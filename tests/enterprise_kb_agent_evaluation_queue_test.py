"""真实 PostgreSQL 上验证 outbox 与并发领取；每次测试会话创建独立数据库。"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from enterprise_kb_agent.application.evals.queue import RocketMQEvaluationQueue
from enterprise_kb_agent.application.evals.transport import dispatch_one, rocketmq_client
from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.storage.repository.evaluation import EvaluationRepository
from enterprise_kb_agent.storage.repository.evaluation_queue import EvaluationLeaseLost, EvaluationQueueRepository


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def queue_engine():
    url = os.getenv("EVAL_QUEUE_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set EVAL_QUEUE_TEST_DATABASE_URL to run PostgreSQL queue integration tests")
    admin = create_engine(url, isolation_level="AUTOCOMMIT")
    database = "eval_queue_test_" + uuid4().hex
    with admin.connect() as connection:
        connection.exec_driver_sql(f'CREATE DATABASE "{database}"')
    engine = create_engine(make_url(url).set(database=database), pool_size=8)
    try:
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
            with connection.connection.driver_connection.cursor() as cursor:
                cursor.execute((ROOT / "sql/postgresql/declaration_qa_postgresql_all.sql").read_text(encoding="utf-8"))
                # 单独迁移在全量初始化后再次执行应当幂等。
                cursor.execute((ROOT / "sql/postgresql/020_evaluation_queue.sql").read_text(encoding="utf-8"))
                cursor.execute((ROOT / "sql/postgresql/021_chunk_evaluation.sql").read_text(encoding="utf-8"))
        yield engine
    finally:
        engine.dispose()
        with admin.connect() as connection:
            connection.exec_driver_sql(f'DROP DATABASE "{database}" WITH (FORCE)')
        admin.dispose()


@pytest.fixture
def queues(queue_engine):
    with queue_engine.begin() as connection:
        connection.execute(text("TRUNCATE declaration_qa.eval_datasets CASCADE"))
    return EvaluationRepository(queue_engine), EvaluationQueueRepository(queue_engine)


def enqueue(queues, **options):
    store, queue = queues
    settings = GovServiceAgentSettings(
        _env_file=None, GOV_SERVICE_AGENT_DATABASE_URL="postgresql+psycopg://unused",
        GOV_SERVICE_AGENT_ROCKETMQ_ENDPOINTS="localhost:32681", **options,
    )
    dataset = store.create_eval_dataset(name="queue test", description="", cases=[{"query": "test"}])
    run = RocketMQEvaluationQueue(settings).submit(
        store, {"dataset_id": dataset["dataset_id"], "top_k": 4},
        dataset_id=dataset["dataset_id"], note="", top_k=4,
    )
    return run["run_id"]


def job_row(queue, run_id):
    with queue.engine.connect() as connection:
        return dict(connection.execute(text("SELECT * FROM declaration_qa.eval_jobs WHERE run_uid=:run"), {"run": run_id}).mappings().one())


def make_due(queue, run_id):
    with queue.engine.begin() as connection:
        connection.execute(text("UPDATE declaration_qa.eval_jobs SET ready_at=clock_timestamp() - interval '1 second', dispatch_until=NULL WHERE run_uid=:run"), {"run": run_id})


def expire(queue, run_id):
    with queue.engine.begin() as connection:
        connection.execute(text("UPDATE declaration_qa.eval_jobs SET lease_until=clock_timestamp() - interval '1 second' WHERE run_uid=:run"), {"run": run_id})


def test_atomic_enqueue_rolls_back_run_if_outbox_fails(queues, monkeypatch):
    store, queue = queues
    def fail(*args):
        raise RuntimeError("outbox unavailable")
    monkeypatch.setattr("enterprise_kb_agent.storage.repository.evaluation.insert_evaluation_job", fail)
    with pytest.raises(RuntimeError, match="outbox unavailable"):
        enqueue(queues)
    with queue.engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM declaration_qa.eval_runs")) == 0
        assert connection.scalar(text("SELECT count(*) FROM declaration_qa.eval_jobs")) == 0


def test_concurrent_delivery_claims_exactly_once_and_success_stops_replay(queues):
    store, queue = queues
    run_id = enqueue(queues)
    barrier = Barrier(6)
    def claim(_):
        barrier.wait()
        return queue.claim(run_id, 90)
    with ThreadPoolExecutor(max_workers=6) as pool:
        claims = list(pool.map(claim, range(6)))
    winners = [value for value in claims if value]
    assert len(winners) == 1
    assert job_row(queue, run_id)["attempts"] == 1
    queue.finish(run_id, winners[0]["attempt_token"], {"status": "succeeded", "gate_result": {"passed": False}})
    assert queue.claim(run_id, 90) is None
    assert queue.claim_dispatch() is None
    assert store.get_eval_run(run_id)["status"] == "succeeded"


def test_crash_recovery_fences_old_writes_and_restarts_without_duplicate_items(queues):
    store, queue = queues
    run_id = enqueue(queues)
    first = queue.claim(run_id, 90)
    store.execution = (run_id, first["attempt_token"])
    item = store.append_eval_run_item(run_id=run_id, item={"query": "partial"})
    store.append_eval_scores(item_id=item["item_id"], scores=[{"metric_name": "partial", "score": 1}])
    expire(queue, run_id)
    assert queue.recover_one()
    assert store.get_eval_run(run_id)["status"] == "queued"
    assert queue.claim(run_id, 90) is None  # 重试退避期间的旧消息不能触发执行。
    with pytest.raises(EvaluationLeaseLost):
        store.append_eval_run_item(run_id=run_id, item={"query": "stale"})
    with pytest.raises(EvaluationLeaseLost):
        store.append_eval_scores(item_id=item["item_id"], scores=[])
    with pytest.raises(EvaluationLeaseLost):
        queue.finish(run_id, first["attempt_token"], {"status": "succeeded"})
    with pytest.raises(EvaluationLeaseLost):
        store.finish_eval_run(run_id=run_id, status="succeeded", metrics={})
    make_due(queue, run_id)
    second = queue.claim(run_id, 90)
    assert second["attempt_token"] != first["attempt_token"]
    assert store.get_eval_run(run_id)["items"] == []
    with queue.engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM declaration_qa.eval_scores")) == 0


def test_retries_back_off_and_exhaust_in_dead_letter(queues):
    store, queue = queues
    run_id = enqueue(queues, GOV_SERVICE_AGENT_EVAL_JOB_MAX_RETRIES=2)
    for attempt in range(1, 4):
        job = queue.claim(run_id, 90)
        assert job["attempts"] == attempt
        queue.finish(run_id, job["attempt_token"], {"status": "failed", "error_message": "temporary"}, retryable=True)
        row = job_row(queue, run_id)
        if attempt < 3:
            assert store.get_eval_run(run_id)["status"] == "queued"
            assert abs((row["ready_at"] - row["updated_at"]).total_seconds() - 10 * 3 ** (attempt - 1)) < 1
            assert not row["dead_letter"]
            make_due(queue, run_id)
        else:
            assert row["dead_letter"] and row["ready_at"] is None
            assert store.get_eval_run(run_id)["status"] == "failed"
            assert queue.claim_dispatch() is None


def test_permanent_error_is_not_retried(queues):
    store, queue = queues
    run_id = enqueue(queues)
    job = queue.claim(run_id, 90)
    queue.finish(run_id, job["attempt_token"], {"status": "failed", "error_message": "ValueError"})
    assert job_row(queue, run_id)["dead_letter"]
    assert queue.claim_dispatch() is None


def test_heartbeat_extends_lease_but_never_execution_deadline(queues):
    _, queue = queues
    run_id = enqueue(queues)
    job = queue.claim(run_id, 10)
    before = job_row(queue, run_id)
    queue.heartbeat(run_id, job["attempt_token"], 90)
    after = job_row(queue, run_id)
    assert after["lease_until"] > before["lease_until"]
    assert after["deadline_at"] == before["deadline_at"]
    with queue.engine.begin() as connection:
        connection.execute(text("UPDATE declaration_qa.eval_jobs SET deadline_at=clock_timestamp() - interval '1 second' WHERE run_uid=:run"), {"run": run_id})
    with pytest.raises(EvaluationLeaseLost):
        queue.heartbeat(run_id, job["attempt_token"], 90)
    assert queue.recover_one()


def test_send_failure_and_lost_delivery_are_recoverable(queues):
    _, queue = queues
    run_id = enqueue(queues)
    class Producer:
        def send(self, message):
            assert message.body == run_id.encode()
            assert message.topic == "evaluation-runs"
            raise TimeoutError("send timed out")
    with pytest.raises(TimeoutError):
        dispatch_one(queue, Producer(), "evaluation-runs")
    row = job_row(queue, run_id)
    assert row["dispatch_error"] == "TimeoutError"
    assert queue.claim_dispatch() is None
    make_due(queue, run_id)
    old = queue.claim_dispatch()
    make_due(queue, run_id)
    current = queue.claim_dispatch()
    queue.send_failed(*old, "stale sender")
    assert job_row(queue, run_id)["dispatch_token"] == current[1]
    assert job_row(queue, run_id)["dispatch_error"] == ""


@pytest.mark.parametrize("single_case", [False, True])
def test_api_returns_202_with_atomic_job_and_exact_parameters(queues, monkeypatch, single_case):
    from fastapi.testclient import TestClient
    from enterprise_kb_agent.api.server.app import create_app
    from enterprise_kb_agent.api.server.routes import evaluation

    store, queue = queues
    settings = GovServiceAgentSettings(
        _env_file=None, GOV_SERVICE_AGENT_DATABASE_URL="postgresql+psycopg://unused",
        GOV_SERVICE_AGENT_ROCKETMQ_ENDPOINTS="localhost:32681",
    )
    dataset = store.create_eval_dataset(name="API queue", description="", cases=[{"query": "case"}])
    dataset_id = dataset["dataset_id"]
    case_id = store.list_eval_cases(dataset_id)[0]["case_id"]
    monkeypatch.setattr(evaluation, "workflow", SimpleNamespace(audit_store=store))
    monkeypatch.setattr(evaluation, "evaluation_queue", RocketMQEvaluationQueue(settings))
    monkeypatch.setattr(evaluation, "ensure_knowledge_base_fresh", lambda: None)
    monkeypatch.setattr(evaluation, "runtime_snapshot", lambda: {})
    path = f"/api/declaration-qa/evaluation/datasets/{dataset_id}"
    if single_case:
        path += f"/cases/{case_id}"
    with TestClient(create_app()) as client:
        response = client.post(path + "/runs", json={"top_k": 7, "use_ragas": True, "run_retrieval_ablation": True})
    assert response.status_code == 202, response.text
    run = response.json()
    assert run["status"] == "queued"
    assert job_row(queue, run["run_id"])["payload"] == {
        "dataset_id": dataset_id, "case_id": case_id if single_case else "", "top_k": 7,
        "use_ragas": True, "run_retrieval_ablation": True,
    }


def test_real_rocketmq_dispatch_renew_and_ack(queues):
    endpoint = os.getenv("EVAL_QUEUE_TEST_ROCKETMQ_ENDPOINTS")
    if not endpoint:
        pytest.skip("Set EVAL_QUEUE_TEST_ROCKETMQ_ENDPOINTS to a dedicated RocketMQ test deployment")
    store, queue = queues
    run_id = enqueue(queues)
    settings = GovServiceAgentSettings(_env_file=None, GOV_SERVICE_AGENT_ROCKETMQ_ENDPOINTS=endpoint)
    with rocketmq_client(settings, producer=True) as producer, rocketmq_client(settings, producer=False) as consumer:
        assert dispatch_one(queue, producer, settings.evaluation_rocketmq_topic)
        deadline = monotonic() + 30
        received = None
        while monotonic() < deadline and received is None:
            for message in consumer.receive(1, invisible_duration=20):
                if message.body == run_id.encode():
                    received = message
                else:
                    consumer.ack(message)
        assert received is not None
        job = queue.claim(run_id, 90)
        for _ in range(2):
            queue.heartbeat(run_id, job["attempt_token"], 90)
            consumer.change_invisible_duration(received, 30)
        queue.finish(run_id, job["attempt_token"], {"status": "succeeded"})
        consumer.ack(received)
        assert queue.claim(run_id, 90) is None
        assert store.get_eval_run(run_id)["status"] == "succeeded"


def test_chunk_evaluation_snapshot_survives_database_read_and_annotation(queues):
    from enterprise_kb_agent.application.evals.evaluators import evaluate_retrieval
    from enterprise_kb_agent.api.schemas import EvaluationRunItemResponse

    store, queue = queues
    run_id = enqueue(queues)
    job = queue.claim(run_id, 90)
    store.execution = (run_id, job["attempt_token"])
    scores, _, records = evaluate_retrieval(
        [{"doc_id": "same-doc", "chunk_id": "a"}],
        expected_doc_ids=["same-doc"], expected_chunk_ids=["a", "b"], top_k=5,
    )
    item = store.append_eval_run_item(run_id=run_id, item={
        "query": "chunk test", "retrieval_evaluation": records[0]["raw_result"], "rule_scores": scores,
    })
    assert item["retrieval_evaluation"]["matched_chunk_ids"]["5"] == ["a"]
    saved = EvaluationRunItemResponse.model_validate(store.get_eval_run(run_id)["items"][0])
    assert saved.retrieval_evaluation["expected_chunk_ids"] == ["a", "b"]
    assert saved.rule_scores["retrieval_recall_at_5"] == 0.5
    annotated = store.annotate_eval_item(item_id=item["item_id"], label="pass", comment="checked")
    assert annotated["retrieval_evaluation"] == item["retrieval_evaluation"]
