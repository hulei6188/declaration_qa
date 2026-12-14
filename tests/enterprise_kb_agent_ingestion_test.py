from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from threading import Barrier
from types import SimpleNamespace

import pytest

from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.indexing.changes import INGESTION_KEY, source_metadata
from enterprise_kb_agent.indexing.jobs import InMemoryIndexJobStore
from enterprise_kb_agent.indexing.queue import InlineIndexQueue, RQIndexQueue
from enterprise_kb_agent.indexing.service.documents import process_document_index
from enterprise_kb_agent.indexing.service.processor import process_index_job, process_index_job_inline
from enterprise_kb_agent.rag.engine.in_memory import InMemoryRAGEngine
from enterprise_kb_agent.rag.model_providers.embeddings.hash_embedding_provider import HashEmbeddingProvider


class CountingEmbeddings(HashEmbeddingProvider):
    def __init__(self):
        super().__init__(dimension=96)
        self.calls = 0
        self.failures = 0

    def embed_documents(self, texts):
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise ConnectionError("embedding temporarily unavailable")
        return super().embed_documents(texts)


class RecordingStore:
    def __init__(self):
        self.records = {}
        self.chunks = {}
        self.writes = []

    def persist_document(self, document, chunks):
        record = {**asdict(document), "document_id": document.id, "raw_text": document.content, "chunk_count": len(chunks)}
        self.records[document.id] = record
        self.chunks[document.id] = list(chunks)
        self.writes.append(record)

    def get_document_record(self, document_id):
        return self.records.get(document_id)

    def list_document_records(self, *, status=None):
        return [record for record in self.records.values() if not status or record["status"] == status]

    def get_document_chunks(self, document_id):
        return list(self.chunks.get(document_id) or [])


@pytest.fixture
def ingestion(tmp_path, monkeypatch):
    monkeypatch.setattr("enterprise_kb_agent.rag.engine.embeddings.time.sleep", lambda _: None)
    settings = GovServiceAgentSettings(
        _env_file=None,
        GOV_SERVICE_AGENT_DOCUMENT_PARSER_PROVIDER="native",
        GOV_SERVICE_AGENT_ATTACHMENT_INDEXING_ENABLED=False,
        GOV_SERVICE_AGENT_IMAGE_SUMMARY_ENABLED=False,
        GOV_SERVICE_AGENT_INDEX_JOB_MAX_RETRIES=2,
        GOV_SERVICE_AGENT_UPLOAD_DIR=str(tmp_path),
    )
    provider = CountingEmbeddings()
    workflow = SimpleNamespace(
        rag_engine=InMemoryRAGEngine(embedding_provider=provider),
        audit_store=RecordingStore(), close=lambda: None,
    )
    return SimpleNamespace(settings=settings, provider=provider, workflow=workflow, jobs=InMemoryIndexJobStore(), tmp_path=tmp_path)


def file_payload(env, content="公司发布规范：上线必须经过代码评审和回归验证。", *, document_id="doc-guide"):
    path = env.tmp_path / f"{document_id}.txt"
    path.write_text(content, encoding="utf-8")
    return {
        "input_type": "file", "document_id": document_id, "file_path": str(path),
        "filename": "guide.txt", "content_type": "text/plain", "title": "发布规范",
        "region_code": "340000", "policy_version": "2025", "status": "published",
        "source_url": "", "audit_node": "", "chunking_strategy": "parent_child",
        "metadata": {"acl_tokens": ["dept:tech"]},
    }


def run_document(env, payload):
    return process_document_index(payload, workflow=env.workflow, settings=env.settings)


def version_payload(env, source_id, content, *, document_id="doc-version"):
    source = env.workflow.audit_store.get_document_record(source_id)
    payload = file_payload(env, content, document_id=document_id)
    payload.update({
        "base_document_id": source_id, "version_group_uid": source["version_group_uid"],
        "version_no": 2, "status": "draft", "rollout_percent": 0,
        "metadata": source_metadata(source["metadata"]),
    })
    return payload


def run_job(env, payload):
    job = env.jobs.create_index_job(job_type="document_index", payload=payload)
    return process_index_job_inline(job["job_uid"], workflow=env.workflow, job_store=env.jobs, settings=env.settings)


def test_identical_upload_skips_parser_and_embeddings(ingestion, monkeypatch):
    payload = file_payload(ingestion)
    first = run_document(ingestion, payload)
    calls = ingestion.provider.calls
    revision = ingestion.workflow.audit_store.get_document_record(payload["document_id"])["metadata"]["knowledge_revision"]

    def unexpected_parse(**kwargs):
        raise AssertionError("unchanged files must not be parsed again")

    monkeypatch.setattr("enterprise_kb_agent.indexing.service.documents.parse_document_bytes", unexpected_parse)
    second = run_document(ingestion, payload)
    assert second["skipped"] is True
    assert second["document_id"] == first["document_id"]
    assert second["chunks_indexed"] == first["chunks_indexed"] > 0
    assert ingestion.provider.calls == calls
    assert ingestion.workflow.audit_store.get_document_record(payload["document_id"])["metadata"]["knowledge_revision"] == revision


def test_acl_and_embedding_configuration_changes_are_not_skipped(ingestion):
    payload = file_payload(ingestion)
    run_document(ingestion, payload)
    calls = ingestion.provider.calls
    changed = {**payload, "metadata": {"acl_tokens": ["group:oncall"]}}
    assert run_document(ingestion, changed)["skipped"] is False
    assert ingestion.provider.calls == calls + 1
    assert ingestion.workflow.audit_store.get_document_record(payload["document_id"])["metadata"]["acl_tokens"] == ["group:oncall"]
    ingestion.settings.embedding_model = "changed-embedding-model"
    assert run_document(ingestion, changed)["skipped"] is False
    assert ingestion.provider.calls == calls + 2


def test_unchanged_version_returns_source_without_creating_draft(ingestion):
    original = file_payload(ingestion)
    run_document(ingestion, original)
    content = ingestion.workflow.audit_store.get_document_record(original["document_id"])["raw_text"]
    version = version_payload(ingestion, original["document_id"], content)
    calls = ingestion.provider.calls
    result = run_document(ingestion, version)
    assert result["skipped"] is True
    assert result["document_id"] == original["document_id"]
    assert result["version_no"] == 1
    assert ingestion.provider.calls == calls
    assert len(ingestion.workflow.audit_store.records) == 1


def test_changed_file_creates_draft_and_repeated_delivery_keeps_version_number(ingestion):
    original = file_payload(ingestion)
    run_document(ingestion, original)
    version = version_payload(ingestion, original["document_id"], "新版发布规范：必须先演练回滚，再完成灰度验证。")
    result = run_document(ingestion, version)
    assert result["outcome"] == "version_created"
    assert result["version_no"] == 2
    assert result["status"] == "draft"
    assert ingestion.workflow.audit_store.get_document_record(original["document_id"])["status"] == "published"
    assert ingestion.workflow.rag_engine.retrieve("新版发布规范", {"doc_id": version["document_id"]}).sources == []
    calls = ingestion.provider.calls
    repeated = run_document(ingestion, {**version, "version_no": 99})
    assert repeated["skipped"] is True
    assert repeated["version_no"] == 2
    assert ingestion.provider.calls == calls


def test_transient_failure_is_retried_and_retains_stage_history(ingestion):
    ingestion.provider.failures = 4
    result = run_job(ingestion, file_payload(ingestion))
    assert result["status"] == "succeeded"
    assert result["error_message"] == ""
    assert result["payload"]["retry"]["attempts"] == 2
    assert result["payload"]["retry"]["dead_letter"] is False
    assert result["payload"]["retry"]["failures"][0]["stage"] == "embedding_load"
    assert any(stage["stage"] == "retry_wait" for stage in result["payload"]["etl"]["stages"])


def test_exhausted_version_failure_preserves_previous_version(ingestion):
    original = file_payload(ingestion)
    run_document(ingestion, original)
    ingestion.provider.failures = 20
    version = version_payload(ingestion, original["document_id"], "新版发布规范：上线之前完成安全扫描。")
    result = run_job(ingestion, version)
    assert result["status"] == "failed"
    assert result["payload"]["retry"]["attempts"] == 3
    assert result["payload"]["retry"]["dead_letter"] is True
    assert ingestion.workflow.audit_store.get_document_record(version["document_id"])["status"] == "failed"
    assert ingestion.workflow.audit_store.get_document_record(original["document_id"])["status"] == "published"
    assert ingestion.workflow.rag_engine.retrieve("发布规范", {"doc_id": original["document_id"]}).sources


def test_failed_promotion_is_not_recorded_as_complete_or_deduplicated(ingestion, monkeypatch):
    payload = file_payload(ingestion)
    engine = ingestion.workflow.rag_engine
    promote = engine.promote_indexed_chunks

    def fail_promotion(*args):
        raise ConnectionError("keyword index failed during promotion")

    monkeypatch.setattr(engine, "promote_indexed_chunks", fail_promotion)
    with pytest.raises(ConnectionError):
        run_document(ingestion, payload)
    record = ingestion.workflow.audit_store.get_document_record(payload["document_id"])
    assert record["metadata"][INGESTION_KEY]["complete"] is False
    assert all(item["status"] != "published" for item in ingestion.workflow.audit_store.writes)
    assert engine.documents() == []
    monkeypatch.setattr(engine, "promote_indexed_chunks", promote)
    assert run_document(ingestion, payload)["skipped"] is False
    assert ingestion.workflow.audit_store.get_document_record(payload["document_id"])["metadata"][INGESTION_KEY]["complete"] is True


def test_concurrent_duplicate_jobs_embed_once(ingestion):
    payload = file_payload(ingestion)
    barrier = Barrier(2)

    def submit():
        barrier.wait(timeout=5)
        return run_job(ingestion, dict(payload))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: submit(), range(2)))
    assert all(result["status"] == "succeeded" for result in results)
    assert sorted(result["payload"]["skipped"] for result in results) == [False, True]
    assert ingestion.provider.calls == 1


def test_rq_worker_reraises_failures_to_enable_queue_retry(ingestion, monkeypatch):
    from enterprise_kb_agent.indexing import tasks
    import rq

    ingestion.provider.failures = 4
    job = ingestion.jobs.create_index_job(job_type="document_index", payload=file_payload(ingestion))
    monkeypatch.setattr(tasks, "get_settings", lambda: ingestion.settings)
    monkeypatch.setattr(tasks, "create_workflow", lambda settings: ingestion.workflow)
    monkeypatch.setattr(tasks, "create_index_job_store", lambda workflow: ingestion.jobs)
    monkeypatch.setattr(rq, "get_current_job", lambda: SimpleNamespace(retries_left=1))
    with pytest.raises(ConnectionError):
        tasks.process_index_job_task(job["job_uid"])
    stored = ingestion.jobs.get_index_job(job["job_uid"])
    assert stored["status"] == "pending"
    assert stored["completed_at"] is None
    assert stored["payload"]["etl"]["current_stage"] == "retry_wait"


def test_rq_dispatch_has_bounded_retry_intervals(ingestion, monkeypatch):
    import redis
    import rq

    captured = {}

    class Queue:
        def __init__(self, *args, **kwargs):
            pass

        def enqueue(self, *args, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(id="rq-job")

    ingestion.settings.redis_url = "redis://127.0.0.1:6379/0"
    monkeypatch.setattr(redis.Redis, "from_url", lambda value: object())
    monkeypatch.setattr(rq, "Queue", Queue)
    RQIndexQueue(ingestion.settings).enqueue("job-1")
    assert captured["retry"].max == 2
    assert captured["retry"].intervals == [10, 30]
    assert captured["failure_ttl"] > 0


@pytest.fixture
def client(ingestion, monkeypatch):
    from fastapi.testclient import TestClient
    from enterprise_kb_agent.api.server import dependencies, knowledge_admin, runtime
    from enterprise_kb_agent.api.server.routes import knowledge
    from enterprise_kb_agent.api.server.app import create_app

    queue = InlineIndexQueue(lambda uid: process_index_job_inline(uid, workflow=ingestion.workflow, job_store=ingestion.jobs, settings=ingestion.settings))
    for module in (runtime, knowledge):
        monkeypatch.setattr(module, "settings", ingestion.settings)
        monkeypatch.setattr(module, "index_job_store", ingestion.jobs)
        monkeypatch.setattr(module, "index_queue", queue)
    monkeypatch.setattr(dependencies, "settings", ingestion.settings)
    monkeypatch.setattr(runtime, "workflow", ingestion.workflow)
    monkeypatch.setattr(knowledge_admin, "workflow", ingestion.workflow)
    return TestClient(create_app())


def test_api_upload_version_deduplication_and_acl_inheritance(client, ingestion):
    data = "发布规范要求先评审再上线。".encode("utf-8")
    original = client.post(
        "/api/declaration-qa/knowledge/upload",
        data={"metadata": '{"acl_tokens":["dept:tech"]}'},
        files={"file": ("guide.txt", data, "text/plain")},
    ).json()
    path = f"/api/declaration-qa/knowledge/documents/{original['document_id']}/versions/upload"
    same = client.post(path, files={"file": ("guide.txt", data, "text/plain")})
    assert same.status_code == 200
    assert same.json()["skipped"] is True
    assert same.json()["document_id"] == original["document_id"]
    updated_data = "发布规范新增上线前回滚演练。".encode("utf-8")
    updated = client.post(path, files={"file": ("guide.txt", updated_data, "text/plain")}).json()
    assert updated["status"] == "draft"
    assert updated["version_no"] == 2
    assert updated["skipped"] is False
    duplicate = client.post(path, files={"file": ("guide.txt", updated_data, "text/plain")}).json()
    assert duplicate["document_id"] == updated["document_id"]
    assert duplicate["version_no"] == 2
    assert duplicate["skipped"] is True
    record = ingestion.workflow.audit_store.get_document_record(updated["document_id"])
    assert record["metadata"]["acl_tokens"] == ["dept:tech"]


def test_identical_text_submission_is_idempotent(client, ingestion):
    request = {"title": "发布规范", "content": "发布前必须完成回滚演练。"}
    first = client.post("/api/declaration-qa/knowledge/documents", json=request).json()
    second = client.post("/api/declaration-qa/knowledge/documents", json=request).json()
    assert first["document_id"] == second["document_id"]
    assert second["skipped"] is True
    assert ingestion.provider.calls == 1


def test_queue_dispatch_failure_can_be_retried_from_api(client, ingestion, monkeypatch):
    from enterprise_kb_agent.api.server.routes import knowledge

    queue = knowledge.index_queue

    class UnavailableQueue:
        backend = "rq"

        def enqueue(self, job_uid):
            raise ConnectionError("queue temporarily unavailable")

    monkeypatch.setattr(knowledge, "index_queue", UnavailableQueue())
    response = client.post("/api/declaration-qa/knowledge/documents", json={"title": "恢复验证", "content": "恢复后重新检查发布规范。"}).json()
    job_id = response["job_id"]
    failed = client.get(f"/api/declaration-qa/index-jobs/{job_id}").json()
    assert failed["status"] == "failed"
    assert failed["payload"]["retry"]["failed_stage"] == "queue"
    monkeypatch.setattr(knowledge, "index_queue", queue)
    retried = client.post(f"/api/declaration-qa/index-jobs/{job_id}/retry").json()
    assert retried["status"] == "succeeded"
    assert retried["payload"]["retry"]["manual_retries"] == 1


def test_retry_does_not_enqueue_an_active_job(client, ingestion):
    job = ingestion.jobs.create_index_job(job_type="document_index", payload=file_payload(ingestion))
    response = client.post(f"/api/declaration-qa/index-jobs/{job['job_uid']}/retry")
    assert response.status_code == 409


def test_publish_and_unpublish_synchronize_retrieval_visibility(client, ingestion):
    original = client.post("/api/declaration-qa/knowledge/documents", json={
        "title": "发布规范", "content": "上线必须经过代码评审。",
    }).json()
    version = client.post(f"/api/declaration-qa/knowledge/documents/{original['document_id']}/versions", json={
        "content": "新版本增加蓝绿发布与自动回滚要求。",
    }).json()
    version_id = version["document_id"]
    query_filter = {"doc_id": version_id}
    assert ingestion.workflow.rag_engine.retrieve("蓝绿发布", query_filter).sources == []
    published = client.post(f"/api/declaration-qa/knowledge/documents/{version_id}/publish")
    assert published.status_code == 200
    assert published.json()["status"] == "published"
    assert ingestion.workflow.rag_engine.retrieve("蓝绿发布", query_filter).sources
    assert ingestion.workflow.audit_store.get_document_record(version_id)["metadata"]["doc_status"] == "published"
    unpublished = client.post(f"/api/declaration-qa/knowledge/documents/{version_id}/unpublish")
    assert unpublished.json()["status"] == "deprecated"
    assert ingestion.workflow.rag_engine.retrieve("蓝绿发布", query_filter).sources == []


def test_failed_publish_is_retryable_without_reparsing_file(client, ingestion):
    original = client.post("/api/declaration-qa/knowledge/documents", json={
        "title": "发布恢复", "content": "发布之前完成检查。", "status": "draft",
    }).json()
    ingestion.provider.failures = 20
    pending = client.post(f"/api/declaration-qa/knowledge/documents/{original['document_id']}/publish").json()
    job_id = pending["job_id"]
    failed = client.get(f"/api/declaration-qa/index-jobs/{job_id}").json()
    assert failed["status"] == "failed"
    ingestion.provider.failures = 0
    retried = client.post(f"/api/declaration-qa/index-jobs/{job_id}/retry").json()
    assert retried["status"] == "succeeded"
    assert retried["payload"]["status"] == "published"
    assert ingestion.workflow.rag_engine.retrieve("发布检查", {"doc_id": original["document_id"]}).sources


def test_configuration_rebuild_does_not_turn_published_version_into_draft(client, ingestion):
    original = client.post("/api/declaration-qa/knowledge/documents", json={
        "title": "发布保留", "content": "原版要求完成检查。",
    }).json()
    path = f"/api/declaration-qa/knowledge/documents/{original['document_id']}/versions"
    request = {"content": "新版要求检查并记录回滚演练结果。"}
    version = client.post(path, json=request).json()
    version_id = version["document_id"]
    assert client.post(f"/api/declaration-qa/knowledge/documents/{version_id}/publish").json()["status"] == "published"
    client.post(f"/api/declaration-qa/knowledge/documents/{version_id}/rollout", json={
        "rollout_percent": 25, "effective_end_time": "2027-12-31",
    })
    ingestion.settings.embedding_model = "updated-embedding-model"
    repeated = client.post(path, json=request).json()
    assert repeated["document_id"] == version_id
    assert repeated["status"] == "published"
    assert repeated["outcome"] == "reindexed"
    assert ingestion.workflow.audit_store.get_document_record(version_id)["rollout_percent"] == 25
    assert ingestion.workflow.audit_store.get_document_record(version_id)["metadata"]["effective_end_time"] == "2027-12-31"


def test_rollout_retry_restores_publication_and_updates_chunk_dates(client, ingestion):
    original = client.post("/api/declaration-qa/knowledge/documents", json={
        "title": "灰度恢复", "content": "灰度发布时检查服务状态。",
    }).json()
    ingestion.provider.failures = 20
    response = client.post(f"/api/declaration-qa/knowledge/documents/{original['document_id']}/rollout", json={
        "rollout_percent": 40, "effective_start_time": "2026-01-01", "effective_end_time": "2027-12-31",
    }).json()
    job_id = response["job_id"]
    assert client.get(f"/api/declaration-qa/index-jobs/{job_id}").json()["status"] == "failed"
    ingestion.provider.failures = 0
    retried = client.post(f"/api/declaration-qa/index-jobs/{job_id}/retry").json()
    assert retried["status"] == "succeeded"
    record = ingestion.workflow.audit_store.get_document_record(original["document_id"])
    assert record["status"] == "published"
    assert record["rollout_percent"] == 40
    chunks = ingestion.workflow.audit_store.get_document_chunks(original["document_id"])
    assert all(chunk.metadata["effective_start_time"] == "2026-01-01" for chunk in chunks)
    assert all(chunk.metadata["effective_end_time"] == "2027-12-31" for chunk in chunks)


def test_in_memory_publish_retry_preserves_indexed_chunks(client, ingestion):
    from enterprise_kb_agent.storage.audit import InMemoryAuditStore

    ingestion.workflow.audit_store = InMemoryAuditStore()
    original = client.post("/api/declaration-qa/knowledge/documents", json={
        "title": "内存发布恢复", "content": "发布前需要完成代码检查。", "status": "draft",
    }).json()
    ingestion.provider.failures = 20
    response = client.post(f"/api/declaration-qa/knowledge/documents/{original['document_id']}/publish").json()
    job_id = response["job_id"]
    assert client.get(f"/api/declaration-qa/index-jobs/{job_id}").json()["status"] == "failed"
    ingestion.provider.failures = 0
    assert client.post(f"/api/declaration-qa/index-jobs/{job_id}/retry").json()["status"] == "succeeded"
    documents = client.get("/api/declaration-qa/knowledge/documents").json()
    assert documents[0]["chunk_count"] > 0
    assert ingestion.workflow.rag_engine.retrieve("发布检查", {"doc_id": original["document_id"]}).sources


def test_partial_external_index_write_is_removed_and_retried(ingestion):
    from enterprise_kb_agent.rag.engine.external_index import ExternalIndexRAGEngine
    from enterprise_kb_agent.storage.cache import InMemoryCacheStore

    class Vectors:
        backend = "test"

        def __init__(self):
            self.chunks = {}

        def delete_by_doc(self, doc_id):
            self.chunks = {key: chunk for key, chunk in self.chunks.items() if chunk.doc_id != doc_id}

        def upsert(self, chunk, vector):
            self.chunks[chunk.id] = chunk

        def flush(self):
            pass

    class Keywords(Vectors):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def upsert_chunks(self, chunks):
            self.calls += 1
            if self.calls == 2:
                raise ConnectionError("fulltext promotion failed")
            self.chunks.update({chunk.id: chunk for chunk in chunks})

    vectors, keywords = Vectors(), Keywords()
    ingestion.workflow.rag_engine = ExternalIndexRAGEngine(
        vector_index=vectors, keyword_index=keywords, chunk_store=ingestion.workflow.audit_store,
        cache_store=InMemoryCacheStore(), embedding_provider=ingestion.provider,
    )
    payload = file_payload(ingestion)
    with pytest.raises(ConnectionError):
        run_document(ingestion, payload)
    assert vectors.chunks == {}
    assert keywords.chunks == {}
    assert ingestion.workflow.audit_store.get_document_record(payload["document_id"])["metadata"][INGESTION_KEY]["complete"] is False
    assert run_document(ingestion, payload)["skipped"] is False
    assert all(chunk.metadata["doc_status"] == "published" for chunk in vectors.chunks.values())
    assert all(chunk.metadata["doc_status"] == "published" for chunk in keywords.chunks.values())


def test_retry_uses_original_version_input_instead_of_noop_result(client, ingestion):
    request = {"title": "输入保留", "content": "版本更新需要保留原始请求。"}
    original = client.post("/api/declaration-qa/knowledge/documents", json=request).json()
    version = client.post(f"/api/declaration-qa/knowledge/documents/{original['document_id']}/versions", json={"content": request["content"]}).json()
    assert version["skipped"] is True
    job_id = version["job_id"]
    stored = client.get(f"/api/declaration-qa/index-jobs/{job_id}").json()
    submitted_id = stored["payload"]["input"]["document_id"]
    assert submitted_id != original["document_id"]
    original_revision = ingestion.workflow.audit_store.get_document_record(original["document_id"])["metadata"]["knowledge_revision"]
    ingestion.settings.embedding_model = "updated-embedding-model"
    retried = client.post(f"/api/declaration-qa/index-jobs/{job_id}/retry").json()
    assert retried["status"] == "succeeded"
    assert retried["payload"]["document_id"] == submitted_id
    assert retried["payload"]["status"] == "draft"
    assert ingestion.workflow.audit_store.get_document_record(original["document_id"])["metadata"]["knowledge_revision"] == original_revision
