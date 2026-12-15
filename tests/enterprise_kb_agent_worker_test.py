import multiprocessing
import os
import time
from threading import Event
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from enterprise_kb_agent.application.evals import worker
from enterprise_kb_agent.application.evals.transport import decode_run_id
from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.storage.repository.evaluation_queue import EvaluationLeaseLost


RUN_ID = "eval-run-" + "a" * 32


def settings(**overrides):
    return GovServiceAgentSettings(_env_file=None, **overrides)


def child_hangs(pipe, *args):
    time.sleep(30)


def child_returns(pipe, *args):
    time.sleep(2)
    pipe.send({"result": {"status": "succeeded", "gate_result": {"passed": False}}, "retryable": False})


def child_crashes(pipe, *args):
    os._exit(9)


class Consumer:
    def __init__(self, body=RUN_ID.encode()):
        self.message = SimpleNamespace(body=body)
        self.acks = []
        self.renewals = []

    def receive(self, *args, **kwargs):
        return [self.message]

    def ack(self, message):
        self.acks.append(message)

    def change_invisible_duration(self, message, duration):
        self.renewals.append(duration)


class Repository:
    def __init__(self, job=None):
        self.job = job
        self.finished = []
        self.heartbeats = []

    def claim(self, *args):
        return self.job

    def heartbeat(self, *args):
        self.heartbeats.append(args)

    def finish(self, *args, **kwargs):
        self.finished.append((args, kwargs))


def job(timeout=10):
    return {"run_uid": RUN_ID, "payload": {}, "attempt_token": "token", "timeout_seconds": timeout}


@pytest.mark.parametrize("values", [
    {"GOV_SERVICE_AGENT_EVAL_QUEUE_BACKEND": "rq"},
    {"GOV_SERVICE_AGENT_EVAL_ROCKETMQ_TOPIC": "knowledge-sync"},
    {"GOV_SERVICE_AGENT_EVAL_ROCKETMQ_GROUP": "knowledge-indexer"},
    {"GOV_SERVICE_AGENT_EVAL_HEARTBEAT_SECONDS": 60},
    {"GOV_SERVICE_AGENT_EVAL_JOB_TIMEOUT_SECONDS": 0},
])
def test_invalid_queue_configuration_is_rejected(values):
    with pytest.raises(ValidationError):
        settings(**values)


def test_duplicate_or_terminal_message_does_not_execute(monkeypatch):
    monkeypatch.setattr(worker, "execute_attempt", lambda *args: pytest.fail("duplicate execution"))
    consumer = Consumer()
    assert worker.consume_one(consumer, Repository(), settings(), Event())
    assert consumer.acks == [consumer.message]


def test_malformed_message_is_discarded_without_claiming():
    assert decode_run_id(RUN_ID.encode()) == RUN_ID
    consumer = Consumer(b"not-a-run")
    repository = Repository(job())
    worker.consume_one(consumer, repository, settings(), Event())
    assert consumer.acks
    assert not repository.finished


def test_quality_failure_is_completed_without_retry(monkeypatch):
    outcome = {"result": {"status": "succeeded", "gate_result": {"passed": False}}, "retryable": False}
    monkeypatch.setattr(worker, "execute_attempt", lambda *args: outcome)
    consumer, repository = Consumer(), Repository(job())
    worker.consume_one(consumer, repository, settings(), Event())
    assert repository.finished[0][0][2] == outcome["result"]
    assert repository.finished[0][1] == {"retryable": False}
    assert consumer.acks


def test_ack_waits_for_durable_finish(monkeypatch):
    monkeypatch.setattr(worker, "execute_attempt", lambda *args: {
        "result": {"status": "succeeded"}, "retryable": False,
    })
    consumer, repository = Consumer(), Repository(job())
    def fail(*args, **kwargs):
        raise ConnectionError("database disconnected")
    repository.finish = fail
    with pytest.raises(ConnectionError):
        worker.consume_one(consumer, repository, settings(), Event())
    assert not consumer.acks


def test_lost_lease_does_not_write_or_ack(monkeypatch):
    def lost(*args):
        raise EvaluationLeaseLost("expired")
    monkeypatch.setattr(worker, "execute_attempt", lost)
    consumer, repository = Consumer(), Repository(job())
    worker.consume_one(consumer, repository, settings(), Event())
    assert not consumer.acks
    assert not repository.finished


def test_supervisor_renews_both_leases_and_returns_result():
    consumer, repository = Consumer(), Repository()
    result = worker.execute_attempt(
        job(), repository, consumer, consumer.message,
        settings(GOV_SERVICE_AGENT_EVAL_HEARTBEAT_SECONDS=1), Event(), child_target=child_returns,
    )
    assert result["result"]["status"] == "succeeded"
    assert len(repository.heartbeats) >= 2
    assert len(consumer.renewals) == len(repository.heartbeats)


@pytest.mark.parametrize("target,timeout,error", [
    (child_hangs, 1, TimeoutError),
    (child_crashes, 10, RuntimeError),
])
def test_supervisor_terminates_hung_or_crashed_children(target, timeout, error):
    before = {p.pid for p in multiprocessing.active_children()}
    consumer = Consumer()
    started = time.monotonic()
    with pytest.raises(error):
        worker.execute_attempt(job(timeout), Repository(), consumer, consumer.message, settings(), Event(), child_target=target)
    assert time.monotonic() - started < 12
    assert {p.pid for p in multiprocessing.active_children()} <= before


def test_shutdown_terminates_child():
    stop = Event()
    stop.set()
    consumer = Consumer()
    with pytest.raises(InterruptedError):
        worker.execute_attempt(job(), Repository(), consumer, consumer.message, settings(), stop, child_target=child_hangs)


def test_parent_watchdog_exits_on_closed_pipe():
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=worker._watch_parent, args=(child, 3))
    process.start()
    child.close()
    parent.close()
    process.join(timeout=8)
    try:
        assert not process.is_alive()
        assert process.exitcode == 70
    finally:
        worker._stop_process(process)
        process.close()
