"""独立 RocketMQ 评测 Worker：投递、租约恢复和受监督的评测子进程。"""

from __future__ import annotations

import logging
import multiprocessing
import os
import signal
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread
from time import monotonic

from sqlalchemy import create_engine, text

from enterprise_kb_agent.application.evals.transport import decode_run_id, dispatch_one, rocketmq_client
from enterprise_kb_agent.core.config import get_settings
from enterprise_kb_agent.storage.repository.evaluation_queue import EvaluationLeaseLost, EvaluationQueueRepository


logger = logging.getLogger(__name__)


def _watch_parent(pipe, silence_seconds):
    """父进程崩溃或续租停滞时退出，避免留下继续调用模型的孤儿进程。"""
    try:
        while pipe.poll(silence_seconds):
            if pipe.recv() != "heartbeat":
                break
    except (EOFError, OSError):
        pass
    os._exit(70)


def _run_child(pipe, run_id, payload, token, silence_seconds):
    Thread(target=_watch_parent, args=(pipe, silence_seconds), daemon=True).start()
    try:
        from enterprise_kb_agent.application.evals.tasks import process_evaluation_run_task

        result = process_evaluation_run_task(run_id, payload, attempt_token=token)
        pipe.send({"result": result, "retryable": False})
    except Exception as exc:
        # 参数/类型错误不会因重试恢复；其余执行异常有界重试。
        pipe.send({
            "result": {"status": "failed", "error_message": f"{type(exc).__name__}: {str(exc)[:900]}"},
            "retryable": not isinstance(exc, (ValueError, TypeError, KeyError, EvaluationLeaseLost)),
        })
    finally:
        pipe.close()


def _stop_process(process):
    if process.is_alive():
        process.terminate()
    process.join(timeout=5)
    if process.is_alive():
        process.kill()
        process.join(timeout=5)
    if process.is_alive():
        raise RuntimeError("Evaluation child could not be stopped")


def execute_attempt(job, repository, consumer, message, settings, stop, *, child_target=_run_child):
    """单次执行有硬超时；监督循环同时续租数据库和消息。"""
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=True)
    process = context.Process(target=child_target, args=(
        child, job["run_uid"], job["payload"], job["attempt_token"], settings.evaluation_lease_seconds,
    ))
    deadline = monotonic() + job["timeout_seconds"]
    next_heartbeat = monotonic()
    started = False
    try:
        process.start()
        started = True
        child.close()
        while True:
            if stop.is_set():
                raise InterruptedError("Evaluation worker shutting down")
            if monotonic() >= deadline:
                raise TimeoutError("Evaluation execution exceeded job timeout")
            if monotonic() >= next_heartbeat:
                repository.heartbeat(job["run_uid"], job["attempt_token"], settings.evaluation_lease_seconds)
                consumer.change_invisible_duration(message, settings.evaluation_invisible_seconds)
                parent.send("heartbeat")
                next_heartbeat = monotonic() + settings.evaluation_heartbeat_seconds
            if parent.poll(0.2):
                try:
                    return parent.recv()
                except EOFError:
                    raise RuntimeError("Evaluation child exited without a result") from None
            if not process.is_alive():
                raise RuntimeError(f"Evaluation child exited with code {process.exitcode}")
    finally:
        if started:
            _stop_process(process)
            process.close()
        child.close()
        parent.close()


def consume_one(consumer, repository, settings, stop):
    messages = consumer.receive(1, invisible_duration=settings.evaluation_invisible_seconds)
    for message in messages:
        try:
            run_id = decode_run_id(message.body)
        except ValueError:
            logger.error("Discarding malformed message on evaluation topic")
            consumer.ack(message)
            continue
        job = repository.claim(run_id, settings.evaluation_lease_seconds)
        if job is None:
            # 重复、终态或未到重试时间；数据库 outbox 负责到期后的再次投递。
            consumer.ack(message)
            continue
        try:
            outcome = execute_attempt(job, repository, consumer, message, settings, stop)
        except EvaluationLeaseLost:
            continue
        except Exception as exc:
            outcome = {"result": {"status": "failed", "error_message": type(exc).__name__}, "retryable": True}
        try:
            repository.finish(run_id, job["attempt_token"], outcome["result"], retryable=outcome["retryable"])
        except EvaluationLeaseLost:
            # 超时/失租不会抢写结果。回收扫描会记录失败并安排有界重试。
            continue
        consumer.ack(message)
    return bool(messages)


def main():
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    if settings.evaluation_queue_backend != "rocketmq":
        raise SystemExit("GOV_SERVICE_AGENT_EVAL_QUEUE_BACKEND=rocketmq is required")
    if not settings.rocketmq_endpoints or not settings.effective_database_url or not settings.effective_evaluation_database_url:
        raise SystemExit("Evaluation worker requires RocketMQ, main PostgreSQL and evaluation PostgreSQL")
    try:
        import rocketmq  # noqa: F401
    except ImportError as exc:
        raise SystemExit("Install rocketmq-python-client before starting the evaluation worker") from exc
    engine = create_engine(settings.effective_database_url, pool_pre_ping=True, connect_args={
        "connect_timeout": 5, "options": "-c statement_timeout=5000 -c lock_timeout=3000",
    })
    repository = EvaluationQueueRepository(engine)
    stop = Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())

    def relay():
        while not stop.is_set():
            try:
                with rocketmq_client(settings, producer=True) as producer:
                    while not stop.is_set():
                        repository.recover_one()
                        if not dispatch_one(repository, producer, settings.evaluation_rocketmq_topic):
                            stop.wait(1)
            except Exception as exc:
                logger.error("Evaluation dispatch unavailable (%s); reconnecting", type(exc).__name__)
                try:
                    repository.recover_one()
                except Exception:
                    logger.exception("Evaluation lease recovery unavailable")
                stop.wait(5)

    def consume():
        while not stop.is_set():
            try:
                with rocketmq_client(settings, producer=False) as consumer:
                    while not stop.is_set():
                        consume_one(consumer, repository, settings, stop)
            except Exception as exc:
                logger.error("Evaluation consumption unavailable (%s); reconnecting", type(exc).__name__)
                stop.wait(5)

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT run_uid FROM declaration_qa.eval_jobs LIMIT 0"))
        with ThreadPoolExecutor(max_workers=settings.evaluation_worker_concurrency + 1) as pool:
            futures = [pool.submit(relay)] + [pool.submit(consume) for _ in range(settings.evaluation_worker_concurrency)]
            try:
                while not stop.wait(1):
                    for future in futures:
                        if future.done():
                            future.result()
                            raise RuntimeError("Evaluation worker loop stopped unexpectedly")
            finally:
                stop.set()
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
