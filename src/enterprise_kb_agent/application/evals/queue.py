"""评测运行的内联执行与 RocketMQ 事务 outbox。"""

from __future__ import annotations

from typing import Any, Callable, Protocol


class EvaluationQueue(Protocol):
    backend: str

    def submit(self, store, payload: dict[str, Any], **run_data) -> dict[str, Any]: ...


class InlineEvaluationQueue:
    backend = "inline"

    def __init__(self, handler: Callable[[str, dict[str, Any]], dict[str, Any]]) -> None:
        self.handler = handler

    def submit(self, store, payload: dict[str, Any], **run_data) -> dict[str, Any]:
        run = store.create_eval_run(**run_data, status="queued")
        return self.handler(run["run_id"], payload)


class RocketMQEvaluationQueue:
    backend = "rocketmq"

    def __init__(self, settings) -> None:
        if not settings.effective_database_url or not settings.rocketmq_endpoints:
            raise ValueError("RocketMQ evaluation queue requires PostgreSQL and GOV_SERVICE_AGENT_ROCKETMQ_ENDPOINTS")
        self.settings = settings

    def submit(self, store, payload: dict[str, Any], **run_data) -> dict[str, Any]:
        if not hasattr(store, "engine"):
            raise RuntimeError("RocketMQ evaluation queue requires a PostgreSQL task store")
        return store.create_eval_run(
            **run_data, status="queued", queue_payload=payload, queue_settings=self.settings,
        )


def build_evaluation_queue(settings, *, inline_handler) -> EvaluationQueue:
    backend = settings.evaluation_queue_backend.strip().lower()
    if backend == "rocketmq":
        return RocketMQEvaluationQueue(settings)
    if backend == "inline":
        return InlineEvaluationQueue(inline_handler)
    raise ValueError(f"Unsupported evaluation queue backend: {settings.evaluation_queue_backend}")
