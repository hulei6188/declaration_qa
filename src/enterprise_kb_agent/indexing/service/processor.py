"""索引任务分发处理。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.indexing.jobs import IndexJobStore
from enterprise_kb_agent.indexing.locks import document_index_lock
from enterprise_kb_agent.indexing.service.delete import process_document_delete
from enterprise_kb_agent.indexing.service.documents import process_document_index
from enterprise_kb_agent.indexing.service.reindex import process_reindex
from enterprise_kb_agent.indexing.service.refresh import process_document_refresh

if TYPE_CHECKING:
    from enterprise_kb_agent.application.workflow import GovServiceAgentWorkflow


def process_index_job(
    job_uid: str,
    *,
    workflow: GovServiceAgentWorkflow,
    job_store: IndexJobStore,
    settings: GovServiceAgentSettings,
    retries_remaining: int = 0,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """执行索引任务并更新任务状态。"""
    item = job_store.get_index_job(job_uid)
    if not item:
        raise ValueError(f"Index job not found: {job_uid}")
    job_type = str(item.get("job_type") or "")
    payload = dict(item.get("payload") or {})
    job_input = dict(payload["input"]) if isinstance(payload.get("input"), dict) else {
        key: value for key, value in payload.items()
        if key not in {"etl", "retry", "outcome", "skipped", "chunks_indexed", "documents_indexed", "attachments", "message", "content_hash"}
    }
    payload["input"] = job_input
    stage_history = list((payload.get("etl") or {}).get("stages") or [])
    attempt = int((payload.get("retry") or {}).get("attempts") or 0) + 1
    payload["retry"] = {
        **(payload.get("retry") or {}),
        "attempts": attempt,
        "remaining": max(0, retries_remaining),
        "dead_letter": False,
    }

    def update_stage(stage: str, progress: int, message: str, details: dict[str, Any] | None = None) -> None:
        nonlocal payload, stage_history
        event = {
            "stage": stage,
            "progress": max(0, min(100, int(progress))),
            "message": message,
            "details": details or {},
            "attempt": attempt,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        stage_history = [*stage_history, event][-200:]
        payload = {
            **payload,
            "etl": {
                "current_stage": stage,
                "stages": stage_history,
                "last_message": message,
                "last_details": details or {},
            },
        }
        job_store.update_index_job(
            job_uid=job_uid,
            status="running",
            progress=progress,
            message=message,
            payload=payload,
        )

    update_stage("accepted", 10, "索引任务已接收", {"job_type": job_type, "attempt": attempt})
    try:
        if job_type == "document_index":
            with document_index_lock(job_input, settings):
                result = process_document_index(
                    job_input,
                    workflow=workflow,
                    settings=settings,
                    job_uid=job_uid,
                    stage_callback=update_stage,
                )
        elif job_type == "document_refresh":
            with document_index_lock(job_input, settings):
                result = process_document_refresh(job_input, workflow=workflow, job_uid=job_uid, stage_callback=update_stage)
        elif job_type == "knowledge_base_reindex":
            update_stage("reindex", 40, "Knowledge base reindex started", {})
            result = process_reindex(workflow)
        elif job_type == "document_delete":
            update_stage("delete", 40, "Document delete started", {"document_id": payload.get("document_id") or ""})
            result = process_document_delete(job_input, workflow=workflow)
        else:
            raise ValueError(f"Unsupported index job type: {job_type}")
        return job_store.update_index_job(
            job_uid=job_uid,
            status="succeeded",
            progress=100,
            message=result.get("message", "Index job succeeded"),
            payload={**payload, **result},
        )
    except Exception as exc:
        failed_stage = (payload.get("etl") or {}).get("current_stage") or "accepted"
        retrying = retries_remaining > 0
        message = f"处理失败，等待自动重试（第 {attempt} 次尝试）" if retrying else "重试已用尽，请检查失败原因后手动重试"
        failure = {
            "stage": failed_stage, "attempt": attempt,
            "error": str(exc), "at": datetime.now(timezone.utc).isoformat(),
        }
        payload = {
            **payload,
            "retry": {
                **payload["retry"],
                "dead_letter": not retrying,
                "failed_stage": failed_stage,
                "failures": [*(payload["retry"].get("failures") or []), failure][-20:],
            },
            "etl": {
                **(payload.get("etl") or {}),
                "current_stage": "retry_wait" if retrying else "dead_letter",
                "last_message": message,
                "last_details": failure,
                "stages": [*stage_history, {**failure, "stage": "retry_wait" if retrying else "dead_letter", "message": message}][-200:],
            },
        }
        result = job_store.update_index_job(
            job_uid=job_uid,
            status="pending" if retrying else "failed",
            progress=0 if retrying else 100,
            message=message,
            error_message=str(exc),
            payload=payload,
        )
        if raise_on_error:
            raise
        return result


def process_index_job_inline(job_uid: str, *, workflow, job_store, settings) -> dict:
    """Development queue uses the same bounded retries without sleeping inside an HTTP request."""
    for remaining in range(settings.index_job_max_retries, -1, -1):
        result = process_index_job(
            job_uid, workflow=workflow, job_store=job_store, settings=settings,
            retries_remaining=remaining,
        )
        if result["status"] != "pending":
            return result
    return result
