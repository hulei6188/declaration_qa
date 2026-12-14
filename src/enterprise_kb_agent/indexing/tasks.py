"""后台索引任务执行入口。"""

from __future__ import annotations

from enterprise_kb_agent.core.config import get_settings
from enterprise_kb_agent.application.factory import create_index_job_store, create_workflow
from enterprise_kb_agent.indexing.service.processor import process_index_job


def process_index_job_task(job_uid: str) -> dict:
    """创建工作流并处理后台索引任务。"""
    settings = get_settings()
    workflow = create_workflow(settings)
    try:
        job_store = create_index_job_store(workflow)
        from rq import get_current_job

        current_job = get_current_job()
        remaining = int(getattr(current_job, "retries_left", 0) or 0)
        return process_index_job(
            job_uid, workflow=workflow, job_store=job_store, settings=settings,
            retries_remaining=remaining, raise_on_error=True,
        )
    finally:
        workflow.close()
