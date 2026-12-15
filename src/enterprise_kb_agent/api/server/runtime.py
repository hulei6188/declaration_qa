"""服务运行时组件。"""

from __future__ import annotations

from atexit import register

from enterprise_kb_agent.application.factory import create_index_job_store, create_workflow
from enterprise_kb_agent.core.config import get_settings
from enterprise_kb_agent.core.runtime import assert_production_ready
from enterprise_kb_agent.application.evals.judge import IndependentJudge
from enterprise_kb_agent.application.evals.queue import build_evaluation_queue
from enterprise_kb_agent.application.evals.runner import EvaluationRunner
from enterprise_kb_agent.application.evaluation_ragas import create_ragas_evaluator
from enterprise_kb_agent.application.factory import create_evaluation_workflow
from enterprise_kb_agent.rag.model_providers.factories import build_agent_model


settings = get_settings()
assert_production_ready(settings)
workflow = create_workflow(settings)
register(workflow.close)
index_job_store = create_index_job_store(workflow)


def require_index_store():
    """同步 API 和索引管理操作都需要持久任务表与 RocketMQ Worker。"""
    from fastapi import HTTPException

    if not settings.rocketmq_endpoints or not hasattr(index_job_store, "engine"):
        raise HTTPException(status_code=503, detail="文档索引需要配置 PostgreSQL 和 RocketMQ")
    return index_job_store


def process_evaluation_inline(run_id: str, payload: dict) -> dict:
    """开发模式内联执行；生产模式由独立 RocketMQ 评测 Worker 执行。"""
    evaluation_workflow = create_evaluation_workflow(settings) if settings.effective_evaluation_database_url else workflow
    owns_workflow = evaluation_workflow is not workflow
    try:
        use_ragas = bool(payload.get("use_ragas"))
        ragas_evaluator, unavailable_reason = (
            create_ragas_evaluator(evaluation_workflow, settings) if use_ragas else (None, "")
        )
        judge_model = None
        if settings.evaluation_judge_enabled:
            judge_model = build_agent_model(
                settings,
                timeout_seconds=settings.agent_timeout_seconds,
                model_name=settings.effective_evaluation_judge_model,
                api_key=settings.effective_evaluation_judge_api_key,
                base_url=settings.effective_evaluation_judge_api_base,
            )
        runner = EvaluationRunner(
            workflow=evaluation_workflow,
            store=workflow.audit_store,
            ragas_evaluator=ragas_evaluator,
            ragas_requested=use_ragas,
            ragas_unavailable_reason=unavailable_reason,
            judge=IndependentJudge(
                judge_model,
                model_name=settings.effective_evaluation_judge_model,
                self_evaluation=settings.evaluation_judge_is_self_evaluation,
            )
            if settings.evaluation_judge_enabled
            else None,
            langfuse_settings=settings,
            run_retrieval_ablation_enabled=bool(payload.get("run_retrieval_ablation")),
        )
        return runner.run(
            dataset_id=str(payload["dataset_id"]),
            run_id=run_id,
            top_k=int(payload.get("top_k") or 4),
            case_id=str(payload.get("case_id") or ""),
        )
    finally:
        if owns_workflow:
            evaluation_workflow.close()


evaluation_queue = build_evaluation_queue(settings, inline_handler=process_evaluation_inline)
