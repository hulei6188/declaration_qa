"""独立评测子进程的任务入口。"""

from __future__ import annotations

from enterprise_kb_agent.application.evaluation_ragas import create_ragas_evaluator
from enterprise_kb_agent.application.evals.judge import IndependentJudge
from enterprise_kb_agent.application.evals.runner import EvaluationRunner
from enterprise_kb_agent.application.factory import create_evaluation_workflow, create_workflow
from enterprise_kb_agent.core.config import get_settings
from enterprise_kb_agent.rag.model_providers.factories import build_agent_model


class AttemptStore:
    """明细使用令牌校验写入，最终状态交给监督进程原子提交。"""

    def __init__(self, store, run_id, token):
        self.store = store
        store.evaluation.execution = (run_id, token)

    def __getattr__(self, name):
        return getattr(self.store, name)

    def finish_eval_run(self, **result):
        return result


def process_evaluation_run_task(run_id: str, payload: dict, *, attempt_token: str | None = None) -> dict:
    """在独立评测工作流中执行已经持久化的运行。"""
    settings = get_settings()
    primary_workflow = create_workflow(settings, preload_knowledge=False)
    evaluation_workflow = None
    try:
        evaluation_workflow = create_evaluation_workflow(settings)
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
            store=AttemptStore(primary_workflow.audit_store, run_id, attempt_token)
            if attempt_token else primary_workflow.audit_store,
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
            raise_errors=bool(attempt_token),
        )
    finally:
        if evaluation_workflow is not None:
            evaluation_workflow.close()
        primary_workflow.close()
