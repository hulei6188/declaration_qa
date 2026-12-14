"""企业知识库问答工作流的回答和审计节点。"""

from __future__ import annotations

from uuid import uuid4

from enterprise_kb_agent.application.evidence_registry import build_evidence_registry
from enterprise_kb_agent.application.prompts import AGENT_PROMPT_VERSION, build_agent_system_prompt
from enterprise_kb_agent.application.tools.knowledge import KNOWLEDGE_TOOL_REGISTRY_VERSION
from enterprise_kb_agent.application.state import GovServiceAgentState
from enterprise_kb_agent.application.helpers.events import add_event
from enterprise_kb_agent.memory.evidence import HISTORICAL_ASSISTANT_PREFIX


class ResponseNodes:
    """拒答、回答生成、后处理和审计节点。"""

    def refuse_or_human(self, state: GovServiceAgentState) -> GovServiceAgentState:
        """在证据不足时生成拒答和人工建议。"""
        next_state = dict(state)
        next_state["refused"] = True
        reason = next_state.get("refuse_reason") or "out_of_scope"
        next_state["refuse_reason"] = reason
        if reason == "clarification_required":
            answer = "请补充想查询的制度、流程或具体问题。"
        elif reason == "unsafe_or_out_of_scope":
            answer = "当前问题超出知识库问答范围。"
        elif reason == "unsupported_operation":
            answer = "我可以查询企业知识库中的制度、流程和操作说明。"
        elif reason == "agent_tool_error":
            answer = "知识库检索暂时不可用，请稍后重试。"
        else:
            answer = "当前可访问的知识库资料中未找到可用于回答的证据。"
        next_state["answer"] = answer
        add_event(next_state, "refused", {"reason": reason})
        return next_state

    def commit_agent_answer(self, state: GovServiceAgentState) -> GovServiceAgentState:
        """直接使用单 Agent 最后一轮无 Tool Call 的文本响应。"""
        next_state = dict(state)
        answer = strip_historical_assistant_prefix(next_state.get("agent_final_answer"))
        prompt = str(next_state.get("agent_final_prompt") or "")
        provider = str(next_state.get("agent_answer_provider") or "")
        next_state["evidence_registry"] = build_evidence_registry(
            next_state.get("retrieved_sources") or [],
            next_state.get("tool_results") or [],
        )
        if not answer:
            next_state["refused"] = True
            next_state["refuse_reason"] = next_state.get("refuse_reason") or "agent_empty_answer"
            answer = "当前无法生成可靠回答，请稍后重试。"
        effective_provider = provider or "native_tool_calling"
        generation_plan = {
            "mode": next_state.get("answer_mode") or "direct",
            "provider": effective_provider,
        }
        next_state["answer"] = answer
        next_state["agent_answer_provider"] = effective_provider
        next_state["answer_generation_plan"] = generation_plan
        audit_payload = dict(next_state.get("audit_payload") or {})
        audit_payload["final_prompt"] = prompt
        audit_payload["answer_generation_plan"] = generation_plan
        next_state["audit_payload"] = audit_payload
        add_event(next_state, "answer_generated", {"intent": next_state.get("intent"), **generation_plan})
        return next_state

    def answer_postprocess(self, state: GovServiceAgentState) -> GovServiceAgentState:
        """为当前问答初始化后续动作字段。"""
        next_state = dict(state)
        next_state["suggested_actions"] = []
        add_event(next_state, "suggested_actions", {"items": next_state["suggested_actions"]})
        return next_state

    def audit_log(self, state: GovServiceAgentState) -> GovServiceAgentState:
        """写入问答审计日志。"""
        next_state = dict(state)
        agent_messages = list(next_state.get("agent_messages") or [])
        answer = str(next_state.get("answer") or "")
        if answer:
            agent_messages.append(
                {
                    "id": uuid4().hex,
                    "role": "assistant",
                    "content": answer,
                }
            )
        next_state["agent_messages"] = agent_messages
        payload = {
            "user_id": next_state.get("user_id"),
            "session_id": next_state.get("session_id"),
            "query": next_state.get("query"),
            "query_image": next_state.get("query_image") or None,
            "query_image_ocr_text": next_state.get("query_image_ocr_text") or "",
            "normalized_query": next_state.get("normalized_query"),
            "intent": next_state.get("intent"),
            "sub_intent": next_state.get("sub_intent"),
            "route": next_state.get("route"),
            "route_decision": next_state.get("route_decision") or {},
            "retrieval_chain": next_state.get("retrieval_chain"),
            "region_code": next_state.get("region_code"),
            "biz_type": next_state.get("biz_type"),
            "business_snapshot": next_state.get("business_snapshot"),
            "agent_plan": next_state.get("agent_plan") or {},
            "agent_query_plan": next_state.get("agent_query_plan") or {},
            "agent_iteration": int(next_state.get("agent_iteration") or 0),
            "agent_answer_provider": next_state.get("agent_answer_provider") or "",
            "answer_mode": next_state.get("answer_mode") or "",
            "agent_final_model": next_state.get("agent_final_model") or "",
            "agent_final_token_usage": next_state.get("agent_final_token_usage") or {},
            "agent_final_latency_ms": next_state.get("agent_final_latency_ms"),
            "agent_system_prompt": build_agent_system_prompt(next_state),
            "agent_prompt_version": AGENT_PROMPT_VERSION,
            "tool_registry_version": KNOWLEDGE_TOOL_REGISTRY_VERSION,
            "agent_model_config": agent_model_config(getattr(self, "agent", None)),
            "agent_selected_item_code": next_state.get("agent_selected_item_code") or "",
            "agent_selected_application_id": next_state.get("agent_selected_application_id"),
            "tool_results": next_state.get("tool_results") or [],
            "agent_messages": agent_messages,
            "retrieval_filter": next_state.get("retrieval_filter"),
            "retrieval_query": next_state.get("retrieval_query") or "",
            "rag_query": next_state.get("rag_query") or "",
            "retrieval_queries": next_state.get("retrieval_queries") or [],
            "retrieved_sources": next_state.get("retrieved_sources") or [],
            "rag_status": next_state.get("rag_status"),
            "evidence_registry": next_state.get("evidence_registry") or {"knowledge": [], "business": []},
            "refused": next_state.get("refused"),
            "refuse_reason": next_state.get("refuse_reason"),
            "answer": next_state.get("answer"),
            "suggested_actions": next_state.get("suggested_actions") or [],
            "events": next_state.get("events") or [],
            "langfuse_trace_id": next_state.get("langfuse_trace_id") or "",
            "long_term_context": next_state.get("long_term_context") or {},
            "conversation_memory": next_state.get("conversation_memory") or {},
            "working_memory": next_state.get("working_memory") or {},
            "dialog_task": next_state.get("dialog_task") or {},
            **(next_state.get("audit_payload") or {}),
        }
        audit_id = self.audit_store.append(payload)
        next_state["audit_id"] = audit_id
        memory_status = self.memory_runtime.schedule_extraction(
            user_id=int(next_state.get("user_id") or 0),
            query=str(next_state.get("query") or ""),
            answer=answer,
        )
        add_event(next_state, "long_term_memory", memory_status)
        add_event(next_state, "audit_logged", {"audit_id": audit_id})
        return next_state


def strip_historical_assistant_prefix(value: object) -> str:
    """移除模型误抄到最终回答开头的历史消息信任标记。"""
    answer = str(value or "").strip()
    while answer.startswith(HISTORICAL_ASSISTANT_PREFIX):
        answer = answer[len(HISTORICAL_ASSISTANT_PREFIX) :].lstrip()
    return answer


def agent_model_config(agent: object | None) -> dict[str, object]:
    """返回用于复现实验的非敏感模型标识字段。"""
    model = getattr(agent, "model", None)
    if model is None:
        return {}
    multimodal_model = getattr(agent, "multimodal_model", None)
    return {
        "class": type(model).__name__,
        "model": str(getattr(model, "model_name", None) or getattr(model, "model", None) or ""),
        "text_model": str(getattr(model, "model_name", None) or getattr(model, "model", None) or ""),
        "multimodal_model": str(
            getattr(multimodal_model, "model_name", None)
            or getattr(multimodal_model, "model", None)
            or ""
        ),
        "multimodal_enabled": bool(getattr(agent, "multimodal_enabled", False)),
        "max_evidence_images": int(getattr(agent, "max_evidence_images", 0) or 0),
    }
