"""单 Agent 的规划、工具执行和观察节点。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from time import perf_counter
from typing import Any
from uuid import uuid4

from enterprise_kb_agent.application.agent import accumulated_knowledge_queries
from enterprise_kb_agent.application.evidence_registry import build_evidence_registry
from enterprise_kb_agent.application.state import GovServiceAgentState
from enterprise_kb_agent.application.tool_policy import (
    allowed_tool_names,
    filter_tool_definitions_for_route,
    partition_tool_calls,
)
from enterprise_kb_agent.application.tools import ToolExecutionContext, ToolExecutionResult
from enterprise_kb_agent.application.tools.knowledge import KnowledgeSearchInput
from enterprise_kb_agent.application.helpers.events import add_event
from enterprise_kb_agent.application.helpers.retrieval_sources import merge_accumulated_source_payloads
from enterprise_kb_agent.application.helpers.text_safety import mask_sensitive_text
from enterprise_kb_agent.observability.performance import log_performance, performance_stage
from enterprise_kb_agent.observability.langfuse import observation, record_error, safe_value
from enterprise_kb_agent.memory.evidence import (
    RECENT_CONVERSATION_USER_TURNS,
    build_conversation_memory,
    project_historical_messages,
    retain_historical_tool_audit,
)
from enterprise_kb_agent.rag.access import access_filter
from enterprise_kb_agent.rag.engine.text import normalize_text
from enterprise_kb_agent.rag.retrieval import KNOWLEDGE_RETRIEVAL_CHAIN, normalize_request_filter
from enterprise_kb_agent.rag.router import ROUTE_KNOWLEDGE_RETRIEVAL


class AgentRuntimeNodes:
    """有界 ReAct 循环使用的 LangGraph 节点。"""

    def agent_prepare(self, state: GovServiceAgentState) -> GovServiceAgentState:
        """冻结可信知识输入、加载非业务上下文并初始化 Agent。"""
        next_state = dict(state)
        frozen_query = normalize_text(mask_sensitive_text(next_state.get("normalized_query") or next_state.get("query") or ""))
        next_state["frozen_knowledge_query"] = frozen_query
        try:
            next_state["long_term_context"] = self.memory_runtime.retrieve(
                user_id=int(next_state.get("user_id") or 0),
                query=str(next_state.get("normalized_query") or next_state.get("query") or ""),
            )
        except Exception as exc:
            # 长期记忆是辅助上下文，失败时仍可继续当前轮检索。
            next_state["long_term_context"] = {
                "items": [],
                "count": 0,
                "backend": "langgraph_store",
                "status": "degraded",
                "error": type(exc).__name__,
            }
        next_state["agent_iteration"] = 0
        next_state["agent_pending_tool_calls"] = []
        next_state["agent_call_signatures"] = []
        historical_messages = list(next_state.get("agent_messages") or [])
        memory_context = retain_historical_tool_audit(
            historical_messages,
            dict(next_state.get("memory_context") or {}),
        )
        next_state["memory_context"] = memory_context
        messages = project_historical_messages(
            historical_messages,
            keep_recent_user_turns=max(0, RECENT_CONVERSATION_USER_TURNS - 1),
            memory_context=memory_context,
        )
        messages.append(
            {
                "id": uuid4().hex,
                "role": "user",
                "content": str(next_state.get("query") or ""),
            }
        )
        next_state["agent_messages"] = messages
        next_state["retrieved_sources"] = []
        next_state["tool_results"] = []
        next_state["conversation_memory"] = build_conversation_memory(memory_context)
        next_state["working_memory"] = {
            "active_knowledge_chunk_ids": [
                str(item.get("chunk_id") or "") for item in next_state["retrieved_sources"]
            ],
            "memory_policy": "current_turn_evidence_only",
            "sufficiency": "agent_decides",
            "route_decision": next_state.get("route_decision") or {},
            "agent_tool_scope": list(next_state.get("agent_tool_scope") or []),
        }
        next_state["active_evidence_registry"] = build_evidence_registry(
            next_state["retrieved_sources"],
            next_state["tool_results"],
        )
        next_state["answer_mode"] = ""
        next_state["agent_plan"] = {}
        next_state["agent_query_plan"] = {}
        next_state["agent_final_answer"] = ""
        next_state["agent_final_prompt"] = ""
        next_state["agent_answer_provider"] = ""
        next_state["agent_final_model"] = ""
        next_state["agent_final_token_usage"] = {}
        next_state["agent_final_latency_ms"] = None
        next_state["agent_selected_item_code"] = ""
        next_state["agent_selected_application_id"] = None
        next_state["retrieval_chain"] = "layered_router"
        add_event(
            next_state,
            "agent_prepared",
            {
                "knowledge_query_frozen": True,
                "query_planner": "layered_router_dynamic_tools",
                "long_term_memory": str((next_state.get("long_term_context") or {}).get("status") or "ready"),
                "route": next_state.get("route") or "clarification",
                "tool_scope": list(next_state.get("agent_tool_scope") or []),
            },
        )
        return next_state

    def agent_summarize(self, state: GovServiceAgentState) -> GovServiceAgentState:
        """根据滚动摘要和最近的完整消息构建模型输入。"""
        next_state = dict(state)
        if is_structured_form_submission(next_state):
            # 结构化表单轮次由服务端直接生成工具调用，不需要模型摘要输入。
            summarized = []
            memory_context = self.memory_runtime.normalize_context(
                dict(next_state.get("memory_context") or {})
            )
        else:
            summarized, memory_context = self.memory_runtime.summarize(
                list(next_state.get("agent_messages") or []),
                dict(next_state.get("memory_context") or {}),
            )
        next_state["agent_input_messages"] = summarized
        next_state["memory_context"] = memory_context
        next_state["conversation_memory"] = build_conversation_memory(memory_context)
        running_summary = memory_context.get("running_summary")
        add_event(
            next_state,
            "conversation_summarized",
            {
                "active_message_count": len(summarized),
                "has_running_summary": bool(getattr(running_summary, "summary", "")),
            },
        )
        return next_state

    def agent_refresh_input(self, state: GovServiceAgentState) -> GovServiceAgentState:
        """工具执行后应用已有摘要，不在当前用户轮次触发新摘要。"""
        next_state = dict(state)
        if is_structured_form_submission(next_state):
            prepared = []
            memory_context = self.memory_runtime.normalize_context(
                dict(next_state.get("memory_context") or {})
            )
        else:
            prepared, memory_context = self.memory_runtime.prepare_input(
                list(next_state.get("agent_messages") or []),
                dict(next_state.get("memory_context") or {}),
            )
        next_state["agent_input_messages"] = prepared
        next_state["memory_context"] = memory_context
        add_event(
            next_state,
            "agent_input_refreshed",
            {"active_message_count": len(prepared)},
        )
        return next_state

    def agent_decide(self, state: GovServiceAgentState) -> GovServiceAgentState:
        """让 Agent 决定下一批工具调用或结束循环。"""
        next_state = dict(state)
        iteration = int(next_state.get("agent_iteration") or 0) + 1
        next_state["agent_iteration"] = iteration
        next_state["answer_mode"] = ""
        if next_state.get("refuse_reason"):
            decision_action = "finish"
            calls = []
            decision_payload = {"action": "finish", "reason": next_state["refuse_reason"], "provider": "guardrail"}
        elif next_state.get("routing_clarification_required"):
            decision_action = "finish"
            calls = []
            route_decision = dict(next_state.get("route_decision") or {})
            next_state["agent_final_answer"] = str(
                route_decision.get("clarification_question")
                or "请补充想查询的制度、流程或具体问题。"
            )
            next_state["agent_answer_provider"] = "structured_router"
            decision_payload = {
                "action": "finish",
                "reason": str(route_decision.get("reason") or "routing_clarification_required"),
                "provider": "structured_router",
                "intent": next_state.get("intent") or "clarification",
                "tool_calls": [],
                "iteration": iteration,
            }
        else:
            final_only = iteration > self.agent_max_iterations
            route_decision = dict(next_state.get("route_decision") or {})
            definitions = filter_tool_definitions_for_route(
                self.tool_registry.definitions(),
                route_decision,
            )
            decision = self.agent.decide(
                next_state,
                [] if final_only else definitions,
            )
            planned_calls = [
                {**call, "origin": "agent"}
                for call in decision.tool_calls
            ] if not final_only else []
            permitted_calls, denied_calls = partition_tool_calls(planned_calls, route_decision)
            for denied_call in denied_calls:
                add_event(
                    next_state,
                    "tool_policy_denied",
                    {
                        "tool_name": str(denied_call.get("name") or ""),
                        "domain": str(route_decision.get("domain") or ""),
                        "operation": str(route_decision.get("operation") or ""),
                        "stage": "planning",
                    },
                )
            calls = unique_new_tool_calls(
                permitted_calls,
                existing_signatures=set(next_state.get("agent_call_signatures") or []),
            )
            policy_denied = bool(planned_calls) and not permitted_calls
            no_progress = bool(permitted_calls) and not calls
            if no_progress:
                decision = self.agent.decide(next_state, [])
            decision_action = "tools" if calls else "finish"
            if policy_denied:
                next_state["agent_final_answer"] = "我可以查询企业知识库中的制度、流程和操作说明。"
                next_state["agent_answer_provider"] = "tool_policy"
            decision_payload = {
                "action": decision_action,
                "reason": (
                    "max_iterations_final"
                    if final_only
                    else "tool_policy_denied"
                    if policy_denied
                    else "duplicate_tool_call_final"
                    if no_progress
                    else decision.reason
                ),
                "provider": decision.provider,
                "intent": next_state.get("intent") or "clarification",
                "tool_calls": [audit_tool_call(call) for call in calls],
                "denied_tool_calls": [audit_tool_call(call) for call in denied_calls],
                "iteration": iteration,
                "assistant_content": decision.assistant_content,
                "model": decision.model,
                "token_usage": decision.token_usage,
                "latency_ms": decision.latency_ms,
            }
            if decision_action == "finish":
                if not policy_denied:
                    next_state["agent_final_answer"] = decision.final_answer or decision.assistant_content
                next_state["agent_final_prompt"] = decision.final_prompt
                if not policy_denied:
                    next_state["agent_answer_provider"] = decision.provider
                next_state["agent_final_model"] = decision.model
                next_state["agent_final_token_usage"] = dict(decision.token_usage or {})
                next_state["agent_final_latency_ms"] = decision.latency_ms
            if calls:
                messages = list(next_state.get("agent_messages") or [])
                messages.append(
                    {
                        "id": uuid4().hex,
                        "role": "assistant",
                        "content": decision.assistant_content,
                        "tool_calls": [
                            {
                                "id": str(call.get("id") or call.get("name") or ""),
                                "name": str(call.get("name") or ""),
                                "args": dict(call.get("arguments") or {}),
                                "type": "tool_call",
                            }
                            for call in calls
                        ],
                    }
                )
                next_state["agent_messages"] = messages
        has_evidence_flow = bool(next_state.get("tool_results") or next_state.get("retrieved_sources"))
        final_answer = str(next_state.get("agent_final_answer") or "").strip()
        if decision_action == "finish" and final_answer:
            next_state["answer_mode"] = "tool_grounded" if has_evidence_flow else "direct"
        elif has_evidence_flow:
            next_state["answer_mode"] = "tool_grounded"
        elif decision_action == "finish" and not next_state.get("refuse_reason"):
            next_state["refuse_reason"] = "agent_empty_answer"
        next_state["agent_pending_tool_calls"] = calls
        next_state["agent_plan"] = decision_payload
        next_state["agent_next"] = decision_action
        add_event(next_state, "agent_decision", decision_payload)
        return next_state

    def agent_execute_tools(self, state: GovServiceAgentState) -> GovServiceAgentState:
        """执行本轮检索工具调用。"""
        next_state = dict(state)
        results = list(next_state.get("tool_results") or [])
        signatures = list(next_state.get("agent_call_signatures") or [])
        calls = list(next_state.get("agent_pending_tool_calls") or [])

        with observation(
            "agent.tool_wave",
            input={
                "call_count": len(calls),
                "tools": [str(call.get("name") or "") for call in calls],
                "parallel": len(calls) > 1,
            },
            metadata={
                "langfuse_trace_id": str(next_state.get("langfuse_trace_id") or ""),
                "session_id": str(next_state.get("session_id") or ""),
                "user_id": int(next_state.get("user_id") or 0),
                "agent_iteration": int(next_state.get("agent_iteration") or 0),
            },
            trace_id=str(next_state.get("langfuse_trace_id") or ""),
        ) as wave_span:
            execution_outputs = [(call, *self._execute_agent_tool_call(call, next_state)) for call in calls]
            wave_span.update(
                output={
                    "call_count": len(execution_outputs),
                    "results": [
                        {
                            "tool_name": str(call.get("name") or ""),
                            "call_id": str(payload.get("call_id") or ""),
                            "ok": bool(payload.get("ok")),
                            "status": str(payload.get("status") or ""),
                            "latency_ms": int(payload.get("latency_ms") or 0),
                        }
                        for call, payload, _ in execution_outputs
                    ],
                }
            )
        for call, payload, signature in execution_outputs:
            results.append(payload)
            append_tool_message(next_state, call, payload)
            if payload.get("status") not in {"policy_denied", "invalid_arguments"}:
                signatures.append(signature)
            add_event(
                next_state,
                "tool_executed",
                {
                    "tool_name": call.get("name") or "",
                    "call_id": payload["call_id"],
                    "ok": payload["ok"],
                    "status": payload["status"],
                    "latency_ms": payload.get("latency_ms"),
                    "parallel": len(calls) > 1,
                },
            )
        next_state["tool_results"] = results
        next_state["agent_call_signatures"] = signatures
        next_state["agent_pending_tool_calls"] = []
        return next_state

    def _execute_agent_tool_call(
        self,
        call: dict[str, Any],
        state: GovServiceAgentState,
    ) -> tuple[dict[str, Any], str]:
        """执行单个已规划工具调用。"""
        started_at = datetime.now(timezone.utc)
        started_clock = perf_counter()
        name = str(call.get("name") or "")
        arguments = dict(call.get("arguments") or {})
        signature = tool_call_signature(name, arguments)
        context = ToolExecutionContext(
            user_id=int(state.get("user_id") or 0),
            region_code=str(state.get("region_code") or ""),
            session_id=str(state.get("session_id") or ""),
            original_query=str(state.get("frozen_knowledge_query") or state.get("normalized_query") or ""),
            metadata={
                "state": state,
                "tool_call_origin": str(call.get("origin") or "agent"),
                "tool_call_id": str(call.get("id") or name),
            },
        )
        call_id = str(call.get("id") or name)
        trace_id = str(state.get("langfuse_trace_id") or "")
        with observation(
            f"agent.tool.{name or 'unknown'}",
            as_type="tool",
            input={
                "tool_name": name,
                "call_id": call_id,
                "arguments": audit_tool_arguments(name, arguments),
            },
            metadata={
                "langfuse_trace_id": trace_id,
                "session_id": str(state.get("session_id") or ""),
                "user_id": int(state.get("user_id") or 0),
                "agent_iteration": int(state.get("agent_iteration") or 0),
                "tool_call_origin": str(call.get("origin") or "agent"),
            },
            trace_id=trace_id,
        ) as tool_span:
            if name not in allowed_tool_names(state.get("route_decision")):
                result = ToolExecutionResult(
                    tool_name=name,
                    call_id=call_id,
                    ok=False,
                    status="policy_denied",
                    error="tool_not_allowed_for_route",
                )
            else:
                result = self.tool_registry.execute(
                    name,
                    arguments,
                    context,
                    call_id=call_id,
                )
            result_payload = result.payload()
            completed_at = datetime.now(timezone.utc)
            payload = {
                **result_payload,
                "arguments": audit_tool_arguments(name, arguments),
                "started_at": started_at.isoformat(),
                "completed_at": completed_at.isoformat(),
                "latency_ms": max(0, round((perf_counter() - started_clock) * 1000)),
            }
            observation_output = safe_value(
                {
                    "tool_name": name,
                    "call_id": call_id,
                    "ok": result.ok,
                    "status": result.status,
                    "data": result_payload.get("data") or {},
                    "error": result.error,
                    "latency_ms": payload["latency_ms"],
                }
            )
            if result.status in {"tool_not_found", "invalid_arguments", "policy_denied", "tool_error"}:
                record_error(
                    tool_span,
                    stage=f"agent.tool.{name or 'unknown'}",
                    reason=result.status,
                    extra=observation_output,
                )
            else:
                tool_span.update(
                    output=observation_output,
                    metadata={"tool_status": result.status, "tool_ok": result.ok},
                )
        log_performance(
            "agent.tool_call",
            started_clock,
            tool_name=name,
            call_id=call_id,
            tool_status=result.status,
            ok=result.ok,
        )
        return payload, signature

    def agent_observe(self, state: GovServiceAgentState) -> GovServiceAgentState:
        """合并当前轮的检索结果和来源证据。"""
        next_state = dict(state)
        for result in next_state.get("tool_results") or []:
            if not isinstance(result, dict) or result.get("tool_name") != "knowledge_search" or not result.get("ok"):
                continue
            data = result.get("data") or {}
            next_state["retrieved_sources"] = merge_accumulated_source_payloads(
                [*(next_state.get("retrieved_sources") or []), *(data.get("sources") or [])],
                min_per_query=int(getattr(self, "min_sources_per_query", 2) or 0),
                max_sources=int(getattr(self, "max_accumulated_sources", 48) or 48),
            )
            next_state["rag_status"] = dict(data.get("rag_status") or {})
            next_state["retrieval_filter"] = dict(data.get("retrieval_filter") or {})
            next_state["retrieval_queries"] = accumulated_knowledge_queries(next_state.get("tool_results") or [])
            next_state["agent_query_plan"] = {
                "requested_queries": list(data.get("requested_queries") or []),
                "executed_queries": next_state["retrieval_queries"],
                "search_round": int(data.get("search_round") or 1),
                "accumulated_query_count": len(next_state["retrieval_queries"]),
                "query_isolation": data.get("query_isolation") or "",
            }
        next_state["active_evidence_registry"] = build_evidence_registry(
            next_state.get("retrieved_sources") or [],
            next_state.get("tool_results") or [],
        )
        working_memory = dict(next_state.get("working_memory") or {})
        working_memory.update(
            {
                "active_knowledge_chunk_ids": [
                    str(item.get("chunk_id") or "")
                    for item in (next_state.get("retrieved_sources") or [])
                    if isinstance(item, dict)
                ],
                "attempted_call_signatures": list(next_state.get("agent_call_signatures") or []),
                "sufficiency": "evidence_available"
                if next_state.get("retrieved_sources") or next_state.get("tool_results")
                else "insufficient",
            }
        )
        next_state["working_memory"] = working_memory
        add_event(
            next_state,
            "agent_observation",
            {
                "tool_result_count": len(next_state.get("tool_results") or []),
                "knowledge_source_count": len(next_state.get("retrieved_sources") or []),
            },
        )
        return next_state

    def execute_knowledge_search(
        self,
        request: KnowledgeSearchInput,
        context: ToolExecutionContext,
    ) -> dict[str, Any]:
        """执行 Agent 本轮生成的查询计划并统一重排本轮候选。"""
        state = dict(context.metadata.get("state") or {})
        search_round = 1 + sum(
            1
            for item in (state.get("tool_results") or [])
            if isinstance(item, dict) and item.get("tool_name") == "knowledge_search"
        )
        retrieval_queries: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, query in enumerate(request.queries, start=1):
            text = normalize_text(mask_sensitive_text(query.text))
            if not text or text in seen:
                continue
            seen.add(text)
            retrieval_queries.append(
                {
                    "id": f"agent_q{index}",
                    "text": text,
                    "strategy": query.strategy,
                    "top_k": int(getattr(self.rag_engine, "rerank_top_n_per_query", 12) or 12),
                }
            )
        rerank_query = "\n".join(item["text"] for item in retrieval_queries)
        isolated_state = {
            **state,
            "query": rerank_query,
            "normalized_query": rerank_query,
            "retrieval_query": rerank_query,
            "frozen_knowledge_query": rerank_query,
            "route": ROUTE_KNOWLEDGE_RETRIEVAL,
            "business_snapshot": None,
            "tool_results": [],
            "retrieval_chain": KNOWLEDGE_RETRIEVAL_CHAIN,
            "retrieval_queries": retrieval_queries,
            "knowledge_search_round": search_round,
        }
        acl_enabled = bool(getattr(self, "acl_enabled", False))
        # 请求体里的过滤条件不可信：ACL 键一律丢弃；开启访问控制后也不允许请求方指定草稿可见性。
        filters = normalize_request_filter(
            state.get("metadata_filter") or {},
            restrict_visibility=acl_enabled,
        )
        if acl_enabled:
            filters = access_filter(filters, state.get("access_tokens"))
        with performance_stage(
            "knowledge_search.retrieve",
            query_count=len(retrieval_queries),
            search_round=search_round,
        ):
            result = self.multi_retrieve(isolated_state, filters)
        current_payloads = [source.payload() for source in result.sources]
        final_sources = merge_accumulated_source_payloads(
            current_payloads,
            min_per_query=int(getattr(self, "min_sources_per_query", 2) or 0),
            max_sources=int(getattr(self, "max_accumulated_sources", 48) or 48),
        )
        rag_status = {
            **(result.status or {}),
            "final_source_count": len(final_sources),
            "final_rerank_applied": False,
            "historical_merge_mode": "current_search_only",
        }
        return {
            "sources": final_sources,
            "rag_status": rag_status,
            "retrieval_filter": result.filter,
            "executed_queries": retrieval_queries,
            "search_round": search_round,
            "accumulated_query_count": len(accumulated_knowledge_queries(state.get("tool_results") or [])) + len(retrieval_queries),
        }


def tool_call_signature(name: str, arguments: dict[str, Any]) -> str:
    if name == "knowledge_search":
        queries = []
        for query in arguments.get("queries") or []:
            if not isinstance(query, dict):
                continue
            queries.append(
                {
                    "text": normalize_text(str(query.get("text") or "")),
                    "strategy": str(query.get("strategy") or "hybrid"),
                }
            )
        queries.sort(key=lambda item: (item["text"], item["strategy"]))
        return f"{name}:{json.dumps(queries, ensure_ascii=False, sort_keys=True)}"
    return f"{name}:{json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)}"


def unique_new_tool_calls(calls: list[dict[str, Any]], *, existing_signatures: set[str]) -> list[dict[str, Any]]:
    output = []
    seen = set(existing_signatures)
    normalized_calls = coalesce_knowledge_search_calls(calls)
    for call in normalized_calls:
        name = str(call.get("name") or "").strip()
        arguments = dict(call.get("arguments") or {})
        signature = tool_call_signature(name, arguments)
        if not name or signature in seen:
            continue
        seen.add(signature)
        output.append(
            {
                "id": str(call.get("id") or name),
                "name": name,
                "arguments": arguments,
                "origin": str(call.get("origin") or "agent"),
            }
        )
    return output


def coalesce_knowledge_search_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """将同一 Agent 决策中的多次知识检索合并为一个受控查询批次。"""
    output: list[dict[str, Any]] = []
    knowledge_call: dict[str, Any] | None = None
    knowledge_index = -1
    seen_queries: set[tuple[str, str]] = set()
    merged_queries: list[dict[str, Any]] = []
    for call in calls:
        if str(call.get("name") or "").strip() != "knowledge_search":
            output.append(call)
            continue
        if knowledge_call is None:
            knowledge_call = dict(call)
            knowledge_index = len(output)
            output.append(knowledge_call)
        for query in dict(call.get("arguments") or {}).get("queries") or []:
            if len(merged_queries) >= 6:
                break
            if not isinstance(query, dict):
                continue
            normalized = {
                "text": normalize_text(str(query.get("text") or "")),
                "strategy": str(query.get("strategy") or "hybrid"),
            }
            signature = (normalized["text"], normalized["strategy"])
            if not normalized["text"] or signature in seen_queries:
                continue
            seen_queries.add(signature)
            merged_queries.append(normalized)
    if knowledge_call is not None:
        if merged_queries:
            output[knowledge_index] = {
                **knowledge_call,
                "arguments": {"queries": merged_queries},
            }
        else:
            output.pop(knowledge_index)
    return output


def append_tool_message(
    state: dict[str, Any],
    call: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    """按工具类型及其生命周期保存可重放的完整工具观察。"""
    messages = list(state.get("agent_messages") or [])
    messages.append(
        {
            "id": uuid4().hex,
            "role": "tool",
            "tool_call_id": str(call.get("id") or payload.get("call_id") or call.get("name") or ""),
            "name": str(call.get("name") or payload.get("tool_name") or ""),
            "content": dict(payload),
        }
    )
    state["agent_messages"] = messages


def audit_tool_arguments(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """在审计中遮盖知识查询文本，仅记录允许工具的参数。"""
    if name != "knowledge_search":
        return {}
    output = dict(arguments)
    queries = []
    for query in output.get("queries") or []:
        if not isinstance(query, dict):
            continue
        queries.append({**query, "text": mask_sensitive_text(str(query.get("text") or ""))})
    output["queries"] = queries
    return output


def audit_tool_call(call: dict[str, Any]) -> dict[str, Any]:
    """返回适合事件和审计记录的工具调用。"""
    name = str(call.get("name") or "")
    payload = {
        "id": str(call.get("id") or name),
        "name": name,
        "arguments": audit_tool_arguments(name, dict(call.get("arguments") or {})),
    }
    if call.get("origin"):
        payload["origin"] = str(call.get("origin"))
    return payload
