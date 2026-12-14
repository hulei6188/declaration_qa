from __future__ import annotations

import pytest

from enterprise_kb_agent.api.schemas import ChatImagePayload, ChatRequest
from enterprise_kb_agent.application.nodes.agent_runtime import tool_call_signature, unique_new_tool_calls
from enterprise_kb_agent.application.tools import (
    KnowledgeSearchTool,
    ToolRegistry,
)
from enterprise_kb_agent.application.agent import AgentDecision, ToolCallingAgent, rule_agent_decision
from enterprise_kb_agent.application.routing import StaticIntentRouter
from enterprise_kb_agent.application.workflow import GovServiceAgentWorkflow as Workflow
from enterprise_kb_agent.core.domain import KnowledgeChunk, RetrievalResult, RetrievedSource


def GovServiceAgentWorkflow(**kwargs):
    kwargs.setdefault(
        "intent_router",
        StaticIntentRouter(
            {
                "domain": "knowledge",
                "operation": "consult",
                "confidence": 1.0,
                "reason": "agent_runtime_test",
            }
        ),
    )
    return Workflow(**kwargs)


class CapturingKnowledgeRag:
    rerank_score_threshold = 0.7
    rerank_max_sources = 36

    def __init__(self):
        self.calls = []
        chunk = KnowledgeChunk(
            id="chunk-materials",
            doc_id="doc-materials",
            parent_id="",
            chunk_type="child",
            title="健康证办理指南",
            content="申请健康证需要身份证明和体检材料。",
            region_code="340000",
            policy_version="2025",
        )
        self.result = RetrievalResult(
            sources=[RetrievedSource(chunk=chunk, score=0.9, rerank_score=0.91, retrieval_channel="hybrid")],
            filter={},
            status={"retrieval_mode": "test", "score_cutoff": {"threshold": 0.7}},
        )

    def retrieve_rewrites(self, original_query, retrieval_queries, filters, *, top_k, retrieval_plan):
        self.calls.append(
            {
                "query": original_query,
                "queries": retrieval_queries,
                "filters": dict(filters),
                "retrieval_plan": dict(retrieval_plan),
            }
        )
        return RetrievalResult(self.result.sources, dict(filters), self.result.status)

    def retrieve(self, query, filters, *, top_k, retrieval_plan):
        self.calls.append(
            {"query": query, "queries": [], "filters": dict(filters), "retrieval_plan": dict(retrieval_plan)}
        )
        return RetrievalResult(self.result.sources, dict(filters), self.result.status)

    def get_chunks_by_ids(self, chunk_ids):
        return [source.chunk for source in self.result.sources if source.chunk.id in chunk_ids]


class HistoricalEvidenceRag(CapturingKnowledgeRag):
    def __init__(self):
        super().__init__()
        self.history_chunk = KnowledgeChunk(
            id="chunk-history",
            doc_id="doc-history",
            parent_id="",
            chunk_type="child",
            title="取水许可办事指南",
            content="审查阶段包括材料核验和现场评估。",
            region_code="340000",
            policy_version="2025",
            status="published",
        )
        self.rerank_inputs = []

    def get_chunks_by_ids(self, chunk_ids):
        return [self.history_chunk] if self.history_chunk.id in chunk_ids else []

    def rerank_candidates(self, query, sources, filters, *, retrieval_plan=None):
        self.rerank_inputs.append([source.chunk.id for source in sources])
        return sorted(sources, key=lambda source: source.chunk.id)


class ScriptedAgent:
    """用显式 Tool Calling 脚本隔离工作流测试，不依赖关键词意图规则。"""

    def __init__(self, decide):
        self._decide = decide

    def decide(self, state, tool_definitions):
        return self._decide(state, tool_definitions)


def tool_call(call_id, name, arguments=None):
    return {"id": call_id, "name": name, "arguments": arguments or {}}


def knowledge_arguments(text):
    return {"query": text, "strategy": "hybrid"}


def test_model_error_returns_service_failure_instead_of_raw_evidence():
    raw_evidence = "| 字段 | 内容 |\n| --- | --- |\n| 材料依据 | 原始证据正文 |"

    decision = rule_agent_decision(
        {"retrieved_sources": [{"title": "办事指南", "evidence_text": raw_evidence}]},
        model_error=TimeoutError("timed out"),
    )

    assert decision.reason == "agent_model_error:TimeoutError"
    assert decision.final_answer == "已检索到相关依据，但回答生成服务暂时不可用，请稍后重试。"
    assert raw_evidence not in decision.final_answer


def test_knowledge_tool_schema_requires_one_query():
    registry = ToolRegistry()
    registry.register(KnowledgeSearchTool(lambda request, context: {"sources": [], "executed_queries": []}))

    parameters = registry.definitions()[0]["function"]["parameters"]

    assert set(parameters["properties"]) == {"query", "strategy", "modality"}
    assert parameters["required"] == ["query"]
    assert parameters["properties"]["query"]["type"] == "string"
    assert parameters["properties"]["modality"]["default"] == "auto"
    assert parameters["properties"]["modality"]["enum"] == ["auto", "image_and_text", "text_only"]
    assert "query_focus" not in parameters["properties"]
    assert "evidence_refs" not in parameters["properties"]
    assert "chunk_ids" not in parameters["properties"]
    assert "user_id" not in parameters["properties"]
    assert "top_k" not in parameters["properties"]


@pytest.mark.parametrize(
    "modes",
    [
        ["text_only"],
        ["text_only", "text_only"],
        ["text_only", "auto"],
        ["text_only", "image_and_text"],
        ["image_and_text", "auto", "text_only"],
    ],
)
def test_knowledge_calls_preserve_each_call_id_and_modality(modes):
    calls = [
        tool_call(str(i), "knowledge_search", {**knowledge_arguments("材料补正"), "modality": mode})
        for i, mode in enumerate(modes)
    ]
    planned = unique_new_tool_calls(calls, existing_signatures=set())
    assert len(planned) == len(calls)
    assert [call["id"] for call in planned] == [call["id"] for call in calls]
    assert [call["arguments"] for call in planned] == [call["arguments"] for call in calls]


def test_repeating_a_query_with_a_different_modality_is_allowed():
    arguments = knowledge_arguments("材料补正")
    previous = {tool_call_signature("knowledge_search", arguments)}
    for mode in ("auto", "text_only", "image_and_text"):
        call = tool_call("retry", "knowledge_search", {**arguments, "modality": mode})
        assert bool(unique_new_tool_calls([call], existing_signatures=previous)) == (mode != "auto")


@pytest.mark.parametrize(
    "question, text_present, expected_image_text, reason",
    [
        ("材料补正手续", True, None, "agent_requested_text_only"),
        ("看图，接下来要做什么？", True, None, "agent_requested_text_only"),
        ("", True, "", "server_fallback_image_only"),
        ("识别附件", False, "", "server_fallback_image_only"),
    ],
)
def test_agent_routes_each_query_independently_and_preserves_image_only_fallback(tmp_path, question, text_present, expected_image_text, reason):
    class ImageRag(CapturingKnowledgeRag):
        def __init__(self):
            super().__init__()
            self.image_texts = []

        def retrieve_image(self, image_path, text, filters, *, top_k, retrieval_plan):
            self.image_texts.append(text)
            return self.result

        def retrieve_many(self, queries, filters, *, retrieval_plan):
            return [self.retrieve(q["text"], filters, top_k=q["top_k"], retrieval_plan=retrieval_plan) for q in queries]

    class Ocr:
        def extract_text(self, **kwargs):
            return "材料补正 重新提交"

    def decide(state, definitions):
        if state.get("tool_results"):
            return AgentDecision("finish", final_answer="已找到相关材料。[证据1]")
        arguments = {**knowledge_arguments("材料补正流程"), "modality": "text_only"}
        return AgentDecision("tools", [tool_call("search", "knowledge_search", arguments)])

    path = tmp_path / "query.png"
    path.write_bytes(b"image")
    rag = ImageRag()
    workflow = GovServiceAgentWorkflow(rag_engine=rag, agent=ScriptedAgent(decide), query_image_ocr_client=Ocr())
    response = workflow.invoke(ChatRequest(
        query=question, query_image=ChatImagePayload(file_path=str(path), text_present=text_present),
    ))
    assert response.tool_results[0]["arguments"]["modality"] == "text_only"
    assert response.agent_query_plan["requested_modality"] == "text_only"
    assert response.agent_query_plan["effective_modality"] == ("text_only" if expected_image_text is None else "image_and_text")
    assert response.rag_status["modality_route"]["reason"] == reason
    assert [call["query"] for call in rag.calls] == ["材料补正流程", "材料补正 重新提交"]
    assert rag.image_texts == ([] if expected_image_text is None else [expected_image_text])
    assert workflow.audit_store.get(response.audit_id)["rag_status"]["modality_route"] == response.rag_status["modality_route"]


def test_empty_search_records_its_route_and_can_retry_with_the_same_text_and_image():
    class RetryRag(CapturingKnowledgeRag):
        def __init__(self):
            super().__init__()
            self.image_texts = []

        def retrieve(self, query, filters, *, top_k, retrieval_plan):
            return RetrievalResult([], dict(filters), {})

        def retrieve_image(self, image_path, text, filters, *, top_k, retrieval_plan):
            self.image_texts.append(text)
            return self.result

    def decide(state, definitions):
        previous = state.get("tool_results") or []
        if len(previous) == 2:
            return AgentDecision("finish", final_answer="已找到相关材料。[证据1]")
        if previous:
            assert previous[0]["status"] == "not_found"
            assert state["agent_query_plan"]["effective_modality"] == "text_only"
            assert state["agent_query_plan"]["executed_queries"][0]["text"] == "材料补正"
            assert state["working_memory"]["sufficiency"] == "insufficient"
        mode = "image_and_text" if previous else "text_only"
        arguments = {**knowledge_arguments("材料补正"), "modality": mode}
        return AgentDecision("tools", [tool_call(mode, "knowledge_search", arguments)])

    rag = RetryRag()
    workflow = GovServiceAgentWorkflow(rag_engine=rag, agent=ScriptedAgent(decide))
    response = workflow.invoke(ChatRequest(query="如何补正材料？", query_image=ChatImagePayload(file_path="query.png")))
    assert [item["status"] for item in response.tool_results] == ["not_found", "success"]
    assert response.agent_query_plan["effective_modality"] == "image_and_text"
    assert rag.image_texts == ["材料补正"]


def test_single_agent_replays_assistant_and_tool_messages_by_call_id():
    captured_states = []

    def decide(state, _definitions):
        captured_states.append(list(state.get("agent_messages") or []))
        if not state.get("tool_results"):
            return AgentDecision("tools", [tool_call("search-call", "knowledge_search", knowledge_arguments("健康证申报材料"))])
        return AgentDecision("finish", final_answer="已检索相关材料。[证据1]")

    response = GovServiceAgentWorkflow(
        rag_engine=CapturingKnowledgeRag(),
        agent=ScriptedAgent(decide),
    ).invoke(ChatRequest(query="健康证需要哪些材料", user_id=1))

    replay = captured_states[-1]
    assert replay[0]["role"] == "user"
    assistant = next(item for item in replay if item.get("role") == "assistant")
    tool = next(item for item in replay if item.get("role") == "tool")
    assert assistant["tool_calls"][0]["id"] == "search-call"
    assert tool["tool_call_id"] == "search-call"
    assert response.answer == "已检索相关材料。[证据1]"


def test_agent_prepare_preserves_checkpoint_summary_context():
    workflow = GovServiceAgentWorkflow(
        rag_engine=CapturingKnowledgeRag(),
        agent=ScriptedAgent(lambda state, definitions: AgentDecision("finish", final_answer="直接回答")),
    )
    state = workflow._initial_state(ChatRequest(query="继续", user_id=1))
    state["normalized_query"] = "继续"
    state["memory_context"] = {"summary_marker": "kept"}

    prepared = workflow.agent_prepare(state)

    assert prepared["memory_context"]["summary_marker"] == "kept"


def test_agent_prepare_exposes_previous_tool_audit_without_result_content():
    workflow = GovServiceAgentWorkflow(
        rag_engine=CapturingKnowledgeRag(),
        agent=ScriptedAgent(lambda state, definitions: AgentDecision("finish", final_answer="直接回答")),
    )
    state = workflow._initial_state(ChatRequest(query="上一轮检索了吗", user_id=1))
    state["normalized_query"] = "上一轮检索了吗"
    state["agent_messages"] = [
        {"id": "user-1", "role": "user", "content": "制水供水是什么"},
        {
            "id": "assistant-tool-1",
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "knowledge-call-1",
                    "name": "knowledge_search",
                    "args": {"queries": [{"text": "不得保留的查询"}]},
                }
            ],
        },
        {
            "id": "tool-1",
            "role": "tool",
            "tool_call_id": "knowledge-call-1",
            "name": "knowledge_search",
            "content": {
                "call_id": "knowledge-call-1",
                "ok": True,
                "status": "success",
                "data": {"sources": [{"evidence_text": "不得保留的结果"}]},
            },
        },
        {"id": "answer-1", "role": "assistant", "content": "上一轮回答"},
    ]

    prepared = workflow.agent_prepare(state)
    summarized = workflow.agent_summarize(prepared)
    memory = summarized["conversation_memory"]

    assert memory["historical_tool_audit"] == [
        {
            "relative_turn": 1,
            "tools": [
                {"tool_name": "knowledge_search", "status": "success", "ok": True}
            ],
        }
    ]
    assert "不得保留的查询" not in str(memory)
    assert "不得保留的结果" not in str(memory)


def test_chat_request_has_no_bound_ticket_fields():
    fields = ChatRequest.model_json_schema().get("properties", {})

    assert "apply_id" not in fields
    assert "apply_context" not in fields
    assert "form_submission" not in fields


def test_agent_knowledge_question_uses_only_knowledge_tool_and_frozen_query():
    rag = CapturingKnowledgeRag()

    def decide(state, _definitions):
        if not state.get("tool_results"):
            return AgentDecision(
                "tools",
                [tool_call("knowledge", "knowledge_search", knowledge_arguments("健康证需要哪些材料"))],
            )
        return AgentDecision("finish", final_answer="申请健康证需要身份证明和体检材料。[证据1]")

    workflow = GovServiceAgentWorkflow(rag_engine=rag, agent=ScriptedAgent(decide))

    response = workflow.invoke(
        ChatRequest(
            query="健康证需要哪些材料",
            user_id=1,
            region_code="340000",
            metadata_filter={"region_code": "340000"},
        )
    )

    assert [item["tool_name"] for item in response.tool_results] == ["knowledge_search"]
    assert response.sources[0].chunk_id == "chunk-materials"
    assert rag.calls
    assert rag.calls[0]["query"] == "健康证需要哪些材料"
    assert rag.calls[0]["filters"] == {"region_code": "340000"}
    assert response.agent_query_plan["executed_queries"][0]["strategy"] == "hybrid"
    assert "ticket_fact_type" not in rag.calls[0]["retrieval_plan"]
    assert "A2002" not in str(rag.calls[0])


def test_agent_final_response_is_used_without_separate_answer_generation():
    class FinalAnswerAgent:
        def decide(self, state, tool_definitions):
            if not state.get("tool_results"):
                return AgentDecision(
                    "tools",
                    [
                        {
                            "id": "knowledge",
                            "name": "knowledge_search",
                            "arguments": {
                                "query": "健康证申请材料", "strategy": "hybrid"
                            },
                        }
                    ],
                )
            return AgentDecision(
                "finish",
                provider="fake_agent",
                final_answer="这是 Agent 根据知识工具证据生成的最终答案。[证据1]",
                final_prompt="agent prompt",
            )

    workflow = GovServiceAgentWorkflow(rag_engine=CapturingKnowledgeRag(), agent=FinalAnswerAgent())

    response = workflow.invoke(ChatRequest(query="健康证需要哪些材料", user_id=1))
    audit = workflow.audit_store.get(response.audit_id)

    assert response.answer == "这是 Agent 根据知识工具证据生成的最终答案。[证据1]"
    assert audit["evidence_registry"]["knowledge"][0]["evidence_id"] == "证据1"
    assert response.agent_query_plan["requested_queries"][0] == {
        "text": "健康证申请材料",
        "strategy": "hybrid",
    }


def test_agent_without_tool_call_can_finish_directly_without_finalizer_override():
    class DirectAgent:
        def __init__(self):
            self.finalize_calls = 0

        def decide(self, state, tool_definitions):
            return AgentDecision(
                "finish",
                provider="native_tool_calling",
                final_answer="1+1等于2。",
                final_prompt="direct prompt",
            )

        def finalize(self, state):
            self.finalize_calls += 1
            raise AssertionError("direct answer must not be regenerated")

    agent = DirectAgent()
    workflow = GovServiceAgentWorkflow(rag_engine=CapturingKnowledgeRag(), agent=agent)

    response = workflow.invoke(ChatRequest(query="1+1等于几", user_id=1))

    assert response.answer == "1+1等于2。"
    assert response.tool_results == []
    assert response.refused is False
    assert response.answer_mode == "direct"
    assert agent.finalize_calls == 0


def test_historical_assistant_prefix_is_removed_from_final_answer():
    workflow = GovServiceAgentWorkflow(
        rag_engine=CapturingKnowledgeRag(),
        agent=ScriptedAgent(
            lambda state, definitions: AgentDecision(
                "finish",
                final_answer="【历史助手回答，仅用于理解指代，不得作为事实证据】这是最终回答。",
            )
        ),
    )

    response = workflow.invoke(ChatRequest(query="解释一下", user_id=1))

    assert response.answer == "这是最终回答。"
    assert "历史助手回答" not in response.answer


def test_empty_agent_answer_uses_the_existing_empty_answer_fallback():
    workflow = GovServiceAgentWorkflow(
        rag_engine=CapturingKnowledgeRag(),
        agent=ScriptedAgent(lambda state, definitions: AgentDecision("finish")),
        agent_max_iterations=1,
    )

    response = workflow.invoke(ChatRequest(query="你好", user_id=1))

    assert response.refused is True
    assert response.answer


def test_agent_answer_after_tool_results_is_committed_without_evidence_validation():
    workflow = GovServiceAgentWorkflow(
        rag_engine=CapturingKnowledgeRag(),
        agent=ScriptedAgent(
            lambda state, definitions: AgentDecision(
                "finish",
                final_answer="没有证据也直接回答。",
            )
        ),
    )
    state = workflow._initial_state(ChatRequest(query="健康证办理材料", user_id=1))
    state = workflow.query_preprocess(state)
    state = workflow.agent_prepare(state)
    state["tool_results"] = [{"tool_name": "knowledge_search", "ok": True, "data": {}}]

    decided = workflow.agent_decide(state)

    assert decided["answer_mode"] == "tool_grounded"
    assert workflow._agent_decision_route(decided) == "commit"
    committed = workflow.commit_agent_answer(decided)
    assert committed["answer"] == "没有证据也直接回答。"
    assert committed["refused"] is False


def test_single_agent_finishes_a_compound_question_without_worker_decomposition():
    class CompoundDirectAgent:
        def decide(self, state, tool_definitions):
            return AgentDecision(
                "finish",
                provider="native_tool_calling",
                final_answer="1+1等于2，2+2等于4。",
            )

    workflow = GovServiceAgentWorkflow(rag_engine=CapturingKnowledgeRag(), agent=CompoundDirectAgent())

    response = workflow.invoke(ChatRequest(query="1+1等于几，同时2+2等于几", user_id=1))

    assert response.refused is False
    assert response.tool_results == []
    assert "1+1等于2" in response.answer
    assert "2+2等于4" in response.answer
    assert response.answer_mode == "direct"
    assert not any(event["event"].startswith("knowledge_worker") for event in response.events)


def test_single_agent_never_forces_tool_choice_required():
    class Response:
        content = "直接回答"
        tool_calls = []
        response_metadata = {}
        usage_metadata = {}

    class BoundModel:
        def invoke(self, messages, config=None):
            return Response()

    class CapturingModel:
        model_name = "test-model"

        def __init__(self):
            self.bind_kwargs = []

        def bind_tools(self, definitions, **kwargs):
            self.bind_kwargs.append(kwargs)
            return BoundModel()

    model = CapturingModel()
    agent = ToolCallingAgent(model)
    definitions = [{"type": "function", "function": {"name": "knowledge_search"}}]

    first = agent.decide({"query": "你好"}, definitions)
    retry = agent.decide({"query": "办理材料", "tool_results": []}, definitions)

    assert first.final_answer == "直接回答"
    assert model.bind_kwargs[0] == {}
    assert model.bind_kwargs[1] == {}
    assert retry.final_answer == "直接回答"


def test_knowledge_search_uses_only_current_search_sources():
    rag = HistoricalEvidenceRag()

    def decide(state, definitions):
        if not state.get("tool_results"):
            return AgentDecision(
                "tools",
                [tool_call("knowledge", "knowledge_search", knowledge_arguments("华侨回国定居审批"))],
            )
        return AgentDecision("finish", final_answer="已根据本轮证据回答。[证据1]")

    workflow = GovServiceAgentWorkflow(rag_engine=rag, agent=ScriptedAgent(decide))
    initial = workflow._initial_state(
        ChatRequest(query="华侨回国定居审批呢", user_id=1, session_id="session-history")
    )
    result = workflow.graph.invoke(
        initial,
        config=workflow._graph_config(user_id=1, session_id="session-history"),
    )

    assert {source["chunk_id"] for source in result["retrieved_sources"]} == {"chunk-materials"}
    assert result["rag_status"]["historical_merge_mode"] == "current_search_only"


def test_follow_up_runs_a_new_search_without_reusing_previous_chunks():
    rag = CapturingKnowledgeRag()

    def decide(state, definitions):
        if not state.get("retrieved_sources"):
            return AgentDecision(
                "tools",
                [tool_call("knowledge", "knowledge_search", knowledge_arguments("健康证申请材料"))],
            )
        return AgentDecision("finish", final_answer="第二项是体检材料。[证据1]")

    workflow = GovServiceAgentWorkflow(rag_engine=rag, agent=ScriptedAgent(decide))
    first = workflow.invoke(
        ChatRequest(query="健康证需要哪些材料", user_id=1, session_id="memory-knowledge")
    )
    first_call_count = len(rag.calls)
    second = workflow.invoke(
        ChatRequest(query="第二项呢", user_id=1, session_id="memory-knowledge")
    )

    assert first.refused is False
    assert second.refused is False
    assert len(rag.calls) == first_call_count + 1
    assert second.sources
    restored = workflow._initial_state(
        ChatRequest(query="第三轮", user_id=1, session_id="memory-knowledge")
    )
    prepared = workflow.agent_prepare(restored)
    assert not [item for item in prepared["agent_messages"] if item.get("role") == "tool"]
    assert prepared["retrieved_sources"] == []
    assert prepared["tool_results"] == []


def test_each_follow_up_searches_again_before_rolling_summary():
    rag = CapturingKnowledgeRag()

    def decide(state, definitions):
        if not state.get("retrieved_sources"):
            return AgentDecision(
                "tools",
                [tool_call("knowledge", "knowledge_search", knowledge_arguments("健康证申请材料"))],
            )
        return AgentDecision("finish", final_answer="根据窗口内完整证据回答。[证据1]")

    workflow = GovServiceAgentWorkflow(rag_engine=rag, agent=ScriptedAgent(decide))
    session_id = "memory-three-turn-window"

    workflow.invoke(ChatRequest(query="第一轮检索", user_id=1, session_id=session_id))
    workflow.invoke(ChatRequest(query="第二轮追问", user_id=1, session_id=session_id))
    workflow.invoke(ChatRequest(query="第三轮追问", user_id=1, session_id=session_id))
    assert len(rag.calls) == 3

    fourth = workflow.invoke(ChatRequest(query="第四轮追问", user_id=1, session_id=session_id))

    assert len(rag.calls) == 4
    assert fourth.sources
    assert not any(
        item.get("role") == "tool"
        and item.get("content", {}).get("memory_trust") == "reference_only"
        for item in workflow._initial_state(
            ChatRequest(query="检查", user_id=1, session_id=session_id)
        )["agent_messages"]
    )
    assert fourth.refused is False


def test_policy_version_change_runs_new_search_instead_of_reference_recall():
    rag = CapturingKnowledgeRag()

    def decide(state, definitions):
        has_current_search = any(
            result.get("tool_name") == "knowledge_search"
            for result in state.get("tool_results") or []
            if isinstance(result, dict)
        )
        if not has_current_search:
            return AgentDecision(
                "tools",
                [tool_call("knowledge", "knowledge_search", knowledge_arguments("健康证申请材料"))],
            )
        return AgentDecision("finish", final_answer="已根据本轮检索结果回答。[证据1]")

    workflow = GovServiceAgentWorkflow(rag_engine=rag, agent=ScriptedAgent(decide))
    workflow.invoke(
        ChatRequest(
            query="健康证需要哪些材料",
            user_id=1,
            session_id="memory-policy-version",
            policy_version="2025",
        )
    )
    first_call_count = len(rag.calls)
    second = workflow.invoke(
        ChatRequest(
            query="第二项呢",
            user_id=1,
            session_id="memory-policy-version",
            policy_version="2026",
        )
    )

    assert len(rag.calls) == first_call_count + 1
    assert not any(event["event"] == "memory_recalled" for event in second.events)


def test_topic_shift_can_search_again_without_reference_recall():
    rag = CapturingKnowledgeRag()

    def decide(state, definitions):
        has_current_search = any(
            result.get("tool_name") == "knowledge_search"
            for result in state.get("tool_results") or []
            if isinstance(result, dict)
        )
        if not has_current_search:
            query = str(state.get("query") or "")
            return AgentDecision(
                "tools",
                [tool_call("knowledge", "knowledge_search", knowledge_arguments(query))],
            )
        return AgentDecision("finish", final_answer="已根据本轮证据回答。[证据1]")

    workflow = GovServiceAgentWorkflow(rag_engine=rag, agent=ScriptedAgent(decide))
    workflow.invoke(
        ChatRequest(query="健康证需要哪些材料", user_id=1, session_id="memory-topic-shift")
    )
    second = workflow.invoke(
        ChatRequest(query="居住证怎么办理", user_id=1, session_id="memory-topic-shift")
    )

    assert len(rag.calls) == 2
    assert not any(event["event"] == "memory_recalled" for event in second.events)
