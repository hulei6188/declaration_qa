from __future__ import annotations

from collections import Counter
from contextvars import ContextVar
from threading import Barrier, Event, Lock

import pytest

from enterprise_kb_agent.api.schemas import ChatImagePayload, ChatRequest
from enterprise_kb_agent.application.agent import AgentDecision
from enterprise_kb_agent.application.evals.retrieval_ablation import extract_agent_retrieval_queries, extract_retrieval_filter
from enterprise_kb_agent.application.evals.trajectory import normalize_agent_run
from enterprise_kb_agent.application.helpers.retrieval_cache import RetrievalCallCache
from enterprise_kb_agent.application.routing import StaticIntentRouter
from enterprise_kb_agent.application.tools import KnowledgeSearchTool, ToolExecutionContext, ToolRegistry
from enterprise_kb_agent.application.tools.knowledge import MAX_KNOWLEDGE_CALLS_PER_ITERATION
from enterprise_kb_agent.application.workflow import GovServiceAgentWorkflow
from enterprise_kb_agent.core.domain import KnowledgeChunk, RetrievalResult, RetrievedSource


def call(call_id, query, *, strategy="hybrid", modality="text_only"):
    return {
        "id": call_id,
        "name": "knowledge_search",
        "arguments": {"query": query, "strategy": strategy, "modality": modality},
    }


def result(query, filters):
    chunk = KnowledgeChunk(
        id=f"chunk:{query}", doc_id=f"doc:{query}", parent_id="", chunk_type="child",
        title=query, content=f"知识内容：{query}",
    )
    return RetrievalResult([RetrievedSource(chunk, score=0.9, rerank_score=0.9)], dict(filters), {})


class RecordingRag:
    def __init__(self):
        self.texts = []
        self.images = []
        self.lock = Lock()

    def retrieve(self, query, filters, *, top_k, retrieval_plan):
        with self.lock:
            self.texts.append((query, dict(filters), dict(retrieval_plan)))
        return result(query, filters)

    def retrieve_image(self, image_path, text, filters, *, top_k, retrieval_plan):
        with self.lock:
            self.images.append((image_path, text, dict(filters)))
        return result(f"图片：{text}", filters)


class Agent:
    def __init__(self, planner):
        self.planner = planner
        self.states = []

    def decide(self, state, definitions):
        self.states.append(dict(state))
        return self.planner(state)


def workflow(rag, agent, **kwargs):
    return GovServiceAgentWorkflow(
        rag_engine=rag,
        agent=agent,
        intent_router=StaticIntentRouter({"domain": "knowledge", "operation": "consult", "confidence": 1.0}),
        **kwargs,
    )


def once(calls):
    return Agent(lambda state: (
        AgentDecision("finish", final_answer="已检索相关知识。[证据1]")
        if state.get("tool_results") else AgentDecision("tools", calls)
    ))


@pytest.mark.parametrize("arguments", [
    {"queries": [{"text": "年假流程"}]},
    {"query": "年假流程", "queries": [{"text": "结转规则"}]},
    {"query": "  \n\t "},
    {"query": ["年假流程", "结转规则"]},
    {"query": "年假流程", "user_id": 99},
    {"query": "年假流程", "modality": "invented"},
])
def test_invalid_queries_are_rejected_before_retrieval(arguments):
    executed = []
    registry = ToolRegistry()
    registry.register(KnowledgeSearchTool(lambda request, context: executed.append(request)))

    response = registry.execute("knowledge_search", arguments, ToolExecutionContext(user_id=1), call_id="invalid")

    assert response.status == "invalid_arguments"
    assert response.call_id == "invalid"
    assert executed == []


def test_independent_calls_run_concurrently_and_keep_messages_and_evidence_in_order():
    both_started = Barrier(2)
    second_completed = Event()
    trace_context = ContextVar("single_query_test_trace", default="missing")

    class ConcurrentRag(RecordingRag):
        def retrieve(self, query, filters, *, top_k, retrieval_plan):
            assert trace_context.get() == "request-trace"
            both_started.wait(timeout=3)
            if query == "年假流程":
                assert second_completed.wait(timeout=3)
            response = super().retrieve(query, filters, top_k=top_k, retrieval_plan=retrieval_plan)
            if query == "结转规则":
                second_completed.set()
            return response

    rag = ConcurrentRag()
    agent = once([call("leave", "年假流程"), call("carry", "结转规则")])
    flow = workflow(rag, agent, min_sources_per_query=1, max_accumulated_sources=2)
    token = trace_context.set("request-trace")
    try:
        response = flow.invoke(
            ChatRequest(query="年假申请和结转有什么规定？", metadata_filter={"region_code": "340000"})
        )
    finally:
        trace_context.reset(token)

    assert [item["call_id"] for item in response.tool_results] == ["leave", "carry"]
    assert [item["status"] for item in response.tool_results] == ["success", "success"]
    messages = agent.states[-1]["agent_messages"]
    assistant = next(message for message in messages if message.get("tool_calls"))
    assert [item["id"] for item in assistant["tool_calls"]] == ["leave", "carry"]
    assert [message["tool_call_id"] for message in messages if message["role"] == "tool"] == ["leave", "carry"]
    assert len(response.sources) == 2
    for item in response.tool_results:
        matches = item["data"]["sources"][0]["metadata"]["retrieval_matches"]
        assert {match["call_id"] for match in matches} == {item["call_id"]}
        assert {match["search_round"] for match in matches} == {1}
    assert [item["call_id"] for item in response.agent_query_plan["executed_queries"]] == ["leave", "carry"]
    assert response.rag_status["query_count"] == 2
    assert {item["call_id"] for item in response.rag_status["queries"]} == {"leave", "carry"}
    saved = flow.audit_store.get_agent_run(user_id=1, run_id=response.audit_id)
    assert all(item["metadata"] == {"parallel": True, "iteration": 1} for item in saved["tool_calls"])
    trajectory = normalize_agent_run(saved)
    assert [item["call_id"] for item in trajectory["calls"]] == ["leave", "carry"]
    assert [item["text"] for item in extract_agent_retrieval_queries(trajectory)] == ["年假流程", "结转规则"]
    assert extract_retrieval_filter(trajectory) == {"region_code": "340000"}


def test_call_limit_and_concurrency_limit_return_a_result_for_every_call():
    assert MAX_KNOWLEDGE_CALLS_PER_ITERATION == 6
    workers_started = Barrier(2)

    class BoundedRag(RecordingRag):
        active = 0
        peak = 0

        def retrieve(self, query, filters, *, top_k, retrieval_plan):
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
            try:
                workers_started.wait(timeout=3)
                return super().retrieve(query, filters, top_k=top_k, retrieval_plan=retrieval_plan)
            finally:
                with self.lock:
                    self.active -= 1

    rag = BoundedRag()
    calls = [call(f"call-{index}", f"独立问题{index}") for index in range(7)]
    agent = once(calls)
    response = workflow(rag, agent, max_retrieval_workers=2).invoke(ChatRequest(query="查询多个制度"))

    assert rag.peak == 2
    assert len(rag.texts) == 6
    assert [item["call_id"] for item in response.tool_results] == [item["id"] for item in calls]
    assert [item["status"] for item in response.tool_results] == ["success"] * 6 + ["call_limit_exceeded"]
    assert len([message for message in agent.states[-1]["agent_messages"] if message["role"] == "tool"]) == 7


def test_one_failed_call_can_retry_without_repeating_the_successful_query():
    class FlakyRag(RecordingRag):
        def __init__(self):
            super().__init__()
            self.counts = Counter()

        def retrieve(self, query, filters, *, top_k, retrieval_plan):
            with self.lock:
                self.counts[query] += 1
                fail = query == "结转规则" and self.counts[query] == 1
            if fail:
                raise TimeoutError("temporary retrieval failure")
            return super().retrieve(query, filters, top_k=top_k, retrieval_plan=retrieval_plan)

    def plan(state):
        previous = state.get("tool_results") or []
        if not previous:
            return AgentDecision("tools", [call("leave", "年假流程"), call("carry", "结转规则")])
        if len(previous) == 2:
            assert [item["status"] for item in previous] == ["success", "tool_error"]
            return AgentDecision("tools", [call("carry-retry", "结转规则")])
        return AgentDecision("finish", final_answer="已找到两项规定。[证据1][证据2]")

    rag = FlakyRag()
    response = workflow(rag, Agent(plan)).invoke(ChatRequest(query="年假流程和结转规则"))

    assert rag.counts == {"年假流程": 1, "结转规则": 2}
    assert [item["status"] for item in response.tool_results] == ["success", "tool_error", "success"]
    assert response.tool_results[-1]["data"]["search_round"] == 2


def test_identical_calls_share_retrieval_but_preserve_both_call_results():
    rag = RecordingRag()
    response = workflow(rag, once([call("a", "年假流程"), call("b", "年假流程")])).invoke(
        ChatRequest(query="查询年假流程")
    )

    assert len(rag.texts) == 1
    assert [item["call_id"] for item in response.tool_results] == ["a", "b"]
    assert {match["call_id"] for match in response.sources[0].metadata["retrieval_matches"]} == {"a", "b"}
    assert sorted(
        item["data"]["rag_status"]["queries"][0]["shared_request_cache"] for item in response.tool_results
    ) == [False, True]


def test_equal_text_with_different_strategies_is_retrieved_and_reported_separately():
    rag = RecordingRag()
    response = workflow(rag, once([
        call("keyword", "年假流程", strategy="keyword"),
        call("semantic", "年假流程", strategy="semantic"),
    ])).invoke(ChatRequest(query="查询年假流程"))

    assert {plan["retrieval_strategy"] for _, _, plan in rag.texts} == {"keyword", "semantic"}
    assert len(response.agent_query_plan["executed_queries"]) == 2


def test_image_routing_uses_each_subquestion_instead_of_the_whole_user_question():
    rag = RecordingRag()
    response = workflow(rag, once([
        call("diagram", "图中审批箭头的顺序", modality="image_and_text"),
        call("policy", "年假结转规则", modality="text_only"),
    ])).invoke(ChatRequest(
        query="看这张流程图，另外介绍年假结转规则", query_image=ChatImagePayload(file_path="query.png"),
    ))

    assert [(path, text) for path, text, _ in rag.images] == [("query.png", "图中审批箭头的顺序")]
    assert [item["data"]["rag_status"]["effective_modality"] for item in response.tool_results] == ["image_and_text", "text_only"]
    assert response.agent_query_plan["requested_modality"] == "mixed"
    assert response.agent_query_plan["effective_modality"] == "image_and_text"


def test_same_image_with_different_subquestions_does_not_share_image_results():
    rag = RecordingRag()
    response = workflow(rag, once([
        call("start", "图中申请节点的位置", modality="image_and_text"),
        call("end", "图中审批节点的位置", modality="image_and_text"),
    ])).invoke(ChatRequest(query="解释流程图", query_image=ChatImagePayload(file_path="query.png")))

    assert {text for _, text, _ in rag.images} == {"图中申请节点的位置", "图中审批节点的位置"}
    assert all(item["status"] == "success" for item in response.tool_results)


def test_ocr_is_extracted_once_and_shared_search_keeps_each_calls_evidence(tmp_path):
    class Ocr:
        count = 0

        def extract_text(self, **kwargs):
            self.count += 1
            return "E102 系统错误"

    ocr = Ocr()
    image_path = tmp_path / "query.png"
    image_path.write_bytes(b"test image")
    rag = RecordingRag()
    response = workflow(rag, once([
        call("meaning", "错误码 E102 的含义"), call("solution", "错误码 E102 的解决步骤"),
    ]), query_image_ocr_client=ocr).invoke(ChatRequest(
        query="解释错误码并给出处理步骤", query_image=ChatImagePayload(file_path=str(image_path)),
    ))

    assert ocr.count == 1
    assert Counter(query for query, _, _ in rag.texts)["E102 系统错误"] == 1
    assert len(rag.texts) == 3
    assert rag.images == []
    ocr_source = next(source for source in response.sources if source.chunk_id == "chunk:E102 系统错误")
    assert {match["call_id"] for match in ocr_source.metadata["retrieval_matches"]} == {"meaning", "solution"}


def test_shared_retrieval_cache_keeps_permission_filters_isolated():
    rag = RecordingRag()
    flow = workflow(rag, once([]))
    cache = RetrievalCallCache()
    for user in (1, 2):
        response = flow.multi_retrieve(
            {"query": "受限制度", "knowledge_search_call_id": f"user-{user}"},
            {"acl_tokens": [f"user:{user}"]},
            retrieval_cache=cache,
        )
        assert response.filter == {"acl_tokens": [f"user:{user}"]}

    assert [filters["acl_tokens"] for _, filters, _ in rag.texts] == [["user:1"], ["user:2"]]
