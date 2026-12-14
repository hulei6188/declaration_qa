from __future__ import annotations

from threading import Barrier
from typing import Any

import pytest

from enterprise_kb_agent.application.nodes.retrieval import route_image_ocr_query
from enterprise_kb_agent.application.workflow import GovServiceAgentWorkflow
from enterprise_kb_agent.core.domain import KnowledgeChunk, KnowledgeDocument, RetrievalResult, RetrievedSource
from enterprise_kb_agent.rag.engine.in_memory import InMemoryRAGEngine


def test_query_image_ocr_is_routed_only_when_the_text_channel_is_relevant():
    assert route_image_ocr_query(
        "这张流程图里材料不齐全怎么办？",
        "申请材料不齐全时通知补正，办结时限 10 个工作日",
        image_only=False,
    ) == (True, "explicit_image_text_intent")
    assert route_image_ocr_query(
        "请介绍行政许可的一般办理规则",
        "申请材料不齐全时通知补正，办结时限 10 个工作日",
        image_only=False,
    ) == (False, "not_relevant_to_query")
    assert route_image_ocr_query("", "OCR 内容", image_only=True) == (True, "image_only_query")
    assert route_image_ocr_query("查询办理时限", "", image_only=False) == (False, "no_ocr_text")


def test_image_and_text_retrieval_are_started_in_parallel():
    both_channels_started = Barrier(2)

    class ParallelRag:
        rerank_score_threshold = 0.0
        rerank_max_sources = 20
        rerank_top_n_per_query = 4

        def retrieve(self, query, filters, *, top_k, retrieval_plan):
            both_channels_started.wait(timeout=2)
            return RetrievalResult([source("text", "文字来源")], dict(filters), {})

        def retrieve_image(self, image_path, text, filters, *, top_k, retrieval_plan):
            both_channels_started.wait(timeout=2)
            return RetrievalResult([source("image", "图片来源")], dict(filters), {})

    workflow = GovServiceAgentWorkflow(rag_engine=ParallelRag(), max_retrieval_workers=2)
    result = workflow.multi_retrieve(
        {
            "query": "请介绍行政许可的一般办理规则",
            "retrieval_queries": [{"id": "q1", "text": "行政许可办理规则", "strategy": "hybrid"}],
            "query_image": {"file_path": "query.png", "text_present": True},
            "query_image_ocr_text": "申请材料不齐全时通知补正",
            "knowledge_search_modality": "image_and_text",
        },
        {},
    )

    assert {item.chunk.id for item in result.sources} == {"text", "image"}
    assert result.status["modality_execution"] == "parallel"
    assert result.status["ocr_query_route"] == {"enabled": False, "reason": "not_relevant_to_query"}
    assert result.status["query_modalities"] == ["text", "image"]
    assert result.status["requested_modality"] == "image_and_text"
    assert result.status["effective_modality"] == "image_and_text"


class RecordingRag:
    def __init__(self):
        self.images = []
        self.texts = []

    def retrieve(self, query, filters, *, top_k, retrieval_plan):
        self.texts.append((query, retrieval_plan))
        return RetrievalResult([source("text", "文字来源")], dict(filters), {})

    def retrieve_many(self, queries, filters, *, retrieval_plan):
        return [self.retrieve(q["text"], filters, top_k=q["top_k"], retrieval_plan=retrieval_plan) for q in queries]

    def retrieve_image(self, image_path, text, filters, *, top_k, retrieval_plan):
        self.images.append((image_path, text, retrieval_plan))
        return RetrievalResult([source("image", "图片来源")], dict(filters), {})


@pytest.mark.parametrize(
    "mode, question, ocr, reason, modalities",
    [
        ("auto", "行政许可办理规则", "账号管理 退出登录", "auto_text_only", ["text"]),
        ("auto", "材料补正流程", "申请材料 补正流程", "auto_query_image_relevance", ["text", "image", "ocr_text"]),
        ("auto", "请帮忙解释一下", "", "auto_no_ocr_text", ["text", "image"]),
        ("text_only", "错误码 E102 怎么办", "系统报错 E102", "agent_requested_text_only", ["text", "ocr_text"]),
        ("text_only", "行政许可办理规则", "", "agent_requested_text_only", ["text"]),
        ("text_only", "这张流程图里材料不齐全怎么办？", "请补正", "server_fallback_visual_intent", ["text", "image", "ocr_text"]),
        ("text_only", "截图里点哪个按钮？", "", "server_fallback_visual_intent", ["text", "image"]),
        ("image_and_text", "行政许可办理规则", "账号管理", "agent_requested_image_and_text", ["text", "image"]),
    ],
)
def test_retrieval_routes_original_image_separately_from_ocr(mode, question, ocr, reason, modalities):
    rag = RecordingRag()
    workflow = GovServiceAgentWorkflow(rag_engine=rag)
    result = workflow.multi_retrieve(
        {
            "query": question,
            "frozen_knowledge_query": "政策咨询",
            "retrieval_queries": [{"id": "q1", "text": "政策咨询", "strategy": "semantic"}],
            "query_image": {"file_path": "query.png", "text_present": True},
            "query_image_ocr_text": ocr,
            "knowledge_search_modality": mode,
            "retrieval_plan": {"query_modality": "image", "query_image_path": "old.png"},
        },
        {},
    )

    image_enabled = "image" in modalities
    assert [q for q, _ in rag.texts] == (["政策咨询", ocr] if "ocr_text" in modalities else ["政策咨询"])
    assert all("query_image_path" not in plan and plan.get("query_modality") != "image" for _, plan in rag.texts)
    assert len(rag.images) == int(image_enabled)
    if image_enabled:
        path, text, plan = rag.images[0]
        assert (path, text) == ("query.png", "政策咨询")
        assert plan["query_image_path"] == path and plan["query_modality"] == "image"
    assert result.status["requested_modality"] == mode
    assert result.status["effective_modality"] == ("image_and_text" if image_enabled else "text_only")
    assert result.status["modality_route"]["reason"] == reason
    assert result.status["query_modalities"] == modalities
    assert result.status["modality_execution"] == ("parallel" if image_enabled else "sequential")


def test_duplicate_ocr_is_not_reported_as_a_separate_search():
    rag = RecordingRag()
    result = GovServiceAgentWorkflow(rag_engine=rag).multi_retrieve(
        {
            "query": "报错 E102", "query_image": {"file_path": "query.png"},
            "query_image_ocr_text": "报错 E102", "knowledge_search_modality": "text_only",
        },
        {},
    )
    assert len(rag.texts) == 1 and not rag.images
    assert result.status["query_modalities"] == ["text"]
    assert result.status["ocr_query_route"] == {"enabled": False, "reason": "duplicate_text_query"}


def test_no_upload_disables_requested_image_search():
    rag = RecordingRag()
    result = GovServiceAgentWorkflow(rag_engine=rag).multi_retrieve(
        {"query": "流程图在哪里", "knowledge_search_modality": "image_and_text"}, {}
    )
    assert not rag.images
    assert result.status["modality_route"]["reason"] == "no_query_image"
    assert result.status["query_modalities"] == ["text"]
    assert result.status["effective_modality"] == "text_only"


def test_reranker_receives_a_bounded_rrf_candidate_window():
    class CaptureReranker:
        name = "capture"

        def __init__(self):
            self.candidate_count = 0

        def rerank(
            self,
            query: str,
            sources: list[RetrievedSource],
            filters: dict[str, Any],
            *,
            top_n: int,
            retrieval_plan: dict[str, Any] | None = None,
        ) -> list[RetrievedSource]:
            self.candidate_count = len(sources)
            return sources[:top_n]

    reranker = CaptureReranker()
    engine = InMemoryRAGEngine(
        reranker=reranker,
        retrieval_candidates_per_query=60,
        rerank_score_threshold=0,
    )
    document = KnowledgeDocument(id="doc-window", title="许可材料", content="许可材料办理规则测试集合")
    chunks = [
        KnowledgeChunk(
            id=f"window-{index}",
            doc_id=document.id,
            parent_id="",
            chunk_type="child",
            title=f"许可材料办理规则 {index}",
            content=f"许可材料办理规则第 {index} 项，申请材料需要提交。",
            metadata={"doc_status": "published"},
        )
        for index in range(60)
    ]
    engine.load_indexed_data([document], chunks)

    result = engine.retrieve("许可材料办理规则", {}, top_k=5)

    assert result.status["channels"]["rrf"] > 20
    assert reranker.candidate_count == 20
    assert result.status["channels"]["rerank_candidates"] == 20


def source(chunk_id: str, content: str) -> RetrievedSource:
    chunk = KnowledgeChunk(
        id=chunk_id,
        doc_id=f"doc-{chunk_id}",
        parent_id="",
        chunk_type="child",
        title=content,
        content=content,
    )
    return RetrievedSource(chunk=chunk, score=1.0, rerank_score=0.9)


def test_image_only_query_uses_ocr_text_and_image_channels():
    class ImageOnlyRag:
        rerank_score_threshold = 0.0
        rerank_max_sources = 20
        rerank_top_n_per_query = 4

        def __init__(self):
            self.text_queries = []
            self.image_text = None

        def retrieve(self, query, filters, *, top_k, retrieval_plan):
            self.text_queries.append(query)
            return RetrievalResult([source("ocr", "OCR 命中")], dict(filters), {})

        def retrieve_image(self, image_path, text, filters, *, top_k, retrieval_plan):
            self.image_text = text
            return RetrievalResult([source("image", "图片命中")], dict(filters), {})

    rag = ImageOnlyRag()
    workflow = GovServiceAgentWorkflow(rag_engine=rag, max_retrieval_workers=2)
    result = workflow.multi_retrieve(
        {
            "query": "",
            "query_image": {"file_path": "query.png", "text_present": False},
            "query_image_ocr_text": "材料不齐全时通知补正",
        },
        {},
    )

    assert rag.text_queries == ["材料不齐全时通知补正"]
    assert rag.image_text == ""
    assert result.status["retrieval_mode"] == "image_ocr_hybrid"
    assert result.status["query_modalities"] == ["image", "ocr_text"]
    assert [item.chunk.id for item in result.sources] == ["ocr", "image"]
