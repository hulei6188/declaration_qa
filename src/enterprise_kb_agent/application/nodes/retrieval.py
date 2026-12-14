"""政务服务智能体工作流的检索和证据节点。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from typing import Any

from enterprise_kb_agent.application.state import GovServiceAgentState
from enterprise_kb_agent.application.helpers.text_safety import mask_sensitive_text
from enterprise_kb_agent.application.helpers.retrieval_cache import RetrievalCallCache
from enterprise_kb_agent.application.helpers.retrieval_sources import (
    dedupe_retrieval_queries,
    merge_query_results_with_coverage,
    query_status_from_result,
)
from enterprise_kb_agent.application.helpers.knowledge_context import (
    knowledge_rag_query,
)
from enterprise_kb_agent.application.tools.knowledge import normalize_knowledge_search_modality
from enterprise_kb_agent.core.domain import RetrievalResult
from enterprise_kb_agent.observability.langfuse import observation, safe_value
from enterprise_kb_agent.rag.engine.text import normalize_text, tokenize
from enterprise_kb_agent.rag.retrieval_plan import normalize_retrieval_plan


# 只有明确指向原图的表达才能覆盖 text_only。编号、金额、报错等也可能只需 OCR。
VISUAL_INTENTS = (
    "图中", "图里", "图上", "图内", "看图", "如图", "这张图", "这幅图", "附图", "上图", "下图",
    "截图", "流程图", "图表", "示意图", "图片中", "图片里", "图片上", "照片中", "照片里", "这张照片",
    "根据图片", "根据照片", "分析图片", "解读图片", "识别图片", "上传的图", "上传的照片", "对照图片",
    "箭头", "连线", "按钮位置", "页面布局", "screenshot", "diagram", "in the image", "in this picture",
    "this image", "this photo", "in the picture",
)
OCR_INTENTS = VISUAL_INTENTS + (
    "图片", "照片", "表格", "页面", "屏幕", "文字", "文本", "标题", "编号", "字段", "日期", "金额",
    "填写", "识别", "读取", "读出", "显示", "按钮", "报错", "错误码", "上面的", "read the text",
)


class RetrievalNodes:
    """只暴露 Agent knowledge_search 内部使用的多路知识检索。"""

    def multi_retrieve(
        self,
        state: GovServiceAgentState,
        filters: dict[str, Any],
        *,
        retrieval_cache: RetrievalCallCache | None = None,
    ) -> RetrievalResult:
        """按 Agent 查询计划执行多路检索并去重合并。"""
        retrieval_queries = state.get("retrieval_queries") or []
        answer_query = knowledge_rag_query(state)
        retrieval_plan = normalize_retrieval_plan(state.get("retrieval_plan") or {})
        # 图片载荷只传给本次启用的图片分支，文本和 OCR 不复用图片重排参数。
        for key in ("query_modality", "query_image_path", "image_rerank_query"):
            retrieval_plan.pop(key, None)
        query_image = state.get("query_image") or {}
        query_image_path = str(query_image.get("file_path") or "").strip() if isinstance(query_image, dict) else ""
        requested_modality = normalize_knowledge_search_modality(state.get("knowledge_search_modality"))
        call_id = str(state.get("knowledge_search_call_id") or "")
        image_query_id = f"{call_id}:image" if call_id else "image"
        user_query = normalize_text(state.get("original_user_query", state.get("query", answer_query)))
        # 单查询工具按自己的子问题路由，避免原问题中的“看图”影响同轮所有调用。
        routing_query = answer_query if call_id else user_query
        image_only = is_image_only_query(state) or bool(query_image_path and not user_query)
        ocr_query = query_image_ocr_query(state)
        planned_ocr_query = any(str(query.get("strategy") or "") == "image_ocr" for query in retrieval_queries)
        use_ocr_query, ocr_route_reason = route_image_ocr_query(
            routing_query if call_id else f"{user_query} {answer_query}",
            ocr_query,
            image_only=image_only,
            explicitly_planned=planned_ocr_query,
        )
        image_retrieval_enabled, modality_route_reason = resolve_image_retrieval_mode(
            requested_modality,
            query=routing_query,
            has_image=bool(query_image_path),
            image_only=image_only,
            has_ocr=bool(ocr_query),
            ocr_relevant=use_ocr_query,
        )
        effective_modality = "image_and_text" if image_retrieval_enabled else "text_only"
        image_query_text = "" if image_only else answer_query
        if not image_only and not retrieval_queries:
            retrieval_queries = [{"id": "rq1", "text": answer_query, "strategy": "fallback", "top_k": 4}]
        if use_ocr_query and not planned_ocr_query:
            retrieval_queries = [
                *retrieval_queries,
                {
                    "id": f"{call_id}:image_ocr" if call_id else "image_ocr",
                    "call_id": call_id,
                    "text": ocr_query,
                    "strategy": "image_ocr",
                    "top_k": 6,
                },
            ]
        executable_queries = dedupe_retrieval_queries(retrieval_queries)
        query_modalities = retrieval_query_modalities(executable_queries, image_retrieval_enabled)
        if use_ocr_query and "ocr_text" not in query_modalities:
            ocr_route_reason = "duplicate_text_query"
        per_query_top_n = int(getattr(self.rag_engine, "rerank_top_n_per_query", 12) or 12)
        for query in executable_queries:
            query["top_k"] = per_query_top_n
        text_retrieval_enabled = bool(executable_queries)
        query_statuses: list[dict[str, Any] | None] = [None] * len(executable_queries)
        observation_metadata = retrieval_observation_metadata(state)

        def retrieve_image_query() -> tuple[RetrievalResult | None, dict[str, Any]]:
            image_retrieval_plan = {
                **retrieval_plan,
                "query_modality": "image",
                "image_rerank_query": image_query_text,
                "query_image_path": query_image_path,
            }
            try:
                with observation(
                    "workflow.retrieve.image_query",
                    input={
                        "query": image_query_text,
                        "embedding_text": image_query_text,
                        "rerank_query": image_query_text,
                        "image_only": image_only,
                        "text_present": not image_only,
                        "ocr_text_present": bool(ocr_query),
                        "top_k": 4,
                        "filter": filters,
                        "retrieval_plan": image_retrieval_plan,
                    },
                    metadata=observation_metadata,
                ) as span:
                    def retrieve() -> RetrievalResult:
                        return self.rag_engine.retrieve_image(
                            query_image_path,
                            image_query_text,
                            filters,
                            top_k=4,
                            retrieval_plan=image_retrieval_plan,
                        )

                    shared = False
                    if retrieval_cache is None:
                        result = retrieve()
                    else:
                        result, shared = retrieval_cache.retrieve(
                            {
                                "kind": "image", "image_path": query_image_path, "query": image_query_text,
                                "filters": filters, "top_k": 4, "retrieval_plan": image_retrieval_plan,
                            },
                            retrieve,
                        )
                    status = {
                        "id": image_query_id,
                        "call_id": call_id,
                        "strategy": "image_query",
                        "query": image_query_text,
                        "embedding_text": image_query_text,
                        "rerank_query": (result.status or {}).get("query") or image_query_text,
                        "top_k": 4,
                        "source_count": len(result.sources),
                        "cache": (result.status or {}).get("cache") or {},
                        "channels": (result.status or {}).get("channels") or {},
                        "shared_request_cache": shared,
                    }
                    span.update(
                        output=safe_value(
                            {
                                "source_count": len(result.sources),
                                "status": result.status or {},
                            }
                        )
                    )
                    return result, status
            except Exception as exc:
                return None, {
                    "id": image_query_id,
                    "call_id": call_id,
                    "strategy": "image_query",
                    "query": image_query_text,
                    "embedding_text": image_query_text,
                    "rerank_query": image_query_text,
                    "top_k": 4,
                    "source_count": 0,
                    "error": type(exc).__name__,
                }

        def retrieve_one(retrieval_query: dict[str, Any]) -> tuple[dict[str, Any], RetrievalResult]:
            text = str(retrieval_query.get("text") or "").strip()
            top_k = int(retrieval_query.get("top_k") or 3)
            query_retrieval_plan = {
                **retrieval_plan,
                "retrieval_strategy": str(retrieval_query.get("strategy") or "hybrid"),
            }
            with observation(
                "workflow.retrieve.text_query",
                input={
                    "id": retrieval_query.get("id") or "",
                    "strategy": retrieval_query.get("strategy") or "",
                    "query": text,
                    "top_k": top_k,
                    "filter": filters,
                    "retrieval_plan": query_retrieval_plan,
                },
                metadata=observation_metadata,
            ) as span:
                def retrieve() -> RetrievalResult:
                    return self.rag_engine.retrieve(
                        text,
                        filters,
                        top_k=top_k,
                        retrieval_plan=query_retrieval_plan,
                    )

                shared = False
                if retrieval_cache is None:
                    result = retrieve()
                else:
                    result, shared = retrieval_cache.retrieve(
                        {"kind": "text", "query": text, "filters": filters, "top_k": top_k, "retrieval_plan": query_retrieval_plan},
                        retrieve,
                    )
                span.update(
                    output=safe_value(
                        {
                            "source_count": len(result.sources),
                            "status": result.status or {},
                        }
                    )
                )
            return (
                {
                    "id": retrieval_query.get("id") or "",
                    "strategy": retrieval_query.get("strategy") or "",
                    "query": text,
                    "top_k": top_k,
                    "source_count": len(result.sources),
                    "cache": (result.status or {}).get("cache") or {},
                    "channels": (result.status or {}).get("channels") or {},
                    "shared_request_cache": shared,
                },
                result,
            )

        def retrieve_text_queries() -> tuple[str, str, list[RetrievalResult], list[dict[str, Any] | None]]:
            batch_degraded = ""
            results: list[RetrievalResult] = []
            statuses: list[dict[str, Any] | None] = [None] * len(executable_queries)
            retrieval_mode = "no_query"
            if not executable_queries and image_only:
                retrieval_mode = "image_only"
            elif len(executable_queries) > 1 and retrieval_cache is None:
                try:
                    retrieval_mode = "per_query_batch_rerank"
                    with observation(
                        "workflow.retrieve.text_batch",
                        input={
                            "query_count": len(executable_queries),
                            "queries": executable_queries,
                            "filter": filters,
                            "retrieval_plan": retrieval_plan,
                        },
                        metadata=observation_metadata,
                    ) as span:
                        results = self.rag_engine.retrieve_many(executable_queries, filters, retrieval_plan=retrieval_plan)
                        span.update(
                            output=safe_value(
                                {
                                    "result_count": len(results),
                                    "source_count": sum(len(result.sources) for result in results),
                                    "statuses": [result.status for result in results],
                                }
                            )
                        )
                    for index, (retrieval_query, result) in enumerate(zip(executable_queries, results)):
                        statuses[index] = query_status_from_result(retrieval_query, result)
                except Exception as exc:
                    batch_degraded = type(exc).__name__
                    statuses = [None] * len(executable_queries)
                    results = []

            if text_retrieval_enabled and not results and len(executable_queries) > 1 and self.max_retrieval_workers > 1:
                retrieval_mode = "parallel_agent_query"
                results_by_index: list[RetrievalResult | None] = [None] * len(executable_queries)
                with ThreadPoolExecutor(max_workers=min(self.max_retrieval_workers, len(executable_queries))) as executor:
                    futures = {
                        executor.submit(copy_context().run, retrieve_one, retrieval_query): index
                        for index, retrieval_query in enumerate(executable_queries)
                    }
                    for future in as_completed(futures):
                        index = futures[future]
                        query_status, result = future.result()
                        statuses[index] = query_status
                        results_by_index[index] = result
                results = [result for result in results_by_index if result is not None]
            elif text_retrieval_enabled and not results:
                retrieval_mode = "image_ocr_hybrid" if image_only else "agent_query"
                results = []
                for index, retrieval_query in enumerate(executable_queries):
                    query_status, result = retrieve_one(retrieval_query)
                    statuses[index] = query_status
                    results.append(result)
            return retrieval_mode, batch_degraded, results, statuses

        image_result: RetrievalResult | None = None
        image_query_status: dict[str, Any] | None = None
        modality_execution = "sequential"
        if image_retrieval_enabled and text_retrieval_enabled:
            modality_execution = "parallel"
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="rag-modalities") as executor:
                image_future = executor.submit(copy_context().run, retrieve_image_query)
                text_future = executor.submit(copy_context().run, retrieve_text_queries)
                image_result, image_query_status = image_future.result()
                retrieval_mode, batch_degraded, results, query_statuses = text_future.result()
        else:
            retrieval_mode, batch_degraded, results, query_statuses = retrieve_text_queries()
            if image_retrieval_enabled:
                image_result, image_query_status = retrieve_image_query()

        merge_queries = list(executable_queries)
        if image_result is not None:
            results.append(image_result)
            merge_queries.append(
                {
                    "id": image_query_id,
                    "call_id": call_id,
                    "text": image_query_text or ocr_query or "图片查询",
                    "strategy": "image_query",
                    "top_k": 4,
                }
            )
        combined_query = "\n".join(str(query.get("text") or "") for query in executable_queries if query.get("text"))
        score_threshold = float(getattr(self.rag_engine, "rerank_score_threshold", 0.0) or 0.0)
        search_round = int(state.get("knowledge_search_round") or 1)
        sources, coverage_merge = merge_query_results_with_coverage(
            merge_queries,
            results,
            search_round=search_round,
            min_per_query=int(getattr(self, "min_sources_per_query", 2) or 0),
            max_sources=int(getattr(self, "max_accumulated_sources", 48) or 48),
        )
        ordered_statuses = [status for status in query_statuses if status is not None]
        if image_query_status is not None:
            ordered_statuses.append(image_query_status)
        status = {
            "query": answer_query,
            "rewrite_query": combined_query,
            "query_count": len([query for query in executable_queries if query.get("text")]),
            "original_query_count": len([query for query in retrieval_queries if query.get("text")]),
            "deduped_query_count": len(executable_queries),
            "queries": ordered_statuses,
            "source_count": len(sources),
            "filter": filters,
            "metadata_filtering": bool(filters),
            "retrieval_mode": retrieval_mode,
            "coverage_merge": coverage_merge,
            "query_modalities": query_modalities,
            "requested_modality": requested_modality,
            "effective_modality": effective_modality,
            "modality_route": {
                "requested": requested_modality,
                "effective": effective_modality,
                "image_retrieval_enabled": image_retrieval_enabled,
                "reason": modality_route_reason,
            },
            "modality_execution": modality_execution,
            "ocr_query_route": {
                "enabled": "ocr_text" in query_modalities,
                "reason": ocr_route_reason,
            },
            "text_retrieval_skipped": not text_retrieval_enabled,
            "text_retrieval_skip_reason": "query_image_ocr_unavailable" if image_only and not text_retrieval_enabled else "",
            "query_image_ocr": state.get("query_image_ocr_status") or {},
            "retrieval_parallelism": min(self.max_retrieval_workers, max(1, len(executable_queries))),
            "batch_degraded": batch_degraded,
            "score_cutoff": {
                "enabled": score_threshold > 0,
                "threshold": score_threshold,
                "max_sources_per_query": per_query_top_n,
                "merged_source_limit": int(getattr(self, "max_accumulated_sources", 48) or 48),
            },
            "retrieval_plan": retrieval_plan,
        }
        return RetrievalResult(sources=sources, filter=filters, status=status)


def retrieval_observation_metadata(state: dict[str, Any]) -> dict[str, Any]:
    """构建检索节点观测的紧凑元数据。"""
    return safe_value(
        {
            "langfuse_trace_id": state.get("langfuse_trace_id") or "",
            "user_id": state.get("user_id"),
            "session_id": state.get("session_id") or "",
            "route": state.get("route") or "",
            "intent": state.get("intent") or "",
            "retrieval_chain": state.get("retrieval_chain") or "",
            "retrieval_plan": state.get("retrieval_plan") or {},
            "knowledge_search_modality": state.get("knowledge_search_modality") or "auto",
        }
    )


def is_image_only_query(state: dict[str, Any]) -> bool:
    """判断本次请求是否只有图片、没有用户输入文本。"""
    query_image = state.get("query_image") or {}
    if not isinstance(query_image, dict) or not query_image:
        return False
    return not bool(query_image.get("text_present", True))


def query_image_ocr_query(state: dict[str, Any]) -> str:
    """返回适合文本向量和 BM25 的查询图片 OCR 文本。"""
    return normalize_text(mask_sensitive_text(str(state.get("query_image_ocr_text") or "")))


def resolve_image_retrieval_mode(
    requested_modality: str,
    *,
    query: str,
    has_image: bool,
    image_only: bool,
    has_ocr: bool,
    ocr_relevant: bool,
) -> tuple[bool, str]:
    """结合用户原话和 Agent 的请求决定是否查原图，返回开关和审计原因。"""
    if not has_image:
        return False, "no_query_image"
    if image_only:
        return True, "server_fallback_image_only"
    if requested_modality == "image_and_text":
        return True, "agent_requested_image_and_text"
    normalized_query = query.lower()
    if any(intent in normalized_query for intent in VISUAL_INTENTS):
        return True, "server_fallback_visual_intent"
    if requested_modality == "text_only":
        return False, "agent_requested_text_only"
    # OCR 失败或原图没有文字时，缺少相关性判断依据，auto 保留原图以免漏掉视觉信息。
    if not has_ocr:
        return True, "auto_no_ocr_text"
    if ocr_relevant:
        return True, "auto_query_image_relevance"
    return False, "auto_text_only"


def route_image_ocr_query(
    query: str,
    ocr_text: str,
    *,
    image_only: bool,
    explicitly_planned: bool = False,
) -> tuple[bool, str]:
    """仅在用户问题需要读图文字时增加 OCR 文本检索通道。"""
    if not ocr_text:
        return False, "no_ocr_text"
    if image_only:
        return True, "image_only_query"
    if explicitly_planned:
        return True, "agent_planned_ocr"

    normalized_query = normalize_text(query).lower()
    if any(intent in normalized_query for intent in OCR_INTENTS):
        return True, "explicit_image_text_intent"

    stopwords = {
        "什么", "怎么", "如何", "哪个", "哪些", "是否", "可以", "需要", "请问", "帮我", "告诉",
        "解释", "说明", "这个", "这张", "有关", "相关", "一下", "的", "是", "吗", "么",
    }
    shared_terms = set(tokenize(normalized_query)).intersection(tokenize(ocr_text)) - stopwords
    if any(term.isalnum() and len(term) > 1 for term in shared_terms):
        return True, "query_ocr_overlap"
    return False, "not_relevant_to_query"


def retrieval_query_modalities(queries: list[dict[str, Any]], image_enabled: bool) -> list[str]:
    """按去重后的实际查询报告通道，避免把 OCR 与同文子查询重复计数。"""
    strategies = {query.get("strategy") for query in queries}
    modalities = ["text"] if strategies - {"image_ocr"} else []
    if image_enabled:
        modalities.append("image")
    if "image_ocr" in strategies:
        modalities.append("ocr_text")
    return modalities
