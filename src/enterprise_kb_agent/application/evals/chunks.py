"""所有检索评测共用的 chunk 标注、排名和证据口径。"""

from __future__ import annotations

from statistics import mean


CHUNK_EVALUATOR_VERSION = "chunk-retrieval-v2"


def unique_chunk_ids(values):
    return list(dict.fromkeys(str(value).strip() for value in values or [] if value is not None and str(value).strip()))


def source_payloads(sources):
    return [source if isinstance(source, dict) else source.model_dump(mode="json")
            if hasattr(source, "model_dump") else vars(source) for source in sources]


def retrieval_snapshot(sources, expected_chunk_ids, *, top_k, expected_doc_ids=(), fixed_ks=(5, 10), mrr_k=10):
    gold = unique_chunk_ids(expected_chunk_ids)
    cutoffs = sorted({max(1, int(top_k)), max(1, int(mrr_k)), *(max(1, int(k)) for k in fixed_ks)})
    # 先截取排名，再对命中去重。重复或缺少 ID 的结果仍占一个排名位置。
    ranked = [str(source.get("chunk_id") or "").strip() for source in sources][:max(cutoffs)]
    return {
        "unit": "chunk",
        "evaluator_version": CHUNK_EVALUATOR_VERSION,
        "status": "evaluated" if gold else "not_applicable",
        "reason": "" if gold else "expected_chunk_ids_missing",
        "document_only_gold": bool(expected_doc_ids) and not gold,
        "top_k": max(1, int(top_k)),
        "expected_chunk_ids": gold,
        "retrieved_chunk_ids": ranked,
        "matched_chunk_ids": {
            str(k): [value for value in unique_chunk_ids(ranked[:k]) if value in set(gold)]
            for k in cutoffs
        },
    }


def chunk_contexts(sources, *, top_k, rag_engine=None):
    """每个实际命中的 chunk 保留一份正文，不以文档或相同文本合并。"""
    selected = source_payloads(sources)[:top_k]
    missing = [source["chunk_id"] for source in selected if source.get("chunk_id")
               and (source.get("metadata") or {}).get("expanded_parent_chunk_id")
               and "retrieved_chunk_text" not in (source.get("metadata") or {})]
    loader = getattr(rag_engine, "get_chunks_by_ids", None)
    originals = {chunk.id: chunk.content for chunk in loader(unique_chunk_ids(missing))} if missing and callable(loader) else {}
    seen, contexts = set(), []
    for source in selected:
        chunk_id = str(source.get("chunk_id") or "").strip()
        if not chunk_id or chunk_id in seen:
            continue
        seen.add(chunk_id)
        metadata = source.get("metadata") or {}
        content = metadata.get("retrieved_chunk_text")
        if content is None:
            content = originals.get(chunk_id, "") if metadata.get("expanded_parent_chunk_id") else source.get("evidence_text") or source.get("snippet") or source.get("content") or ""
        if str(content).strip():
            contexts.append(str(content).strip())
    return contexts


def mean_retrieval_score(items, name):
    values = [(item.get("rule_scores") or {}).get(name) for item in items]
    values = [float(value) for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
    return round(mean(values), 6) if values else None


def retrieval_summary(items):
    snapshots = [item.get("retrieval_evaluation") or {} for item in items]
    return {
        "unit": "chunk", "evaluator_version": CHUNK_EVALUATOR_VERSION, "aggregation": "macro_mean",
        "evaluated_case_count": sum(snapshot.get("status") == "evaluated" for snapshot in snapshots),
        "unlabeled_case_count": sum(snapshot.get("status") == "not_applicable" for snapshot in snapshots),
        "document_only_case_count": sum(bool(snapshot.get("document_only_gold")) for snapshot in snapshots),
    }
