"""Elasticsearch 关键词索引辅助函数。"""

from __future__ import annotations

from typing import Any

from enterprise_kb_agent.core.domain import KnowledgeChunk
from enterprise_kb_agent.rag.access import ACL_FILTER_KEY, chunk_acl_tokens
from enterprise_kb_agent.rag.retrieval import ORGANIZATION_FILTER_KEYS, normalize_retrieval_filter

# 访问控制与组织维度的精确匹配字段；已有索引通过追加映射获得这些字段，无需重建。
ELASTICSEARCH_ACCESS_FIELD_MAPPINGS: dict[str, dict[str, str]] = {
    key: {"type": "keyword"} for key in (ACL_FILTER_KEY, *ORGANIZATION_FILTER_KEYS)
}


def elasticsearch_chunk_document(chunk: KnowledgeChunk) -> dict[str, Any]:
    """将 chunk 转换为可写入 Elasticsearch 的检索文档。"""
    metadata = compact_elasticsearch_metadata(chunk.metadata or {})
    return {
        ACL_FILTER_KEY: chunk_acl_tokens(chunk.metadata),
        **{key: elasticsearch_keyword_value(metadata.get(key)) for key in ORGANIZATION_FILTER_KEYS},
        "doc_id": chunk.doc_id,
        "chunk_type": chunk.chunk_type,
        "title": chunk.title,
        "content": chunk.content,
        "region_code": chunk.region_code or metadata.get("region_code") or "",
        "region_key": metadata.get("region_key") or chunk.region_code or "",
        "policy_version": chunk.policy_version or metadata.get("policy_version") or "",
        "source_version": metadata.get("source_version") or chunk.policy_version or "",
        "catalog_name": metadata.get("catalog_name") or "",
        "catalog_subitem_name": metadata.get("catalog_subitem_name") or "",
        "item_code": metadata.get("item_code") or "",
        "item_name": metadata.get("item_name") or "",
        "item_type": metadata.get("item_type") or "",
        "ssqd_code": metadata.get("ssqd_code") or "",
        "ssqd_id": metadata.get("ssqd_id") or "",
        "theme_code": metadata.get("theme_code") or "",
        "service_object": metadata.get("service_object") or "",
        "audit_node": chunk.audit_node or metadata.get("audit_node") or "",
        "status": chunk.status or metadata.get("status") or "published",
        "doc_status": metadata.get("doc_status") or chunk.status or metadata.get("status") or "published",
        "metadata": metadata,
    }


def elasticsearch_keyword_value(value: Any) -> Any:
    """把组织维度取值转换为 keyword 字段可接受的字符串或字符串数组。"""
    if isinstance(value, (list, tuple, set, frozenset)):
        return [str(item).strip() for item in value if str(item or "").strip()]
    return str(value or "").strip()


def compact_elasticsearch_metadata(metadata: dict[str, Any], *, text_preview_size: int = 500) -> dict[str, Any]:
    """避免将完整 OCR 重复写入 ES 元数据，正文检索由 chunk content 负责。"""
    compact = dict(metadata or {})
    for key in ("asset_text", "ocr_text", "visual_summary"):
        value = str(compact.pop(key, "") or "").strip()
        if value:
            compact[f"{key}_preview"] = value[:text_preview_size]
    return compact


def elasticsearch_filter_clauses(filters: dict[str, Any]) -> list[dict[str, Any]]:
    """将标准化后的检索过滤条件转换为 Elasticsearch filter 子句。"""
    clauses: list[dict[str, Any]] = [{"term": {"chunk_type": "child"}}]
    for key, value in normalize_retrieval_filter(filters).items():
        if value in ("", None, []):
            continue
        if key in {"as_of", "rollout_key"}:
            continue
        field = elasticsearch_filter_field(key)
        if isinstance(value, list):
            values = [item for item in value if str(item or "").strip()]
            if values:
                clauses.append({"terms": {field: values}})
        else:
            clauses.append({"term": {field: value}})
    return clauses


def elasticsearch_filter_field(key: str) -> str:
    """返回过滤条件对应的精确匹配字段。"""
    if key in {"catalog_name", "catalog_subitem_name", "item_name"}:
        return f"{key}.keyword"
    if key == "doc_status":
        return "status"
    return key


def import_elasticsearch():
    """延迟导入 Elasticsearch SDK，确保该后端仍然是可选依赖。"""
    from elasticsearch import Elasticsearch, NotFoundError
    from elasticsearch.helpers import bulk

    return Elasticsearch, NotFoundError, bulk
