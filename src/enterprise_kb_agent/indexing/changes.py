"""Document change detection shared by uploads and version updates."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from enterprise_kb_agent.rag.retrieval import sanitize_metadata


INGESTION_KEY = "ingestion"
PIPELINE_VERSION = 1
DERIVED_METADATA_KEYS = frozenset({
    INGESTION_KEY, "doc_status", "knowledge_revision", "etl_task_id",
    "revision_stage", "revision_visible", "document_parse", "attachment_indexing",
    "uploaded_visual_asset_count", "uploaded_visual_chunk_count", "uploaded_visual_asset_error",
    "chonkie_chunking_fallback_reason",
})
CONFIGURATION_KEYS = (
    "embedding_provider", "embedding_model", "embedding_dimensions", "embedding_image_res_level",
    "vector_backend", "milvus_uri", "milvus_collection", "keyword_backend", "elasticsearch_url", "elasticsearch_index",
    "document_parser_provider", "document_parser_order", "document_parser_fallback_enabled",
    "mineru_backend", "mineru_method", "mineru_language", "mineru_model_source", "mineru_formula_enabled",
    "llamaparse_base_url", "llamaparse_result_type", "mineru_api_url", "ocr_api_url", "ocr_model", "chonkie_text_max_chars", "chonkie_text_min_chars",
    "image_summary_enabled", "image_summary_api_url", "image_summary_model", "image_summary_max_tokens",
    "chonkie_table_max_chars", "attachment_indexing_enabled", "attachment_max_per_document",
    "attachment_pdf_ocr_fallback_enabled", "attachment_pdf_ocr_max_pages", "attachment_pdf_ocr_dpi",
    "legacy_doc_conversion_enabled", "legacy_doc_converter_command", "openai_api_base",
)


def content_hash(value: str | bytes) -> str:
    data = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(data).hexdigest()


def fingerprint(value: Any) -> str:
    return content_hash(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str))


def source_metadata(metadata: dict | None) -> dict:
    """Keep business metadata, including ACLs, but never trust processing receipts from a request."""
    return {
        key: value for key, value in sanitize_metadata(dict(metadata or {})).items()
        if key not in DERIVED_METADATA_KEYS
    }


def ingestion_receipt(payload: dict, settings, *, input_hash: str) -> dict:
    specification = {
        key: payload.get(key) or ""
        for key in (
            "input_type", "title", "filename", "content_type", "chunking_strategy",
            "region_code", "policy_version", "source_url", "audit_node",
            "effective_start_time", "effective_end_time",
        )
    }
    specification["metadata"] = source_metadata(payload.get("metadata"))
    return {
        "pipeline_version": PIPELINE_VERSION,
        "input_hash": input_hash,
        "request_hash": fingerprint(specification),
        "config_hash": fingerprint({key: getattr(settings, key, None) for key in CONFIGURATION_KEYS}),
        "complete": False,
    }


def stable_text_document_id(payload: dict) -> str:
    return f"doc-{fingerprint({'type': 'text', **payload})[:32]}"


def stable_version_document_id(source_document_id: str, payload: dict, *, input_hash: str) -> str:
    identity = {
        "source_document_id": source_document_id,
        "input_hash": input_hash,
        "title": payload.get("title"),
        "policy_version": payload.get("policy_version"),
        "filename": payload.get("filename"),
        "metadata": source_metadata(payload.get("metadata")),
    }
    return f"doc-{fingerprint(identity)[:32]}"


def indexed_document_record(workflow, document_id: str) -> dict | None:
    if not document_id:
        return None
    store = getattr(workflow, "audit_store", None)
    getter = getattr(store, "get_document_record", None)
    if callable(getter):
        # The persistent record is authoritative, including an incomplete write.
        return getter(document_id)
    engine = getattr(workflow, "rag_engine", None)
    documents = getattr(engine, "documents", None)
    for document in documents() if callable(documents) else []:
        if document.id != document_id:
            continue
        return {
            "document_id": document.id,
            "raw_text": document.content,
            "title": document.title,
            "filename": document.filename,
            "content_type": document.content_type,
            "region_code": document.region_code,
            "policy_version": document.policy_version,
            "source_url": document.source_url,
            "audit_node": document.audit_node,
            "status": document.status,
            "version_group_uid": document.version_group_uid or document.id,
            "version_no": document.version_no,
            "rollout_percent": document.rollout_percent,
            "change_note": document.change_note,
            "metadata": document.metadata,
            "chunk_count": (document.metadata.get(INGESTION_KEY) or {}).get("chunks_indexed", 0),
        }
    return None


def unchanged_document(payload: dict, receipt: dict, existing: dict | None, *, version_source: bool = False) -> bool:
    if not existing or existing.get("status") in {"indexing", "failed"}:
        return False
    metadata = dict(existing.get("metadata") or {})
    previous = metadata.get(INGESTION_KEY) or {}
    if not isinstance(previous, dict) or previous.get("complete") is not True or previous.get("pipeline_version") != PIPELINE_VERSION:
        return False
    if previous.get("config_hash") != receipt["config_hash"]:
        return False
    if not version_source:
        return all(previous.get(key) == receipt[key] for key in ("input_hash", "request_hash"))
    if str(payload.get("input_type") or "text") == "file":
        if previous.get("input_hash") != receipt["input_hash"]:
            return False
        if (payload.get("filename") or "") != (existing.get("filename") or ""):
            return False
    elif content_hash(str(payload.get("content") or "")) != content_hash(str(existing.get("raw_text") or "")):
        return False
    for key in ("title", "region_code", "policy_version", "source_url", "audit_node"):
        current = existing.get(key) or metadata.get(key) or ""
        if str(payload.get(key) or "") != str(current):
            return False
    return source_metadata(payload.get("metadata")) == source_metadata(metadata)


def unchanged_result(existing: dict) -> dict:
    metadata = dict(existing.get("metadata") or {})
    receipt = metadata.get(INGESTION_KEY) or {}
    return {
        "document_id": existing["document_id"],
        "version_group_uid": existing.get("version_group_uid") or existing["document_id"],
        "version_no": int(existing.get("version_no") or 1),
        "status": existing.get("status") or "draft",
        "chunks_indexed": int(existing.get("chunk_count") or receipt.get("chunks_indexed") or 0),
        "filename": existing.get("filename") or "",
        "content_type": existing.get("content_type") or "text/plain",
        "chunking_strategy": metadata.get("chunking_strategy") or "chonkie",
        "content_hash": receipt.get("content_hash") or content_hash(str(existing.get("raw_text") or "")),
        "outcome": "unchanged",
        "skipped": True,
        "message": "内容和索引配置未变化，已跳过重复处理",
    }


def next_version_number(workflow, source: dict, existing: dict | None) -> int:
    """Called under the version-family lock, including when an earlier attempt needs repair."""
    if existing:
        return int(existing.get("version_no") or 1)
    group = source.get("version_group_uid") or source["document_id"]
    getter = getattr(getattr(workflow, "audit_store", None), "list_document_records", None)
    if callable(getter):
        versions = [int(item.get("version_no") or 1) for item in getter() if (item.get("version_group_uid") or item.get("document_id")) == group]
    else:
        versions = [doc.version_no for doc in workflow.rag_engine.documents() if (doc.version_group_uid or doc.id) == group]
    return max(versions or [int(source.get("version_no") or 1)]) + 1
