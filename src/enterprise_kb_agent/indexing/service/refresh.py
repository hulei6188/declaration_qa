"""Synchronize publication and rollout changes to the database and both search indexes."""

from __future__ import annotations

from dataclasses import replace

from enterprise_kb_agent.core.domain import KnowledgeChunk, KnowledgeDocument
from enterprise_kb_agent.indexing.changes import INGESTION_KEY, indexed_document_record
from enterprise_kb_agent.indexing.service.documents import parse_optional_date
from enterprise_kb_agent.indexing.service.workflow_index import index_document_for_workflow
from enterprise_kb_agent.indexing.sync.events import source_acl_tokens


def process_document_refresh(payload, *, workflow, job_uid="", stage_callback=None):
    document_id = str(payload["document_id"])
    snapshot = payload.get("source_snapshot") or {}
    record = indexed_document_record(workflow, document_id) or snapshot.get("record")
    if not record:
        raise ValueError("Document not found")
    metadata = dict(record.get("metadata") or {})
    if record.get("status") in {"indexing", "failed"} and metadata.get("etl_task_id") != job_uid:
        raise ValueError("请先完成或重试文档索引，再调整发布状态")
    changes = dict(payload.get("changes") or {})
    status = record["status"]
    if status in {"indexing", "failed"}:
        status = (metadata.get(INGESTION_KEY) or {}).get("target_status") or "draft"
    target_status = str(changes.get("status") or status)
    rollout = changes.get("rollout_percent", record.get("rollout_percent", 100))
    for key in ("effective_start_time", "effective_end_time"):
        if key in changes:
            metadata[key] = changes[key]
    if "acl_tokens" in changes:
        metadata["acl_tokens"] = source_acl_tokens(changes["acl_tokens"])
    getter = getattr(workflow.audit_store, "get_document_chunks", None)
    if callable(getter):
        chunks = getter(document_id)
    else:
        current = next((doc for doc in workflow.rag_engine.documents() if doc.id == document_id), None)
        engine_getter = getattr(workflow.rag_engine, "get_document_chunks", None)
        if current:
            chunks = engine_getter(document_id) if callable(engine_getter) else workflow.rag_engine.document_chunks(current)
        else:
            chunks = [KnowledgeChunk(**{
                **chunk,
                "effective_start_time": parse_optional_date(chunk.get("effective_start_time")),
                "effective_end_time": parse_optional_date(chunk.get("effective_end_time")),
            }) for chunk in snapshot.get("chunks") or []]
    if "acl_tokens" in changes:
        chunks = [replace(chunk, metadata={**chunk.metadata, "acl_tokens": metadata["acl_tokens"]}) for chunk in chunks]
    document = KnowledgeDocument(
        id=document_id, title=str(record.get("title") or ""), content=str(record.get("raw_text") or ""),
        filename=str(record.get("filename") or ""), content_type=str(record.get("content_type") or "text/plain"),
        region_code=str(record.get("region_code") or metadata.get("region_code") or metadata.get("region_key") or ""),
        policy_version=str(record.get("policy_version") or metadata.get("policy_version") or metadata.get("source_version") or ""),
        source_url=str(record.get("source_url") or ""), audit_node=str(record.get("audit_node") or ""),
        status=target_status, version_group_uid=str(record.get("version_group_uid") or document_id),
        version_no=int(record.get("version_no") or 1), rollout_percent=int(rollout),
        change_note=str(changes.get("change_note", record.get("change_note")) or ""),
        effective_start_time=parse_optional_date(metadata.get("effective_start_time")),
        effective_end_time=parse_optional_date(metadata.get("effective_end_time")),
        metadata={**metadata, INGESTION_KEY: {**(metadata.get(INGESTION_KEY) or {}), "complete": False}},
    )
    count = index_document_for_workflow(workflow, document, task_id=job_uid, stage_callback=stage_callback, existing_chunks=chunks)
    if payload.get("retire_other_versions"):
        getter = getattr(workflow.audit_store, "list_document_records", None)
        records = getter() if callable(getter) else [{
            "document_id": doc.id, "version_group_uid": doc.version_group_uid or doc.id, "status": doc.status,
        } for doc in workflow.rag_engine.documents()]
        for other in records:
            if (other.get("version_group_uid") or other["document_id"]) != document.version_group_uid or other["document_id"] == document_id:
                continue
            other_metadata = other.get("metadata") or {}
            retry_incomplete = other["status"] in {"failed", "indexing"} and other_metadata.get("etl_task_id") == job_uid
            if other["status"] == "published" or retry_incomplete:
                process_document_refresh(
                    {"document_id": other["document_id"], "changes": {"status": "deprecated"}},
                    workflow=workflow, job_uid=job_uid, stage_callback=stage_callback,
                )
    return {
        "document_id": document_id, "status": target_status,
        "version_group_uid": document.version_group_uid, "version_no": document.version_no,
        "rollout_percent": document.rollout_percent, "chunks_indexed": count,
        "outcome": "rolled_back" if payload.get("retire_other_versions") else "visibility_updated",
        "message": "文档发布状态和检索索引已同步",
    }
