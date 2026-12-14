"""工作流索引写入入口。"""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from enterprise_kb_agent.core.domain import KnowledgeChunk, KnowledgeDocument
from enterprise_kb_agent.indexing.changes import INGESTION_KEY


logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from enterprise_kb_agent.application.workflow import GovServiceAgentWorkflow


def index_document_for_workflow(
    workflow: GovServiceAgentWorkflow,
    document: KnowledgeDocument,
    *,
    task_id: str = "",
    stage_callback=None,
    existing_chunks: list[KnowledgeChunk] | None = None,
) -> int:
    """将知识文档通过分阶段 ETL 写入工作流索引和持久化存储。

    文档先以 ``indexing`` 临时版本落库和写索引；普通问答默认只检索
    ``published``，因此临时版本不可见。全部索引写入成功后，再将同一
    document/chunk id 以目标状态重写一次，完成版本切换。
    """
    final_status = document.status or "published"
    final_revision = build_knowledge_revision(task_id)
    staging_revision = f"{final_revision}:staging"

    stage_callback = stage_callback or (lambda *args, **kwargs: None)
    staging_document = document_variant(
        document,
        status="indexing",
        revision=staging_revision,
        task_id=task_id,
        visible=False,
    )
    staging_chunks = chunks_for_storage(
        chunks_for_variant(workflow, staging_document, existing_chunks),
        document_status=staging_document.status,
    )
    if not any(chunk.chunk_type == "child" for chunk in staging_chunks):
        raise ValueError("文档没有可检索的内容，无法完成索引")
    stage_callback(
        "transform",
        35,
        "Document transformed into hierarchical chunks",
        {"chunks": len(staging_chunks), "knowledge_revision": staging_revision},
    )
    final_document = document_variant(
        document,
        status=final_status,
        revision=final_revision,
        task_id=task_id,
        visible=final_status == "published",
    )
    final_document = replace(final_document, metadata={
        **final_document.metadata,
        INGESTION_KEY: {
            **(final_document.metadata.get(INGESTION_KEY) or {}),
            "complete": True,
            "chunks_indexed": len(staging_chunks),
            "completed_at": datetime.now(timezone.utc).isoformat(),
        },
    })
    final_chunks = chunks_for_storage(
        chunks_for_variant(workflow, final_document, existing_chunks),
        document_status=final_document.status,
    )
    try:
        if hasattr(workflow.audit_store, "persist_document"):
            workflow.audit_store.persist_document(staging_document, staging_chunks)
        stage_callback(
            "embedding_load", 65, "正在生成向量并写入检索索引",
            {"chunks": len(staging_chunks), "knowledge_revision": staging_revision},
        )
        workflow.rag_engine.index_chunks(staging_document, staging_chunks)
        stage_callback(
            "atomic_publish", 90, "正在确认索引写入并完成版本切换",
            {"chunks": len(final_chunks), "knowledge_revision": final_revision, "status": final_status},
        )
        chunks_indexed = workflow.rag_engine.promote_indexed_chunks(final_document, final_chunks)
        # Never persist a successful receipt before both search indexes have acknowledged the write.
        if hasattr(workflow.audit_store, "persist_document"):
            workflow.audit_store.persist_document(final_document, final_chunks)
        stage_callback("completed", 100, "文档和检索索引已同步", {"chunks": chunks_indexed})
        return chunks_indexed
    except Exception:
        # 源事件会原地覆盖文档，失败时隐藏不完整的索引并保留发布目标供重试使用。
        try:
            workflow.rag_engine.delete_document(document.id)
        except Exception:
            logger.exception("Could not remove incomplete search indexes for %s", document.id)
        if hasattr(workflow.audit_store, "persist_document"):
            try:
                workflow.audit_store.persist_document(
                    document_variant(document, status="failed", revision=staging_revision, task_id=task_id, visible=False),
                    staging_chunks,
                )
            except Exception:
                logger.exception("Could not record failed indexing for %s", document.id)
        raise


def document_variant(
    document: KnowledgeDocument,
    *,
    status: str,
    revision: str,
    task_id: str,
    visible: bool,
) -> KnowledgeDocument:
    """返回携带 ETL 可见性元数据的文档副本。"""
    metadata = {
        **document.metadata,
        INGESTION_KEY: {
            **(document.metadata.get(INGESTION_KEY) or {}),
            "target_status": document.status or "published",
        },
        "doc_status": status,
        "knowledge_revision": revision,
        "etl_task_id": task_id,
        "revision_stage": "active" if visible else "staging",
        "revision_visible": visible,
    }
    return replace(document, status=status, metadata=metadata)


def chunks_for_storage(chunks: list[KnowledgeChunk], *, document_status: str) -> list[KnowledgeChunk]:
    """将业务文档状态映射为片段表允许的存储状态。"""
    storage_status = chunk_storage_status(document_status)
    return [replace(chunk, status=storage_status) for chunk in chunks]


def chunks_for_variant(workflow, document: KnowledgeDocument, existing_chunks: list[KnowledgeChunk] | None) -> list[KnowledgeChunk]:
    if existing_chunks is None:
        return workflow.rag_engine.document_chunks(document)
    visibility = {
        key: document.metadata.get(key)
        for key in ("doc_status", "knowledge_revision", "etl_task_id", "revision_stage", "revision_visible", INGESTION_KEY)
    }
    visibility.update({
        "rollout_percent": document.rollout_percent,
        "version_group_uid": document.version_group_uid or document.id,
        "version_no": document.version_no,
        "effective_start_time": document.effective_start_time.isoformat() if document.effective_start_time else None,
        "effective_end_time": document.effective_end_time.isoformat() if document.effective_end_time else None,
    })
    return [replace(
        chunk, status=document.status,
        effective_start_time=document.effective_start_time, effective_end_time=document.effective_end_time,
        metadata={**chunk.metadata, **visibility},
    ) for chunk in existing_chunks]


def chunk_storage_status(document_status: str) -> str:
    """返回数据库约束允许的片段状态。"""
    if document_status == "published":
        return "published"
    if document_status == "deprecated":
        return "deprecated"
    return "draft"


def build_knowledge_revision(task_id: str) -> str:
    """构建紧凑且单调递增的知识修订标识。"""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    suffix = str(task_id or "manual")[:8]
    return f"v{timestamp}-{suffix}"
