"""知识库管理和索引任务路由。"""

from __future__ import annotations

from fastapi import Depends, HTTPException

from enterprise_kb_agent.api.auth import RequestContext, require_service_or_user
from enterprise_kb_agent.api.schemas import (
    DeleteDocumentResponse,
    DocumentCompareResponse,
    DocumentRollbackRequest,
    DocumentRolloutRequest,
    DocumentRolloutResponse,
    DocumentStatusResponse,
    IndexJobResponse,
    KnowledgeDocumentAdminRecord,
    ReindexResponse,
    RetryIndexJobResponse,
)
from enterprise_kb_agent.api.server.dependencies import auth_context
from enterprise_kb_agent.api.server.knowledge_admin import (
    compare_text,
    create_refresh_payload,
    get_document_record,
    list_document_records,
)
from enterprise_kb_agent.api.server.runtime import index_job_store, require_index_store, settings
from enterprise_kb_agent.indexing.sync.events import DocumentChange
from enterprise_kb_agent.storage.repository.sync import RevisionConflict, SyncRepository


def enqueue_document_refresh(document_id: str, changes: dict, *, retire_other_versions: bool = False) -> dict:
    payload = create_refresh_payload(document_id, changes, retire_other_versions=retire_other_versions)
    job = require_index_store().create_index_job(job_type="document_refresh", payload=payload)
    return {"job_id": job["job_uid"], "status": "indexing"}


def require_sync_service(context: RequestContext) -> None:
    if not context.service:
        raise HTTPException(status_code=403, detail="外部知识同步需要内部服务身份")


def register_knowledge_routes(app):
    """注册知识库管理和索引任务路由。"""
    @app.post("/api/declaration-qa/knowledge/sync/events", status_code=202)
    def receive_change(event: DocumentChange, context: RequestContext = Depends(auth_context)):
        """持久化来自 Webhook 或 CDC 适配器的快照。已接收不代表完成索引。"""
        require_sync_service(context)
        if event.operation == "upsert" and "all" not in event.metadata["acl_tokens"] and not settings.acl_enabled:
            raise HTTPException(status_code=409, detail="同步受限文档前请先启用知识库 ACL")
        try:
            accepted = SyncRepository(require_index_store().engine).accept(event)
        except RevisionConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"job_id": event.job_id, "document_id": event.document_id, "duplicate": not accepted}

    @app.post("/api/declaration-qa/knowledge/reindex", response_model=ReindexResponse)
    def reindex_documents(context: RequestContext = Depends(auth_context)):
        """创建知识库重建索引任务。"""
        require_service_or_user(context, settings)
        job = require_index_store().create_index_job(job_type="knowledge_base_reindex", payload={})
        final_job = index_job_store.get_index_job(job["job_uid"]) or job
        final_payload = final_job.get("payload") or {}
        return ReindexResponse(
            job_id=job["job_uid"],
            documents_indexed=int(final_payload.get("documents_indexed") or 0),
            chunks_indexed=int(final_payload.get("chunks_indexed") or 0),
        )

    @app.get("/api/declaration-qa/index-jobs/{job_id}", response_model=IndexJobResponse)
    def get_index_job(job_id: str, context: RequestContext = Depends(auth_context)):
        """查询索引任务状态。"""
        require_service_or_user(context, settings)
        if job_id.startswith("sync-"):
            require_sync_service(context)
        item = index_job_store.get_index_job(job_id)
        if not item:
            raise HTTPException(status_code=404, detail="Index job not found")
        return item

    @app.post("/api/declaration-qa/index-jobs/{job_id}/retry", response_model=RetryIndexJobResponse)
    def retry_index_job(job_id: str, context: RequestContext = Depends(auth_context)):
        """重试已失败的索引任务，保留原始输入和失败记录。"""
        require_service_or_user(context, settings)
        if job_id.startswith("sync-"):
            require_sync_service(context)
        store = require_index_store()
        if not store.get_index_job(job_id):
            raise HTTPException(status_code=404, detail="Index job not found")
        if not SyncRepository(store.engine).retry(job_id):
            raise HTTPException(status_code=409, detail="只可重试已失败的 RocketMQ 索引任务")
        return {**store.get_index_job(job_id), "retried": True}

    @app.delete("/api/declaration-qa/knowledge/documents/{document_id}", response_model=DeleteDocumentResponse)
    def delete_document(document_id: str, context: RequestContext = Depends(auth_context)):
        """删除知识文档及相关片段。"""
        require_service_or_user(context, settings)
        job = require_index_store().create_index_job(job_type="document_delete", payload={"document_id": document_id})
        final_job = index_job_store.get_index_job(job["job_uid"]) or job
        final_payload = final_job.get("payload") or {}
        return DeleteDocumentResponse(document_id=document_id, deleted=bool(final_payload.get("deleted")), job_id=job["job_uid"])

    @app.get("/api/declaration-qa/knowledge/documents", response_model=list[KnowledgeDocumentAdminRecord])
    def list_knowledge_documents(status: str | None = None, context: RequestContext = Depends(auth_context)):
        """查询知识文档管理列表。"""
        require_service_or_user(context, settings)
        return list_document_records(status=status)

    @app.post("/api/declaration-qa/knowledge/documents/{document_id}/publish", response_model=DocumentStatusResponse)
    def publish_document(document_id: str, context: RequestContext = Depends(auth_context)):
        """发布指定知识文档。"""
        require_service_or_user(context, settings)
        source = get_document_record(document_id)
        rollout = int((source or {}).get("rollout_percent") or 100)
        payload = enqueue_document_refresh(document_id, {"status": "published", "rollout_percent": rollout})
        return DocumentStatusResponse(document_id=document_id, status=payload["status"], job_id=payload["job_id"])

    @app.post("/api/declaration-qa/knowledge/documents/{document_id}/unpublish", response_model=DocumentStatusResponse)
    def unpublish_document(document_id: str, context: RequestContext = Depends(auth_context)):
        """下线指定知识文档。"""
        require_service_or_user(context, settings)
        payload = enqueue_document_refresh(document_id, {"status": "deprecated"})
        return DocumentStatusResponse(document_id=document_id, status=payload["status"], job_id=payload["job_id"])

    @app.post("/api/declaration-qa/knowledge/documents/{document_id}/rollout", response_model=DocumentRolloutResponse)
    def update_document_rollout(document_id: str, request: DocumentRolloutRequest, context: RequestContext = Depends(auth_context)):
        """调整知识文档灰度比例。"""
        require_service_or_user(context, settings)
        payload = enqueue_document_refresh(document_id, request.model_dump(mode="json", exclude_unset=True))
        return DocumentRolloutResponse(document_id=document_id, **request.model_dump(mode="json"), job_id=payload["job_id"])

    @app.get("/api/declaration-qa/knowledge/documents/{left_document_id}/compare/{right_document_id}", response_model=DocumentCompareResponse)
    def compare_documents(left_document_id: str, right_document_id: str, context: RequestContext = Depends(auth_context)):
        """比较两个知识文档版本的文本差异。"""
        require_service_or_user(context, settings)
        left = get_document_record(left_document_id)
        right = get_document_record(right_document_id)
        if not left or not right:
            raise HTTPException(status_code=404, detail="Document not found")
        added, removed = compare_text(str(left.get("raw_text") or ""), str(right.get("raw_text") or ""))
        return DocumentCompareResponse(
            left_document_id=left_document_id,
            right_document_id=right_document_id,
            added=added,
            removed=removed,
            changed=bool(added or removed),
        )

    @app.post("/api/declaration-qa/knowledge/documents/rollback", response_model=DocumentStatusResponse)
    def rollback_document(request: DocumentRollbackRequest, context: RequestContext = Depends(auth_context)):
        """将文档版本组回滚到指定版本。"""
        require_service_or_user(context, settings)
        payload = enqueue_document_refresh(
            request.target_document_id,
            {"status": "published", "rollout_percent": 100, "change_note": request.change_note},
            retire_other_versions=True,
        )
        return DocumentStatusResponse(document_id=request.target_document_id, status=payload["status"], job_id=payload["job_id"])
