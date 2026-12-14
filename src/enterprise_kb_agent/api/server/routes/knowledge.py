"""知识库管理和索引任务路由。"""

from __future__ import annotations

from fastapi import Depends, File, Form, HTTPException, UploadFile

from enterprise_kb_agent.api.auth import RequestContext, require_service_or_user
from enterprise_kb_agent.api.schemas import (
    DeleteDocumentResponse,
    DocumentCompareResponse,
    DocumentRollbackRequest,
    DocumentRolloutRequest,
    DocumentRolloutResponse,
    DocumentStatusResponse,
    DocumentVersionRequest,
    DocumentVersionResponse,
    IndexJobResponse,
    KnowledgeBatchUploadResponse,
    KnowledgeDocumentAdminRecord,
    KnowledgeDocumentRequest,
    KnowledgeDocumentResponse,
    KnowledgeUploadResponse,
    ReindexResponse,
    RetryIndexJobResponse,
)
from enterprise_kb_agent.api.server.dependencies import auth_context
from enterprise_kb_agent.api.server.knowledge_admin import (
    compare_text,
    create_refresh_payload,
    create_version,
    ensure_knowledge_base_fresh,
    get_document_record,
    list_document_records,
)
from enterprise_kb_agent.api.server.runtime import index_job_store, index_queue, settings
from enterprise_kb_agent.api.server.uploads import batch_upload_title, enqueue_upload_document, parse_metadata_form, stage_upload_bytes
from enterprise_kb_agent.indexing.changes import content_hash, source_metadata, stable_text_document_id, stable_version_document_id
from enterprise_kb_agent.indexing.queue import enqueue_index_job
from enterprise_kb_agent.rag.engine.chunking import normalize_chunking_strategy


def enqueue_job(job_uid: str) -> dict:
    return enqueue_index_job(job_uid, queue=index_queue, job_store=index_job_store)


def enqueue_document_version(document_id: str, request: DocumentVersionRequest, *, data: bytes | None = None, filename: str = "", content_type: str = "") -> DocumentVersionResponse:
    payload = create_version(document_id, "", request)
    payload.update({
        "base_document_id": document_id,
        "input_type": "file" if data is not None else "text",
        "status": "draft", "rollout_percent": 0, "change_note": request.change_note,
        "chunking_strategy": normalize_chunking_strategy((payload.get("metadata") or {}).get("chunking_strategy")),
    })
    if data is not None:
        payload.update({"filename": filename, "content_type": content_type or "application/octet-stream"})
    new_document_id = stable_version_document_id(
        document_id, payload, input_hash=content_hash(data if data is not None else payload["content"]),
    )
    payload["document_id"] = new_document_id
    if data is not None:
        payload["file_path"] = str(stage_upload_bytes(data, filename=filename, document_id=new_document_id))
        payload.pop("content", None)
    job = index_job_store.create_index_job(job_type="document_index", payload=payload)
    enqueue_job(job["job_uid"])
    result = (index_job_store.get_index_job(job["job_uid"]) or job).get("payload") or payload
    return DocumentVersionResponse(
        document_id=str(result.get("document_id") or new_document_id),
        version_group_uid=str(result.get("version_group_uid") or payload["version_group_uid"]),
        version_no=int(result.get("version_no") or payload["version_no"]),
        status=str(result.get("status") or "draft"), job_id=job["job_uid"],
        skipped=bool(result.get("skipped")), outcome=str(result.get("outcome") or "queued"),
        content_hash=str(result.get("content_hash") or ""),
    )


def enqueue_document_refresh(document_id: str, changes: dict, *, retire_other_versions: bool = False) -> dict:
    payload = create_refresh_payload(document_id, changes, retire_other_versions=retire_other_versions)
    job = index_job_store.create_index_job(job_type="document_refresh", payload=payload)
    enqueue_job(job["job_uid"])
    result = index_job_store.get_index_job(job["job_uid"]) or job
    return {"job_id": job["job_uid"], "job_status": result["status"], **(result.get("payload") or {})}


def register_knowledge_routes(app):
    """注册知识库管理和索引任务路由。"""
    @app.post("/api/declaration-qa/knowledge/documents", response_model=KnowledgeDocumentResponse)
    def add_document(request: KnowledgeDocumentRequest, context: RequestContext = Depends(auth_context)):
        """创建文本知识文档索引任务。"""
        require_service_or_user(context, settings)
        document_id = stable_text_document_id(request.model_dump(mode="json"))
        job = index_job_store.create_index_job(
            job_type="document_index",
            payload={
                "input_type": "text",
                "document_id": document_id,
                "title": request.title,
                "content": request.content,
                "filename": "",
                "content_type": "text/plain",
                "chunking_strategy": normalize_chunking_strategy(request.chunking_strategy),
                "region_code": request.region_code,
                "policy_version": request.policy_version,
                "source_url": request.source_url,
                "audit_node": request.audit_node,
                "status": request.status,
                "effective_start_time": request.effective_start_time.isoformat() if request.effective_start_time else None,
                "effective_end_time": request.effective_end_time.isoformat() if request.effective_end_time else None,
                "metadata": source_metadata(request.metadata),
            },
        )
        enqueue_job(job["job_uid"])
        final_job = index_job_store.get_index_job(job["job_uid"]) or job
        final_payload = final_job.get("payload") or {}
        return KnowledgeDocumentResponse(
            document_id=document_id,
            chunks_indexed=int(final_payload.get("chunks_indexed") or 0),
            job_id=job["job_uid"],
            skipped=bool(final_payload.get("skipped")),
            outcome=str(final_payload.get("outcome") or "queued"),
            content_hash=str(final_payload.get("content_hash") or ""),
        )

    @app.post("/api/declaration-qa/knowledge/upload", response_model=KnowledgeUploadResponse)
    async def upload_document(
        context: RequestContext = Depends(auth_context),
        file: UploadFile = File(...),
        title: str = Form(""),
        region_code: str = Form("340000"),
        policy_version: str = Form("2025"),
        source_url: str = Form(""),
        audit_node: str = Form(""),
        status: str = Form("published"),
        effective_start_time: str = Form(""),
        effective_end_time: str = Form(""),
        metadata: str = Form(""),
        chunking_strategy: str = Form("chonkie"),
    ):
        """接收单个文件上传并创建索引任务。"""
        require_service_or_user(context, settings)
        upload_data = await file.read()
        return enqueue_upload_document(
            data=upload_data,
            filename=file.filename or "upload.bin",
            content_type=file.content_type or "application/octet-stream",
            title=title,
            region_code=region_code,
            policy_version=policy_version,
            source_url=source_url,
            audit_node=audit_node,
            status=status,
            effective_start_time=effective_start_time,
            effective_end_time=effective_end_time,
            metadata=parse_metadata_form(metadata),
            chunking_strategy=chunking_strategy,
        )

    @app.post("/api/declaration-qa/knowledge/uploads", response_model=KnowledgeBatchUploadResponse)
    async def upload_documents(
        context: RequestContext = Depends(auth_context),
        files: list[UploadFile] = File(...),
        title: str = Form(""),
        region_code: str = Form("340000"),
        policy_version: str = Form("2025"),
        source_url: str = Form(""),
        audit_node: str = Form(""),
        status: str = Form("published"),
        effective_start_time: str = Form(""),
        effective_end_time: str = Form(""),
        metadata: str = Form(""),
        chunking_strategy: str = Form("chonkie"),
    ):
        """接收批量文件上传并创建索引任务。"""
        require_service_or_user(context, settings)
        parsed_metadata = parse_metadata_form(metadata)
        responses = []
        for file_index, upload in enumerate(files):
            upload_data = await upload.read()
            filename = upload.filename or f"upload-{file_index + 1}.bin"
            item_title = batch_upload_title(title, filename, len(files))
            responses.append(
                enqueue_upload_document(
                    data=upload_data,
                    filename=filename,
                    content_type=upload.content_type or "application/octet-stream",
                    title=item_title,
                    region_code=region_code,
                    policy_version=policy_version,
                    source_url=source_url,
                    audit_node=audit_node,
                    status=status,
                    effective_start_time=effective_start_time,
                    effective_end_time=effective_end_time,
                    metadata=parsed_metadata,
                    chunking_strategy=chunking_strategy,
                )
            )
        return KnowledgeBatchUploadResponse(total_files=len(responses), documents=responses)

    @app.post("/api/declaration-qa/knowledge/reindex", response_model=ReindexResponse)
    def reindex_documents(context: RequestContext = Depends(auth_context)):
        """创建知识库重建索引任务。"""
        require_service_or_user(context, settings)
        job = index_job_store.create_index_job(job_type="knowledge_base_reindex", payload={})
        enqueue_job(job["job_uid"])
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
        item = index_job_store.get_index_job(job_id)
        if not item:
            raise HTTPException(status_code=404, detail="Index job not found")
        return item

    @app.post("/api/declaration-qa/index-jobs/{job_id}/retry", response_model=RetryIndexJobResponse)
    def retry_index_job(job_id: str, context: RequestContext = Depends(auth_context)):
        """重新投递已结束的任务，保留原始输入和失败记录。"""
        require_service_or_user(context, settings)
        item = index_job_store.get_index_job(job_id)
        if not item:
            raise HTTPException(status_code=404, detail="Index job not found")
        if item.get("status") in {"pending", "running"}:
            raise HTTPException(status_code=409, detail="任务仍在排队或执行，请等待当前尝试结束")
        payload = item.get("payload") or {}
        job_type = item.get("job_type")
        if job_type not in {"knowledge_base_reindex", "document_delete", "document_index", "document_refresh"}:
            raise HTTPException(status_code=400, detail=f"Unsupported index job type: {job_type}")
        retry = payload.get("retry") or {}
        index_job_store.update_index_job(
            job_uid=job_id, status="pending", progress=0, message="等待重新处理",
            payload={
                **payload,
                "retry": {**retry, "attempts": 0, "remaining": settings.index_job_max_retries, "dead_letter": False, "manual_retries": int(retry.get("manual_retries") or 0) + 1},
                "etl": {**(payload.get("etl") or {}), "current_stage": "pending", "last_message": "等待重新处理"},
            },
        )
        enqueue_job(job_id)
        updated = index_job_store.get_index_job(job_id) or item
        return {**updated, "retried": True}

    @app.delete("/api/declaration-qa/knowledge/documents/{document_id}", response_model=DeleteDocumentResponse)
    def delete_document(document_id: str, context: RequestContext = Depends(auth_context)):
        """删除知识文档及相关片段。"""
        require_service_or_user(context, settings)
        job = index_job_store.create_index_job(job_type="document_delete", payload={"document_id": document_id})
        enqueue_job(job["job_uid"])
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
        ensure_knowledge_base_fresh(force=True)
        return DocumentStatusResponse(document_id=document_id, status=payload.get("status") or "indexing", job_id=payload["job_id"])

    @app.post("/api/declaration-qa/knowledge/documents/{document_id}/unpublish", response_model=DocumentStatusResponse)
    def unpublish_document(document_id: str, context: RequestContext = Depends(auth_context)):
        """下线指定知识文档。"""
        require_service_or_user(context, settings)
        payload = enqueue_document_refresh(document_id, {"status": "deprecated"})
        ensure_knowledge_base_fresh(force=True)
        return DocumentStatusResponse(document_id=document_id, status=payload.get("status") or "indexing", job_id=payload["job_id"])

    @app.post("/api/declaration-qa/knowledge/documents/{document_id}/rollout", response_model=DocumentRolloutResponse)
    def update_document_rollout(document_id: str, request: DocumentRolloutRequest, context: RequestContext = Depends(auth_context)):
        """调整知识文档灰度比例。"""
        require_service_or_user(context, settings)
        payload = enqueue_document_refresh(document_id, request.model_dump(mode="json"))
        ensure_knowledge_base_fresh(force=True)
        return DocumentRolloutResponse(document_id=document_id, **request.model_dump(mode="json"), job_id=payload["job_id"])

    @app.post("/api/declaration-qa/knowledge/documents/{document_id}/versions", response_model=DocumentVersionResponse)
    def create_document_version(document_id: str, request: DocumentVersionRequest, context: RequestContext = Depends(auth_context)):
        """基于已有文档创建新版本。"""
        require_service_or_user(context, settings)
        return enqueue_document_version(document_id, request)

    @app.post("/api/declaration-qa/knowledge/documents/{document_id}/versions/upload", response_model=DocumentVersionResponse)
    async def upload_document_version(
        document_id: str,
        context: RequestContext = Depends(auth_context),
        file: UploadFile = File(...),
        title: str = Form("", max_length=200),
        policy_version: str = Form("", max_length=80),
        change_note: str = Form("上传文件更新", max_length=1000),
    ):
        """上传替换文件，沿用原文档的版本组和业务权限。"""
        require_service_or_user(context, settings)
        data = await file.read()
        if not data:
            raise HTTPException(status_code=422, detail="上传文件不能为空")
        return enqueue_document_version(
            document_id,
            DocumentVersionRequest(title=title or None, policy_version=policy_version or None, change_note=change_note),
            data=data, filename=file.filename or "upload.bin", content_type=file.content_type or "application/octet-stream",
        )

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
        ensure_knowledge_base_fresh(force=True)
        return DocumentStatusResponse(document_id=request.target_document_id, status=payload.get("status") or "indexing", job_id=payload["job_id"])
