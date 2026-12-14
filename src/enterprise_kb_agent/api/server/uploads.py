"""知识文件上传暂存和索引任务创建。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import HTTPException, UploadFile

from enterprise_kb_agent.api.schemas import KnowledgeUploadResponse
from enterprise_kb_agent.indexing.changes import source_metadata
from enterprise_kb_agent.indexing.queue import enqueue_index_job
from enterprise_kb_agent.rag.engine.chunking import normalize_chunking_strategy
from enterprise_kb_agent.rag.retrieval import sanitize_metadata

def parse_metadata_form(value: str) -> dict:
    """解析表单中的元数据 JSON。"""
    if not str(value or "").strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="metadata must be a JSON object") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="metadata must be a JSON object")
    return sanitize_metadata(parsed)


def enqueue_upload_document(
    *,
    data: bytes,
    filename: str,
    content_type: str,
    title: str,
    region_code: str,
    policy_version: str,
    source_url: str,
    audit_node: str,
    status: str,
    effective_start_time: str,
    effective_end_time: str,
    metadata: dict,
    chunking_strategy: str,
) -> KnowledgeUploadResponse:
    """创建上传文档索引任务并投递队列。"""
    from enterprise_kb_agent.api.server.runtime import index_job_store, index_queue

    document_id = stable_upload_document_id(data)
    staged_path = stage_upload_bytes(data, filename=filename, document_id=document_id)
    strategy = normalize_chunking_strategy(chunking_strategy)
    job = index_job_store.create_index_job(
        job_type="document_index",
        payload={
            "input_type": "file",
            "document_id": document_id,
            "title": title or filename or document_id,
            "filename": filename or staged_path.name,
            "content_type": content_type or "application/octet-stream",
            "file_path": str(staged_path),
            "chunking_strategy": strategy,
            "region_code": region_code,
            "policy_version": policy_version,
            "source_url": source_url,
            "audit_node": audit_node,
            "status": status,
            "effective_start_time": effective_start_time or None,
            "effective_end_time": effective_end_time or None,
            "metadata": source_metadata(metadata),
        },
    )
    enqueue_index_job(job["job_uid"], queue=index_queue, job_store=index_job_store)
    final_job = index_job_store.get_index_job(job["job_uid"]) or job
    final_payload = final_job.get("payload") or {}
    return KnowledgeUploadResponse(
        document_id=document_id,
        chunks_indexed=int(final_payload.get("chunks_indexed") or 0),
        job_id=job["job_uid"],
        filename=str(final_payload.get("filename") or filename or staged_path.name),
        content_type=str(final_payload.get("content_type") or content_type or "application/octet-stream"),
        chunking_strategy=str(final_payload.get("chunking_strategy") or strategy),
        skipped=bool(final_payload.get("skipped")),
        outcome=str(final_payload.get("outcome") or "queued"),
        content_hash=str(final_payload.get("content_hash") or ""),
    )


def batch_upload_title(title: str, filename: str, file_count: int) -> str:
    """生成批量上传文档标题。"""
    if not title:
        return filename
    return f"{title} - {filename}" if file_count > 1 else title

async def stage_upload_file(file: UploadFile, *, document_id: str) -> Path:
    """将上传文件保存到临时目录。"""
    return stage_upload_bytes(await file.read(), filename=file.filename or "upload.bin", document_id=document_id)


def stage_upload_bytes(data: bytes, *, filename: str, document_id: str) -> Path:
    """将文件字节写入上传暂存目录。"""
    from enterprise_kb_agent.api.server.runtime import settings

    settings.effective_upload_dir.mkdir(parents=True, exist_ok=True)
    filename = safe_filename(filename)
    path = settings.effective_upload_dir / f"{document_id}-{hashlib.sha256(data).hexdigest()[:16]}-{filename}"
    if path.is_file() and path.read_bytes() == data:
        return path
    # A concurrent duplicate upload must never truncate a file already being parsed by a worker.
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=settings.effective_upload_dir, prefix="upload-", suffix=".tmp", delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(data)
        try:
            temporary_path.replace(path)
        except PermissionError:
            # Windows may have a reader on the identical file another upload just installed.
            if not path.is_file() or path.read_bytes() != data:
                raise
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path


def stable_upload_document_id(data: bytes) -> str:
    """根据文件内容生成稳定文档 ID。"""
    return f"doc-{hashlib.sha256(data).hexdigest()[:32]}"


def safe_filename(value: str) -> str:
    """清理上传文件名中的不安全字符。"""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "upload.bin"
