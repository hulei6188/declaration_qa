"""单篇知识文档索引处理。"""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.core.domain import KnowledgeDocument
from enterprise_kb_agent.indexing.changes import (
    INGESTION_KEY, content_hash, indexed_document_record, ingestion_receipt, next_version_number,
    source_metadata, unchanged_document, unchanged_result,
)
from enterprise_kb_agent.indexing.chunking import (
    ChonkieChunkingError,
    build_fallback_chunk_specs,
    build_markdown_chunk_specs,
)
from enterprise_kb_agent.indexing.attachments.assets import extract_visual_assets
from enterprise_kb_agent.indexing.attachments.chunks import build_attachment_asset_chunk_specs
from enterprise_kb_agent.indexing.attachments.models import AttachmentRef, DownloadedAttachment, ExtractedAttachment
from enterprise_kb_agent.indexing.attachments.pipeline import build_attachment_chunks_for_document, build_vision_summary_client
from enterprise_kb_agent.indexing.documents import HttpOcrClient, parse_document_bytes
from enterprise_kb_agent.indexing.service.metadata import extract_document_metadata
from enterprise_kb_agent.indexing.service.workflow_index import index_document_for_workflow
from enterprise_kb_agent.rag.engine.constants import CHUNKING_CHONKIE, CHUNKING_MINERU
from enterprise_kb_agent.rag.engine.chunking import normalize_chunking_strategy
from enterprise_kb_agent.rag.retrieval import sanitize_metadata
from enterprise_kb_agent.rag.access import ACL_DENY_ALL_TOKEN

if TYPE_CHECKING:
    from enterprise_kb_agent.application.workflow import GovServiceAgentWorkflow


def process_document_index(
    payload: dict[str, Any],
    *,
    workflow: GovServiceAgentWorkflow,
    settings: GovServiceAgentSettings,
    job_uid: str = "",
    stage_callback: Callable[[str, int, str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """处理单篇知识文档的索引入库。"""
    stage_callback = stage_callback or (lambda *args, **kwargs: None)
    if payload.get("sync") and not settings.acl_enabled and "all" not in (payload.get("metadata") or {}).get("acl_tokens", []):
        raise ValueError("同步受限文档前请先在索引 Worker 启用 ACL")
    input_type = str(payload.get("input_type") or "text")
    uploaded_data = b""
    uploaded_blocks = []
    uploaded_parser_name = ""
    ocr_client = None
    if input_type == "file":
        file_path = Path(str(payload.get("file_path") or ""))
        if not file_path.is_file():
            raise FileNotFoundError(f"Uploaded file is missing: {file_path}")
        uploaded_data = file_path.read_bytes()
    receipt = ingestion_receipt(
        payload, settings,
        input_hash=content_hash(uploaded_data if input_type == "file" else str(payload.get("content") or "")),
    )
    stage_callback("change_detect", 15, "正在检查内容哈希和索引配置", {"input_hash": receipt["input_hash"]})
    existing = indexed_document_record(workflow, str(payload["document_id"]))
    source = indexed_document_record(workflow, str(payload.get("base_document_id") or ""))
    for candidate, is_source in ((existing, False), (source, True)):
        if unchanged_document(payload, receipt, candidate, version_source=is_source) or (
            not is_source and payload.get("base_document_id") and unchanged_document(payload, receipt, candidate, version_source=True)
        ):
            result = unchanged_result(candidate)
            stage_callback("unchanged", 100, result["message"], {"document_id": result["document_id"], "content_hash": result["content_hash"]})
            return result
    if payload.get("base_document_id"):
        if not source:
            raise ValueError("原文档已不存在，无法创建版本")
        payload = {**payload, "version_no": next_version_number(workflow, source, existing)}
    if existing:
        # 保留后台发布决策，重试时从暂存回执恢复，缺少目标的旧失败记录保持不可见。
        existing_metadata = dict(existing.get("metadata") or {})
        previous_receipt = existing_metadata.get(INGESTION_KEY) or {}
        status = existing["status"]
        if status in {"indexing", "failed"}:
            status = previous_receipt.get("target_status") or "draft"
        payload = {
            **payload,
            "status": status,
            "rollout_percent": existing.get("rollout_percent", payload.get("rollout_percent", 100)),
            "change_note": existing.get("change_note", payload.get("change_note", "")),
        }
        if payload.get("base_document_id") or previous_receipt.get("request_hash") == receipt["request_hash"]:
            dates = {}
            for key in ("effective_start_time", "effective_end_time"):
                value = existing.get(key) or existing_metadata.get(key)
                dates[key] = value.isoformat() if hasattr(value, "isoformat") else value
            payload = {**payload, **dates, "metadata": {**(payload.get("metadata") or {}), **dates}}
    if existing and (payload.get("sync") or {}).get("source") in {"confluence", "dingtalk"}:
        # 附件失败不能阻止收回旧权限；也不能向新增读者暴露旧版本正文。
        old_acl = set((existing.get("metadata") or {}).get("acl_tokens") or ["all"])
        new_acl = set((payload.get("metadata") or {}).get("acl_tokens") or [ACL_DENY_ALL_TOKEN])
        safe_acl = new_acl if "all" in old_acl else old_acl if "all" in new_acl else old_acl & new_acl
        safe_acl = safe_acl or {ACL_DENY_ALL_TOKEN}
        if safe_acl != old_acl:
            from enterprise_kb_agent.indexing.service.refresh import process_document_refresh

            stage_callback("acl", 16, "正在收回旧索引中已失效的读取权限", {})
            process_document_refresh(
                {"document_id": payload["document_id"], "changes": {"acl_tokens": sorted(safe_acl)}},
                workflow=workflow, job_uid=job_uid,
            )
    stage_callback("extract", 20, "正在解析文档", {})
    if input_type == "file":
        data = uploaded_data
        ocr_client = (
            HttpOcrClient(url=settings.ocr_api_url, api_key=settings.ocr_api_key, model=settings.ocr_model)
            if settings.ocr_api_url
            else None
        )
        parsed = parse_document_bytes(
            filename=str(payload.get("filename") or file_path.name),
            content_type=str(payload.get("content_type") or "application/octet-stream"),
            data=data,
            ocr_client=ocr_client,
            parser_provider=settings.document_parser_provider,
            parser_order=settings.document_parser_order,
            parser_fallback_enabled=settings.document_parser_fallback_enabled,
            llamaparse_api_key=settings.llamaparse_api_key,
            llamaparse_base_url=settings.llamaparse_base_url,
            llamaparse_result_type=settings.llamaparse_result_type,
            mineru_api_url=settings.mineru_api_url,
            mineru_backend=settings.mineru_backend,
            mineru_method=settings.mineru_method,
            mineru_language=settings.mineru_language,
            mineru_model_source=settings.mineru_model_source,
            mineru_formula_enabled=settings.mineru_formula_enabled,
            mineru_timeout_seconds=settings.mineru_timeout_seconds,
            chonkie_text_max_chars=settings.chonkie_text_max_chars,
            chonkie_text_min_chars=settings.chonkie_text_min_chars,
            chonkie_table_max_chars=settings.chonkie_table_max_chars,
            legacy_doc_conversion_enabled=settings.legacy_doc_conversion_enabled,
            legacy_doc_converter_command=settings.legacy_doc_converter_command,
            legacy_doc_conversion_timeout_seconds=settings.legacy_doc_conversion_timeout_seconds,
        )
        content = parsed.text
        filename = parsed.filename
        content_type = parsed.content_type
        uploaded_blocks = list(parsed.blocks or [])
        uploaded_parser_name = str(parsed.parser_name or "")
        parse_metadata = dict(parsed.metadata or {})
    else:
        content = str(payload.get("content") or "")
        filename = str(payload.get("filename") or "")
        content_type = str(payload.get("content_type") or "text/plain")
        parse_metadata = {}
    chonkie_chunk_specs = list(parse_metadata.pop("chonkie_chunk_specs", []) or [])
    legacy_mineru_chunk_specs = list(parse_metadata.pop("mineru_chunk_specs", []) or [])
    title = str(payload.get("title") or filename or payload["document_id"])
    source_url = str(payload.get("source_url") or "")
    parsed_metadata = extract_document_metadata(content, title=title, source_url=source_url)
    metadata = {**parsed_metadata, **source_metadata(payload.get("metadata"))}
    metadata[INGESTION_KEY] = {**receipt, "content_hash": content_hash(content)}
    if payload.get("sync"):
        # BIGINT 以字符串返回给前端，避免 JavaScript 舍入较大的 LSN。
        metadata[INGESTION_KEY]["source_revision"] = str(payload["sync"]["revision"])
    if parse_metadata:
        metadata["document_parse"] = sanitize_metadata(parse_metadata)
    requested_chunking_strategy = normalize_chunking_strategy(
        payload.get("chunking_strategy") or metadata.get("chunking_strategy") or CHUNKING_CHONKIE
    )
    if not chonkie_chunk_specs and requested_chunking_strategy == CHUNKING_CHONKIE:
        try:
            chonkie_chunk_specs = build_markdown_chunk_specs(
                content,
                text_max_chars=settings.chonkie_text_max_chars,
                text_min_chars=settings.chonkie_text_min_chars,
                table_max_chars=settings.chonkie_table_max_chars,
            )
        except ChonkieChunkingError as exc:
            metadata["chonkie_chunking_fallback_reason"] = str(exc)
            chonkie_chunk_specs = build_fallback_chunk_specs(content)
    if chonkie_chunk_specs:
        metadata["chunking_strategy"] = CHUNKING_CHONKIE
    elif legacy_mineru_chunk_specs:
        metadata["chunking_strategy"] = CHUNKING_MINERU
    else:
        metadata["chunking_strategy"] = requested_chunking_strategy
    for key in ["region_code", "policy_version", "effective_start_time", "effective_end_time"]:
        if payload.get(key) not in ("", None) and key not in metadata:
            metadata[key] = payload.get(key)
    if metadata.get("region_code") and not metadata.get("region_key"):
        metadata["region_key"] = metadata["region_code"]
    if metadata.get("policy_version") and not metadata.get("source_version"):
        metadata["source_version"] = metadata["policy_version"]
    try:
        uploaded_asset_specs = build_uploaded_file_asset_specs(
            document_id=str(payload["document_id"]),
            filename=filename,
            content_type=content_type,
            data=uploaded_data,
            extracted_text=content,
            parsed_blocks=uploaded_blocks,
            parser_name=uploaded_parser_name,
            title=title,
            source_url=source_url,
            document_metadata=metadata,
            settings=settings,
            ocr_client=ocr_client,
        ) if uploaded_data else []
    except Exception as exc:
        uploaded_asset_specs = []
        metadata["uploaded_visual_asset_error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
    if uploaded_asset_specs:
        metadata["uploaded_visual_asset_count"] = sum(
            1 for spec in uploaded_asset_specs if (spec.get("metadata") or {}).get("modality") == "image"
        )
        metadata["uploaded_visual_chunk_count"] = len(uploaded_asset_specs)
    stage_callback(
        "metadata",
        30,
        "文档元数据已提取",
        {
            "item_code": metadata.get("item_code") or "",
            "item_name": metadata.get("item_name") or "",
            "region_code": metadata.get("region_code") or metadata.get("region_key") or "",
            "chunking_strategy": metadata["chunking_strategy"],
        },
    )
    attachment_result = build_attachment_chunks_for_document(
        document_id=str(payload["document_id"]),
        content=content,
        metadata=metadata,
        settings=settings,
        stage_callback=stage_callback,
    )
    if attachment_result.total_count:
        metadata["attachment_indexing"] = {
            "enabled": settings.attachment_indexing_enabled,
            "attachment_count": attachment_result.total_count,
            "success_count": attachment_result.success_count,
            "failed_count": attachment_result.failed_count,
            "skipped_count": attachment_result.skipped_count,
            "chunk_count": len(attachment_result.chunk_specs),
            "failures": attachment_result.failures[:10],
        }
    derived_chunks = [
        *chonkie_chunk_specs,
        *legacy_mineru_chunk_specs,
        *uploaded_asset_specs,
        *attachment_result.chunk_specs,
    ]
    document = KnowledgeDocument(
        id=str(payload["document_id"]),
        title=title,
        filename=filename,
        content_type=content_type,
        content=content,
        region_code=str(metadata.get("region_code") or metadata.get("region_key") or ""),
        policy_version=str(metadata.get("policy_version") or metadata.get("source_version") or ""),
        source_url=source_url or str(metadata.get("official_source_url") or metadata.get("source_url") or ""),
        audit_node=str(payload.get("audit_node") or ""),
        status=str(payload.get("status") or "published"),
        version_group_uid=str(payload.get("version_group_uid") or payload["document_id"]),
        version_no=int(payload.get("version_no") or 1),
        rollout_percent=max(0, min(100, int(payload.get("rollout_percent") if payload.get("rollout_percent") is not None else 100))),
        change_note=str(payload.get("change_note") or ""),
        effective_start_time=parse_optional_date(metadata.get("effective_start_time")),
        effective_end_time=parse_optional_date(metadata.get("effective_end_time")),
        metadata=metadata,
        derived_chunks=derived_chunks,
    )
    chunks_indexed = index_document_for_workflow(
        workflow,
        document,
        task_id=job_uid,
        stage_callback=stage_callback,
    )
    return {
        "document_id": document.id,
        "version_group_uid": document.version_group_uid,
        "version_no": document.version_no,
        "status": document.status,
        "chunks_indexed": chunks_indexed,
        "filename": filename,
        "content_type": content_type,
        "chunking_strategy": metadata["chunking_strategy"],
        "attachments": metadata.get("attachment_indexing") or {},
        "content_hash": metadata[INGESTION_KEY]["content_hash"],
        "outcome": "reindexed" if existing else "version_created" if payload.get("base_document_id") else "indexed",
        "skipped": False,
        "message": "文档索引已更新，保留现有发布状态" if existing else "新版本草稿已完成索引" if payload.get("base_document_id") else "文档已完成索引",
    }


def parse_optional_date(value) -> date | None:
    """将可选输入解析为日期对象。"""
    if isinstance(value, date):
        return value
    if not value:
        return None
    return date.fromisoformat(str(value)[:10])


def build_uploaded_file_asset_specs(
    *,
    document_id: str,
    filename: str,
    content_type: str,
    data: bytes,
    extracted_text: str,
    parsed_blocks: list,
    parser_name: str,
    title: str,
    source_url: str,
    document_metadata: dict[str, Any],
    settings: GovServiceAgentSettings,
    ocr_client: HttpOcrClient | None,
) -> list[dict[str, Any]]:
    """为直接上传的 PDF、图片或 DOCX 构建视觉资产 chunk。"""
    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in {"pdf", "docx", "png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"}:
        return []
    ref = AttachmentRef(
        index=0,
        name=filename,
        url=source_url,
        extension=extension,
        section_path=title,
        section_title=title,
        node_title=title,
        parent_section_id=f"{document_id}#uploaded-file",
        material_name=title,
        role="other_attachment",
    )
    downloaded = DownloadedAttachment(
        ref=ref,
        data=data,
        content_type=content_type,
        cache_path="",
        sha256=hashlib.sha256(data).hexdigest(),
    )
    assets = extract_visual_assets(
        downloaded,
        asset_dir=Path(settings.attachment_asset_dir),
        extracted_text=extracted_text,
        ocr_client=ocr_client,
        vision_summary_client=build_vision_summary_client(settings),
        pdf_max_pages=int(settings.attachment_pdf_ocr_max_pages),
        pdf_dpi=int(settings.attachment_pdf_ocr_dpi),
        parsed_blocks=parsed_blocks,
        pdf_page_fallback=parser_name != "mineru",
    )
    if not assets:
        return []
    extracted = ExtractedAttachment(
        ref=ref,
        text="",
        content_type=content_type,
        sha256=downloaded.sha256,
        metadata={
            "semantic_chunk_type": "attachment_text",
            "document_parser": parser_name,
            "extraction_method": parser_name or "native",
        },
        assets=assets,
    )
    return build_attachment_asset_chunk_specs(extracted, document_metadata=document_metadata)
