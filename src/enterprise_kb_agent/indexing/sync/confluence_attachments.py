"""Confluence 附件快照与认证下载；任务只保存标识和版本，不保存令牌或签名 URL。"""

from __future__ import annotations

import hashlib
from pathlib import PurePosixPath
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, quote, urlencode, urljoin, urlsplit, urlunsplit

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from enterprise_kb_agent.indexing.attachments.downloader import AttachmentDownloadError
from enterprise_kb_agent.indexing.attachments.models import AttachmentRef, DownloadedAttachment
from enterprise_kb_agent.indexing.sync.confluence_events import ConfluenceError, numeric_id

if TYPE_CHECKING:
    from enterprise_kb_agent.indexing.sync.confluence import ConfluenceSource


MANIFEST_KEY = "confluence_attachments"
SUPPORTED_EXTENSIONS = {"pdf", "docx", "doc"}


class ConfluenceAttachment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    filename: str = Field(min_length=1, max_length=255)
    version: int = Field(strict=True, gt=0)
    media_type: str = Field(min_length=1, max_length=120)
    file_size: int = Field(strict=True, ge=0)

    @field_validator("id", mode="before")
    @classmethod
    def validate_id(cls, value):
        # Cloud 的响应也可能使用 att123 形式，REST 下载接口使用数字 ID。
        return numeric_id(value.removeprefix("att") if isinstance(value, str) else value)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value):
        if any(character in value for character in ("/", "\\", "\x00", "\r", "\n")):
            raise ValueError("附件文件名无效")
        if PurePosixPath(value).suffix.lower().lstrip(".") not in SUPPORTED_EXTENSIONS:
            raise ValueError("不支持的 Confluence 附件类型")
        return value


def attachment_snapshot(item: dict, page_id: str, *, cloud: bool) -> ConfluenceAttachment:
    """只接受属于当前页面的完整附件元数据。"""
    if not isinstance(item, dict):
        raise ConfluenceError("Confluence 附件记录无效")
    parent = item.get("pageId") if cloud else (item.get("container") or {}).get("id")
    if numeric_id(parent) != page_id or item.get("status") != "current":
        raise ConfluenceError("Confluence 附件所属页面或状态发生变化")
    if not cloud and item.get("type") != "attachment":
        raise ConfluenceError("Confluence 返回的内容不是附件")
    extensions = item.get("extensions") or {}
    try:
        return ConfluenceAttachment(
            id=item.get("id"), filename=item.get("title"),
            version=(item.get("version") or {}).get("number"),
            media_type=item.get("mediaType") if cloud else extensions.get("mediaType"),
            file_size=item.get("fileSize") if cloud else extensions.get("fileSize"),
        )
    except (ValidationError, TypeError, ValueError) as exc:
        raise ConfluenceError("Confluence 附件元数据不完整或无效") from exc


def list_page_attachments(source: ConfluenceSource, session, page_id: str) -> list[dict]:
    """完整枚举后才返回快照；分页失败或超过限制时不推进页面游标。"""
    page_id = numeric_id(page_id)
    path = f"/pages/{page_id}/attachments" if source.cloud else f"/content/{page_id}/child/attachment"
    params = {"limit": 100, "status": "current"}
    if not source.cloud:
        params.update(expand="version,container", start=0)
    field = "cursor" if source.cloud else "start"
    seen_cursors = {"", "0"}
    attachments = {}
    while True:
        data, link = source._get(session, path, params)
        if not isinstance(data.get("results"), list):
            raise ConfluenceError("Confluence 附件列表无效")
        for item in data["results"]:
            if not isinstance(item, dict) or not isinstance(item.get("title"), str):
                raise ConfluenceError("Confluence 附件记录无效")
            if PurePosixPath(item["title"]).suffix.lower().lstrip(".") not in SUPPORTED_EXTENSIONS:
                continue
            attachment = attachment_snapshot(item, page_id, cloud=source.cloud)
            snapshot = attachment.model_dump()
            if attachment.id in attachments and attachments[attachment.id] != snapshot:
                raise ConfluenceError("Confluence 附件在分页期间发生变化")
            attachments[attachment.id] = snapshot
            if len(attachments) > source.settings.attachment_max_per_document:
                raise ConfluenceError("Confluence 附件数量超过 ATTACHMENT_MAX_PER_DOCUMENT，请调整限制")
        if not link:
            return [attachments[key] for key in sorted(attachments)]
        token = parse_qs(urlsplit(link).query).get(field, [""])[0]
        if token in seen_cursors or (not source.cloud and not token.isdecimal()):
            raise ConfluenceError("Confluence 附件分页游标缺失或重复")
        seen_cursors.add(token)
        params[field] = token


class ConfluenceAttachmentDownloader:
    """按任务中的版本回查和下载，重定向到 CDN 时不携带 Confluence 凭据。"""

    def __init__(self, settings, metadata: dict, document_id: str):
        from enterprise_kb_agent.indexing.sync.confluence import ConfluenceSource

        self.source = ConfluenceSource(settings)
        self.settings = settings
        self.page_id = numeric_id(metadata.get("confluence_page_id"))
        if (metadata.get("confluence_site_url") != self.source.site
                or metadata.get("sync_source") != "confluence"
                or metadata.get("sync_external_id") != f"{self.source.site}/pages/{self.page_id}"):
            raise ConfluenceError("Confluence 附件任务与当前站点配置不一致")
        try:
            self.attachments = [ConfluenceAttachment.model_validate(item) for item in metadata[MANIFEST_KEY]]
        except (ValidationError, TypeError, ValueError) as exc:
            raise ConfluenceError("Confluence 附件任务快照无效") from exc
        if (len(self.attachments) > settings.attachment_max_per_document
                or len({item.id for item in self.attachments}) != len(self.attachments)):
            raise ConfluenceError("Confluence 附件任务超过数量限制或包含重复 ID")
        self.refs = [
            AttachmentRef(
                index=index, name=item.filename,
                url=f"{self.source.site}/download/attachments/{self.page_id}/{quote(item.filename, safe='')}?version={item.version}",
                extension=PurePosixPath(item.filename).suffix.lower().lstrip("."),
                section_path=item.filename, section_title="Confluence 附件", node_title=item.filename,
                parent_section_id=f"{document_id}#confluence-attachment-{item.id}",
            )
            for index, item in enumerate(self.attachments)
        ]

    def download(self, ref: AttachmentRef) -> DownloadedAttachment:
        item = self.attachments[ref.index]
        if item.file_size > self.settings.attachment_max_bytes:
            raise AttachmentDownloadError("Confluence 附件超过 ATTACHMENT_MAX_BYTES")
        for attempt in range(max(0, self.settings.attachment_download_retries) + 1):
            try:
                with self.source._session() as session:
                    path = f"/attachments/{item.id}" if self.source.cloud else f"/content/{item.id}"
                    params = {} if self.source.cloud else {"expand": "version,container"}
                    detail, _ = self.source._get(session, path, params)
                    if attachment_snapshot(detail, self.page_id, cloud=self.source.cloud) != item:
                        raise ConfluenceError("Confluence 附件版本已变化，等待新同步任务")
                    if self.source.cloud:
                        api = self.source.api.removesuffix("/api/v2")
                        url = f"{api}/rest/api/content/{self.page_id}/child/attachment/{item.id}/download?version={item.version}"
                    else:
                        link = (detail.get("_links") or {}).get("download")
                        if not isinstance(link, str) or not link:
                            raise ConfluenceError("Confluence 附件缺少下载地址")
                        # Data Center 的 _links.download 可能相对于站点上下文根目录。
                        url = self.source.site + link if link.startswith("/download/") else urljoin(self.source.site + "/", link)
                        parsed = urlsplit(url)
                        prefix = urlsplit(self.source.site).path + f"/download/attachments/{self.page_id}/"
                        if self._origin(url) != self._origin(self.source.site) or not parsed.path.startswith(prefix):
                            raise ConfluenceError("Confluence 附件下载地址不属于配置的页面")
                        query = parse_qs(parsed.query)
                        query["version"] = [str(item.version)]
                        url = urlunsplit(parsed._replace(query=urlencode(query, doseq=True)))
                    data = self._fetch(session, url, item)
                return DownloadedAttachment(ref=ref, data=data, content_type=item.media_type,
                                            cache_path="", sha256=hashlib.sha256(data).hexdigest())
            except (requests.RequestException, ConfluenceError, AttachmentDownloadError, ValueError) as exc:
                if attempt == max(0, self.settings.attachment_download_retries):
                    # requests 的异常包含带签名的 URL，只保留可公开的错误或类型。
                    message = str(exc) if isinstance(exc, (ConfluenceError, AttachmentDownloadError)) else type(exc).__name__
                    raise AttachmentDownloadError(message) from None
        raise AssertionError("unreachable")

    @staticmethod
    def _origin(url: str):
        parsed = urlsplit(url)
        return parsed.scheme, parsed.hostname, parsed.port or 443

    def _fetch(self, session, url: str, item: ConfluenceAttachment) -> bytes:
        trusted_origin = self._origin(url)
        # 独立无认证会话，不继承 Confluence Cookie；显式空认证禁用 netrc 自动认证。
        # 保留部署环境的代理和 CA 配置，适配企业出站网络。
        with requests.Session() as public_session:
            public_session.auth = lambda prepared: prepared
            for _ in range(5):
                parsed = urlsplit(url)
                same_origin = self._origin(url) == trusted_origin
                host = parsed.hostname or ""
                cdn = self.source.cloud and (
                    host == "api.media.atlassian.com"
                    or host.endswith((".media.atlassian.com", ".atl-paas.net", ".amazonaws.com"))
                )
                if (parsed.scheme != "https" or parsed.username is not None or parsed.password is not None
                        or (not same_origin and parsed.port not in (None, 443))
                        or parsed.fragment or not (same_origin or cdn)):
                    raise ConfluenceError("Confluence 附件重定向目标不受信任")
                client = session if same_origin else public_session
                with client.get(url, headers={"Accept": "application/octet-stream"}, stream=True,
                                allow_redirects=False, timeout=self.settings.attachment_download_timeout_seconds) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = response.headers.get("Location")
                        if not location:
                            raise ConfluenceError("Confluence 附件重定向缺少地址")
                        url = urljoin(url, location)
                        continue
                    if response.status_code != 200:
                        raise ConfluenceError(f"Confluence 附件下载返回 HTTP {response.status_code}")
                    if "text/html" in response.headers.get("Content-Type", "").lower():
                        raise ConfluenceError("Confluence 附件下载返回登录页面")
                    length = response.headers.get("Content-Length")
                    if length and int(length) > self.settings.attachment_max_bytes:
                        raise AttachmentDownloadError("Confluence 附件超过 ATTACHMENT_MAX_BYTES")
                    result = bytearray()
                    for chunk in response.iter_content(chunk_size=64 * 1024):
                        result.extend(chunk)
                        if len(result) > self.settings.attachment_max_bytes:
                            raise AttachmentDownloadError("Confluence 附件超过 ATTACHMENT_MAX_BYTES")
                    if not result or len(result) != item.file_size:
                        raise AttachmentDownloadError("Confluence 附件下载不完整或与快照大小不一致")
                    return bytes(result)
        raise ConfluenceError("Confluence 附件重定向次数过多")
