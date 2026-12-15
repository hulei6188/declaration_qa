"""Confluence 站点标识和页面通知。通知只用于定位页面，正文和权限由 Worker 确定。"""

from __future__ import annotations

import re
from urllib.parse import urlsplit

from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.indexing.changes import content_hash


class ConfluenceError(RuntimeError):
    """只包含可写入日志的诊断信息，不包含响应正文或凭据。"""


def site_url(settings: GovServiceAgentSettings) -> str:
    cloud = settings.confluence_edition == "cloud"
    url = urlsplit(settings.confluence_base_url.strip().rstrip("/"))
    if (url.scheme != "https" or not url.hostname or url.username is not None or url.password is not None
            or url.query or url.fragment or (cloud and url.path not in {"", "/wiki"})):
        raise ValueError("请配置 Confluence HTTPS 站点地址，Cloud 可带 /wiki，Data Center 可带上下文路径")
    return f"https://{url.netloc.lower()}" + ("/wiki" if cloud else url.path)


def site_prefix(site: str) -> str:
    return f"confluence:{content_hash(site)[:32]}:"


def numeric_id(value: object) -> str:
    if type(value) not in (str, int) or not re.fullmatch(r"[1-9][0-9]{0,29}", str(value)):
        raise ConfluenceError("页面或空间 ID 无效")
    return str(value)


_PAGE_EVENTS = {
    "page_created", "page_updated", "page_moved", "page_copied", "page_published", "blueprint_page_created",
    "page_trashed", "page_removed", "page_deleted", "page_restored", "page_archived", "page_unarchived",
    "page_permissions_updated", "page_permission_updated", "page_started", "page_snapshotted",
}
_CONTENT_EVENTS = {
    "content_created", "content_updated", "content_removed", "content_trashed", "content_restored",
    "content_permissions_updated", "content_permission_updated", "permissions_updated",
}
_ATTACHMENT_EVENTS = {
    "attachment_created", "attachment_updated", "attachment_removed", "attachment_deleted",
    "attachment_trashed", "attachment_restored", "attachment_moved",
}


def webhook_page_id(payload: object, event_key: str = "") -> str | None:
    """页面或附件通知均只定位所属页面；附件变更由 Worker 重新枚举。"""
    if not isinstance(payload, dict):
        raise ConfluenceError("通知需要 JSON 对象")
    event = payload.get("eventType") or payload.get("event") or payload.get("webhookEvent") or event_key
    if not isinstance(event, str):
        raise ConfluenceError("通知事件类型无效")
    if event.startswith("avi:confluence:") and event.endswith(":page"):
        event = "page_" + event[len("avi:confluence:"):-len(":page")]
    if event.startswith("avi:confluence:") and event.endswith(":attachment"):
        event = "attachment_" + event[len("avi:confluence:"):-len(":attachment")]
    event = event.removeprefix("confluence:")
    if event in _ATTACHMENT_EVENTS:
        page = payload.get("page")
        if isinstance(page, dict) and page.get("type", page.get("contentType", "page")) == "page":
            return numeric_id(page.get("id"))
        attachment = payload.get("attachment", payload.get("content"))
        if not isinstance(attachment, dict):
            return None  # 未携带所属页面的通知由轮询补齐，绝不把附件 ID 当成页面 ID。
        container = attachment.get("container")
        if isinstance(container, dict) and container.get("type", container.get("contentType")) == "page":
            return numeric_id(container.get("id"))
        if attachment.get("containerType") == "page":
            return numeric_id(attachment.get("containerId"))
        return None
    if event and event not in _PAGE_EVENTS and event not in _CONTENT_EVENTS:
        return None

    # Connect 可以仅传 page 对象，不带事件名。不要从评论、附件的 parent 中提取页面。
    page = payload.get("page", payload.get("content"))
    if page is None and event in _PAGE_EVENTS:
        return numeric_id(payload.get("pageId", payload.get("contentId")))
    if not isinstance(page, dict):
        if not event and page is None:
            return None
        raise ConfluenceError("通知缺少页面对象")
    kind = page.get("contentType", page.get("type"))
    if kind is not None and kind != "page":
        return None
    if kind is None and (event in _CONTENT_EVENTS or (not event and "page" not in payload)):
        return None
    return numeric_id(page.get("id"))
