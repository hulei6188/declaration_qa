"""Confluence Cloud v2 和 Data Center 的只读页面适配器。"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from contextlib import ExitStack
from threading import Event
from urllib.parse import parse_qs, quote, urlsplit

import requests
from bs4 import BeautifulSoup

from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.indexing.changes import fingerprint
from enterprise_kb_agent.indexing.sync.confluence_events import ConfluenceError, numeric_id, site_prefix, site_url
from enterprise_kb_agent.indexing.sync.confluence_permissions import ConfluencePermissions
from enterprise_kb_agent.indexing.sync.confluence_attachments import MANIFEST_KEY, list_page_attachments
from enterprise_kb_agent.indexing.sync.events import ChangePage, DocumentChange, source_acl_tokens
from enterprise_kb_agent.rag.access import ACL_DENY_ALL_TOKEN
from enterprise_kb_agent.storage.repository.sync import SyncRepository


logger = logging.getLogger(__name__)


def storage_text(markup: str) -> str:
    """只取页面自身的文本，不执行宏，也不跟随附件、嵌入页面和外部链接。"""
    soup = BeautifulSoup(markup, "html.parser")
    for node in soup.find_all(["script", "style", "ac:parameter", "ac:placeholder"]):
        node.decompose()
    for node in soup.find_all("ri:page"):
        if not node.find_next_sibling(["ac:link-body", "ac:plain-text-link-body"]):
            node.replace_with(node.get("ri:content-title", ""))
    for row in soup.find_all("tr"):
        cells = row.find_all(["th", "td"], recursive=False)
        row.replace_with("\n" + " | ".join(cell.get_text(" ", strip=True) for cell in cells) + "\n")
    for node in soup.find_all(["p", "div", "li", "br", "pre", "ac:plain-text-body", "blockquote",
                               "h1", "h2", "h3", "h4", "h5", "h6"]):
        prefix = "#" * int(node.name[1]) + " " if node.name.startswith("h") else ""
        node.insert_before("\n" + prefix)
        node.insert_after("\n")
    return re.sub(r"\n[ \t\n]*\n", "\n\n", soup.get_text().replace("\xa0", " ")).strip()


def _version(page: dict) -> int:
    value = page["version"]["number"]
    if type(value) is not int or value < 1:
        raise ConfluenceError("页面版本号无效")
    return value


class ConfluenceSource:
    def __init__(self, settings: GovServiceAgentSettings):
        self.settings = settings
        self.cloud = settings.confluence_edition == "cloud"
        self.site = site_url(settings)
        self.api = self.site + ("/api/v2" if self.cloud else "/rest/api")
        cloud_id = settings.confluence_cloud_id.strip()
        if cloud_id:
            if not self.cloud or not re.fullmatch(r"[a-zA-Z0-9-]+", cloud_id):
                raise ValueError("Confluence Cloud ID 配置无效")
            self.api = f"https://api.atlassian.com/ex/confluence/{cloud_id}/wiki/api/v2"
        if not settings.confluence_token.strip() or (self.cloud and not settings.confluence_email.strip()):
            raise ValueError("请配置 Confluence 令牌，Cloud 还需要账号邮箱")
        self.keys = {key.strip() for key in settings.confluence_space_keys.split(",") if key.strip()}
        if not self.keys or any(not re.fullmatch(r"[~\w.:-]+", key) or key in {".", ".."} for key in self.keys):
            raise ValueError("请用英文逗号分隔 Confluence 空间 Key")
        self.acl_mode = settings.confluence_acl_mode
        if self.acl_mode == "inherit":
            if not settings.acl_enabled:
                raise ValueError("继承 Confluence 页面权限前请先在 API 和 Worker 启用 ACL")
            if not settings.acl_directory_file.strip():
                raise ValueError("继承 Confluence 页面权限需要 GOV_SERVICE_AGENT_ACL_DIRECTORY_FILE")
            # 可选的固定 ACL 是安全上限；留空表示只使用 Confluence 有效阅读权限。
            self.acl = (
                source_acl_tokens(settings.confluence_acl_tokens.split(","))
                if settings.confluence_acl_tokens.strip() else []
            )
        else:
            self.acl = source_acl_tokens(settings.confluence_acl_tokens.split(","))
            if self.acl != ["all"] and not settings.acl_enabled:
                raise ValueError("同步受限 Confluence 文档前请先在 API 和 Worker 启用 ACL")
        if "all" in self.acl and len(self.acl) > 1:
            raise ValueError("Confluence 全员可见不能与受限 ACL 混用")
        self.policy = fingerprint([self.acl_mode, self.acl])
        self.prefix = site_prefix(self.site)
        self.attachments_enabled = settings.confluence_attachments_enabled and settings.attachment_indexing_enabled

    def _session(self) -> requests.Session:
        session = requests.Session()
        session.headers["Accept"] = "application/json"
        token = self.settings.confluence_token.strip()
        if self.cloud:
            session.auth = (self.settings.confluence_email.strip(), token)
        else:
            session.headers["Authorization"] = f"Bearer {token}"
        return session

    def _permission_session(self) -> requests.Session:
        session = requests.Session()
        session.headers["Accept"] = "application/json"
        token = self.settings.confluence_permission_token.strip() or self.settings.confluence_token.strip()
        if self.cloud:
            email = self.settings.confluence_permission_email.strip() or self.settings.confluence_email.strip()
            session.auth = (email, token)
        else:
            session.headers["Authorization"] = f"Bearer {token}"
        return session

    def _permission_client(self, stack: ExitStack) -> ConfluencePermissions | None:
        if self.acl_mode != "inherit":
            return None
        return ConfluencePermissions(
            self.settings, self.api, stack.enter_context(self._permission_session()), self.acl,
        )

    def _get(self, session: requests.Session, path: str, params: dict, *, allow_missing: bool = False):
        response = session.get(self.api + path, params=params, allow_redirects=False,
                               timeout=self.settings.external_request_timeout_seconds)
        if allow_missing and response.status_code == 404:
            return None, None
        if response.status_code != 200:
            raise ConfluenceError(f"Confluence 返回 HTTP {response.status_code}")
        data = response.json()
        if not isinstance(data, dict):
            raise ConfluenceError("Confluence 返回格式异常")
        link = response.links.get("next", {}).get("url") or data.get("_links", {}).get("next")
        return data, link

    def _spaces(self, session: requests.Session) -> dict[str, str]:
        spaces = {}
        for key in sorted(self.keys):
            if self.cloud:
                data, _ = self._get(session, "/spaces", {"keys": key})
                matches = [space for space in data["results"] if space["key"] == key]
                if len(matches) != 1:
                    raise ConfluenceError("找不到指定的 Confluence 空间或无权读取")
                spaces[numeric_id(matches[0]["id"])] = key
            else:
                space, _ = self._get(session, "/space/" + quote(key, safe=""), {})
                if space["key"] != key:
                    raise ConfluenceError("Confluence 返回的空间与配置不一致")
                spaces[key] = key
        return spaces

    def _space(self, page: dict) -> str:
        if self.cloud:
            return numeric_id(page["spaceId"])
        key = page["space"]["key"]
        if not isinstance(key, str) or not key.strip():
            raise ConfluenceError("Confluence 页面空间 Key 无效")
        return key

    def _pages(self, session: requests.Session, space: str) -> Iterator[dict]:
        path = f"/spaces/{space}/pages" if self.cloud else "/content"
        params = {"status": "current", "limit": 100}
        if not self.cloud:
            params.update(type="page", spaceKey=space, expand="space,version", start=0)
        field = "cursor" if self.cloud else "start"
        seen = {"", "0"} if not self.cloud else {""}
        while True:
            data, link = self._get(session, path, params)
            if not isinstance(data["results"], list):
                raise ConfluenceError("Confluence 页面列表无效")
            for page in data["results"]:
                if self._space(page) != space or page["status"] != "current":
                    raise ConfluenceError("Confluence 页面范围异常，停止本轮同步")
                yield page
            if not link:
                return
            # 只读取分页参数，下一次请求始终发往配置的 API 地址。
            token = parse_qs(urlsplit(link).query).get(field, [""])[0]
            if token in seen or (not self.cloud and not token.isdecimal()):
                raise ConfluenceError("Confluence 分页游标缺失或重复")
            seen.add(token)
            params[field] = token

    def _detail(self, session: requests.Session, page_id: str, *, body: bool) -> dict | None:
        path = ("/pages/" if self.cloud else "/content/") + numeric_id(page_id)
        if self.cloud:
            params = {"body-format": "storage"} if body else {}
        else:
            expand = "space,version,body.storage,ancestors" if body else "space,version,ancestors"
            params = {"expand": expand}
        page, _ = self._get(session, path, params, allow_missing=True)
        if page is not None:
            if numeric_id(page["id"]) != page_id:
                raise ConfluenceError("Confluence 返回的页面 ID 不一致")
            if not isinstance(page.get("status"), str) or not page["status"].strip():
                raise ConfluenceError("Confluence 页面状态无效")
        return page

    def _policy(self, acl_tokens: list[str]) -> str:
        return fingerprint([self.acl_mode, acl_tokens])

    def _page_acl(self, page: dict, space_key: str, permissions: ConfluencePermissions | None) -> list[str]:
        if self.acl_mode == "fixed":
            return self.acl
        if permissions is None:
            raise ConfluenceError("Confluence 权限继承客户端未初始化")
        readers = permissions.readers(page, space_key)
        # 维持文档记录但拒绝所有本地主体，等待目录映射或源权限恢复。
        return readers or [ACL_DENY_ALL_TOKEN]

    def _unchanged(self, old: dict, space_key: str, version: int, policy: str | None = None,
                   attachments: list[dict] | None = None) -> bool:
        return (old.get("version") == version and old.get("space") == space_key
                and old.get("policy") == (policy or self.policy)
                and old.get("attachments") == fingerprint(attachments or []))

    def _save(
        self, repo: SyncRepository, page_id: str, previous: str, space_key: str, page: dict | None,
        acl_tokens: list[str] | None = None,
        attachments: list[dict] | None = None,
    ) -> int | None:
        # 删除、恢复、调整可见范围均可能不增加 Confluence 版本，另行维护单调事件序号。
        old = json.loads(previous) if previous else {}
        version = _version(page) if page is not None else 0
        last_version = old.get("last_version", old.get("version", 0))
        if page is None:
            if not old.get("version") or old["space"] not in self.keys:
                return 0  # 未导入、已删除或已停用的空间，不创建删除任务。
            space_key = old["space"]
        elif version < last_version:
            return 0
        if page is not None:
            if self.acl_mode == "inherit" and not acl_tokens:
                raise ConfluenceError("继承模式缺少已解析的页面 ACL")
            acl_tokens = self.acl if acl_tokens is None else acl_tokens
        page_policy = self._policy(acl_tokens) if page is not None else self.policy
        if page is not None and self._unchanged(old, space_key, version, page_policy, attachments):
            return 0
        revision = max(old.get("revision", 0) + 1, version)
        state = {"revision": revision, "version": version, "space": space_key, "policy": page_policy,
                 "attachments": fingerprint(attachments or [])}
        fields = dict(source="confluence", external_id=f"{self.site}/pages/{page_id}", revision=revision)
        if page is None:
            state["last_version"] = last_version
            event = DocumentChange(**fields, operation="delete")
        else:
            title = page["title"].strip()
            markup = page["body"]["storage"]["value"]
            if not isinstance(markup, str):
                raise ConfluenceError("Confluence 未返回有效正文")
            event = DocumentChange(
                **fields, operation="upsert", title=title[:200], content=storage_text(markup) or title,
                source_url=f"{self.site}/pages/viewpage.action?pageId={page_id}",
                metadata={"acl_tokens": acl_tokens, "confluence_acl_mode": self.acl_mode,
                          "confluence_space_key": space_key, "confluence_page_id": page_id,
                          "confluence_version": version, "confluence_site_url": self.site,
                          MANIFEST_KEY: attachments or []},
            )
        change = ChangePage(events=[event], next_cursor=json.dumps(state, separators=(",", ":")))
        return repo.accept_page(self.prefix + page_id, previous, change)

    def _refresh_page(
        self, repo: SyncRepository, session: requests.Session, spaces: dict[str, str],
        page_id: str, permissions: ConfluencePermissions | None,
    ) -> None:
        # 先读游标再回查，若轮询抢先提交，必须按新游标重新获取详情，不能重放旧快照。
        for _ in range(2):
            if permissions is not None:
                permissions.clear_cache()
            previous = repo.cursor(self.prefix + page_id)
            summary = self._detail(session, page_id, body=False)
            if summary is not None and not self.cloud and summary["type"] != "page":
                return  # Data Center 的 /content 也可能返回博客或附件。
            space = self._space(summary) if summary is not None and summary["status"] == "current" else None
            key = spaces.get(space, "")
            page = None
            acl_tokens = None
            attachments = []
            if key:
                # 只拉取授权范围内变更页的正文，再确认读取期间没有跨空间移动或下线。
                page = self._detail(session, page_id, body=True)
                if page is None or page["status"] != "current" or self._space(page) != space:
                    continue
                acl_tokens = self._page_acl(page, key, permissions)
                if self.attachments_enabled:
                    attachments = list_page_attachments(self, session, page_id)
                old = json.loads(previous) if previous else {}
                if self._unchanged(old, key, _version(page), self._policy(acl_tokens), attachments):
                    return
            if self._save(repo, page_id, previous, key, page, acl_tokens, attachments) is not None:
                return
        raise ConfluenceError("页面或游标持续变化，保留通知待重试")

    def process_webhooks(self, repo: SyncRepository, stop: Event) -> int:
        """按需回查，短批次共享空间映射。仅在提交任务或确认无需变更后移除通知。"""
        processed = 0
        with ExitStack() as stack:
            session = stack.enter_context(self._session())
            permissions = self._permission_client(stack)
            spaces = None
            while processed < 20 and not stop.is_set():
                notice = repo.claim_confluence(self.prefix)
                if notice is None:
                    break
                notice_id, page_id = notice
                if spaces is None:
                    spaces = self._spaces(session)
                self._refresh_page(repo, session, spaces, page_id, permissions)
                repo.complete_confluence(notice_id)
                processed += 1
        return processed

    def poll(self, repository: SyncRepository) -> int:
        with ExitStack() as stack:
            session = stack.enter_context(self._session())
            permissions = self._permission_client(stack)
            spaces = self._spaces(session)
            previous = repository.cursors_by_prefix(self.prefix)
            seen = set()
            count = 0
            for space, key in spaces.items():
                for summary in self._pages(session, space):
                    page_id = numeric_id(summary["id"])
                    if page_id in seen:
                        continue
                    seen.add(page_id)
                    cursor = previous.get(page_id, "")
                    old = json.loads(cursor) if cursor else {}
                    if not self.attachments_enabled and self.acl_mode == "fixed" and self._unchanged(old, key, _version(summary)):
                        continue
                    page = self._detail(session, page_id, body=True)
                    if page is None or page["status"] != "current" or self._space(page) != space:
                        continue  # 列表与详情之间发生移动或删除，下轮重新判断。
                    acl_tokens = self._page_acl(page, key, permissions)
                    attachments = list_page_attachments(self, session, page_id) if self.attachments_enabled else []
                    if self._unchanged(old, key, _version(page), self._policy(acl_tokens), attachments):
                        continue
                    count += self._save(repository, page_id, cursor, key, page, acl_tokens, attachments) or 0

            # 所有空间都完整枚举后才处理缺失页。再按 ID 查询，避免分页漂移导致误删。
            for page_id in previous.keys() - seen:
                cursor = previous[page_id]
                old = json.loads(cursor)
                if not old["version"] or old["space"] not in self.keys:
                    continue
                page = self._detail(session, page_id, body=False)
                if page is not None and page["status"] == "current" and self._space(page) in spaces:
                    continue
                count += self._save(repository, page_id, cursor, old["space"], None) or 0
        logger.info("Confluence 本轮发现 %d 篇页面，新增 %d 条同步任务", len(seen), count)
        return count
