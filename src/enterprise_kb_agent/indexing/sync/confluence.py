"""Confluence Cloud v2 和 Data Center 的只读页面适配器。"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from urllib.parse import parse_qs, quote, urlsplit

import requests
from bs4 import BeautifulSoup

from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.indexing.changes import content_hash, fingerprint
from enterprise_kb_agent.indexing.sync.events import ChangePage, DocumentChange, source_acl_tokens
from enterprise_kb_agent.storage.repository.sync import SyncRepository


logger = logging.getLogger(__name__)


class ConfluenceError(RuntimeError):
    """只包含可写入日志的诊断信息，不包含响应正文或凭据。"""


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


def _numeric_id(value: object) -> str:
    if not re.fullmatch(r"[1-9][0-9]{0,29}", str(value)):
        raise ConfluenceError("页面或空间 ID 无效")
    return str(value)


def _version(page: dict) -> int:
    value = page["version"]["number"]
    if type(value) is not int or value < 1:
        raise ConfluenceError("页面版本号无效")
    return value


class ConfluenceSource:
    def __init__(self, settings: GovServiceAgentSettings):
        self.settings = settings
        self.cloud = settings.confluence_edition == "cloud"
        url = urlsplit(settings.confluence_base_url.strip().rstrip("/"))
        if (url.scheme != "https" or not url.hostname or url.username is not None or url.password is not None
                or url.query or url.fragment or (self.cloud and url.path not in {"", "/wiki"})):
            raise ValueError("请配置 Confluence HTTPS 站点地址，Cloud 可带 /wiki，Data Center 可带上下文路径")
        self.site = f"https://{url.netloc.lower()}" + ("/wiki" if self.cloud else url.path)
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
        self.acl = source_acl_tokens(settings.confluence_acl_tokens.split(","))
        if "all" in self.acl and len(self.acl) > 1:
            raise ValueError("Confluence 全员可见不能与受限 ACL 混用")
        if self.acl != ["all"] and not settings.acl_enabled:
            raise ValueError("同步受限 Confluence 文档前请先在 API 和 Worker 启用 ACL")
        self.policy = fingerprint(self.acl)
        self.prefix = f"confluence:{content_hash(self.site)[:32]}:"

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
                spaces[_numeric_id(matches[0]["id"])] = key
            else:
                space, _ = self._get(session, "/space/" + quote(key, safe=""), {})
                if space["key"] != key:
                    raise ConfluenceError("Confluence 返回的空间与配置不一致")
                spaces[key] = key
        return spaces

    def _space(self, page: dict) -> str:
        return _numeric_id(page["spaceId"]) if self.cloud else page["space"]["key"]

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
        path = ("/pages/" if self.cloud else "/content/") + _numeric_id(page_id)
        if self.cloud:
            params = {"body-format": "storage"} if body else {}
        else:
            params = {"expand": "space,version,body.storage" if body else "space,version"}
        page, _ = self._get(session, path, params, allow_missing=True)
        if page is not None and _numeric_id(page["id"]) != page_id:
            raise ConfluenceError("Confluence 返回的页面 ID 不一致")
        return page

    def _save(self, repo: SyncRepository, page_id: str, previous: str, space_key: str, page: dict | None) -> int:
        # 删除、恢复、调整可见范围均可能不增加 Confluence 版本，另行维护单调事件序号。
        old = json.loads(previous) if previous else {}
        version = _version(page) if page is not None else 0
        revision = max(old.get("revision", 0) + 1, version)
        state = {"revision": revision, "version": version, "space": space_key, "policy": self.policy}
        fields = dict(source="confluence", external_id=f"{self.site}/pages/{page_id}", revision=revision)
        if page is None:
            event = DocumentChange(**fields, operation="delete")
        else:
            title = page["title"].strip()
            markup = page["body"]["storage"]["value"]
            if not isinstance(markup, str):
                raise ConfluenceError("Confluence 未返回有效正文")
            event = DocumentChange(
                **fields, operation="upsert", title=title[:200], content=storage_text(markup) or title,
                source_url=f"{self.site}/pages/viewpage.action?pageId={page_id}",
                metadata={"acl_tokens": self.acl, "confluence_space_key": space_key,
                          "confluence_page_id": page_id, "confluence_version": version},
            )
        change = ChangePage(events=[event], next_cursor=json.dumps(state, separators=(",", ":")))
        return repo.accept_page(self.prefix + page_id, previous, change) or 0

    def poll(self, repository: SyncRepository) -> int:
        with requests.Session() as session:
            session.headers["Accept"] = "application/json"
            token = self.settings.confluence_token.strip()
            if self.cloud:
                session.auth = (self.settings.confluence_email.strip(), token)
            else:
                session.headers["Authorization"] = f"Bearer {token}"
            spaces = self._spaces(session)
            previous = repository.cursors_by_prefix(self.prefix)
            seen = set()
            count = 0
            for space, key in spaces.items():
                for summary in self._pages(session, space):
                    page_id = _numeric_id(summary["id"])
                    if page_id in seen:
                        continue
                    seen.add(page_id)
                    cursor = previous.get(page_id, "")
                    old = json.loads(cursor) if cursor else {}
                    if (old.get("version") == _version(summary) and old.get("space") == key
                            and old.get("policy") == self.policy):
                        continue
                    page = self._detail(session, page_id, body=True)
                    if page is None or page["status"] != "current" or self._space(page) != space:
                        continue  # 列表与详情之间发生移动或删除，下轮重新判断。
                    if _version(page) < old.get("version", 0):
                        continue
                    count += self._save(repository, page_id, cursor, key, page)

            # 所有空间都完整枚举后才处理缺失页。再按 ID 查询，避免分页漂移导致误删。
            for page_id in previous.keys() - seen:
                cursor = previous[page_id]
                old = json.loads(cursor)
                if not old["version"] or old["space"] not in self.keys:
                    continue
                page = self._detail(session, page_id, body=False)
                if page is not None and page["status"] == "current" and self._space(page) in spaces:
                    continue
                count += self._save(repository, page_id, cursor, old["space"], None)
        logger.info("Confluence 本轮发现 %d 篇页面，新增 %d 条同步任务", len(seen), count)
        return count
