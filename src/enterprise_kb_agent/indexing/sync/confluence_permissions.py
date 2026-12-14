"""将 Confluence 的有效阅读权限映射到本地用户。缓存只在本轮同步内有效。"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote

import requests

from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.indexing.sync.confluence_events import ConfluenceError, numeric_id
from enterprise_kb_agent.rag.access import StaticPrincipalDirectory


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("ACL 目录包含重复字段或用户 ID")
        result[key] = value
    return result


def mapped_users(settings: GovServiceAgentSettings, ceiling: list[str]) -> dict[str, str]:
    """远端稳定标识到 user:<本地 ID> 的一对一映射。固定 ACL 只可进一步收窄可见范围。"""
    field = "confluence_account_id" if settings.confluence_edition == "cloud" else "confluence_user_key"
    try:
        text = Path(settings.acl_directory_file).read_text(encoding="utf-8-sig")
        data = json.loads(text, object_pairs_hook=_unique_fields)
        users = data.get("users", data) if isinstance(data, dict) else None
        if not isinstance(users, dict) or any(
            not re.fullmatch(r"[1-9][0-9]{0,18}", uid) or not isinstance(entry, dict)
            for uid, entry in users.items()
        ):
            raise ValueError
        directory = StaticPrincipalDirectory(users)
    except (OSError, TypeError, ValueError):
        raise ValueError("无法读取 Confluence 用户映射，请检查 GOV_SERVICE_AGENT_ACL_DIRECTORY_FILE") from None

    result = {}
    seen = set()
    for uid, entry in users.items():
        aliases = (
            field,
            "accountId" if field == "confluence_account_id" else "userKey",
            "account_id" if field == "confluence_account_id" else "user_key",
        )
        identifiers = [entry[key] for key in aliases if key in entry]
        if not identifiers:
            continue
        external = identifiers[0]
        if (not isinstance(external, str) or not external.strip() or external.strip() != external
                or external in seen or external in {".", ".."}
                or any(value != external for value in identifiers)):
            raise ValueError(f"ACL 目录的 {field} 必须为唯一的非空字符串")
        seen.add(external)
        principal = directory.lookup(int(uid))
        if not ceiling or "all" in ceiling or set(ceiling).intersection(principal.tokens()):
            result[external] = f"user:{uid}"
    return result


class ConfluencePermissions:
    """Cloud 调用按账号的权限检查。Data Center 按用户展开组，在每层取交集。"""

    def __init__(self, settings: GovServiceAgentSettings, api: str, session: requests.Session, ceiling: list[str]):
        self.cloud = settings.confluence_edition == "cloud"
        # 仅替换 API 后缀，保留站点 /wiki 或 Cloud ID 网关 /ex/confluence/<id>/wiki 前缀。
        self.api = api.removesuffix("/api/v2") + "/rest/api" if self.cloud else api
        self.session = session
        self.timeout = settings.external_request_timeout_seconds
        self.users = mapped_users(settings, ceiling)
        self.clear_cache()

    def clear_cache(self) -> None:
        """新通知或游标冲突后重新获取权限，避免用旧授权覆盖刚收紧的 ACL。"""
        self._memberships: dict[str, set[str]] | None = None
        self._spaces: dict[str, set[str]] = {}
        self._restrictions: dict[str, set[str] | None] = {}
        self._cloud_read: dict[tuple[str, str], bool] = {}
        self._global_use: dict[tuple[str, str], bool] = {}

    def _request(self, path: str, *, params: dict | None = None, body: dict | None = None):
        try:
            response = self.session.request(
                "POST" if body is not None else "GET", self.api + path, params=params, json=body,
                allow_redirects=False, timeout=self.timeout,
            )
            if response.status_code != 200:
                raise ConfluenceError(f"Confluence 权限查询返回 HTTP {response.status_code}")
            return response.json()
        except (requests.RequestException, ValueError):
            raise ConfluenceError("Confluence 权限查询失败或响应无效") from None

    def readers(self, page: dict, space_key: str) -> list[str]:
        page_id = numeric_id(page["id"])
        if not self.users:
            return []
        if self.cloud:
            accounts = {account for account in self.users if self._can_read(page_id, account)}
        else:
            ancestors = page.get("ancestors")
            if not isinstance(ancestors, list) or any(not isinstance(item, dict) for item in ancestors):
                raise ConfluenceError("未取得 Confluence 页面祖先链")
            chain = [numeric_id(item.get("id")) for item in ancestors] + [page_id]
            if len(set(chain)) != len(chain):
                raise ConfluenceError("Confluence 页面祖先链异常")
            accounts = self._space_readers(space_key).copy()
            for content_id in chain:
                if not accounts:
                    break
                if content_id not in self._restrictions:
                    self._restrictions[content_id] = self._restricted_readers(content_id)
                allowed = self._restrictions[content_id]
                if allowed is not None:
                    accounts.intersection_update(allowed)
        return sorted(self.users[account] for account in accounts)

    def _can_read(self, page_id: str, account: str) -> bool:
        cache_key = (page_id, account)
        if cache_key in self._cloud_read:
            return self._cloud_read[cache_key]
        data = self._request(f"/content/{page_id}/permission/check", body={
            "operation": "read", "subject": {"type": "user", "identifier": account},
        })
        if not isinstance(data, dict) or type(data.get("hasPermission")) is not bool:
            raise ConfluenceError("Confluence 未返回有效的读取权限")
        self._cloud_read[cache_key] = data["hasPermission"]
        return self._cloud_read[cache_key]

    def _directory_pages(self, path: str, **params: str) -> Iterator[dict]:
        start = 0
        while True:
            data = self._request(path, params={**params, "start": start, "limit": 200})
            rows, more = _page(data, start)
            yield from rows
            if not more:
                return
            start += len(rows)

    def _active_groups(self) -> dict[str, set[str]]:
        if self._memberships is None:
            # 已停用的账号可能仍保有旧的组关系和授权，必须先筛选当前活跃的许可用户。
            active = set()
            for user in self._directory_pages("/admin/users/list/active"):
                key = _identifier(user, "userKey")
                if key in self.users:
                    active.add(key)
                if len(active) == len(self.users):
                    break
            # 只展开映射账号的组，未映射账号不进入知识库授权。
            self._memberships = {
                key: {_identifier(group, "name") for group in self._directory_pages("/user/memberof", key=key)}
                for key in sorted(active)
            }
        return self._memberships

    def _space_readers(self, space: str) -> set[str]:
        if space not in self._spaces:
            members = self._active_groups()
            # 通过专用路径查询，权限列表中可能只有不唯一的 displayName。
            def granted(kind: str, identifier: str) -> bool:
                if not identifier or identifier in {".", ".."}:
                    raise ConfluenceError("空间权限主体无效")
                path = f"/space/{quote(space, safe='')}/permissions/{kind}/{quote(identifier, safe='')}"
                entries = self._request(path)
                if not isinstance(entries, list):
                    raise ConfluenceError("Confluence 空间权限返回格式无效")
                for entry in entries:
                    operation = entry.get("operation") if isinstance(entry, dict) else None
                    if not isinstance(operation, dict) or entry.get("spaceKey", space) != space:
                        raise ConfluenceError("Confluence 空间权限与所选空间不符")
                    if operation.get("targetType") == "space" and operation.get("operationKey") == "read":
                        return True
                return False

            groups = {name for names in members.values() for name in names}
            readable = {name for name in groups if granted("group", name)}
            self._spaces[space] = {
                key for key, names in members.items()
                if (self._has_global_use("user", key)
                    or any(self._has_global_use("group", name) for name in sorted(names)))
                and (names & readable or granted("user", key))
            }
        return self._spaces[space]

    def _has_global_use(self, kind: str, identifier: str) -> bool:
        cache_key = (kind, identifier)
        if cache_key not in self._global_use:
            if not identifier or identifier in {".", ".."}:
                raise ConfluenceError("全局权限主体无效")
            entries = self._request(f"/permissions/{kind}/{quote(identifier, safe='')}")
            if not isinstance(entries, list):
                raise ConfluenceError("Confluence 全局权限返回格式无效")
            allowed = False
            for entry in entries:
                operation = entry.get("operation") if isinstance(entry, dict) else None
                if not isinstance(operation, dict):
                    raise ConfluenceError("Confluence 全局权限操作无效")
                if (operation.get("operationKey") == "use"
                        and operation.get("targetType") == "application"):
                    allowed = True
                    break
            self._global_use[cache_key] = allowed
        return self._global_use[cache_key]

    def _restricted_readers(self, content_id: str) -> set[str] | None:
        """None 表示本层没有阅读限制。有限制但无人匹配时，返回空集合。"""
        users, groups = set(), set()
        pending = {"user", "group"}
        start = 0
        while pending:
            data = self._request(f"/content/{content_id}/restriction/byOperation/read", params={
                "expand": "restrictions.user,restrictions.group", "start": start, "limit": 200,
            })
            if not isinstance(data, dict) or data.get("operation") != "read" or not isinstance(data.get("restrictions"), dict):
                raise ConfluenceError("Confluence 页面阅读限制无效")
            steps = set()
            for kind in tuple(pending):
                restriction_page = data["restrictions"].get(kind)
                rows, more = _page(restriction_page, start)
                if kind == "user":
                    users.update(_identifier(row, "userKey") for row in rows)
                else:
                    groups.update(_identifier(row, "name") for row in rows)
                if more:
                    steps.add(len(rows))
                else:
                    pending.remove(kind)
            if len(steps) > 1:
                raise ConfluenceError("Confluence 阅读限制分页不一致")
            if steps:
                start += steps.pop()
        if not users and not groups:
            return None
        return {key for key, names in self._active_groups().items() if key in users or names & groups}


def _identifier(row: dict, field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ConfluenceError("Confluence 权限主体缺少稳定标识")
    return value


def _page(data: object, start: int) -> tuple[list[dict], bool]:
    """未展开、截断或分页异常的授权数据不能当成空限制。"""
    if not isinstance(data, dict) or type(data.get("start")) is not int or data["start"] != start:
        raise ConfluenceError("Confluence 权限分页起点无效")
    rows, limit = data.get("results"), data.get("limit")
    if (not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows)
            or type(limit) is not int or limit <= 0 or len(rows) > limit or data.get("size") != len(rows)):
        raise ConfluenceError("Confluence 权限列表不完整")
    total = data.get("totalCount")
    links = data.get("_links") or {}
    if not isinstance(links, dict):
        raise ConfluenceError("Confluence 权限分页链接无效")
    more = bool(links.get("next")) or len(rows) == limit
    if type(total) is int and total >= 0:
        if start + len(rows) > total:
            raise ConfluenceError("Confluence 权限总数不一致")
        more = start + len(rows) < total
    if more and not rows:
        raise ConfluenceError("Confluence 权限分页未推进")
    return rows, more
