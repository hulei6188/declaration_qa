"""钉钉在线文档/知识库轮询：完整目录枚举、逐用户权限检查和事务游标。"""

from __future__ import annotations

import json
import logging
from collections import deque
from pathlib import Path

from enterprise_kb_agent.indexing.changes import fingerprint
from enterprise_kb_agent.indexing.sync.dingtalk_blocks import DingTalkBlockRenderer
from enterprise_kb_agent.indexing.sync.dingtalk_client import DingTalkClient, DingTalkError, READ_ROLES, identifier, permission_role
from enterprise_kb_agent.indexing.sync.events import ChangePage, DocumentChange, source_acl_tokens
from enterprise_kb_agent.rag.access import ACL_DENY_ALL_TOKEN, StaticPrincipalDirectory


logger = logging.getLogger(__name__)


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("用户映射存在重复字段")
        result[key] = value
    return result


def mapped_users(settings, ceiling: list[str]) -> dict[str, str]:
    """本地认证 ID 与钉钉 unionId 一对一映射，部门/组仅作为可选本地 ACL 上限。"""
    try:
        data = json.loads(Path(settings.acl_directory_file).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_fields)
        users = data.get("users", data) if isinstance(data, dict) else None
        if not isinstance(users, dict):
            raise ValueError
        for uid, entry in users.items():
            if not isinstance(uid, str) or not uid.isdecimal() or str(int(uid)) != uid or int(uid) <= 0 or not isinstance(entry, dict):
                raise ValueError
        directory = StaticPrincipalDirectory(users)
        result, seen = {}, set()
        for uid, entry in users.items():
            union_id = entry.get("dingtalk_union_id")
            if union_id is None:
                continue
            union_id = identifier(union_id, "用户 unionId")
            if union_id in seen:
                raise ValueError
            seen.add(union_id)
            if not ceiling or ceiling == ["all"] or set(ceiling).intersection(directory.lookup(int(uid)).tokens()):
                result[union_id] = f"user:{uid}"
        return result
    except (OSError, ValueError, TypeError, DingTalkError):
        raise DingTalkError("钉钉用户映射无效，请检查 ACL_DIRECTORY_FILE 中唯一的 dingtalk_union_id") from None


def is_document(node: dict) -> bool:
    return node.get("type") == "FILE" and node.get("category") == "ALIDOC" and str(node.get("extension") or "").lower() == "adoc"


def _node_stamp(node: dict) -> str:
    return fingerprint({key: node.get(key) for key in (
        "nodeId", "workspaceId", "name", "type", "category", "extension", "modifiedTime", "modifiedTimestamp", "permissionRole",
    )})


class DingTalkSource:
    def __init__(self, settings):
        self.settings = settings
        try:
            self.corp_id = identifier(settings.dingtalk_corp_id, "企业 corpId")
            self.operator_id = identifier(settings.dingtalk_operator_union_id, "同步账号 unionId")
            self.workspace_ids = {identifier(value.strip(), "知识库 ID") for value in settings.dingtalk_workspace_ids.split(",") if value.strip()}
            self.document_ids = {identifier(value.strip(), "文档节点 ID") for value in settings.dingtalk_document_ids.split(",") if value.strip()}
        except DingTalkError as exc:
            raise ValueError(str(exc)) from None
        if not settings.dingtalk_app_key.strip() or not settings.dingtalk_app_secret.strip():
            raise ValueError("请配置 DINGTALK_APP_KEY 和 DINGTALK_APP_SECRET")
        if not self.workspace_ids and not self.document_ids:
            raise ValueError("请配置 DINGTALK_WORKSPACE_IDS 或 DINGTALK_DOCUMENT_IDS")
        if len(self.workspace_ids) + len(self.document_ids) > settings.dingtalk_max_nodes:
            raise ValueError("钉钉配置范围超过 DINGTALK_MAX_NODES 限制")
        self.acl_mode = settings.dingtalk_acl_mode
        self.ceiling = source_acl_tokens(settings.dingtalk_acl_tokens.split(",")) if settings.dingtalk_acl_tokens.strip() else []
        if "all" in self.ceiling and len(self.ceiling) > 1:
            raise ValueError("钉钉全员可见不能与受限 ACL 混用")
        if self.acl_mode == "inherit":
            if not settings.acl_enabled or not settings.acl_directory_file.strip():
                raise ValueError("钉钉权限继承需要 ACL_ENABLED=true 和 ACL_DIRECTORY_FILE")
        elif not self.ceiling or (self.ceiling != ["all"] and not settings.acl_enabled):
            raise ValueError("钉钉固定 ACL 必须显式配置，受限文档需开启 ACL_ENABLED")
        self.prefix = "dingtalk:" + fingerprint(self.corp_id)[:32] + ":"

    @staticmethod
    def _cursor(value: str) -> dict:
        if not value:
            return {}
        try:
            state = json.loads(value)
            if (not isinstance(state, dict) or type(state.get("revision")) is not int
                    or not 0 < state["revision"] < 2**63 - 1 or type(state.get("active")) is not bool):
                raise ValueError
            identifier(state.get("workspace_id"), "知识库 ID")
            return state
        except (ValueError, TypeError):
            raise DingTalkError("钉钉同步游标无效") from None

    def _node(self, client, node_id: str, *, allow_inaccessible: bool = False):
        try:
            node = client.node(node_id, self.operator_id)
        except DingTalkError as exc:
            if allow_inaccessible and exc.inaccessible:
                return None
            raise
        if permission_role(node) == "NONE":
            if allow_inaccessible:
                return None
            raise DingTalkError("钉钉同步账号无权读取节点")
        return node

    def _enumerate(self, client, tracked_ids: set[str]) -> tuple[dict[str, dict], set[str]]:
        documents, visited, discovered, workspaces = {}, set(), set(), set()
        for workspace_id in sorted(self.workspace_ids):
            workspace = client.workspace(workspace_id)
            workspaces.add(workspace_id)
            pending = deque([workspace["rootNodeId"]])
            discovered.add(workspace["rootNodeId"])
            while pending:
                parent_id = pending.popleft()
                if parent_id in visited:
                    raise DingTalkError("钉钉知识库目录出现循环或重复节点")
                visited.add(parent_id)
                if len(visited) > self.settings.dingtalk_max_nodes:
                    raise DingTalkError("钉钉知识库超过 DINGTALK_MAX_NODES 限制")
                for node in client.children(parent_id):
                    node_id = identifier(node.get("nodeId"), "节点 ID")
                    if node.get("workspaceId") != workspace_id or node_id in discovered:
                        raise DingTalkError("钉钉目录范围或分页节点异常")
                    discovered.add(node_id)
                    if len(discovered) > self.settings.dingtalk_max_nodes:
                        raise DingTalkError("钉钉知识库超过 DINGTALK_MAX_NODES 限制")
                    if type(node.get("hasChildren")) is not bool:
                        raise DingTalkError("钉钉目录未返回 hasChildren 标志")
                    if permission_role(node) not in READ_ROLES:
                        continue
                    if node.get("hasChildren"):
                        pending.append(node_id)
                    if is_document(node):
                        if node_id in documents:
                            raise DingTalkError("钉钉知识库文档出现在多个目录中")
                        documents[node_id] = node
        for node_id in sorted(self.document_ids):
            node = self._node(client, node_id, allow_inaccessible=True)
            if node is None:
                continue
            workspace_id = node["workspaceId"]
            if workspace_id not in workspaces:
                client.workspace(workspace_id)  # 校验显式文档同样属于当前企业。
                workspaces.add(workspace_id)
            if not is_document(node) and node_id not in tracked_ids:
                raise DingTalkError("DINGTALK_DOCUMENT_IDS 仅支持钉钉在线文字文档（adoc）")
            documents[node_id] = node
        if len(documents) > self.settings.dingtalk_max_nodes:
            raise DingTalkError("钉钉文档数量超过 DINGTALK_MAX_NODES 限制")
        return documents, workspaces

    def _readers(self, client, node: dict, users: dict[str, str]) -> list[str]:
        if self.acl_mode == "fixed":
            return self.ceiling
        readers = []
        for union_id, local_token in sorted(users.items()):
            try:
                result = node if union_id == self.operator_id else client.node(node["nodeId"], union_id)
            except DingTalkError as exc:
                if exc.inaccessible:
                    continue
                raise
            if result.get("workspaceId") != node["workspaceId"]:
                raise DingTalkError("钉钉文档在权限检查期间跨知识库移动")
            if permission_role(result) in READ_ROLES:
                readers.append(local_token)
        return sorted(readers) or [ACL_DENY_ALL_TOKEN]

    def _save(self, repository, node_id: str, previous: str, *, workspace_id: str, node: dict | None = None,
              content: str = "", acl: list[str] | None = None, unsupported: dict | None = None):
        old = self._cursor(previous)
        fields = {"source": "dingtalk", "external_id": f"{self.corp_id}/nodes/{node_id}"}
        if node is None:
            if not old.get("active"):
                return 0
            digest = ""
            payload = {"operation": "delete"}
        else:
            title = node.get("name")
            if not isinstance(title, str) or not title.strip():
                raise DingTalkError("钉钉文档标题无效")
            payload = {
                "operation": "upsert", "title": title.strip()[:200], "content": content or title.strip(),
                "source_url": f"https://alidocs.dingtalk.com/i/nodes/{node_id}",
                "metadata": {
                    "acl_tokens": acl, "dingtalk_acl_mode": self.acl_mode,
                    "dingtalk_corp_id": self.corp_id, "dingtalk_workspace_id": workspace_id,
                    "dingtalk_node_id": node_id, "dingtalk_modified_time": node.get("modifiedTime", ""),
                    "dingtalk_modified_timestamp": node.get("modifiedTimestamp"),
                    "dingtalk_unsupported_blocks": unsupported or {}, "space": workspace_id,
                },
            }
            digest = fingerprint(payload)
            if old.get("active") and old.get("hash") == digest:
                return 0
        revision = old.get("revision", 0) + 1
        event = DocumentChange(**fields, revision=revision, **payload)
        state = {"revision": revision, "active": node is not None, "hash": digest, "workspace_id": workspace_id}
        return repository.accept_page(self.prefix + node_id, previous, ChangePage(
            events=[event], next_cursor=json.dumps(state, separators=(",", ":")),
        ))

    def _sync_document(self, repository, client, node_id: str, users: dict[str, str]) -> int:
        for _ in range(2):
            previous = repository.cursor(self.prefix + node_id)
            node = self._node(client, node_id, allow_inaccessible=True)
            if node is None:
                old = self._cursor(previous)
                return self._save(repository, node_id, previous, workspace_id=old.get("workspace_id", "")) or 0
            workspace_id = node["workspaceId"]
            if (workspace_id not in self.workspace_ids and node_id not in self.document_ids) or not is_document(node):
                return self._save(repository, node_id, previous, workspace_id=workspace_id) or 0
            if workspace_id not in self.workspace_ids:
                client.workspace(workspace_id)
            # 在正文与权限读取前后核对节点版本，变动或游标竞争时重新读取，不重放旧快照。
            acl = self._readers(client, node, users)
            renderer = DingTalkBlockRenderer(max_blocks=self.settings.dingtalk_max_blocks)
            content = renderer.render(client.blocks(node_id))
            after = self._node(client, node_id, allow_inaccessible=True)
            if after is None or _node_stamp(node) != _node_stamp(after):
                continue
            result = self._save(repository, node_id, previous, workspace_id=workspace_id, node=node,
                                content=content, acl=acl, unsupported=dict(renderer.unsupported))
            if result is not None:
                return result
        raise DingTalkError("钉钉文档或同步游标持续变化，等待下轮重试")

    def poll(self, repository) -> int:
        users = mapped_users(self.settings, self.ceiling) if self.acl_mode == "inherit" else {}
        previous = repository.cursors_by_prefix(self.prefix)
        count = 0
        with DingTalkClient(self.settings) as client:
            documents, _ = self._enumerate(client, set(previous))
            for node_id in sorted(documents):
                count += self._sync_document(repository, client, node_id, users)
            # 所有配置知识库完成枚举之后才核对缺失项；失败不能变成批量删除。
            for node_id in sorted(previous.keys() - documents.keys()):
                identifier(node_id, "游标节点 ID")
                old = self._cursor(previous[node_id])
                if not old.get("active") or (old["workspace_id"] not in self.workspace_ids and node_id not in self.document_ids):
                    continue  # 停用同步范围保留历史内容，不视为源系统删除。
                node = self._node(client, node_id, allow_inaccessible=True)
                if node is not None and is_document(node) and (
                    node["workspaceId"] in self.workspace_ids or node_id in self.document_ids
                ):
                    continue  # 分页漂移或移动，下一轮重新枚举。
                count += self._save(repository, node_id, previous[node_id], workspace_id=old["workspace_id"]) or 0
        logger.info("钉钉本轮发现 %d 篇在线文档，新增 %d 条同步任务", len(documents), count)
        return count
