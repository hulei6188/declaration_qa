"""钉钉企业内部应用只读客户端，契约来自官方 wiki_2.0 / doc_1.0 / oauth2_1.0 API。"""

from __future__ import annotations

import re
import time
from urllib.parse import quote

import requests


API_BASE = "https://api.dingtalk.com"
READ_ROLES = frozenset({"OWNER", "MANAGER", "EDITOR", "DOWNLOADER", "READER"})
MISSING_CODES = frozenset({"nodeNotExist", "docNotExist", "invalidRequest.resource.notFound"})
DENIED_CODES = frozenset({"permissionDenied", "forbidden.accessDenied"})


class DingTalkError(RuntimeError):
    """日志可公开的错误，仅包含状态、错误码或本地诊断，不包含响应正文和令牌。"""

    def __init__(self, message: str, *, status: int = 0, code: str = ""):
        super().__init__(message)
        self.status = status
        self.code = code

    @property
    def inaccessible(self) -> bool:
        return (self.status == 404 and self.code in MISSING_CODES) or (
            self.status == 403 and self.code in DENIED_CODES
        )


def identifier(value: object, label: str = "ID") -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", value):
        raise DingTalkError(f"钉钉 {label} 无效")
    return value


def permission_role(node: dict) -> str:
    role = node.get("permissionRole")
    if role not in READ_ROLES | {"NONE"}:
        raise DingTalkError("钉钉未返回有效的用户读取权限")
    return role


class DingTalkClient:
    def __init__(self, settings):
        self.settings = settings
        self.session = requests.Session()
        self._token = ""
        self._expires_at = 0.0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.session.close()

    def _send(self, method: str, path: str, **kwargs) -> dict:
        for attempt in range(3):
            try:
                with self.session.request(
                    method, API_BASE + path, allow_redirects=False,
                    timeout=self.settings.external_request_timeout_seconds, **kwargs,
                ) as response:
                    try:
                        data = response.json()
                    except ValueError:
                        raise DingTalkError("钉钉响应不是有效 JSON", status=response.status_code) from None
                    if not isinstance(data, dict):
                        raise DingTalkError("钉钉响应格式异常", status=response.status_code)
                    if response.status_code == 200 and data.get("success") is not False:
                        return data
                    raw_code = data.get("code")
                    code = raw_code if isinstance(raw_code, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", raw_code) else "unknown"
                    error = DingTalkError(f"钉钉接口返回 HTTP {response.status_code} ({code})",
                                          status=response.status_code, code=code)
                    if response.status_code not in {429, 500, 502, 503, 504} or attempt == 2:
                        raise error
                    retry_after = response.headers.get("Retry-After", "")
                    delay = min(float(retry_after), 10.0) if retry_after.isdecimal() else 0.5 * 2**attempt
            except requests.RequestException:
                if attempt == 2:
                    raise DingTalkError("钉钉连接失败或请求超时") from None
                delay = 0.5 * 2**attempt
            time.sleep(delay)
        raise AssertionError("unreachable")

    def _access_token(self) -> str:
        if self._token and time.monotonic() < self._expires_at:
            return self._token
        data = self._send("POST", "/v1.0/oauth2/accessToken", json={
            "appKey": self.settings.dingtalk_app_key, "appSecret": self.settings.dingtalk_app_secret,
        })
        token, lifetime = data.get("accessToken"), data.get("expireIn")
        if not isinstance(token, str) or not token or type(lifetime) is not int or lifetime <= 0:
            raise DingTalkError("钉钉 accessToken 响应无效")
        self._token = token
        self._expires_at = time.monotonic() + max(1, lifetime - min(60, lifetime / 10))
        return token

    def get(self, path: str, *, operator_id: str, **params) -> dict:
        for attempt in range(2):
            try:
                return self._send("GET", path, params={**params, "operatorId": operator_id},
                                  headers={"x-acs-dingtalk-access-token": self._access_token()})
            except DingTalkError as exc:
                if exc.status != 401 or attempt:
                    raise
                self._token = ""
        raise AssertionError("unreachable")

    def node(self, node_id: str, operator_id: str) -> dict:
        data = self.get(f"/v2.0/wiki/nodes/{quote(identifier(node_id), safe='')}",
                        operator_id=operator_id, withPermissionRole="true")
        node = data.get("node")
        if not isinstance(node, dict) or node.get("nodeId") != node_id:
            raise DingTalkError("钉钉返回的节点 ID 不一致")
        identifier(node.get("workspaceId"), "知识库 ID")
        permission_role(node)
        return node

    def workspace(self, workspace_id: str) -> dict:
        data = self.get(f"/v2.0/wiki/workspaces/{quote(identifier(workspace_id), safe='')}",
                        operator_id=self.settings.dingtalk_operator_union_id, withPermissionRole="true")
        workspace = data.get("workspace")
        if (not isinstance(workspace, dict) or workspace.get("workspaceId") != workspace_id
                or workspace.get("corpId") != self.settings.dingtalk_corp_id):
            raise DingTalkError("钉钉知识库与配置的企业不一致")
        identifier(workspace.get("rootNodeId"), "根节点 ID")
        if permission_role(workspace) not in READ_ROLES:
            raise DingTalkError("钉钉同步账号无权读取知识库")
        return workspace

    def children(self, parent_id: str):
        token = ""
        seen = {""}
        for _ in range(self.settings.dingtalk_max_nodes):
            params = {"parentNodeId": identifier(parent_id), "maxResults": 50, "withPermissionRole": "true"}
            if token:
                params["nextToken"] = token
            data = self.get("/v2.0/wiki/nodes", operator_id=self.settings.dingtalk_operator_union_id, **params)
            nodes = data.get("nodes")
            if not isinstance(nodes, list) or len(nodes) > 50 or any(not isinstance(node, dict) for node in nodes):
                raise DingTalkError("钉钉节点列表格式异常")
            yield from nodes
            token = data.get("nextToken")
            if token in (None, ""):
                return
            if not isinstance(token, str) or token in seen or not nodes:
                raise DingTalkError("钉钉节点分页游标异常，停止本轮同步")
            seen.add(token)
        raise DingTalkError("钉钉节点分页超过安全上限")

    def blocks(self, node_id: str) -> list:
        # 不指定起止位置和 blockType，读取完整的一级块及其内嵌 children。
        data = self.get(f"/v1.0/doc/suites/documents/{quote(identifier(node_id), safe='')}/blocks",
                        operator_id=self.settings.dingtalk_operator_union_id)
        result = data.get("result")
        if data.get("success") is not True or not isinstance(result, dict) or not isinstance(result.get("data"), list):
            raise DingTalkError("钉钉文档正文响应不完整")
        return result["data"]
