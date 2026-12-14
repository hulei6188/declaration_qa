"""知识库文档级访问控制：ACL token 归一化、访问主体和可信过滤条件。

模型说明：
- 文档在元数据 ``acl_tokens`` 中声明允许访问的 token，例如 ``all``（全员）、
  ``dept:tech/infra``（部门及其下级）、``group:oncall-payments``（用户组）、``user:1024``（个人）。
- 访问主体由服务端根据认证身份展开为 token 集合；部门按路径逐级展开，
  因此授权给上级部门的文档对下级部门成员可见，反之不成立。
- 文档 token 与主体 token 有交集即可访问。过滤条件在召回前下推到向量库和关键词索引，
  不依赖召回后的二次过滤。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

ACL_FILTER_KEY = "acl_tokens"
ACL_PUBLIC_TOKEN = "all"
# 永远不会出现在文档上的哨兵值：主体没有任何 token 时用它保证过滤条件仍然生效（拒绝全部）。
ACL_DENY_TOKEN = "__deny__"
# 文档拒绝标记与空主体过滤哨兵不同，避免两者相交。主体归一化仍拒绝所有内部 token。
ACL_DENY_ALL_TOKEN = "__deny_all__"
ACL_TOKEN_MAX_LENGTH = 120


def normalize_acl_token(value: Any) -> str:
    """归一化单个 token：去空白、转小写；内部保留字（双下划线前缀）一律丢弃。"""
    token = "".join(str(value or "").split()).lower()
    if not token or token.startswith("__") or len(token) > ACL_TOKEN_MAX_LENGTH:
        return ""
    return token


def normalize_acl_tokens(value: Any) -> list[str]:
    """把任意输入归一化为去重后的 token 列表。"""
    if value is None:
        return []
    items = value if isinstance(value, (list, tuple, set, frozenset)) else [value]
    output: list[str] = []
    for item in items:
        token = normalize_acl_token(item)
        if token and token not in output:
            output.append(token)
    return output


def chunk_acl_tokens(metadata: dict[str, Any] | None) -> list[str]:
    """返回片段写入索引时使用的 ACL token；未声明权限的文档默认全员可见。"""
    value = (metadata or {}).get(ACL_FILTER_KEY)
    items = value if isinstance(value, (list, tuple, set, frozenset)) else [value]
    if ACL_DENY_ALL_TOKEN in items:
        return [ACL_DENY_ALL_TOKEN]
    return normalize_acl_tokens(value) or [ACL_PUBLIC_TOKEN]


def department_tokens(department: Any) -> list[str]:
    """把部门路径展开为自身及全部上级部门的 token。"""
    parts = [part for part in (normalize_acl_token(item) for item in str(department or "").split("/")) if part]
    return [f"dept:{'/'.join(parts[: index + 1])}" for index in range(len(parts))]


@dataclass(frozen=True)
class AccessPrincipal:
    """一次请求的访问主体。"""

    user_id: int | None = None
    departments: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()

    def tokens(self) -> list[str]:
        """展开为可与文档 ACL 求交集的 token 集合。"""
        tokens = [ACL_PUBLIC_TOKEN]
        if self.user_id:
            tokens.append(f"user:{int(self.user_id)}")
        for department in self.departments:
            tokens.extend(department_tokens(department))
        for group in self.groups:
            name = normalize_acl_token(group)
            if name:
                tokens.append(f"group:{name}")
        return normalize_acl_tokens(tokens)


class PrincipalDirectory(Protocol):
    """用户到部门、用户组的目录查询协议；生产环境由 SSO 或 HR 系统同步实现。"""

    def lookup(self, user_id: int) -> AccessPrincipal | None:
        """返回用户的访问主体，未知用户返回 None。"""


class StaticPrincipalDirectory:
    """基于静态映射的目录实现，用于本地开发、评测和测试。"""

    def __init__(self, entries: dict[Any, dict[str, Any]] | None = None) -> None:
        self._entries: dict[int, AccessPrincipal] = {}
        for raw_user_id, entry in (entries or {}).items():
            user_id = int(raw_user_id)
            self._entries[user_id] = AccessPrincipal(
                user_id=user_id,
                departments=string_tuple((entry or {}).get("departments")),
                groups=string_tuple((entry or {}).get("groups")),
            )

    @classmethod
    def from_file(cls, path: str | Path) -> "StaticPrincipalDirectory":
        """从 JSON 文件加载：``{"users": {"1001": {"departments": [...], "groups": [...]}}}``。"""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        users = payload.get("users") if isinstance(payload, dict) and "users" in payload else payload
        if not isinstance(users, dict):
            raise ValueError("ACL directory file must contain an object of users")
        return cls(users)

    def lookup(self, user_id: int) -> AccessPrincipal | None:
        return self._entries.get(int(user_id))


def string_tuple(value: Any) -> tuple[str, ...]:
    """把字符串或列表统一为去空白的字符串元组。"""
    if value is None:
        return ()
    items = value if isinstance(value, (list, tuple, set, frozenset)) else [value]
    return tuple(str(item).strip() for item in items if str(item or "").strip())


def merge_principals(user_id: int | None, *principals: AccessPrincipal | None) -> AccessPrincipal:
    """合并令牌声明和目录查询得到的主体；user_id 只取服务端已认证的值。"""
    departments: list[str] = []
    groups: list[str] = []
    for principal in principals:
        if principal is None:
            continue
        departments.extend(item for item in principal.departments if item not in departments)
        groups.extend(item for item in principal.groups if item not in groups)
    return AccessPrincipal(user_id=user_id, departments=tuple(departments), groups=tuple(groups))


def access_filter(filters: dict[str, Any] | None, tokens: Any) -> dict[str, Any]:
    """在检索过滤条件上追加访问主体的 ACL token；主体没有 token 时拒绝全部。"""
    return {**(filters or {}), ACL_FILTER_KEY: normalize_acl_tokens(tokens) or [ACL_DENY_TOKEN]}
