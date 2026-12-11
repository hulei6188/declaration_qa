"""检索过滤条件、元数据清洗和链路辅助函数。"""

from __future__ import annotations

from datetime import date
from typing import Any

from enterprise_kb_agent.rag.access import ACL_DENY_TOKEN, ACL_FILTER_KEY, normalize_acl_tokens

KNOWLEDGE_RETRIEVAL_CHAIN = "knowledge_retrieval"

# 企业内部知识库的组织维度：知识空间、归属部门、文档类型、负责人、标签。
ORGANIZATION_FILTER_KEYS = ("space", "department", "doc_type", "owner", "tags")
# 只能由服务端注入的过滤键；请求体里出现一律丢弃。
RESERVED_FILTER_KEYS = frozenset({ACL_FILTER_KEY})
# 决定草稿、未发布版本可见性的过滤键；开启访问控制后不接受请求方指定。
VISIBILITY_FILTER_KEYS = frozenset({"status", "doc_status"})

SUPPORTED_FILTER_KEYS = {
    ACL_FILTER_KEY,
    *ORGANIZATION_FILTER_KEYS,
    "doc_id",
    "region_code",
    "region_key",
    "policy_version",
    "source_version",
    "catalog_name",
    "catalog_subitem_name",
    "item_code",
    "item_name",
    "item_type",
    "ssqd_code",
    "ssqd_id",
    "theme_code",
    "service_object",
    "doc_status",
    "audit_node",
    "as_of",
    "rollout_key",
    "status",
}

REMOVED_METADATA_KEYS = {
    "biz_type",
    "source_type",
    "material_code",
    "reject_code",
    "theme_name",
    "主题分类",
    "主题名称",
}

REQUIRED_METADATA_BY_CHAIN = {
    KNOWLEDGE_RETRIEVAL_CHAIN: [],
}


def normalize_retrieval_filter(filters: dict[str, Any] | None) -> dict[str, Any]:
    """标准化外部传入的检索过滤条件。"""
    normalized: dict[str, Any] = {}
    for raw_key, raw_value in (filters or {}).items():
        key = str(raw_key)
        if key not in SUPPORTED_FILTER_KEYS:
            continue
        if key == ACL_FILTER_KEY:
            # 只要带了 ACL 键就必须生效：空列表不能被当成“无过滤”，否则会退化为全量可见。
            normalized[key] = normalize_acl_tokens(raw_value) or [ACL_DENY_TOKEN]
            continue
        value = normalize_filter_value(raw_value)
        if value in ("", [], None):
            continue
        normalized[key] = value
    return normalized


def normalize_request_filter(filters: dict[str, Any] | None, *, restrict_visibility: bool = False) -> dict[str, Any]:
    """标准化请求方传入的过滤条件，丢弃只能由服务端决定的键。

    ``restrict_visibility`` 为真时同时丢弃 ``status`` / ``doc_status``，
    避免普通用户通过过滤条件读取尚未发布的草稿。
    """
    blocked = RESERVED_FILTER_KEYS | (VISIBILITY_FILTER_KEYS if restrict_visibility else frozenset())
    return {
        key: value
        for key, value in normalize_retrieval_filter(filters).items()
        if key not in blocked
    }


def published_visibility_filter(filters: dict[str, Any] | None) -> dict[str, Any]:
    """返回检索实际执行时使用的可见性过滤条件。

    普通问答默认只召回已发布知识。后台 ETL 可以把文档先写成
    ``indexing`` 或 ``draft`` 状态，直到最终发布前都不会被默认问答命中。
    调试或管理接口如果显式传入 ``status`` / ``doc_status``，则尊重调用方。
    """
    normalized = normalize_retrieval_filter(filters)
    if "status" not in normalized and "doc_status" not in normalized:
        normalized["doc_status"] = "published"
    return normalized


def normalize_filter_value(value: Any) -> Any:
    """标准化单个检索过滤值。"""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, list):
        return [normalize_filter_value(item) for item in value if normalize_filter_value(item) not in ("", None)]
    return value


def sanitize_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """移除不应参与知识检索的元数据字段。"""
    return {
        str(key): value
        for key, value in (metadata or {}).items()
        if str(key) not in REMOVED_METADATA_KEYS
    }


def metadata_coverage(filters: dict[str, Any], *, chain: str) -> dict[str, Any]:
    """计算检索链路所需元数据的覆盖情况。"""
    required = REQUIRED_METADATA_BY_CHAIN.get(chain, REQUIRED_METADATA_BY_CHAIN[KNOWLEDGE_RETRIEVAL_CHAIN])
    present = [key for key in required if bool(filters.get(key))]
    missing = [key for key in required if not filters.get(key)]
    coverage = 1.0 if not required else round(len(present) / len(required), 4)
    return {
        "required": required,
        "present": present,
        "missing": missing,
        "coverage": coverage,
    }
