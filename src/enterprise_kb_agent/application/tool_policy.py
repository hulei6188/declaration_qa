"""知识搜索工具的显式允许策略。"""

from __future__ import annotations

from typing import Any


KNOWLEDGE_TOOLS = frozenset({"knowledge_search"})


def allowed_tool_names(route_decision: dict[str, Any] | None) -> frozenset[str]:
    """仅对无需澄清的知识咨询开放检索。"""
    decision = route_decision or {}
    if decision.get("domain") == "knowledge" and not decision.get("needs_clarification"):
        return KNOWLEDGE_TOOLS
    return frozenset()


def filter_tool_definitions_for_route(
    definitions: list[dict[str, Any]],
    route_decision: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """只向模型暴露当前领域白名单中的工具。"""
    allowed = allowed_tool_names(route_decision)
    return [item for item in definitions if tool_definition_name(item) in allowed]


def partition_tool_calls(
    calls: list[dict[str, Any]],
    route_decision: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """在执行前再次划分允许和越权调用。"""
    allowed = allowed_tool_names(route_decision)
    accepted, denied = [], []
    for call in calls:
        (accepted if str(call.get("name") or "") in allowed else denied).append(call)
    return accepted, denied


def tool_definition_name(item: dict[str, Any]) -> str:
    function = item.get("function") if isinstance(item.get("function"), dict) else {}
    return str(item.get("name") or function.get("name") or "")
