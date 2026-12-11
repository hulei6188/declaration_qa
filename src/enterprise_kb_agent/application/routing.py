"""结构化意图路由器。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from enterprise_kb_agent.observability.langfuse import invoke_with_langfuse


RouteDomain = Literal["knowledge", "conversation", "clarification", "unsupported"]
RouteOperation = Literal["consult", "chat", "clarify", "decline"]

class IntentRoute(BaseModel):
    """一级领域路由的稳定输出契约。"""

    model_config = ConfigDict(extra="forbid")

    domain: RouteDomain
    operation: RouteOperation
    item_name: str = Field(default="", max_length=160)
    requested_channel: Literal["online", "offline", "unspecified"] = "unspecified"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_clarification: bool = False
    clarification_kind: Literal["none", "item_name", "service_channel", "target", "question"] = "none"
    clarification_question: str = Field(default="", max_length=240)
    reason: str = Field(default="", max_length=240)


class IntentRouter(Protocol):
    """工作流使用的路由器协议。"""

    name: str

    def route(self, state: dict[str, Any]) -> dict[str, Any]:
        """返回可写入工作流状态的结构化路由结果。"""


ROUTER_SYSTEM_PROMPT = """你是企业知识库智能体的意图路由器。根据当前问题和必要的对话上下文输出 IntentRoute。

- knowledge / consult：咨询企业制度、工程规范、财务或人力流程、操作手册、产品和数据口径。咨询如何完成某项操作也属于此类。
- conversation / chat：寒暄、身份介绍等无需查证企业事实的普通对话。核对上一轮的企业知识答案仍属于 knowledge。
- clarification / clarify：缺少回答所需的主题、系统或其他必要信息。将 needs_clarification 设为 true，并在 clarification_question 写出一个简短问题。
- unsupported / decline：要求代为审批、预约、提交或修改记录，或者查询个人实时业务状态。
confidence 表示分类把握。item_name 可记录明确提到的主题；requested_channel 保持 unspecified。不要猜测用户未提供的信息。"""


class StructuredIntentRouter:
    """通过模型原生结构化 Tool Call 执行一级路由。"""

    name = "structured_model_router"

    def __init__(self, model: Any | None) -> None:
        self.model = model

    def route(self, state: dict[str, Any]) -> dict[str, Any]:
        if self.model is None:
            return router_unavailable_decision("router_model_unavailable")
        from langchain_core.messages import HumanMessage, SystemMessage

        recent_messages = []
        for message in reversed(state.get("agent_messages") or []):
            if not isinstance(message, dict) or message.get("role") not in {"user", "assistant"}:
                continue
            content = str(message.get("content") or "").strip()
            if content:
                recent_messages.append({"role": message["role"], "content": content[:500]})
            if len(recent_messages) >= 6:
                break
        recent_messages.reverse()
        payload = {
            "query": str(state.get("normalized_query") or state.get("query") or ""),
            "has_query_image": bool(state.get("query_image")),
            "query_image_ocr_text": str(state.get("query_image_ocr_text") or "")[:2000],
            "recent_conversation": recent_messages,
        }
        started_at = perf_counter()
        try:
            bound = self.model.bind_tools([IntentRoute], tool_choice="IntentRoute")
            response = invoke_with_langfuse(
                bound,
                [
                    SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                    HumanMessage(content=json.dumps(payload, ensure_ascii=False, default=str)),
                ],
                state,
                run_name="intent.route",
            )
            calls = list(getattr(response, "tool_calls", None) or [])
            if not calls:
                return router_unavailable_decision("router_missing_structured_output")
            decision = IntentRoute.model_validate(dict(calls[0].get("args") or {})).model_dump()
            decision.update(
                {
                    "source": "model",
                    "router": self.name,
                    "latency_ms": max(0, round((perf_counter() - started_at) * 1000)),
                    "model": str(
                        (getattr(response, "response_metadata", None) or {}).get("model_name")
                        or getattr(self.model, "model_name", "")
                        or getattr(self.model, "model", "")
                    ),
                }
            )
            return decision
        except Exception as exc:
            return router_unavailable_decision(f"router_error:{type(exc).__name__}")


@dataclass
class StaticIntentRouter:
    """测试和受控调用使用的静态结构化路由器。"""

    decision: dict[str, Any]
    name: str = "static_router"

    def route(self, state: dict[str, Any]) -> dict[str, Any]:
        return {
            **IntentRoute.model_validate(self.decision).model_dump(),
            "source": "static",
            "router": self.name,
            "latency_ms": 0,
            "model": "",
        }


def router_unavailable_decision(reason: str) -> dict[str, Any]:
    """路由模型不可用时安全停在澄清态，不向 Agent 暴露工具。"""
    return {
        **IntentRoute(
            domain="clarification",
            operation="clarify",
            confidence=0.0,
            needs_clarification=True,
            clarification_kind="question",
            clarification_question="暂时无法判断你想查询的内容，请说明具体制度、流程或问题。",
            reason=reason,
        ).model_dump(),
        "source": "guardrail",
        "router": "safe_fallback",
        "latency_ms": 0,
        "model": "",
    }
