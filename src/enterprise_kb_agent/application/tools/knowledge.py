"""知识检索工具；Agent 规划查询，服务端控制执行边界。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

from enterprise_kb_agent.application.tools.registry import ToolExecutionContext, ToolExecutionResult
from enterprise_kb_agent.application.helpers.text_safety import mask_sensitive_text


KnowledgeSearchModality = Literal["auto", "image_and_text", "text_only"]
MAX_KNOWLEDGE_CALLS_PER_ITERATION = 6
KNOWLEDGE_TOOL_REGISTRY_VERSION = "knowledge-single-query-v2"


def normalize_knowledge_search_modality(value: Any) -> str:
    """归一化 Agent 请求的图文检索模式；未知值安全回退到 auto。"""
    normalized = str(value or "auto").strip().lower()
    return normalized if normalized in get_args(KnowledgeSearchModality) else "auto"


class KnowledgeSearchInput(BaseModel):
    """一次工具调用检索一个知识问题，可信上下文由服务端注入。"""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=2,
        max_length=300,
        description=(
            "完整、独立、无指代歧义的知识检索表达，依据用户问题、对话和上传图片生成。"
        ),
    )
    strategy: Literal["keyword", "semantic", "hybrid"] = Field(
        default="hybrid",
        description=(
            "检索偏好：keyword 偏重精确名称和组织术语；semantic 偏重语义表达；"
            "hybrid 使用默认混合检索。执行器始终保留双通道降级能力。"
        ),
    )

    modality: KnowledgeSearchModality = Field(
        default="auto",
        description=(
            "本次调用的检索模式。默认 auto，由服务端判断是否需要原图。"
            "依赖图片布局、连线或位置时选 image_and_text，文字足够时选 text_only。"
            "服务端独立判断是否检索 OCR 文本，纯图片或明确看图的问题会保留原图检索。"
        ),
    )

    @field_validator("query", mode="before")
    @classmethod
    def normalize_query(cls, value: Any) -> Any:
        return " ".join(value.split()) if isinstance(value, str) else value


class KnowledgeSearchTool:
    """调用现有混合 RAG 的受控工具包装器。"""

    name = "knowledge_search"
    description = (
        "检索一个企业知识问题，并返回当前用户有权访问的引用来源。"
        "复合问题按证据需求拆分为多次调用；相互独立的查询可以在同一轮发起。"
    )
    input_model = KnowledgeSearchInput

    def __init__(self, search: Callable[[KnowledgeSearchInput, ToolExecutionContext], dict[str, Any]]) -> None:
        self.search = search

    def execute(self, arguments: BaseModel, context: ToolExecutionContext) -> ToolExecutionResult:
        request = KnowledgeSearchInput.model_validate(arguments)
        result = self.search(request, context)
        data = {
            **result,
            "requested_query": {
                "text": mask_sensitive_text(request.query),
                "strategy": request.strategy,
            },
            "rerank_query": mask_sensitive_text(request.query),
            "query_isolation": "single_tool_call",
            "source_type": "knowledge_rag",
        }
        return ToolExecutionResult(
            tool_name=self.name,
            call_id=self.name,
            ok=bool(data.get("sources")),
            status="success" if data.get("sources") else "not_found",
            data=data,
        )
