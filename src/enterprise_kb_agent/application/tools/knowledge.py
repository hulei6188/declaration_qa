"""知识检索工具；Agent 规划查询，服务端控制执行边界。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from enterprise_kb_agent.application.tools.registry import ToolExecutionContext, ToolExecutionResult
from enterprise_kb_agent.application.helpers.text_safety import mask_sensitive_text


class KnowledgeSubQuery(BaseModel):
    """Agent 针对一个原子知识问题规划的检索表达。"""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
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
    @field_validator("text")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        return " ".join(str(value or "").split())


class KnowledgeSearchInput(BaseModel):
    """模型规划知识查询，可信上下文由服务端注入。"""

    model_config = ConfigDict(extra="forbid")

    queries: list[KnowledgeSubQuery] = Field(
        min_length=1,
        max_length=6,
        description=(
            "按用户问题规划原子知识查询。简单问题生成一路，复合问题按不同事实拆分。"
        ),
    )

class KnowledgeSearchTool:
    """调用现有混合 RAG 的受控工具包装器。"""

    name = "knowledge_search"
    description = (
        "检索企业知识库中的制度、操作手册、工程规范和业务口径，并返回当前用户有权访问的引用来源。"
    )
    input_model = KnowledgeSearchInput

    def __init__(self, search: Callable[[KnowledgeSearchInput, ToolExecutionContext], dict[str, Any]]) -> None:
        self.search = search

    def execute(self, arguments: BaseModel, context: ToolExecutionContext) -> ToolExecutionResult:
        request = KnowledgeSearchInput.model_validate(arguments)
        result = self.search(request, context)
        data = {
            **result,
            "requested_queries": [
                {**query.model_dump(), "text": mask_sensitive_text(query.text)}
                for query in request.queries
            ],
            "rerank_query": "\n".join(mask_sensitive_text(query.text) for query in request.queries),
            "query_isolation": "agent_planned_queries",
            "source_type": "knowledge_rag",
        }
        return ToolExecutionResult(
            tool_name=self.name,
            call_id=self.name,
            ok=bool(data.get("sources")),
            status="success" if data.get("sources") else "not_found",
            data=data,
        )
