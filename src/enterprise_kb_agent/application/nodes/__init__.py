"""GovServiceAgentWorkflow 使用的节点集合。"""

from __future__ import annotations

from enterprise_kb_agent.application.nodes.agent_runtime import AgentRuntimeNodes
from enterprise_kb_agent.application.nodes.preprocessing import PreprocessingNodes
from enterprise_kb_agent.application.nodes.response import ResponseNodes
from enterprise_kb_agent.application.nodes.retrieval import RetrievalNodes
from enterprise_kb_agent.application.nodes.routing import RoutingNodes


class ApplicationNodes(
    PreprocessingNodes,
    AgentRuntimeNodes,
    RetrievalNodes,
    RoutingNodes,
    ResponseNodes,
):
    """GovServiceAgentWorkflow 使用的全部 LangGraph 节点方法。"""
