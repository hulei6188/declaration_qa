from enterprise_kb_agent.api.schemas import ChatRequest
from enterprise_kb_agent.application.agent import AgentDecision
from enterprise_kb_agent.application.prompts import build_agent_system_prompt
from enterprise_kb_agent.application.routing import StaticIntentRouter
from enterprise_kb_agent.application.tool_policy import allowed_tool_names, partition_tool_calls
from enterprise_kb_agent.application.workflow import GovServiceAgentWorkflow


def test_knowledge_route_exposes_only_knowledge_search():
    decision = {"domain": "knowledge", "operation": "consult"}
    assert allowed_tool_names(decision) == {"knowledge_search"}
    assert not allowed_tool_names({**decision, "needs_clarification": True})
    for domain in ("conversation", "clarification", "unsupported", "appointment"):
        assert not allowed_tool_names({"domain": domain})

    search = {"name": "knowledge_search"}
    retired = {"name": "appointment_book"}
    assert partition_tool_calls([retired, search], decision) == ([search], [retired])


def test_only_knowledge_prompt_requests_a_tool():
    knowledge = build_agent_system_prompt({"route_decision": {"domain": "knowledge"}})
    conversation = build_agent_system_prompt({"route_decision": {"domain": "conversation"}})
    assert "knowledge_search" in knowledge
    assert "knowledge_search" not in conversation
    assert "appointment_book" not in knowledge


def test_unsupported_operation_stops_before_agent_planning():
    class UnexpectedAgent:
        def decide(self, state, definitions):
            raise AssertionError("The unsupported request reached the agent")

    workflow = GovServiceAgentWorkflow(
        intent_router=StaticIntentRouter({"domain": "unsupported", "operation": "decline"}),
        agent=UnexpectedAgent(),
    )
    response = workflow.invoke(ChatRequest(query="帮我提交报销单"))
    assert response.refuse_reason == "unsupported_operation"
    assert response.refused
    assert not response.tool_results


def test_agent_declines_a_tool_outside_its_registry():
    class UnexpectedToolAgent:
        def decide(self, state, definitions):
            assert {item["function"]["name"] for item in definitions} == {"knowledge_search"}
            return AgentDecision("tools", [{"id": "old", "name": "application_submit", "arguments": {}}])

    workflow = GovServiceAgentWorkflow(
        intent_router=StaticIntentRouter({"domain": "knowledge", "operation": "consult"}),
        agent=UnexpectedToolAgent(),
    )
    response = workflow.invoke(ChatRequest(query="报销制度是什么"))
    assert not response.tool_results
    assert any(event["event"] == "tool_policy_denied" for event in response.events)
