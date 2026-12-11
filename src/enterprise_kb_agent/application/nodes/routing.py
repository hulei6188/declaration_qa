"""问答入口的状态校验与意图路由。"""

from __future__ import annotations

from enterprise_kb_agent.application.helpers.events import add_event
from enterprise_kb_agent.application.helpers.text_safety import is_unsafe_query
from enterprise_kb_agent.application.routing import IntentRoute
from enterprise_kb_agent.application.state import GovServiceAgentState
from enterprise_kb_agent.application.tool_policy import allowed_tool_names


class RoutingNodes:
    """在 Agent 运行前区分知识查询、对话和澄清。"""

    def state_gate(self, state: GovServiceAgentState) -> GovServiceAgentState:
        next_state = dict(state)
        query = str(next_state.get("normalized_query") or "")
        if is_unsafe_query(query):
            next_state["refuse_reason"] = "unsafe_or_out_of_scope"
            gate = {"mode": "blocked", "reason": "unsafe_or_out_of_scope"}
        elif not query and not next_state.get("query_image"):
            next_state["refuse_reason"] = "clarification_required"
            gate = {"mode": "blocked", "reason": "empty_request"}
        else:
            gate = {"mode": "route", "reason": "model_routing_required"}
        next_state["workflow_gate"] = gate
        add_event(next_state, "state_gated", gate)
        return next_state

    def intent_route(self, state: GovServiceAgentState) -> GovServiceAgentState:
        next_state = dict(state)
        gate = next_state.get("workflow_gate") or {}
        if gate.get("mode") == "blocked":
            decision = IntentRoute(
                domain="clarification",
                operation="clarify",
                needs_clarification=True,
                clarification_kind="question",
                clarification_question="请说明想查询的制度、流程或具体问题。",
                reason=str(gate.get("reason") or "blocked"),
            ).model_dump()
            decision.update({"source": "state_gate", "router": "state_gate", "latency_ms": 0, "model": ""})
        else:
            decision = dict(self.intent_router.route(next_state))
        if decision.get("domain") == "clarification":
            decision["needs_clarification"] = True
        needs_clarification = bool(decision.get("needs_clarification"))
        domain = "clarification" if needs_clarification else str(decision.get("domain") or "clarification")
        if domain == "unsupported":
            next_state["refuse_reason"] = "unsupported_operation"
        next_state["route_decision"] = decision
        next_state["route"] = domain
        next_state["intent"] = domain
        next_state["sub_intent"] = str(decision.get("operation") or "clarify")
        next_state["routing_clarification_required"] = needs_clarification
        next_state["agent_tool_scope"] = sorted(allowed_tool_names(decision))
        add_event(
            next_state,
            "intent_routed",
            {
                "domain": domain,
                "intended_domain": decision.get("domain"),
                "operation": decision.get("operation"),
                "item_name": decision.get("item_name") or "",
                "requested_channel": decision.get("requested_channel") or "unspecified",
                "confidence": float(decision.get("confidence") or 0.0),
                "needs_clarification": needs_clarification,
                "clarification_kind": decision.get("clarification_kind") or "none",
                "tool_scope": list(next_state["agent_tool_scope"]),
                "router": decision.get("router") or "",
                "latency_ms": int(decision.get("latency_ms") or 0),
            },
        )
        return next_state
