from pathlib import Path

import pytest
from pydantic import ValidationError

from enterprise_kb_agent.api.schemas import ChatRequest
from enterprise_kb_agent.application.agent import AgentDecision
from enterprise_kb_agent.application.routing import StaticIntentRouter
from enterprise_kb_agent.application.workflow import GovServiceAgentWorkflow as Workflow
from enterprise_kb_agent.core.domain import KnowledgeDocument
from enterprise_kb_agent.rag.engine.seed import build_seed_rag_engine
from enterprise_kb_agent.rag.router import parse_json_object


def GovServiceAgentWorkflow(**kwargs):
    kwargs.setdefault(
        "intent_router",
        StaticIntentRouter(
            {
                "domain": "knowledge",
                "operation": "consult",
                "confidence": 1.0,
                "reason": "workflow_test",
            }
        ),
    )
    return Workflow(**kwargs)


class KnowledgeScriptAgent:
    def decide(self, state, tool_definitions):
        if state.get("tool_results"):
            return AgentDecision("finish", final_answer="发布前需要完成代码评审。[证据1]")
        assert {item["function"]["name"] for item in tool_definitions} == {"knowledge_search"}
        return AgentDecision(
            "tools",
            [{
                "id": "kb-search",
                "name": "knowledge_search",
                "arguments": {"query": "发布前完成代码评审"},
            }],
        )


def release_workflow():
    engine = build_seed_rag_engine(include_seed=False)
    engine.index_document(KnowledgeDocument(
        id="internal-release",
        title="发布流程与代码评审",
        content="发布前必须完成代码评审，然后运行自动化检查。",
        metadata={"chunking_strategy": "parent_child"},  # 内存测试直接入库，不经过文档解析流水线。
        region_code="340000",
        policy_version="2025",
    ))
    return GovServiceAgentWorkflow(rag_engine=engine, agent=KnowledgeScriptAgent())


def test_chat_routes_have_no_ticket_selection_endpoint():
    routes = Path("src/enterprise_kb_agent/api/server/routes/chat.py").read_text(encoding="utf-8")

    assert '"/api/declaration-qa/chat"' in routes
    assert '"/api/declaration-qa/chat/stream"' in routes
    assert '"/api/declaration-qa/chat/confirm/stream"' not in routes
    assert "/tickets" not in routes


def test_chat_request_rejects_legacy_bound_ticket_fields():
    with pytest.raises(ValidationError):
        ChatRequest(query="我的申请进度", apply_id="A1001")
    with pytest.raises(ValidationError):
        ChatRequest(query="我的申请进度", apply_context={"apply_id": "A1001"})


def test_agentic_workflow_records_knowledge_evidence():
    workflow = release_workflow()
    response = workflow.invoke(ChatRequest(query="发布前完成哪些代码评审？"))

    assert response.route == "knowledge"
    assert response.rag_status["requested_modality"] == "auto"
    assert response.rag_status["effective_modality"] == "text_only"
    assert response.rag_status["query_modalities"] == ["text"]
    assert [result["tool_name"] for result in response.tool_results] == ["knowledge_search"]
    assert "代码评审" in response.answer
    audit = workflow.audit_store.get(response.audit_id)
    assert audit["evidence_registry"]["knowledge"][0]["evidence_id"] == "证据1"
    assert not audit["evidence_registry"]["business"]


def test_stream_done_event_contains_knowledge_result():
    events = list(release_workflow().stream(ChatRequest(query="发布前的代码评审要求是什么？")))
    executed = [event["data"]["tool_name"] for event in events if event["event"] == "tool_executed"]
    assert executed == ["knowledge_search"]
    done = next(event for event in events if event["event"] == "done")
    assert done["data"]["audit_id"]
    assert done["data"]["route"] == "knowledge"


def test_agentic_schema_and_migration_define_complete_application_history():
    schema = Path("sql/postgresql/declaration_qa_postgresql_all.sql").read_text(encoding="utf-8")

    for token in ["item_code", "sequence_no", "from_status", "occurred_at", "source_event_id"]:
        assert token in schema
    for token in ["agent_plan", "agent_query_plan", "agent_answer_provider", "tool_results", "agent_selected_application_id"]:
        assert token in schema


def test_parse_json_object_accepts_fenced_model_output():
    assert parse_json_object('```json\n{"route":"business_query"}\n```') == {"route": "business_query"}
