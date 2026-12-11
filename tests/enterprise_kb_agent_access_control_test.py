from __future__ import annotations

import json

from jose import jwt

from enterprise_kb_agent.api.auth import decode_jwt_context, request_principal
from enterprise_kb_agent.api.schemas import ChatRequest
from enterprise_kb_agent.application.routing import StaticIntentRouter
from enterprise_kb_agent.application.tools import ToolExecutionContext
from enterprise_kb_agent.application.tools.knowledge import KnowledgeSearchInput
from enterprise_kb_agent.application.workflow import GovServiceAgentWorkflow
from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.core.domain import KnowledgeChunk, KnowledgeDocument
from enterprise_kb_agent.indexing.service.documents import process_document_index
from enterprise_kb_agent.rag.access import (
    ACL_DENY_TOKEN,
    AccessPrincipal,
    StaticPrincipalDirectory,
    access_filter,
    chunk_acl_tokens,
    department_tokens,
    merge_principals,
    normalize_acl_tokens,
)
from enterprise_kb_agent.rag.engine.in_memory import InMemoryRAGEngine
from enterprise_kb_agent.rag.retrieval import normalize_request_filter, normalize_retrieval_filter
from enterprise_kb_agent.search.keyword import elasticsearch_chunk_document, elasticsearch_filter_clauses
from enterprise_kb_agent.search.vector.metadata import milvus_filter_expr, milvus_metadata_row

QUERY = "发布流程 审批 要求"

DIRECTORY = {
    1001: {"departments": ["tech/infra/sre"], "groups": ["oncall-payments"]},
    2001: {"departments": ["hr"]},
    3001: {"departments": ["tech/product"]},
}


def knowledge_document(doc_id: str, *, acl_tokens: list[str] | None, **metadata) -> KnowledgeDocument:
    # 默认的 chonkie 策略由入库管道切分；这里直接索引文档，改用引擎内置的父子切分。
    document_metadata = {"chunking_strategy": "parent_child", **metadata}
    if acl_tokens is not None:
        document_metadata["acl_tokens"] = acl_tokens
    return KnowledgeDocument(
        id=doc_id,
        title=f"{doc_id} 发布流程",
        content=f"{doc_id}：发布流程需要经过审批，变更窗口内完成灰度后再全量，要求值班负责人确认。",
        metadata=document_metadata,
    )


def build_engine() -> InMemoryRAGEngine:
    engine = InMemoryRAGEngine()
    for document in (
        knowledge_document("doc-public", acl_tokens=["all"], doc_type="spec", department="tech"),
        knowledge_document("doc-unlabeled", acl_tokens=None),
        knowledge_document("doc-tech", acl_tokens=["dept:tech"], doc_type="spec", department="tech"),
        knowledge_document("doc-sre", acl_tokens=["dept:tech/infra/sre"], doc_type="runbook", department="tech/infra/sre"),
        knowledge_document("doc-hr", acl_tokens=["dept:hr"], doc_type="policy", department="hr"),
        knowledge_document("doc-oncall", acl_tokens=["group:oncall-payments"], doc_type="runbook"),
        knowledge_document("doc-personal", acl_tokens=["user:2001"], doc_type="policy"),
    ):
        engine.index_document(document)
    return engine


def retrieved_doc_ids(engine: InMemoryRAGEngine, principal: AccessPrincipal, **extra_filter) -> set[str]:
    filters = access_filter(extra_filter, principal.tokens())
    result = engine.retrieve(QUERY, filters, top_k=20)
    return {source.chunk.doc_id for source in result.sources}


def test_acl_tokens_are_normalized_and_reserved_tokens_are_dropped():
    assert normalize_acl_tokens([" Dept:Tech/Infra ", "dept:tech/infra", "ALL", "", None, ACL_DENY_TOKEN]) == [
        "dept:tech/infra",
        "all",
    ]
    assert normalize_acl_tokens("group:Oncall") == ["group:oncall"]
    assert chunk_acl_tokens({}) == ["all"]
    assert chunk_acl_tokens({"acl_tokens": ["dept:hr"]}) == ["dept:hr"]


def test_department_tokens_expand_to_ancestors_only():
    assert department_tokens("Tech/Infra/SRE") == ["dept:tech", "dept:tech/infra", "dept:tech/infra/sre"]
    assert department_tokens("") == []


def test_principal_tokens_cover_user_departments_and_groups():
    principal = AccessPrincipal(user_id=1001, departments=("tech/infra/sre",), groups=("oncall-payments",))

    assert principal.tokens() == [
        "all",
        "user:1001",
        "dept:tech",
        "dept:tech/infra",
        "dept:tech/infra/sre",
        "group:oncall-payments",
    ]


def test_retrieval_only_returns_documents_the_principal_may_read():
    engine = build_engine()
    directory = StaticPrincipalDirectory(DIRECTORY)

    assert retrieved_doc_ids(engine, directory.lookup(1001)) == {
        "doc-public",
        "doc-unlabeled",
        "doc-tech",
        "doc-sre",
        "doc-oncall",
    }
    assert retrieved_doc_ids(engine, directory.lookup(2001)) == {
        "doc-public",
        "doc-unlabeled",
        "doc-hr",
        "doc-personal",
    }
    # 上级部门授权对下级可见；授权给下级团队的文档对同一上级部门的其他团队不可见。
    assert retrieved_doc_ids(engine, directory.lookup(3001)) == {"doc-public", "doc-unlabeled", "doc-tech"}
    assert retrieved_doc_ids(engine, AccessPrincipal(user_id=9999)) == {"doc-public", "doc-unlabeled"}


def test_acl_filter_combines_with_organization_metadata_filters():
    engine = build_engine()
    principal = StaticPrincipalDirectory(DIRECTORY).lookup(1001)

    assert retrieved_doc_ids(engine, principal, doc_type="runbook") == {"doc-sre", "doc-oncall"}
    assert retrieved_doc_ids(engine, principal, department="hr") == set()


def test_empty_acl_filter_denies_everything_instead_of_disabling_the_filter():
    engine = build_engine()

    assert normalize_retrieval_filter({"acl_tokens": []}) == {"acl_tokens": [ACL_DENY_TOKEN]}
    assert access_filter({}, [])["acl_tokens"] == [ACL_DENY_TOKEN]
    assert engine.retrieve(QUERY, {"acl_tokens": []}, top_k=20).sources == []


def test_retrieval_cache_is_isolated_between_principals():
    engine = build_engine()
    directory = StaticPrincipalDirectory(DIRECTORY)

    first = engine.retrieve(QUERY, access_filter({}, directory.lookup(2001).tokens()), top_k=20)
    second = engine.retrieve(QUERY, access_filter({}, directory.lookup(3001).tokens()), top_k=20)
    repeated = engine.retrieve(QUERY, access_filter({}, directory.lookup(2001).tokens()), top_k=20)

    assert "doc-hr" in {source.chunk.doc_id for source in first.sources}
    assert not (second.status.get("cache") or {}).get("hit")
    assert "doc-hr" not in {source.chunk.doc_id for source in second.sources}
    assert (repeated.status.get("cache") or {}).get("hit") is True
    assert {source.chunk.doc_id for source in repeated.sources} == {source.chunk.doc_id for source in first.sources}


def test_request_filter_cannot_inject_acl_tokens_or_draft_visibility():
    requested = {"acl_tokens": ["dept:hr"], "doc_status": "draft", "status": "draft", "doc_type": "policy"}

    assert normalize_request_filter(requested) == {"doc_status": "draft", "status": "draft", "doc_type": "policy"}
    assert normalize_request_filter(requested, restrict_visibility=True) == {"doc_type": "policy"}


def test_milvus_row_and_filter_expression_carry_acl_tokens():
    restricted = KnowledgeChunk(
        id="chunk-1",
        doc_id="doc-1",
        parent_id="",
        chunk_type="child",
        title="值班手册",
        content="content",
        metadata={"acl_tokens": ["Dept:Tech/Infra"], "department": "tech/infra", "tags": ["oncall"]},
    )
    oversized = KnowledgeChunk(
        id="chunk-2",
        doc_id="doc-2",
        parent_id="",
        chunk_type="child",
        title="超大元数据",
        content="content",
        metadata={"acl_tokens": ["dept:hr"], "bulky": "x" * (64 * 1024)},
    )

    assert milvus_metadata_row(restricted)["metadata"]["acl_tokens"] == ["dept:tech/infra"]
    oversized_metadata = milvus_metadata_row(oversized)["metadata"]
    assert oversized_metadata["milvus_metadata_truncated"] is True
    assert oversized_metadata["acl_tokens"] == ["dept:hr"]

    expr = milvus_filter_expr(
        {
            "acl_tokens": ["all", 'dept:"x'],
            "doc_type": "runbook",
            "department": ["tech", "tech/infra"],
            "tags": "oncall",
            "doc_status": "published",
        }
    )

    assert expr == (
        'json_contains_any(metadata["acl_tokens"], ["all", "dept:\\"x"])'
        ' and metadata["doc_type"] == "runbook"'
        ' and (metadata["department"] == "tech" or metadata["department"] == "tech/infra")'
        ' and json_contains_any(metadata["tags"], ["oncall"])'
        ' and doc_status == "published"'
    )


def test_elasticsearch_document_and_filter_clauses_carry_acl_tokens():
    chunk = KnowledgeChunk(
        id="chunk-1",
        doc_id="doc-1",
        parent_id="",
        chunk_type="child",
        title="报销制度",
        content="content",
        metadata={"acl_tokens": ["dept:hr", "group:finance"], "space": "HR 制度", "doc_type": "policy", "tags": ["报销", "差旅"]},
    )

    document = elasticsearch_chunk_document(chunk)

    assert document["acl_tokens"] == ["dept:hr", "group:finance"]
    assert document["space"] == "HR 制度"
    assert document["doc_type"] == "policy"
    assert document["tags"] == ["报销", "差旅"]
    assert elasticsearch_chunk_document(
        KnowledgeChunk(id="c", doc_id="d", parent_id="", chunk_type="child", title="t", content="c")
    )["acl_tokens"] == ["all"]

    assert elasticsearch_filter_clauses({"acl_tokens": ["all", "dept:hr"], "doc_type": "policy"}) == [
        {"term": {"chunk_type": "child"}},
        {"terms": {"acl_tokens": ["all", "dept:hr"]}},
        {"term": {"doc_type": "policy"}},
    ]
    assert elasticsearch_filter_clauses({"acl_tokens": []}) == [
        {"term": {"chunk_type": "child"}},
        {"terms": {"acl_tokens": [ACL_DENY_TOKEN]}},
    ]


def test_jwt_department_and_group_claims_become_access_principal():
    settings = GovServiceAgentSettings(_env_file=None, GOV_SERVICE_AGENT_JWT_SECRET="secret")
    token = jwt.encode(
        {"sub": "1001", "user_id": 1001, "departments": ["tech/infra/sre"], "groups": "oncall-payments, release-managers"},
        "secret",
        algorithm="HS256",
    )

    context = decode_jwt_context(token, settings)
    principal = request_principal(context)

    assert principal == AccessPrincipal(
        user_id=1001,
        departments=("tech/infra/sre",),
        groups=("oncall-payments", "release-managers"),
    )
    plain = decode_jwt_context(jwt.encode({"sub": "7", "user_id": 7}, "secret", algorithm="HS256"), settings)
    assert request_principal(plain) is None


def test_merge_principals_never_takes_user_id_from_claims():
    merged = merge_principals(
        2001,
        AccessPrincipal(user_id=1001, groups=("release-managers",)),
        AccessPrincipal(user_id=2001, departments=("hr",)),
    )

    assert merged == AccessPrincipal(user_id=2001, departments=("hr",), groups=("release-managers",))
    assert "user:1001" not in merged.tokens()


def test_static_principal_directory_loads_from_file(tmp_path):
    path = tmp_path / "directory.json"
    path.write_text(json.dumps({"users": {"2001": {"departments": ["hr"], "groups": ["hrbp"]}}}), encoding="utf-8")

    directory = StaticPrincipalDirectory.from_file(path)

    assert directory.lookup(2001) == AccessPrincipal(user_id=2001, departments=("hr",), groups=("hrbp",))
    assert directory.lookup(404) is None


def knowledge_workflow(*, acl_enabled: bool) -> GovServiceAgentWorkflow:
    return GovServiceAgentWorkflow(
        rag_engine=build_engine(),
        intent_router=StaticIntentRouter(
            {"domain": "knowledge", "operation": "consult", "confidence": 1.0, "reason": "access_control_test"}
        ),
        acl_enabled=acl_enabled,
        principal_directory=StaticPrincipalDirectory(DIRECTORY),
    )


def search_doc_ids(workflow: GovServiceAgentWorkflow, request: ChatRequest, **invoke_kwargs) -> tuple[set[str], dict]:
    state = workflow._initial_state(request, **invoke_kwargs)
    result = workflow.execute_knowledge_search(
        KnowledgeSearchInput(queries=[{"text": QUERY}]),
        ToolExecutionContext(user_id=request.user_id, metadata={"state": state}),
    )
    return {source["doc_id"] for source in result["sources"]}, result


def test_knowledge_search_tool_enforces_acl_for_the_authenticated_user():
    workflow = knowledge_workflow(acl_enabled=True)

    hr_docs, hr_result = search_doc_ids(workflow, ChatRequest(query=QUERY, user_id=2001))
    product_docs, _ = search_doc_ids(workflow, ChatRequest(query=QUERY, user_id=3001))

    assert hr_docs == {"doc-public", "doc-unlabeled", "doc-hr", "doc-personal"}
    assert product_docs == {"doc-public", "doc-unlabeled", "doc-tech"}
    assert hr_result["retrieval_filter"]["acl_tokens"] == ["all", "user:2001", "dept:hr"]


def test_knowledge_search_tool_ignores_acl_tokens_supplied_in_the_request_body():
    workflow = knowledge_workflow(acl_enabled=True)

    doc_ids, result = search_doc_ids(
        workflow,
        ChatRequest(
            query=QUERY,
            user_id=3001,
            metadata_filter={"acl_tokens": ["dept:hr", "user:2001"], "doc_status": "draft"},
        ),
    )

    assert doc_ids == {"doc-public", "doc-unlabeled", "doc-tech"}
    assert result["retrieval_filter"]["acl_tokens"] == ["all", "user:3001", "dept:tech", "dept:tech/product"]
    assert "doc_status" not in result["retrieval_filter"]


def test_token_claims_extend_directory_membership_for_the_same_user():
    workflow = knowledge_workflow(acl_enabled=True)

    doc_ids, _ = search_doc_ids(
        workflow,
        ChatRequest(query=QUERY, user_id=3001),
        principal=AccessPrincipal(user_id=3001, groups=("oncall-payments",)),
    )

    assert doc_ids == {"doc-public", "doc-unlabeled", "doc-tech", "doc-oncall"}


def test_acl_disabled_keeps_previous_unfiltered_behavior():
    workflow = knowledge_workflow(acl_enabled=False)

    doc_ids, result = search_doc_ids(workflow, ChatRequest(query=QUERY, user_id=3001))

    assert doc_ids == {
        "doc-public",
        "doc-unlabeled",
        "doc-tech",
        "doc-sre",
        "doc-hr",
        "doc-oncall",
        "doc-personal",
    }
    assert "acl_tokens" not in result["retrieval_filter"]


def test_acl_metadata_survives_the_real_ingestion_pipeline():
    """走真实入库管道（解析、Chonkie 切分、索引），确认上传时声明的权限落到每个片段上。"""
    settings = GovServiceAgentSettings(_env_file=None, GOV_SERVICE_AGENT_ATTACHMENT_INDEXING_ENABLED=False)
    workflow = GovServiceAgentWorkflow(
        rag_engine=InMemoryRAGEngine(),
        intent_router=StaticIntentRouter(
            {"domain": "knowledge", "operation": "consult", "confidence": 1.0, "reason": "access_control_test"}
        ),
        acl_enabled=True,
        principal_directory=StaticPrincipalDirectory(DIRECTORY),
    )
    for document_id, title, acl_tokens in (
        ("kb-salary", "薪酬调整流程", ["Dept:HR"]),
        ("kb-release", "发布流程规范", ["all"]),
    ):
        process_document_index(
            {
                "input_type": "text",
                "document_id": document_id,
                "title": title,
                "content": f"# {title}\n\n## 审批要求\n\n{title}需要经过审批，发布流程按要求执行并留存记录。\n",
                "metadata": {"acl_tokens": acl_tokens, "department": "hr", "doc_type": "policy"},
            },
            workflow=workflow,
            settings=settings,
        )

    salary_children = [
        chunk
        for chunk in workflow.rag_engine._chunks.values()
        if chunk.doc_id == "kb-salary" and chunk.chunk_type == "child"
    ]
    assert salary_children
    assert all(chunk_acl_tokens(chunk.metadata) == ["dept:hr"] for chunk in salary_children)
    assert all(chunk.metadata.get("doc_type") == "policy" for chunk in salary_children)

    hr_docs, _ = search_doc_ids(workflow, ChatRequest(query=QUERY, user_id=2001))
    product_docs, _ = search_doc_ids(workflow, ChatRequest(query=QUERY, user_id=3001))

    assert hr_docs == {"kb-salary", "kb-release"}
    assert product_docs == {"kb-release"}
