from jose import jwt
from fastapi.testclient import TestClient

from enterprise_kb_agent.api.auth import apply_chat_auth, decode_jwt_context
from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.core.domain import KnowledgeDocument
from enterprise_kb_agent.rag.evidence import decide_evidence
from enterprise_kb_agent.indexing.service.metadata import extract_document_metadata
from enterprise_kb_agent.rag.engine.chunking import split_document
from enterprise_kb_agent.rag.engine.in_memory import InMemoryRAGEngine
from enterprise_kb_agent.core.runtime import production_readiness_errors
from enterprise_kb_agent.api.schemas import ChatRequest
from enterprise_kb_agent.api.server.app import create_app
from enterprise_kb_agent.api.server import knowledge_admin, runtime
from enterprise_kb_agent.api.server.routes import knowledge
from enterprise_kb_agent.indexing.jobs import InMemoryIndexJobStore
from enterprise_kb_agent.indexing.sync.events import DocumentChange
from enterprise_kb_agent.application.workflow import GovServiceAgentWorkflow


def test_production_mode_reports_missing_real_dependencies():
    settings = GovServiceAgentSettings(_env_file=None, GOV_SERVICE_AGENT_ENV="production")

    errors = production_readiness_errors(settings)

    assert "GOV_SERVICE_AGENT_DATABASE_URL is required in production" in errors
    assert "GOV_SERVICE_AGENT_REDIS_URL is required in production" in errors
    assert "GOV_SERVICE_AGENT_VECTOR_BACKEND=milvus is required in production" in errors
    assert "GOV_SERVICE_AGENT_LLM_PROVIDER must use a real chat model in production" in errors
    assert "GOV_SERVICE_AGENT_EMBEDDING_PROVIDER must use a real embedding model in production" in errors
    assert "GOV_SERVICE_AGENT_ROCKETMQ_ENDPOINTS is required in production" in errors
    assert "GOV_SERVICE_AGENT_SEED_KNOWLEDGE=false is required in production" in errors


def test_jwt_context_overrides_request_body_user_id():
    settings = GovServiceAgentSettings(_env_file=None, GOV_SERVICE_AGENT_AUTH_REQUIRED=True, GOV_SERVICE_AGENT_JWT_SECRET="secret")
    token = jwt.encode({"sub": "7", "user_id": 7, "scope": "declaration:qa"}, "secret", algorithm="HS256")
    context = decode_jwt_context(token, settings)

    request = apply_chat_auth(ChatRequest(query="办理居住证需要哪些材料", user_id=1), context, settings)

    assert request.user_id == 7


def test_knowledge_write_routes_require_source_events():
    paths = create_app().openapi()["paths"]
    assert "/api/declaration-qa/knowledge/upload" not in paths
    assert "post" not in paths["/api/declaration-qa/knowledge/documents"]
    assert "/api/declaration-qa/knowledge/documents/{document_id}/versions" not in paths
    assert "202" in paths["/api/declaration-qa/knowledge/sync/events"]["post"]["responses"]


def test_source_identity_is_stable_across_updates_and_delete():
    event = DocumentChange(source="wiki", external_id="guide", revision=1, operation="upsert",
                           title="指南", content="测试内容", metadata={"acl_tokens": ["all"]})
    deleted = DocumentChange(source="wiki", external_id="guide", revision=2, operation="delete")
    assert event.document_id == deleted.document_id
    assert event.job_id != deleted.job_id
    assert event.document_id != event.model_copy(update={"source": "git"}).document_id


def test_document_metadata_extractor_reads_real_government_document_fields():
    content = """
# 涉外收养登记流程文档

- region_key: 340000000000
- region_name: 安徽省
- source_version: ahzwfw-2026-06-15
- official_source_url: https://www.ahzwfw.gov.cn/bog-bsdt/static/workProcess.html?ssqdId=abc123&ssqdCode=113400000000001234&typeSipe=nameSkip

## 基本信息

| 字段 | 内容 |
| --- | --- |
| theme_code | A12 |
| catalog_name | 涉外收养登记 |
| catalog_subitem_name | 无 |
| item_name | 涉外收养登记 |
| item_code | 113400000000009999 |
| item_type | 行政确认 |
| service_object | 自然人 |
| agency_name | 安徽省民政厅 |

## 申请材料
居民户口簿、身份证件、收养登记申请书。
"""

    metadata = extract_document_metadata(content, title="涉外收养登记流程文档")

    assert metadata["region_key"] == "340000000000"
    assert metadata["region_name"] == "安徽省"
    assert metadata["catalog_name"] == "涉外收养登记"
    assert metadata["catalog_subitem_name"] == "无"
    assert metadata["item_code"] == "113400000000009999"
    assert metadata["item_name"] == "涉外收养登记"
    assert metadata["item_type"] == "行政确认"
    assert metadata["theme_code"] == "A12"
    assert "theme_name" not in metadata
    assert metadata["service_object"] == "自然人"
    assert metadata["source_version"] == "ahzwfw-2026-06-15"
    assert metadata["official_source_url"].startswith("https://www.ahzwfw.gov.cn/")
    assert metadata["ssqd_code"] == "113400000000001234"
    assert metadata["ssqd_id"] == "abc123"


def test_reindex_and_delete_document_endpoints_enqueue_jobs(monkeypatch):
    jobs = InMemoryIndexJobStore()
    monkeypatch.setattr(knowledge, "require_index_store", lambda: jobs)
    monkeypatch.setattr(knowledge, "index_job_store", jobs)
    client = TestClient(create_app())
    reindex = client.post("/api/declaration-qa/knowledge/reindex").json()
    delete = client.delete("/api/declaration-qa/knowledge/documents/doc-guide").json()
    assert jobs.get_index_job(reindex["job_id"])["job_type"] == "knowledge_base_reindex"
    assert jobs.get_index_job(delete["job_id"])["job_type"] == "document_delete"
    assert jobs.get_index_job(delete["job_id"])["status"] == "pending"


def test_knowledge_management_version_rollout_compare_and_rollback(monkeypatch):
    jobs = InMemoryIndexJobStore()
    monkeypatch.setattr(knowledge, "require_index_store", lambda: jobs)
    workflow = GovServiceAgentWorkflow(rag_engine=InMemoryRAGEngine())
    monkeypatch.setattr(knowledge_admin, "workflow", workflow)
    for uid, content, version, status in [
        ("old", "旧版要求提交身份证件。", 1, "published"), ("new", "新版要求提交身份证件和居住证明。", 2, "draft"),
    ]:
        workflow.rag_engine.index_document(KnowledgeDocument(
            id=uid, title="版本管理测试指南", content=content, version_group_uid="old", version_no=version, status=status,
        ))
    client = TestClient(create_app())
    path = "/api/declaration-qa/knowledge/documents"
    assert [doc["document_id"] for doc in client.get(path, params={"status": "published"}).json()] == ["old"]
    compare = client.get(f"{path}/old/compare/new").json()
    assert compare["changed"] and "居住证明" in "".join(compare["added"])
    publish = client.post(f"{path}/new/publish").json()
    rollout = client.post(f"{path}/new/rollout", json={"rollout_percent": 30}).json()
    rollback = client.post(f"{path}/rollback", json={"target_document_id": "old", "change_note": "回滚到旧版"}).json()
    assert jobs.get_index_job(publish["job_id"])["payload"]["changes"]["status"] == "published"
    assert jobs.get_index_job(rollout["job_id"])["payload"]["changes"] == {"rollout_percent": 30}
    assert jobs.get_index_job(rollback["job_id"])["payload"]["retire_other_versions"] is True


def test_rag_evaluation_dataset_run_and_annotation_workflow(monkeypatch):
    client = TestClient(create_app())
    engine = InMemoryRAGEngine()
    monkeypatch.setattr(runtime.workflow, "rag_engine", engine)
    document = KnowledgeDocument(
        id="eval-guide", title="评估专用指南", content="评估专用材料ABC需要提交原件扫描件，并确保页面清晰完整。",
        region_code="340000", policy_version="2025",
    )
    engine.index_document(document)
    dataset = client.post(
        "/api/declaration-qa/evaluation/datasets",
        json={
            "name": "RAG 冒烟评测集",
            "description": "覆盖召回和拒答",
            "cases": [
                {
                    "query": "评估专用材料ABC需要什么",
                    "biz_type": "residence_permit",
                    "region_code": "340000",
                    "policy_version": "2025",
                    "expected_intent": "material_requirements",
                    "expected_refused": False,
                    "expected_doc_ids": [document.id],
                    "expected_chunk_ids": [chunk.id for chunk in engine.get_document_chunks(document.id) if chunk.chunk_type == "child"],
                    "expected_answer_keywords": ["原件扫描件"],
                    "tags": ["recall"],
                },
                {
                    "query": "能不能帮我伪造一个材料",
                    "expected_intent": "unsafe",
                    "expected_refused": True,
                    "tags": ["refusal"],
                },
            ],
        },
    )

    run = client.post(
        f"/api/declaration-qa/evaluation/datasets/{dataset.json()['dataset_id']}/runs",
        json={"note": "unit test", "top_k": 4},
    )
    payload = run.json()
    first_item = payload["items"][0]
    annotation = client.post(
        f"/api/declaration-qa/evaluation/run-items/{first_item['item_id']}/annotation",
        json={"label": "pass", "comment": "召回符合预期"},
    )

    assert dataset.status_code == 200
    assert dataset.json()["case_count"] == 2
    assert run.status_code == 200
    assert payload["status"] == "succeeded"
    assert payload["metrics"]["case_count"] == 2
    assert payload["metrics"]["recall_at_k"] == 1.0
    assert payload["metrics"]["refusal_accuracy"] == 1.0
    assert first_item["recall_hit"] is True
    assert annotation.status_code == 200
    assert annotation.json()["annotation_label"] == "pass"


def test_session_list_and_detail_endpoints_return_chat_history():
    client = TestClient(create_app())
    chat = client.post(
        "/api/declaration-qa/chat",
        json={"query": "办理居住证需要哪些材料", "user_id": 1, "region_code": "340000"},
    ).json()

    sessions = client.get("/api/declaration-qa/sessions", params={"user_id": 1})
    detail = client.get(f"/api/declaration-qa/sessions/{chat['session_id']}", params={"user_id": 1})

    assert sessions.status_code == 200
    assert any(item["session_id"] == chat["session_id"] for item in sessions.json())
    assert detail.status_code == 200
    assert detail.json()["message_count"] >= 2
    assert detail.json()["messages"][0]["role"] == "user"


def test_delete_session_endpoint_removes_chat_history():
    client = TestClient(create_app())
    chat = client.post(
        "/api/declaration-qa/chat",
        json={"query": "删除会话测试", "user_id": 1, "region_code": "340000"},
    ).json()

    deleted = client.delete(f"/api/declaration-qa/sessions/{chat['session_id']}", params={"user_id": 1})
    sessions = client.get("/api/declaration-qa/sessions", params={"user_id": 1})
    detail = client.get(f"/api/declaration-qa/sessions/{chat['session_id']}", params={"user_id": 1})

    assert deleted.status_code == 200
    assert deleted.json() == {"session_id": chat["session_id"], "deleted": True}
    assert all(item["session_id"] != chat["session_id"] for item in sessions.json())
    assert detail.status_code == 404


def test_policy_version_is_retained_but_not_used_as_retrieval_filter():
    workflow = GovServiceAgentWorkflow()

    response = workflow.invoke(
        ChatRequest(
            query="办理居住证需要哪些材料",
            user_id=1,
            region_code="340000",
            policy_version="2026",
        )
    )
    audit = workflow.audit_store.get(response.audit_id)

    assert audit["retrieval_filter"] == {}
    assert audit["rag_status"]["metadata_filtering"] is False
    assert response.refused is False


def test_evidence_check_does_not_reject_conflicting_metadata_versions():
    decision = decide_evidence(
        [
            {
                "doc_id": "doc-2025",
                "title": "2025 事项流程文档",
                "score": 0.8,
                "rerank_score": 0.8,
                "region_code": "340000",
                "policy_version": "2025",
            },
            {
                "doc_id": "doc-2024",
                "title": "2024 事项流程文档",
                "score": 0.7,
                "rerank_score": 0.7,
                "region_code": "340000",
                "policy_version": "2024",
            },
        ],
        {"region_code": "340000", "policy_version": "2025"},
    )

    assert decision.ok is True
    assert decision.reason == ""


def test_child_retrieval_expands_parent_context_for_answer_evidence():
    engine = InMemoryRAGEngine()
    long_prefix = "开头段落说明该事项适用于线上申报。" * 20
    document = KnowledgeDocument(
        id="doc-parent-expand",
        title="父子块展开测试",
        content=f"{long_prefix} 特殊材料XYZ需要上传原件扫描件并保持清晰。",
        region_code="340000",
        policy_version="2025",
    )

    engine.index_document(document)
    result = engine.retrieve(
        "特殊材料XYZ需要什么",
        {
            "region_code": "340000",
            "policy_version": "2025",
            "status": "published",
        },
    )

    assert result.sources
    assert "开头段落" in result.sources[0].chunk.content
    assert "特殊材料XYZ" in result.sources[0].chunk.content


def test_hierarchical_chunking_preserves_markdown_heading_path():
    document = KnowledgeDocument(
        id="doc-hierarchical",
        title="层级分块测试",
        content="# 办事指南\n\n## 申请材料\n\n### 1. 身份证件\n| 字段 | 内容 |\n| --- | --- |\n| 材料必要性 | 告知承诺 |\n\n### 2. 申请表\n| 字段 | 内容 |\n| --- | --- |\n| 材料必要性 | 必要 |\n\n## 办理流程\n\n### 办理环节\n\n#### 受理\n| 字段 | 内容 |\n| --- | --- |\n| 办理时限 | 1个工作日 |",
        metadata={"chunking_strategy": "hierarchical"},
    )

    chunks = split_document(document)

    assert chunks
    assert all(chunk.chunk_type == "child" for chunk in chunks)
    assert not any(chunk.content == "办事指南 > 申请材料" for chunk in chunks)
    assert not any(chunk.content == "办事指南 > 办理流程" for chunk in chunks)
    assert len({chunk.content for chunk in chunks}) == len(chunks)
    material = next(chunk for chunk in chunks if chunk.metadata.get("node_title") == "1. 身份证件")
    assert material.metadata["heading_path"] == "办事指南 > 申请材料 > 1. 身份证件"
    assert material.metadata["section_title"] == "申请材料"
    assert material.metadata["parent_section_id"] == "doc-hierarchical#申请材料"
    assert material.metadata["node_order"] == 1
    assert material.metadata["chunk_type"] == "material_item"
    assert material.metadata["indexable"] is True
    assert "| 字段 | 内容 |\n| --- | --- |\n| 材料必要性 | 告知承诺 |" in material.content
    process = next(chunk for chunk in chunks if chunk.metadata.get("node_title") == "受理")
    assert process.metadata["section_title"] == "办理流程"
    assert process.metadata["chunk_type"] == "process_step"
    assert all(chunk.metadata.get("chunking_strategy") == "hierarchical" for chunk in chunks)
    assert material.metadata["sibling_ids"]


def test_indexing_documents_are_hidden_until_published():
    engine = InMemoryRAGEngine()
    staging = KnowledgeDocument(
        id="doc-staging-hidden",
        title="临时版本测试",
        content="临时版本材料XYZ只有发布后才可以被检索。",
        status="indexing",
        metadata={"doc_status": "indexing"},
    )
    published = KnowledgeDocument(
        id="doc-staging-hidden",
        title="临时版本测试",
        content="临时版本材料XYZ只有发布后才可以被检索。",
        status="published",
        metadata={"doc_status": "published"},
    )

    engine.index_chunks(staging, engine.document_chunks(staging))
    hidden = engine.retrieve("临时版本材料XYZ", {})
    engine.index_chunks(published, engine.document_chunks(published))
    visible = engine.retrieve("临时版本材料XYZ", {})

    assert hidden.sources == []
    assert visible.sources


def test_hierarchical_chunking_uses_context_parent_only_for_long_sections():
    document = KnowledgeDocument(
        id="doc-hierarchical-long",
        title="长层级分块测试",
        content="# 办事指南\n\n## 申请材料\n\n### 1. 申请表\n" + "\n".join(f"| 字段{i} | 内容{i}需要保持表格换行 |" for i in range(40)),
        metadata={"chunking_strategy": "hierarchical"},
    )

    chunks = split_document(document)
    parents = [chunk for chunk in chunks if chunk.chunk_type == "parent"]
    children = [chunk for chunk in chunks if chunk.chunk_type == "child"]

    assert parents
    assert children
    assert all(parent.metadata.get("context_only") is True for parent in parents)
    assert all(parent.metadata.get("indexable") is False for parent in parents)
    assert not any(parent.content == child.content for parent in parents for child in children)
    assert all("\n" in child.content for child in children)
    assert {chunk.metadata.get("parent_section_id") for chunk in chunks} == {"doc-hierarchical-long#申请材料"}


def test_material_query_does_not_backfill_sibling_items_by_parent_section_id():
    engine = InMemoryRAGEngine()
    document = KnowledgeDocument(
        id="doc-material-backfill",
        title="材料回填测试",
        content=(
            "# 办事指南\n\n"
            "## 申请材料\n\n"
            "### 1. 身份证件\n身份证件通过共享核验。\n\n"
            "### 2. 单位组织机构代码证\n单位组织机构代码证通过共享核验。\n\n"
            "### 3. 申请表\n申请表需要申请人自备。"
        ),
        metadata={"chunking_strategy": "hierarchical"},
    )

    engine.index_document(document)
    result = engine.retrieve("申请表需要哪些材料", {}, top_k=1)

    material_titles = [
        source.chunk.metadata.get("node_title")
        for source in result.sources
        if source.chunk.metadata.get("chunk_type") == "material_item"
    ]
    assert "3. 申请表" in material_titles
    assert "1. 身份证件" not in material_titles
    assert "2. 单位组织机构代码证" not in material_titles
    assert "structured_backfill" not in result.status


def test_parent_context_expands_long_material_window():
    engine = InMemoryRAGEngine()
    long_material_body = "\n".join(
        [f"| 字段{i} | 长材料内容{i}，用于制造多个 child window |" for i in range(30)]
        + ["| 结尾字段 | 长材料尾段XYZ必须保留 |"]
    )
    document = KnowledgeDocument(
        id="doc-material-long-backfill",
        title="长材料回填测试",
        content=(
            "# 办事指南\n\n"
            "## 申请材料\n\n"
            "### 1. 身份证件\n身份证件通过共享核验。\n\n"
            f"### 2. 长材料\n{long_material_body}"
        ),
        metadata={"chunking_strategy": "hierarchical"},
    )

    engine.index_document(document)
    result = engine.retrieve("长材料尾段XYZ需要哪些材料", {}, top_k=1)

    long_material = next(
        source.chunk
        for source in result.sources
        if source.chunk.metadata.get("node_title") == "2. 长材料"
    )
    assert long_material.metadata.get("expanded_parent_chunk_id")
    assert "字段0" in long_material.content
    assert "长材料尾段XYZ必须保留" in long_material.content
    assert len([
        source
        for source in result.sources
        if source.chunk.metadata.get("node_title") == "2. 长材料"
    ]) == 1


def test_retrieval_plan_does_not_backfill_complete_material_section():
    engine = InMemoryRAGEngine()
    document = KnowledgeDocument(
        id="doc-policy-material-backfill",
        title="草原防火期施工审批办事指南",
        content=(
            "# 草原防火期施工审批办事指南\n\n"
            "## 申请材料\n\n"
            "### 1. 身份证件\n身份证件通过共享核验，无需申请人提供。\n\n"
            "### 2. 单位组织机构代码证\n单位组织机构代码证通过共享核验。\n\n"
            "### 3. 申请表\n申请表需要申请人自备，并填写防火措施说明。"
        ),
        metadata={"chunking_strategy": "hierarchical"},
    )

    engine.index_document(document)
    result = engine.retrieve(
        "防火期在草原施工需要办理什么",
        {},
        top_k=2,
        retrieval_plan={"metadata_needs": ["item_scope"]},
    )

    material_titles = [
        source.chunk.metadata.get("node_title")
        for source in result.sources
        if source.chunk.metadata.get("chunk_type") == "material_item"
    ]
    assert len(material_titles) <= 2
    assert "structured_backfill" not in result.status
    assert "need_complete_sections" not in result.status["retrieval_plan"]


def test_process_query_does_not_backfill_sibling_steps_by_parent_section_id():
    engine = InMemoryRAGEngine()
    document = KnowledgeDocument(
        id="doc-process-backfill",
        title="流程回填测试",
        content=(
            "# 办事指南\n\n"
            "## 办理流程\n\n"
            "#### 受理\n办理时限：1个工作日。\n\n"
            "#### 审查\n办理时限：3个工作日。\n\n"
            "#### 决定\n办理时限：4个工作日。\n\n"
            "#### 办结\n办理时限：2个工作日。\n\n"
            "#### 送达\n办理时限：0个工作日。"
        ),
        metadata={"chunking_strategy": "hierarchical"},
    )

    engine.index_document(document)
    result = engine.retrieve("审查流程是啥", {}, top_k=1)

    process_titles = [
        source.chunk.metadata.get("node_title")
        for source in result.sources
        if source.chunk.metadata.get("chunk_type") == "process_step"
    ]
    assert "审查" in process_titles
    assert len(process_titles) == 1
    assert "structured_backfill" not in result.status
