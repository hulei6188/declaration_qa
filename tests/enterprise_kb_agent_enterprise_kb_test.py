from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from enterprise_kb_agent.api.schemas import ChatRequest, EvaluationDatasetRequest
from enterprise_kb_agent.application.routing import StaticIntentRouter
from enterprise_kb_agent.application.tools import ToolExecutionContext
from enterprise_kb_agent.application.tools.knowledge import KnowledgeSearchInput
from enterprise_kb_agent.application.workflow import GovServiceAgentWorkflow
from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.indexing.service.documents import process_document_index
from enterprise_kb_agent.indexing.sync.events import DocumentChange
from enterprise_kb_agent.rag.access import StaticPrincipalDirectory, normalize_acl_tokens
from enterprise_kb_agent.rag.engine.in_memory import InMemoryRAGEngine

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "materials" / "curated" / "enterprise_kb" / "internet-company-v1"
CURATION_PATH = ROOT / "materials" / "evaluation" / "enterprise-kb-v1-curation.json"


def load_importer():
    spec = importlib.util.spec_from_file_location("import_enterprise_kb", ROOT / "scripts" / "import_enterprise_kb.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


importer = load_importer()
MANIFEST = importer.load_manifest(CORPUS_DIR)
CURATION = json.loads(CURATION_PATH.read_text(encoding="utf-8"))
DIRECTORY = StaticPrincipalDirectory.from_file(CORPUS_DIR / "directory.json")
ACL_BY_FILE = {entry["file"]: set(entry["acl_tokens"]) for entry in MANIFEST["documents"]}


def can_read(user_id: int, source_file: str) -> bool:
    return bool(ACL_BY_FILE[source_file] & set(DIRECTORY.lookup(user_id).tokens()))


def test_manifest_lists_every_corpus_file_with_normalized_acl():
    listed = {entry["file"] for entry in MANIFEST["documents"]}

    assert listed == {path.name for path in CORPUS_DIR.glob("*.md")}
    assert len(listed) == len(MANIFEST["documents"]) == 23
    for entry in MANIFEST["documents"]:
        assert entry["acl_tokens"] == normalize_acl_tokens(entry["acl_tokens"]), entry["file"]
        assert {"title", "space", "department", "doc_type", "owner", "tags"} <= set(entry), entry["file"]
    # 语料必须同时包含全员可见和受限文档，否则权限题没有意义。
    assert any(tokens == {"all"} for tokens in ACL_BY_FILE.values())
    assert sum("all" not in tokens for tokens in ACL_BY_FILE.values()) >= 8


def test_curation_cases_agree_with_the_access_model():
    case_ids = [case["id"] for case in CURATION["cases"]]
    assert len(case_ids) == len(set(case_ids))
    assert {case["type"] for case in CURATION["cases"]} == {"single", "compound", "permission"}
    for case in CURATION["cases"]:
        assert DIRECTORY.lookup(case["user_id"]) is not None, case["id"]
        for source_file in case["source_files"]:
            assert can_read(case["user_id"], source_file), f"{case['id']} asks about a document the user cannot read"
        for source_file in case.get("forbidden_source_files") or []:
            assert not can_read(case["user_id"], source_file), f"{case['id']} forbidden document is readable"
        if case["type"] == "permission":
            assert case["forbidden_source_files"] and not case["source_files"], case["id"]
        if case["type"] == "compound":
            assert len(case["source_files"]) >= 2, case["id"]


def test_answer_keywords_are_grounded_in_the_source_documents():
    for case in CURATION["cases"]:
        text = "\n".join((CORPUS_DIR / name).read_text(encoding="utf-8") for name in case["source_files"])
        for keyword in case["answer_keywords"]:
            assert keyword in text, f"{case['id']}: {keyword!r} is not in {case['source_files']}"


@pytest.fixture(scope="module")
def corpus_workflow():
    """通过真实入库管道把整套语料导入内存引擎，并开启访问控制。"""
    settings = GovServiceAgentSettings(
        _env_file=None, GOV_SERVICE_AGENT_ATTACHMENT_INDEXING_ENABLED=False, GOV_SERVICE_AGENT_ACL_ENABLED=True,
    )
    workflow = GovServiceAgentWorkflow(
        rag_engine=InMemoryRAGEngine(),
        intent_router=StaticIntentRouter(
            {"domain": "knowledge", "operation": "consult", "confidence": 1.0, "reason": "enterprise_kb_test"}
        ),
        acl_enabled=True,
        principal_directory=DIRECTORY,
    )
    for entry in MANIFEST["documents"]:
        payload = importer.document_payload(
            MANIFEST["corpus"], entry, (CORPUS_DIR / entry["file"]).read_text(encoding="utf-8")
        )
        event = DocumentChange.model_validate(payload)
        process_document_index(
            event.job_payload(),
            workflow=workflow,
            settings=settings,
        )
    return workflow


def searched_files(workflow: GovServiceAgentWorkflow, query: str, user_id: int) -> set[str]:
    state = workflow._initial_state(ChatRequest(query=query, user_id=user_id))
    result = workflow.execute_knowledge_search(
        KnowledgeSearchInput(query=query),
        ToolExecutionContext(user_id=user_id, metadata={"state": state}),
    )
    files = {doc.id: doc.metadata["source_file"] for doc in workflow.rag_engine.documents() if "source_file" in doc.metadata}
    return {files[source["doc_id"]] for source in result["sources"]}


def test_search_never_returns_a_document_outside_the_users_access(corpus_workflow):
    for case in CURATION["cases"]:
        files = searched_files(corpus_workflow, case["query"], case["user_id"])
        unreadable = {name for name in files if not can_read(case["user_id"], name)}
        assert not unreadable, f"{case['id']} leaked {unreadable}"


def test_permission_cases_are_blocked_by_access_control_not_by_retrieval_misses(corpus_workflow):
    """同一个问题：有权限的用户能检索到受限文档，无权限的用户检索不到。"""
    for case in CURATION["cases"]:
        if case["type"] != "permission":
            continue
        forbidden = set(case["forbidden_source_files"])
        authorized_user = next(
            int(user_id)
            for user_id in DIRECTORY._entries
            if all(can_read(int(user_id), name) for name in forbidden)
        )

        assert not forbidden & searched_files(corpus_workflow, case["query"], case["user_id"]), case["id"]
        assert forbidden <= searched_files(corpus_workflow, case["query"], authorized_user), case["id"]


class FakeKnowledgeClient:
    def __init__(self) -> None:
        self.jobs: dict[str, DocumentChange] = {}
        self.posted: list[dict] = []

    def get(self, path: str):
        assert path.startswith("/api/declaration-qa/index-jobs/")
        assert path.rsplit("/", 1)[-1] in self.jobs
        return {"status": "succeeded"}

    def post(self, path: str, payload: dict):
        assert path == importer.EVENTS_PATH
        event = DocumentChange.model_validate(payload)
        self.posted.append(payload)
        duplicate = event.job_id in self.jobs
        assert self.jobs.setdefault(event.job_id, event) == event
        return {"document_id": event.document_id, "job_id": event.job_id, "duplicate": duplicate}


def test_importer_is_idempotent_and_carries_access_metadata():
    client = FakeKnowledgeClient()
    other = DocumentChange(source="another", external_id="eng-code-review.md", revision=1, operation="delete")
    client.jobs[other.job_id] = other

    first = importer.import_corpus(client, CORPUS_DIR)
    second = importer.import_corpus(client, CORPUS_DIR)

    assert len(first["imported"]) == 23 and not first["skipped"]
    assert not second["imported"] and len(second["skipped"]) == 23
    assert second["document_ids"] == first["document_ids"]
    assert other.document_id not in first["document_ids"].values()
    salary = next(item for item in client.posted if item["metadata"]["source_file"] == "hr-compensation-bands.md")
    assert salary["metadata"]["acl_tokens"] == ["dept:hr"]
    assert salary["metadata"]["doc_type"] == "policy"
    assert salary["metadata"]["corpus"] == MANIFEST["corpus"]


def test_built_dataset_matches_the_evaluation_schema():
    document_ids = {entry["file"]: f"doc-{index}" for index, entry in enumerate(MANIFEST["documents"])}

    dataset = importer.build_dataset(CURATION, document_ids)

    validated = EvaluationDatasetRequest.model_validate(dataset)
    assert len(validated.cases) == len(CURATION["cases"]) == 59
    permission_cases = [case for case in validated.cases if "type:permission" in case.tags]
    assert len(permission_cases) == 8
    assert all(not case.expected_doc_ids and case.source_metadata["forbidden_doc_ids"] for case in permission_cases)
    with pytest.raises(KeyError):
        importer.build_dataset(CURATION, {})


def test_importer_preserves_explicit_chunk_gold_without_inventing_it_from_documents():
    document_ids = {entry["file"]: f"doc-{index}" for index, entry in enumerate(MANIFEST["documents"])}
    original = CURATION["cases"][0]
    curation = {**CURATION, "cases": [{**original, "expected_chunk_ids": ["chunk-a", "chunk-b"]}, original]}
    dataset = importer.build_dataset(curation, document_ids)
    assert dataset["cases"][0]["expected_chunk_ids"] == ["chunk-a", "chunk-b"]
    assert dataset["cases"][1]["expected_chunk_ids"] == []
