from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from threading import Barrier
from types import SimpleNamespace

import pytest

from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.indexing.changes import INGESTION_KEY, source_metadata
from enterprise_kb_agent.indexing.jobs import InMemoryIndexJobStore
from enterprise_kb_agent.indexing.service.documents import process_document_index
from enterprise_kb_agent.indexing.service.processor import process_index_job
from enterprise_kb_agent.indexing.sync.events import DocumentChange
from enterprise_kb_agent.indexing.sync.transport import process_delivery
from enterprise_kb_agent.rag.engine.in_memory import InMemoryRAGEngine
from enterprise_kb_agent.rag.model_providers.embeddings.hash_embedding_provider import HashEmbeddingProvider


class CountingEmbeddings(HashEmbeddingProvider):
    def __init__(self):
        super().__init__(dimension=96)
        self.calls = 0
        self.failures = 0

    def embed_documents(self, texts):
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise ConnectionError("embedding temporarily unavailable")
        return super().embed_documents(texts)


class RecordingStore:
    def __init__(self):
        self.records = {}
        self.chunks = {}
        self.writes = []

    def persist_document(self, document, chunks):
        record = {**asdict(document), "document_id": document.id, "raw_text": document.content, "chunk_count": len(chunks)}
        self.records[document.id] = record
        self.chunks[document.id] = list(chunks)
        self.writes.append(record)

    def get_document_record(self, document_id):
        return self.records.get(document_id)

    def list_document_records(self, *, status=None):
        return [record for record in self.records.values() if not status or record["status"] == status]

    def get_document_chunks(self, document_id):
        return list(self.chunks.get(document_id) or [])


@pytest.fixture
def ingestion(tmp_path, monkeypatch):
    monkeypatch.setattr("enterprise_kb_agent.rag.engine.embeddings.time.sleep", lambda _: None)
    settings = GovServiceAgentSettings(
        _env_file=None,
        GOV_SERVICE_AGENT_DOCUMENT_PARSER_PROVIDER="native",
        GOV_SERVICE_AGENT_ATTACHMENT_INDEXING_ENABLED=False,
        GOV_SERVICE_AGENT_IMAGE_SUMMARY_ENABLED=False,
        GOV_SERVICE_AGENT_INDEX_JOB_MAX_RETRIES=2,
        GOV_SERVICE_AGENT_INTERNAL_API_KEY="test-sync-key",
    )
    provider = CountingEmbeddings()
    workflow = SimpleNamespace(
        rag_engine=InMemoryRAGEngine(embedding_provider=provider),
        audit_store=RecordingStore(), close=lambda: None,
    )
    return SimpleNamespace(settings=settings, provider=provider, workflow=workflow, jobs=InMemoryIndexJobStore(), tmp_path=tmp_path)


def file_payload(env, content="公司发布规范：上线必须经过代码评审和回归验证。", *, document_id="doc-guide"):
    path = env.tmp_path / f"{document_id}.txt"
    path.write_text(content, encoding="utf-8")
    return {
        "input_type": "file", "document_id": document_id, "file_path": str(path),
        "filename": "guide.txt", "content_type": "text/plain", "title": "发布规范",
        "region_code": "340000", "policy_version": "2025", "status": "published",
        "source_url": "", "audit_node": "", "chunking_strategy": "parent_child",
        "metadata": {"acl_tokens": ["dept:tech"]},
    }


def run_document(env, payload):
    return process_document_index(payload, workflow=env.workflow, settings=env.settings)


def version_payload(env, source_id, content, *, document_id="doc-version"):
    source = env.workflow.audit_store.get_document_record(source_id)
    payload = file_payload(env, content, document_id=document_id)
    payload.update({
        "base_document_id": source_id, "version_group_uid": source["version_group_uid"],
        "version_no": 2, "status": "draft", "rollout_percent": 0,
        "metadata": source_metadata(source["metadata"]),
    })
    return payload


def run_job(env, payload):
    job = env.jobs.create_index_job(job_type="document_index", payload=payload)
    return finish_job(env, job["job_uid"])


def finish_job(env, job_id):
    for remaining in range(env.settings.index_job_max_retries, -1, -1):
        job = process_index_job(job_id, workflow=env.workflow, job_store=env.jobs, settings=env.settings,
                                retries_remaining=remaining)
        if job["status"] != "pending":
            return job
    raise AssertionError("任务未进入终态")


def test_identical_file_skips_parser_and_embeddings(ingestion, monkeypatch):
    payload = file_payload(ingestion)
    first = run_document(ingestion, payload)
    calls = ingestion.provider.calls
    revision = ingestion.workflow.audit_store.get_document_record(payload["document_id"])["metadata"]["knowledge_revision"]

    def unexpected_parse(**kwargs):
        raise AssertionError("unchanged files must not be parsed again")

    monkeypatch.setattr("enterprise_kb_agent.indexing.service.documents.parse_document_bytes", unexpected_parse)
    second = run_document(ingestion, payload)
    assert second["skipped"] is True
    assert second["document_id"] == first["document_id"]
    assert second["chunks_indexed"] == first["chunks_indexed"] > 0
    assert ingestion.provider.calls == calls
    assert ingestion.workflow.audit_store.get_document_record(payload["document_id"])["metadata"]["knowledge_revision"] == revision


def test_acl_and_embedding_configuration_changes_are_not_skipped(ingestion):
    payload = file_payload(ingestion)
    run_document(ingestion, payload)
    calls = ingestion.provider.calls
    changed = {**payload, "metadata": {"acl_tokens": ["group:oncall"]}}
    assert run_document(ingestion, changed)["skipped"] is False
    assert ingestion.provider.calls == calls + 1
    assert ingestion.workflow.audit_store.get_document_record(payload["document_id"])["metadata"]["acl_tokens"] == ["group:oncall"]
    ingestion.settings.embedding_model = "changed-embedding-model"
    assert run_document(ingestion, changed)["skipped"] is False
    assert ingestion.provider.calls == calls + 2


def test_unchanged_version_returns_source_without_creating_draft(ingestion):
    original = file_payload(ingestion)
    run_document(ingestion, original)
    content = ingestion.workflow.audit_store.get_document_record(original["document_id"])["raw_text"]
    version = version_payload(ingestion, original["document_id"], content)
    calls = ingestion.provider.calls
    result = run_document(ingestion, version)
    assert result["skipped"] is True
    assert result["document_id"] == original["document_id"]
    assert result["version_no"] == 1
    assert ingestion.provider.calls == calls
    assert len(ingestion.workflow.audit_store.records) == 1


def test_changed_file_creates_draft_and_repeated_delivery_keeps_version_number(ingestion):
    original = file_payload(ingestion)
    run_document(ingestion, original)
    version = version_payload(ingestion, original["document_id"], "新版发布规范：必须先演练回滚，再完成灰度验证。")
    result = run_document(ingestion, version)
    assert result["outcome"] == "version_created"
    assert result["version_no"] == 2
    assert result["status"] == "draft"
    assert ingestion.workflow.audit_store.get_document_record(original["document_id"])["status"] == "published"
    assert ingestion.workflow.rag_engine.retrieve("新版发布规范", {"doc_id": version["document_id"]}).sources == []
    calls = ingestion.provider.calls
    repeated = run_document(ingestion, {**version, "version_no": 99})
    assert repeated["skipped"] is True
    assert repeated["version_no"] == 2
    assert ingestion.provider.calls == calls


def test_transient_failure_is_retried_and_retains_stage_history(ingestion):
    ingestion.provider.failures = 4
    result = run_job(ingestion, file_payload(ingestion))
    assert result["status"] == "succeeded"
    assert result["error_message"] == ""
    assert result["payload"]["retry"]["attempts"] == 2
    assert result["payload"]["retry"]["dead_letter"] is False
    assert result["payload"]["retry"]["failures"][0]["stage"] == "embedding_load"
    assert any(stage["stage"] == "retry_wait" for stage in result["payload"]["etl"]["stages"])


def test_exhausted_version_failure_preserves_previous_version(ingestion):
    original = file_payload(ingestion)
    run_document(ingestion, original)
    ingestion.provider.failures = 20
    version = version_payload(ingestion, original["document_id"], "新版发布规范：上线之前完成安全扫描。")
    result = run_job(ingestion, version)
    assert result["status"] == "failed"
    assert result["payload"]["retry"]["attempts"] == 3
    assert result["payload"]["retry"]["dead_letter"] is True
    assert ingestion.workflow.audit_store.get_document_record(version["document_id"])["status"] == "failed"
    assert ingestion.workflow.audit_store.get_document_record(original["document_id"])["status"] == "published"
    assert ingestion.workflow.rag_engine.retrieve("发布规范", {"doc_id": original["document_id"]}).sources


def test_failed_promotion_is_not_recorded_as_complete_or_deduplicated(ingestion, monkeypatch):
    payload = file_payload(ingestion)
    engine = ingestion.workflow.rag_engine
    promote = engine.promote_indexed_chunks

    def fail_promotion(*args):
        raise ConnectionError("keyword index failed during promotion")

    monkeypatch.setattr(engine, "promote_indexed_chunks", fail_promotion)
    with pytest.raises(ConnectionError):
        run_document(ingestion, payload)
    record = ingestion.workflow.audit_store.get_document_record(payload["document_id"])
    assert record["metadata"][INGESTION_KEY]["complete"] is False
    assert all(item["status"] != "published" for item in ingestion.workflow.audit_store.writes)
    assert engine.documents() == []
    monkeypatch.setattr(engine, "promote_indexed_chunks", promote)
    assert run_document(ingestion, payload)["skipped"] is False
    assert ingestion.workflow.audit_store.get_document_record(payload["document_id"])["metadata"][INGESTION_KEY]["complete"] is True


def test_concurrent_duplicate_jobs_embed_once(ingestion):
    payload = file_payload(ingestion)
    barrier = Barrier(2)

    def submit():
        barrier.wait(timeout=5)
        return run_job(ingestion, dict(payload))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: submit(), range(2)))
    assert all(result["status"] == "succeeded" for result in results)
    assert sorted(result["payload"]["skipped"] for result in results) == [False, True]
    assert ingestion.provider.calls == 1


def test_consumer_persists_backoff_before_finishing_delivery(ingestion):
    delays = []

    @contextmanager
    def delivery(job_id):
        yield SimpleNamespace(superseded=False, schedule=delays.append)

    store = ingestion.workflow.audit_store
    store.get_index_job = ingestion.jobs.get_index_job
    store.update_index_job = ingestion.jobs.update_index_job
    ingestion.provider.failures = 20
    job = ingestion.jobs.create_index_job(job_type="document_index", payload=file_payload(ingestion))
    for _ in range(3):
        process_delivery(job["job_uid"], SimpleNamespace(delivery=delivery), ingestion.workflow, ingestion.settings)
    assert delays == [10, 30, None]
    assert store.get_index_job(job["job_uid"])["status"] == "failed"


@pytest.fixture
def client(ingestion, monkeypatch):
    from fastapi.testclient import TestClient
    from enterprise_kb_agent.api.server import dependencies, knowledge_admin
    from enterprise_kb_agent.api.server.routes import knowledge
    from enterprise_kb_agent.api.server.app import create_app

    monkeypatch.setattr(knowledge, "settings", ingestion.settings)
    monkeypatch.setattr(knowledge, "index_job_store", ingestion.jobs)
    monkeypatch.setattr(knowledge, "require_index_store", lambda: ingestion.jobs)
    monkeypatch.setattr(dependencies, "settings", ingestion.settings)
    monkeypatch.setattr(knowledge_admin, "workflow", ingestion.workflow)
    return TestClient(create_app())


def source_event(revision=1, content="发布规范要求先评审再上线。"):
    return DocumentChange(source="wiki", external_id="guide", revision=revision, operation="upsert",
                          title="发布规范", content=content, metadata={"acl_tokens": ["all"]})


def test_event_endpoint_accepts_only_service_snapshots_with_explicit_acl(client, ingestion, monkeypatch):
    from enterprise_kb_agent.api.server.routes import knowledge

    sent = []
    ingestion.jobs.engine = object()
    monkeypatch.setattr(knowledge.SyncRepository, "accept", lambda repo, change: sent.append(change) or True)
    headers = {"X-Gov-Service-Agent-API-Key": "test-sync-key"}
    path = "/api/declaration-qa/knowledge/sync/events"
    event = source_event()
    body = event.model_dump()
    assert client.post(path, json=body).status_code == 403
    assert client.post(path, json={**body, "metadata": {}}, headers=headers).status_code == 422
    restricted = {**body, "metadata": {"acl_tokens": ["dept:tech"]}}
    assert client.post(path, json=restricted, headers=headers).status_code == 409
    response = client.post(path, json=body, headers=headers)
    assert response.status_code == 202
    assert response.json() == {"job_id": event.job_id, "document_id": event.document_id, "duplicate": False}
    assert sent == [event]


def test_unchanged_source_revision_skips_embedding(ingestion):
    first = run_document(ingestion, source_event().job_payload())
    second = run_document(ingestion, source_event(2).job_payload())
    assert first["document_id"] == second["document_id"]
    assert second["skipped"] is True
    assert ingestion.provider.calls == 1


def test_retry_does_not_enqueue_an_active_job(client, ingestion, monkeypatch):
    from enterprise_kb_agent.api.server.routes import knowledge

    ingestion.jobs.engine = object()
    monkeypatch.setattr(knowledge.SyncRepository, "retry", lambda repo, job_id: False)
    job = ingestion.jobs.create_index_job(job_type="document_index", payload=file_payload(ingestion))
    response = client.post(f"/api/declaration-qa/index-jobs/{job['job_uid']}/retry")
    assert response.status_code == 409


def test_publish_and_unpublish_synchronize_retrieval_visibility(client, ingestion):
    payload = {**source_event().job_payload(), "status": "draft"}
    doc_id = run_document(ingestion, payload)["document_id"]
    query_filter = {"doc_id": doc_id}
    assert not ingestion.workflow.rag_engine.retrieve("发布规范", query_filter).sources
    for action, expected in [("publish", "published"), ("unpublish", "deprecated")]:
        response = client.post(f"/api/declaration-qa/knowledge/documents/{doc_id}/{action}").json()
        assert response["status"] == "indexing"
        job = finish_job(ingestion, response["job_id"])
        assert job["payload"]["status"] == expected
        assert ingestion.workflow.audit_store.get_document_record(doc_id)["metadata"]["doc_status"] == expected
        assert bool(ingestion.workflow.rag_engine.retrieve("发布规范", query_filter).sources) == (expected == "published")


def test_failed_publish_is_retryable_without_reparsing_file(client, ingestion):
    original = run_document(ingestion, {**file_payload(ingestion), "status": "draft"})
    ingestion.provider.failures = 20
    pending = client.post(f"/api/declaration-qa/knowledge/documents/{original['document_id']}/publish").json()
    assert finish_job(ingestion, pending["job_id"])["status"] == "failed"
    ingestion.provider.failures = 0
    retried = finish_job(ingestion, pending["job_id"])
    assert retried["status"] == "succeeded"
    assert retried["payload"]["status"] == "published"
    assert ingestion.workflow.rag_engine.retrieve("发布检查", {"doc_id": original["document_id"]}).sources


def test_configuration_rebuild_preserves_rollout_and_publication(client, ingestion):
    doc_id = run_document(ingestion, source_event().job_payload())["document_id"]
    change = client.post(f"/api/declaration-qa/knowledge/documents/{doc_id}/rollout", json={
        "rollout_percent": 25, "effective_end_time": "2027-12-31",
    }).json()
    finish_job(ingestion, change["job_id"])
    ingestion.settings.embedding_model = "updated-embedding-model"
    repeated = run_document(ingestion, source_event(2).job_payload())
    assert repeated["status"] == "published"
    assert repeated["outcome"] == "reindexed"
    record = ingestion.workflow.audit_store.get_document_record(doc_id)
    assert record["rollout_percent"] == 25
    assert record["metadata"]["effective_end_time"] == "2027-12-31"


def test_rollout_retry_restores_publication_and_updates_chunk_dates(client, ingestion):
    original = run_document(ingestion, source_event().job_payload())
    ingestion.provider.failures = 20
    response = client.post(f"/api/declaration-qa/knowledge/documents/{original['document_id']}/rollout", json={
        "rollout_percent": 40, "effective_start_time": "2026-01-01", "effective_end_time": "2027-12-31",
    }).json()
    assert finish_job(ingestion, response["job_id"])["status"] == "failed"
    ingestion.provider.failures = 0
    assert finish_job(ingestion, response["job_id"])["status"] == "succeeded"
    record = ingestion.workflow.audit_store.get_document_record(original["document_id"])
    assert record["status"] == "published"
    assert record["rollout_percent"] == 40
    chunks = ingestion.workflow.audit_store.get_document_chunks(original["document_id"])
    assert all(chunk.metadata["effective_start_time"] == "2026-01-01" for chunk in chunks)
    assert all(chunk.metadata["effective_end_time"] == "2027-12-31" for chunk in chunks)


def test_in_memory_publish_retry_preserves_indexed_chunks(client, ingestion):
    from enterprise_kb_agent.storage.audit import InMemoryAuditStore

    ingestion.workflow.audit_store = InMemoryAuditStore()
    original = run_document(ingestion, {**source_event().job_payload(), "status": "draft"})
    ingestion.provider.failures = 20
    response = client.post(f"/api/declaration-qa/knowledge/documents/{original['document_id']}/publish").json()
    assert finish_job(ingestion, response["job_id"])["status"] == "failed"
    ingestion.provider.failures = 0
    assert finish_job(ingestion, response["job_id"])["status"] == "succeeded"
    documents = client.get("/api/declaration-qa/knowledge/documents").json()
    assert documents[0]["chunk_count"] > 0
    assert ingestion.workflow.rag_engine.retrieve("发布检查", {"doc_id": original["document_id"]}).sources


def test_partial_external_index_write_is_removed_and_retried(ingestion):
    from enterprise_kb_agent.rag.engine.external_index import ExternalIndexRAGEngine
    from enterprise_kb_agent.storage.cache import InMemoryCacheStore

    class Vectors:
        backend = "test"

        def __init__(self):
            self.chunks = {}

        def delete_by_doc(self, doc_id):
            self.chunks = {key: chunk for key, chunk in self.chunks.items() if chunk.doc_id != doc_id}

        def upsert(self, chunk, vector):
            self.chunks[chunk.id] = chunk

        def flush(self):
            pass

    class Keywords(Vectors):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def upsert_chunks(self, chunks):
            self.calls += 1
            if self.calls == 2:
                raise ConnectionError("fulltext promotion failed")
            self.chunks.update({chunk.id: chunk for chunk in chunks})

    vectors, keywords = Vectors(), Keywords()
    ingestion.workflow.rag_engine = ExternalIndexRAGEngine(
        vector_index=vectors, keyword_index=keywords, chunk_store=ingestion.workflow.audit_store,
        cache_store=InMemoryCacheStore(), embedding_provider=ingestion.provider,
    )
    payload = file_payload(ingestion)
    with pytest.raises(ConnectionError):
        run_document(ingestion, payload)
    assert vectors.chunks == {}
    assert keywords.chunks == {}
    assert ingestion.workflow.audit_store.get_document_record(payload["document_id"])["metadata"][INGESTION_KEY]["complete"] is False
    assert run_document(ingestion, payload)["skipped"] is False
    assert all(chunk.metadata["doc_status"] == "published" for chunk in vectors.chunks.values())
    assert all(chunk.metadata["doc_status"] == "published" for chunk in keywords.chunks.values())


def test_source_retry_does_not_republish_a_deprecated_document(ingestion):
    event = source_event()
    run_document(ingestion, {**event.job_payload(), "status": "deprecated"})
    ingestion.provider.failures = 4
    changed = source_event(2, "更新后的发布规范要求完成回滚演练。")
    result = run_job(ingestion, changed.job_payload())
    assert result["status"] == "succeeded"
    assert result["payload"]["input"]["content"] == changed.content
    assert result["payload"]["status"] == "deprecated"
    assert ingestion.workflow.audit_store.get_document_record(event.document_id)["status"] == "deprecated"
