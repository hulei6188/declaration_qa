"""Confluence 附件同步、认证下载和真实 PDF/Word 解析的离线回归。"""

import copy
import io
import json
import zipfile
from types import SimpleNamespace

import pytest
import requests

from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.indexing.attachments.downloader import AttachmentDownloadError
from enterprise_kb_agent.indexing.attachments.models import DownloadedAttachment
from enterprise_kb_agent.indexing.service.delete import process_document_delete
from enterprise_kb_agent.indexing.service.documents import process_document_index
from enterprise_kb_agent.indexing.sync.confluence import ConfluenceSource
from enterprise_kb_agent.indexing.sync.confluence_attachments import (
    MANIFEST_KEY, ConfluenceAttachmentDownloader, attachment_snapshot, list_page_attachments,
)
from enterprise_kb_agent.indexing.sync.confluence_events import ConfluenceError, webhook_page_id
from enterprise_kb_agent.rag.access import ACL_DENY_ALL_TOKEN, access_filter
from enterprise_kb_agent.rag.engine.in_memory import InMemoryRAGEngine
from enterprise_kb_agent.storage.audit import InMemoryAuditStore


def settings(**overrides):
    values = dict(
        GOV_SERVICE_AGENT_CONFLUENCE_BASE_URL="https://example.atlassian.net/wiki",
        GOV_SERVICE_AGENT_CONFLUENCE_SPACE_KEYS="ENG",
        GOV_SERVICE_AGENT_CONFLUENCE_EMAIL="reader@example.test",
        GOV_SERVICE_AGENT_CONFLUENCE_TOKEN="test-token",
        GOV_SERVICE_AGENT_CONFLUENCE_ACL_TOKENS="group:engineering",
        GOV_SERVICE_AGENT_ACL_ENABLED=True,
        GOV_SERVICE_AGENT_DOCUMENT_PARSER_PROVIDER="native",
        GOV_SERVICE_AGENT_IMAGE_SUMMARY_ENABLED=False,
        GOV_SERVICE_AGENT_ATTACHMENT_DOWNLOAD_RETRIES=0,
    )
    return GovServiceAgentSettings(_env_file=None, **(values | overrides))


def cloud_attachment(*, attachment_id="att200", filename="guide.pdf", version=1, size=8, page_id="100"):
    media_type = ("application/vnd.openxmlformats-officedocument.wordprocessingml.document" if filename.endswith(".docx")
                  else "application/msword" if filename.endswith(".doc") else "application/pdf")
    return {"id": attachment_id, "title": filename, "status": "current", "pageId": page_id,
            "version": {"number": version}, "mediaType": media_type, "fileSize": size}


def dc_attachment(**kwargs):
    item = cloud_attachment(**kwargs)
    return {"id": item["id"], "title": item["title"], "type": "attachment", "status": "current",
            "version": item["version"], "container": {"id": item["pageId"], "type": "page"},
            "extensions": {"mediaType": item["mediaType"], "fileSize": item["fileSize"]},
            "_links": {"download": f"/download/attachments/100/{item['title']}?version={item['version']['number']}"}}


class Repository:
    def __init__(self):
        self.cursors = {}
        self.events = []

    def cursor(self, key):
        return self.cursors.get(key, "")

    def cursors_by_prefix(self, prefix):
        return {key[len(prefix):]: value for key, value in self.cursors.items() if key.startswith(prefix)}

    def accept_page(self, key, expected, page):
        if self.cursor(key) != expected:
            return None
        self.cursors[key] = page.next_cursor
        self.events.extend(page.events)
        return len(page.events)


class Response:
    def __init__(self, status=200, *, data=b"%PDFtest", headers=None):
        self.status_code = status
        self.data = data
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_content(self, **kwargs):
        yield self.data


class Session:
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.calls = []
        self.headers = {}
        self.auth = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def source_fixture(monkeypatch, config=None):
    source = ConfluenceSource(config or settings())
    page = {"id": "100", "spaceId": "10", "status": "current", "title": "Operations",
            "version": {"number": 1}, "body": {"storage": {"value": "<p>Page introduction.</p>"}}}
    state = {"page": page, "attachments": [cloud_attachment()]}
    monkeypatch.setattr(source, "_session", lambda: Session())
    monkeypatch.setattr(source, "_spaces", lambda session: {"10": "ENG"})
    monkeypatch.setattr(source, "_pages", lambda session, space: iter([state["page"]] if state["page"] else []))
    monkeypatch.setattr(source, "_detail", lambda *args, **kwargs: copy.deepcopy(state["page"]))

    def get(session, path, params):
        assert path == "/pages/100/attachments"
        if isinstance(state["attachments"], Exception):
            raise state["attachments"]
        return {"results": copy.deepcopy(state["attachments"])}, None

    monkeypatch.setattr(source, "_get", get)
    return source, state, Repository()


def test_attachment_changes_trigger_sync_without_page_version_changes(monkeypatch):
    source, state, repo = source_fixture(monkeypatch)
    assert source.poll(repo) == 1
    assert source.poll(repo) == 0
    state["attachments"][0]["version"]["number"] = 2
    assert source.poll(repo) == 1
    state["attachments"][0]["title"] = "renamed.pdf"
    assert source.poll(repo) == 1
    state["attachments"] = []
    assert source.poll(repo) == 1
    assert [event.revision for event in repo.events] == [1, 2, 3, 4]
    assert all(event.metadata["confluence_version"] == 1 for event in repo.events)
    assert repo.events[-1].metadata[MANIFEST_KEY] == []
    assert all(event.metadata["acl_tokens"] == ["group:engineering"] for event in repo.events)
    assert "test-token" not in json.dumps([event.model_dump() for event in repo.events])


def test_page_removal_and_restore_include_attachment_lifecycle(monkeypatch):
    source, state, repo = source_fixture(monkeypatch)
    source.poll(repo)
    saved_page = state["page"]
    state["page"] = None
    assert source.poll(repo) == 1
    assert repo.events[-1].operation == "delete"
    state["page"] = saved_page
    assert source.poll(repo) == 1
    assert repo.events[-1].revision == 3
    assert len(repo.events[-1].metadata[MANIFEST_KEY]) == 1


def test_attachment_listing_error_does_not_advance_cursor_or_remove_existing_data(monkeypatch):
    source, state, repo = source_fixture(monkeypatch)
    source.poll(repo)
    cursors = dict(repo.cursors)
    state["attachments"] = ConfluenceError("Confluence 返回 HTTP 403")
    with pytest.raises(ConfluenceError):
        source.poll(repo)
    assert repo.cursors == cursors
    assert len(repo.events) == 1


def test_disabling_attachment_sync_removes_old_manifest_on_next_poll(monkeypatch):
    source, state, repo = source_fixture(monkeypatch)
    source.poll(repo)
    source.attachments_enabled = False
    assert source.poll(repo) == 1
    assert repo.events[-1].metadata[MANIFEST_KEY] == []
    assert source.poll(repo) == 0


def test_page_webhook_refreshes_attachments_even_if_page_is_unchanged(monkeypatch):
    source, state, repo = source_fixture(monkeypatch)
    source.poll(repo)
    state["attachments"][0]["version"]["number"] = 2
    source._refresh_page(repo, Session(), {"10": "ENG"}, "100", None)
    assert repo.events[-1].metadata[MANIFEST_KEY][0]["version"] == 2
    assert len(repo.events) == 2


def test_inherited_acl_changes_apply_to_unchanged_attachments(monkeypatch):
    source, state, repo = source_fixture(monkeypatch)
    source.acl_mode = "inherit"
    readers = ["user:7"]
    monkeypatch.setattr(source, "_permission_client", lambda stack: SimpleNamespace(readers=lambda *args: readers))
    assert source.poll(repo) == 1
    readers[:] = ["user:8"]
    assert source.poll(repo) == 1
    assert repo.events[-1].metadata["acl_tokens"] == ["user:8"]


@pytest.mark.parametrize("cloud", [True, False])
def test_complete_attachment_pagination_and_format_filtering(monkeypatch, cloud):
    source = ConfluenceSource(settings(**({} if cloud else {"GOV_SERVICE_AGENT_CONFLUENCE_EDITION": "data_center"})))
    create = cloud_attachment if cloud else dc_attachment
    field = "cursor" if cloud else "start"
    results = [
        ({"results": [create(), create(attachment_id="201", filename="skip.png")]}, f"https://untrusted.test/ignored?{field}=100"),
        ({"results": [create(attachment_id="202", filename="manual.docx")]}, None),
    ]
    calls = []

    def get(session, path, params):
        calls.append((path, dict(params)))
        return results.pop(0)

    monkeypatch.setattr(source, "_get", get)
    snapshots = list_page_attachments(source, Session(), "100")
    assert [item["id"] for item in snapshots] == ["200", "202"]
    assert calls[0][0] == ("/pages/100/attachments" if cloud else "/content/100/child/attachment")
    assert calls[1][1][field] == "100"


@pytest.mark.parametrize("mode", ["loop", "count", "wrong_parent", "missing_version"])
def test_invalid_attachment_enumeration_fails_closed(monkeypatch, mode):
    source = ConfluenceSource(settings(GOV_SERVICE_AGENT_ATTACHMENT_MAX_PER_DOCUMENT=1))
    items = [cloud_attachment()]
    link = None
    if mode == "loop":
        link = "?cursor=repeated"
    elif mode == "count":
        items.append(cloud_attachment(attachment_id="201"))
    elif mode == "wrong_parent":
        items[0]["pageId"] = "999"
    else:
        items[0].pop("version")
    monkeypatch.setattr(source, "_get", lambda *args: ({"results": items}, link))
    with pytest.raises(ConfluenceError):
        list_page_attachments(source, Session(), "100")


def metadata_for(config, attachments):
    site = ConfluenceSource(config).site
    return {"confluence_site_url": site, "confluence_page_id": "100", "sync_source": "confluence",
            "sync_external_id": f"{site}/pages/100", "acl_tokens": ["group:engineering"],
            MANIFEST_KEY: [attachment_snapshot(item, "100", cloud=config.confluence_edition == "cloud").model_dump()
                           for item in attachments]}


def downloader_fixture(monkeypatch, *, config=None, item=None, responses=(), public_responses=()):
    config = config or settings()
    item = item or cloud_attachment()
    downloader = ConfluenceAttachmentDownloader(config, metadata_for(config, [item]), "doc-test")
    private, public = Session(responses), Session(public_responses)
    monkeypatch.setattr(downloader.source, "_session", lambda: private)
    monkeypatch.setattr(downloader.source, "_get", lambda *args: (copy.deepcopy(item), None))
    monkeypatch.setattr(requests, "Session", lambda: public)
    return downloader, private, public


@pytest.mark.parametrize("scoped", [False, True])
def test_cloud_download_pins_version_and_does_not_forward_auth_to_cdn(monkeypatch, scoped):
    config = settings(GOV_SERVICE_AGENT_CONFLUENCE_CLOUD_ID="cloud-123" if scoped else "")
    downloader, private, public = downloader_fixture(
        monkeypatch, config=config,
        responses=[Response(302, headers={"Location": "https://api.media.atlassian.com/file/1/binary?token=secret"})],
        public_responses=[Response()],
    )
    result = downloader.download(downloader.refs[0])
    assert result.data == b"%PDFtest"
    expected = "https://api.atlassian.com/ex/confluence/cloud-123/wiki" if scoped else "https://example.atlassian.net/wiki"
    assert private.calls[0][0] == expected + "/rest/api/content/100/child/attachment/200/download?version=1"
    assert len(private.calls) == len(public.calls) == 1
    assert callable(public.auth)
    prepared = requests.Request("GET", "https://api.media.atlassian.com/file").prepare()
    assert "Authorization" not in public.auth(prepared).headers
    assert "Authorization" not in public.calls[0][1]["headers"]
    assert "token=secret" not in result.ref.url


def test_data_center_download_preserves_context_path_and_version(monkeypatch):
    config = settings(GOV_SERVICE_AGENT_CONFLUENCE_EDITION="data_center",
                      GOV_SERVICE_AGENT_CONFLUENCE_BASE_URL="https://wiki.example.test/confluence")
    downloader, private, public = downloader_fixture(monkeypatch, config=config, item=dc_attachment(), responses=[Response()])
    assert downloader.download(downloader.refs[0]).data == b"%PDFtest"
    assert private.calls[0][0] == "https://wiki.example.test/confluence/download/attachments/100/guide.pdf?version=1"
    assert not public.calls


@pytest.mark.parametrize("target", ["http://api.media.atlassian.com/file", "https://evil.test/file",
                                   "https://user:pass@api.media.atlassian.com/file", "https://127.0.0.1/file"])
def test_download_rejects_untrusted_redirects(monkeypatch, target):
    downloader, private, public = downloader_fixture(monkeypatch, responses=[Response(302, headers={"Location": target})])
    with pytest.raises(AttachmentDownloadError, match="不受信任"):
        downloader.download(downloader.refs[0])
    assert not public.calls


@pytest.mark.parametrize("response", [Response(401), Response(headers={"Content-Type": "text/html"}),
                                     Response(data=b"short"), Response(data=b"x" * 21),
                                     Response(headers={"Content-Length": "30"})])
def test_download_errors_never_return_partial_or_login_content(monkeypatch, response):
    downloader, _, _ = downloader_fixture(monkeypatch, config=settings(GOV_SERVICE_AGENT_ATTACHMENT_MAX_BYTES=20),
                                          responses=[response])
    with pytest.raises(AttachmentDownloadError):
        downloader.download(downloader.refs[0])


def test_download_revalidates_attachment_version_before_fetch(monkeypatch):
    downloader, private, public = downloader_fixture(monkeypatch)
    monkeypatch.setattr(downloader.source, "_get", lambda *args: (cloud_attachment(version=2), None))
    with pytest.raises(AttachmentDownloadError, match="版本"):
        downloader.download(downloader.refs[0])
    assert not private.calls and not public.calls


def test_download_exception_does_not_expose_signed_url(monkeypatch):
    downloader, _, _ = downloader_fixture(monkeypatch, responses=[requests.ConnectionError("https://cdn/?token=secret")])
    with pytest.raises(AttachmentDownloadError) as exc:
        downloader.download(downloader.refs[0])
    assert str(exc.value) == "ConnectionError"


def test_attachment_tasks_cannot_select_a_different_site():
    config = settings()
    metadata = metadata_for(config, [cloud_attachment()])
    metadata["confluence_site_url"] = "https://other.atlassian.net/wiki"
    with pytest.raises(ConfluenceError):
        ConfluenceAttachmentDownloader(config, metadata, "doc-test")


@pytest.mark.parametrize("payload, expected", [
    ({"event": "attachment_created", "attachment": {"id": "200", "container": {"id": "100", "type": "page"}}}, "100"),
    ({"event": "attachment_updated", "page": {"id": "100"}, "attachment": {"id": "200"}}, "100"),
    ({"eventType": "avi:confluence:deleted:attachment", "content": {"id": "200", "containerId": "100", "containerType": "page"}}, "100"),
    ({"event": "attachment_removed", "attachment": {"id": "200"}}, None),
    ({"event": "attachment_created", "attachment": {"container": {"id": "100", "type": "blogpost"}}}, None),
    ({"event": "comment_created", "page": {"id": "100"}}, None),
    ({"event": "page_updated", "page": {"id": "100"}}, "100"),
])
def test_attachment_webhooks_only_use_explicit_parent_page(payload, expected):
    assert webhook_page_id(payload) == expected


def docx_bytes(text):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                         '<w:body><w:p><w:r><w:t>' + text + '</w:t></w:r></w:p></w:body></w:document>')
    return stream.getvalue()


def pdf_bytes(text):
    import fitz
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
        return pdf.tobytes()


@pytest.mark.parametrize("filename, make_bytes", [("runbook.docx", docx_bytes), ("runbook.pdf", pdf_bytes)])
def test_real_attachment_parsing_acl_update_and_removal(monkeypatch, tmp_path, filename, make_bytes):
    config = settings(GOV_SERVICE_AGENT_ATTACHMENT_ASSET_DIR=str(tmp_path / "assets"))
    source, state, repo = source_fixture(monkeypatch, config)
    content = "Release verification requires approval from the engineering lead."
    binary = {"data": make_bytes(content)}
    state["attachments"] = [cloud_attachment(filename=filename, size=len(binary["data"]))]
    source.poll(repo)

    def download(self, ref):
        return DownloadedAttachment(ref=ref, data=binary["data"], content_type=self.attachments[ref.index].media_type,
                                    cache_path="", sha256="fixture-hash")

    monkeypatch.setattr(ConfluenceAttachmentDownloader, "download", download)
    workflow = SimpleNamespace(rag_engine=InMemoryRAGEngine(), audit_store=InMemoryAuditStore())
    payload = repo.events[-1].job_payload()
    result = process_document_index(payload, workflow=workflow, settings=config)
    assert result["attachments"]["success_count"] == 1
    chunks = workflow.rag_engine.get_document_chunks(payload["document_id"])
    attachments = [chunk for chunk in chunks if chunk.metadata.get("attachment_name") == filename]
    assert attachments and any(content in chunk.content for chunk in attachments)
    assert all(chunk.metadata["acl_tokens"] == ["group:engineering"] for chunk in attachments)
    assert all(chunk.metadata["confluence_attachment_version"] == 1 for chunk in attachments)
    assert all("version=1" in chunk.source_url for chunk in attachments)
    assert not (tmp_path / "assets").exists()
    allowed = workflow.rag_engine.retrieve("Release verification approval", access_filter({}, ["all", "group:engineering"]), top_k=10)
    denied = workflow.rag_engine.retrieve("Release verification approval", access_filter({}, ["all", "group:hr"]), top_k=10)
    assert any(source.chunk.metadata.get("attachment_name") == filename for source in allowed.sources)
    assert not denied.sources

    binary["data"] = make_bytes("Updated release policy requires approval from the security team.")
    state["attachments"][0].update(version={"number": 2}, fileSize=len(binary["data"]))
    source.poll(repo)
    process_document_index(repo.events[-1].job_payload(), workflow=workflow, settings=config)
    chunks = workflow.rag_engine.get_document_chunks(payload["document_id"])
    assert any("security team" in chunk.content for chunk in chunks)
    assert not any("engineering lead" in chunk.content for chunk in chunks)

    state["attachments"] = []
    source.poll(repo)
    process_document_index(repo.events[-1].job_payload(), workflow=workflow, settings=config)
    assert not any(chunk.metadata.get("attachment_name") for chunk in workflow.rag_engine.get_document_chunks(payload["document_id"]))
    state["page"] = None
    source.poll(repo)
    process_document_delete(repo.events[-1].job_payload(), workflow=workflow)
    assert not workflow.rag_engine.get_document_chunks(payload["document_id"])


def test_attachment_failure_preserves_previously_published_chunks(monkeypatch):
    source, state, repo = source_fixture(monkeypatch)
    state["attachments"] = []
    source.poll(repo)
    workflow = SimpleNamespace(rag_engine=InMemoryRAGEngine(), audit_store=InMemoryAuditStore())
    process_document_index(repo.events[-1].job_payload(), workflow=workflow, settings=source.settings)
    previous = workflow.rag_engine.get_document_chunks(repo.events[-1].document_id)
    state["attachments"] = [cloud_attachment()]
    source.poll(repo)

    def fail(self, ref):
        raise AttachmentDownloadError("HTTP 503")

    monkeypatch.setattr(ConfluenceAttachmentDownloader, "download", fail)
    with pytest.raises(AttachmentDownloadError):
        process_document_index(repo.events[-1].job_payload(), workflow=workflow, settings=source.settings)
    assert workflow.rag_engine.get_document_chunks(repo.events[-1].document_id) == previous


def test_legacy_word_attachment_uses_existing_conversion_pipeline(monkeypatch):
    from enterprise_kb_agent.indexing.document_parsing.legacy_doc import LegacyDocConversionResult

    source, state, repo = source_fixture(monkeypatch)
    state["attachments"] = [cloud_attachment(filename="legacy.doc", size=11)]
    source.poll(repo)
    calls = []

    def convert(**kwargs):
        calls.append(kwargs)
        return LegacyDocConversionResult(
            filename="legacy.docx", content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            data=docx_bytes("Legacy procedure requires engineering approval before deployment."),
            converter_command="test-soffice",
        )

    monkeypatch.setattr("enterprise_kb_agent.indexing.document_parsing.factory.convert_legacy_doc_to_docx", convert)
    monkeypatch.setattr(ConfluenceAttachmentDownloader, "download", lambda self, ref: DownloadedAttachment(
        ref=ref, data=b"legacy-word", content_type="application/msword", cache_path="", sha256="legacy-fixture",
    ))
    workflow = SimpleNamespace(rag_engine=InMemoryRAGEngine(), audit_store=InMemoryAuditStore())
    result = process_document_index(repo.events[-1].job_payload(), workflow=workflow, settings=source.settings)
    assert result["attachments"]["success_count"] == 1
    assert calls and calls[0]["data"] == b"legacy-word"
    assert any("Legacy procedure" in chunk.content for chunk in workflow.rag_engine.get_document_chunks(repo.events[-1].document_id))


def test_existing_page_cursor_is_upgraded_without_a_page_version_change(monkeypatch):
    source, state, repo = source_fixture(monkeypatch)
    source.poll(repo)
    key = source.prefix + "100"
    cursor = json.loads(repo.cursors[key])
    del cursor["attachments"]
    repo.cursors[key] = json.dumps(cursor)
    assert source.poll(repo) == 1
    assert repo.events[-1].revision == 2
    assert repo.events[-1].metadata[MANIFEST_KEY]


def test_attachment_parsing_failure_preserves_existing_page(monkeypatch):
    source, state, repo = source_fixture(monkeypatch)
    state["attachments"] = []
    source.poll(repo)
    workflow = SimpleNamespace(rag_engine=InMemoryRAGEngine(), audit_store=InMemoryAuditStore())
    process_document_index(repo.events[-1].job_payload(), workflow=workflow, settings=source.settings)
    before = workflow.rag_engine.get_document_chunks(repo.events[-1].document_id)
    state["attachments"] = [cloud_attachment(filename="broken.docx")]
    source.poll(repo)
    monkeypatch.setattr(ConfluenceAttachmentDownloader, "download", lambda self, ref: DownloadedAttachment(
        ref=ref, data=b"not a docx", content_type=self.attachments[ref.index].media_type, cache_path="", sha256="broken",
    ))
    with pytest.raises(AttachmentDownloadError):
        process_document_index(repo.events[-1].job_payload(), workflow=workflow, settings=source.settings)
    assert workflow.rag_engine.get_document_chunks(repo.events[-1].document_id) == before


@pytest.mark.parametrize("old_acl, new_acl, retained_acl", [
    (["all"], ["group:engineering"], ["group:engineering"]),
    (["group:engineering"], ["group:hr"], [ACL_DENY_ALL_TOKEN]),
    (["group:engineering"], ["all"], ["group:engineering"]),
])
def test_failed_attachment_cannot_keep_revoked_permissions_or_grant_access_to_old_text(
    monkeypatch, old_acl, new_acl, retained_acl,
):
    source, state, repo = source_fixture(monkeypatch)
    state["attachments"] = []
    source.poll(repo)
    workflow = SimpleNamespace(rag_engine=InMemoryRAGEngine(), audit_store=InMemoryAuditStore())
    initial = repo.events[-1].job_payload()
    initial["metadata"]["acl_tokens"] = old_acl
    process_document_index(initial, workflow=workflow, settings=source.settings)
    state["attachments"] = [cloud_attachment()]
    source.poll(repo)
    changed = repo.events[-1].job_payload()
    changed["metadata"]["acl_tokens"] = new_acl

    def fail(self, ref):
        raise AttachmentDownloadError("HTTP 503")

    monkeypatch.setattr(ConfluenceAttachmentDownloader, "download", fail)
    with pytest.raises(AttachmentDownloadError):
        process_document_index(changed, workflow=workflow, settings=source.settings)
    chunks = workflow.rag_engine.get_document_chunks(repo.events[-1].document_id)
    assert chunks and all(chunk.metadata["acl_tokens"] == retained_acl for chunk in chunks)
    assert any("Page introduction" in chunk.content for chunk in chunks)
