"""钉钉官方 API 契约、目录/权限同步、正文转换与检索的离线回归。"""

import copy
import json
import sys
from types import SimpleNamespace

import pytest
import requests

from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.indexing.attachments.downloader import AttachmentDownloader
from enterprise_kb_agent.indexing.service.documents import process_document_index
from enterprise_kb_agent.indexing.sync import dingtalk, dingtalk_client
from enterprise_kb_agent.indexing.sync.dingtalk import DingTalkSource, mapped_users
from enterprise_kb_agent.indexing.sync.dingtalk_blocks import DingTalkBlockRenderer
from enterprise_kb_agent.indexing.sync.dingtalk_client import DingTalkClient, DingTalkError
from enterprise_kb_agent.rag.access import ACL_DENY_ALL_TOKEN, access_filter
from enterprise_kb_agent.rag.engine.in_memory import InMemoryRAGEngine
from enterprise_kb_agent.storage.audit import InMemoryAuditStore


def settings(**overrides):
    values = {
        "GOV_SERVICE_AGENT_DINGTALK_ENABLED": True,
        "GOV_SERVICE_AGENT_DINGTALK_APP_KEY": "app-key",
        "GOV_SERVICE_AGENT_DINGTALK_APP_SECRET": "app-secret",
        "GOV_SERVICE_AGENT_DINGTALK_CORP_ID": "ding-corp",
        "GOV_SERVICE_AGENT_DINGTALK_OPERATOR_UNION_ID": "sync-user",
        "GOV_SERVICE_AGENT_DINGTALK_WORKSPACE_IDS": "ws1",
        "GOV_SERVICE_AGENT_ACL_ENABLED": True,
    }
    return GovServiceAgentSettings(_env_file=None, **(values | overrides))


def node(node_id="doc1", *, workspace="ws1", **overrides):
    return {"nodeId": node_id, "workspaceId": workspace, "name": "Release procedure", "type": "FILE",
            "category": "ALIDOC", "extension": "adoc", "hasChildren": False,
            "permissionRole": "READER", "modifiedTime": "2026-12-15T08:00Z", "modifiedTimestamp": 100,
            **overrides}


def paragraph(text, **extra):
    return {"blockType": "paragraph", "paragraph": {"text": text}, **extra}


class Response:
    def __init__(self, data, status=200, headers=None):
        self.data, self.status_code, self.headers = data, status, headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def json(self):
        if isinstance(self.data, Exception):
            raise self.data
        return copy.deepcopy(self.data)


class Session:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
        self.closed = False

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def close(self):
        self.closed = True


def client_fixture(monkeypatch, responses):
    session = Session(responses)
    monkeypatch.setattr(dingtalk_client.requests, "Session", lambda: session)
    delays = []
    monkeypatch.setattr(dingtalk_client.time, "sleep", delays.append)
    return DingTalkClient(settings()), session, delays


TOKEN = {"accessToken": "token-one", "expireIn": 7200}


def test_client_uses_official_endpoints_headers_and_whole_document_query(monkeypatch):
    client, session, _ = client_fixture(monkeypatch, [Response(TOKEN), Response({"node": node()}),
        Response({"success": True, "result": {"data": [paragraph("完整正文")]}})])
    with client:
        assert client.node("doc1", "sync-user")["nodeId"] == "doc1"
        assert client.blocks("doc1") == [paragraph("完整正文")]
    assert session.closed
    assert session.calls[0] == ("POST", "https://api.dingtalk.com/v1.0/oauth2/accessToken", {
        "allow_redirects": False, "timeout": 10.0, "json": {"appKey": "app-key", "appSecret": "app-secret"},
    })
    assert session.calls[1][1].endswith("/v2.0/wiki/nodes/doc1")
    assert session.calls[1][2]["params"] == {"operatorId": "sync-user", "withPermissionRole": "true"}
    assert session.calls[2][1].endswith("/v1.0/doc/suites/documents/doc1/blocks")
    assert session.calls[2][2]["params"] == {"operatorId": "sync-user"}
    assert session.calls[2][2]["headers"] == {"x-acs-dingtalk-access-token": "token-one"}


def test_expired_token_is_refreshed_once(monkeypatch):
    client, session, _ = client_fixture(monkeypatch, [Response(TOKEN), Response({"code": "InvalidAuthentication"}, 401),
        Response({"accessToken": "token-two", "expireIn": 7200}), Response({"node": node()})])
    assert client.node("doc1", "sync-user")
    assert session.calls[-1][2]["headers"]["x-acs-dingtalk-access-token"] == "token-two"
    assert sum(call[0] == "POST" for call in session.calls) == 2


@pytest.mark.parametrize("status", [429, 500, 503])
def test_transient_errors_have_bounded_retries(monkeypatch, status):
    client, session, delays = client_fixture(monkeypatch, [Response(TOKEN), Response({"code": "busy"}, status, {"Retry-After": "999"}),
        Response({"code": "busy"}, status), Response({"node": node()})])
    assert client.node("doc1", "sync-user")
    assert delays == [10.0, 1.0]


def test_timeout_errors_and_api_errors_do_not_leak_credentials_or_bodies(monkeypatch):
    client, _, _ = client_fixture(monkeypatch, [requests.Timeout("app-secret token-one private body")] * 3)
    with pytest.raises(DingTalkError) as error:
        client.node("doc1", "sync-user")
    assert all(value not in str(error.value) for value in ["app-secret", "token-one", "private body"])
    client, _, _ = client_fixture(monkeypatch, [Response(TOKEN), Response({"code": "missingScope", "message": "app-secret private body"}, 403)])
    with pytest.raises(DingTalkError) as error:
        client.node("doc1", "sync-user")
    assert "private body" not in str(error.value) and not error.value.inaccessible


@pytest.mark.parametrize("data", [{"accessToken": "token"}, {"accessToken": "", "expireIn": 20},
                                   {"accessToken": "token", "expireIn": 0}, []])
def test_invalid_token_payload_fails_closed(monkeypatch, data):
    client, _, _ = client_fixture(monkeypatch, [Response(data)])
    with pytest.raises(DingTalkError):
        client.node("doc1", "sync-user")


def test_api_node_pagination_uses_documented_limit_and_cursor(monkeypatch):
    client, session, _ = client_fixture(monkeypatch, [Response(TOKEN), Response({"nodes": [node()], "nextToken": "next-1"}),
        Response({"nodes": [node("doc2")], "nextToken": ""})])
    assert [item["nodeId"] for item in client.children("root1")] == ["doc1", "doc2"]
    assert session.calls[-1][2]["params"] == {
        "parentNodeId": "root1", "maxResults": 50, "withPermissionRole": "true", "nextToken": "next-1", "operatorId": "sync-user",
    }


def test_repeated_node_cursor_is_an_error(monkeypatch):
    client, _, _ = client_fixture(monkeypatch, [Response(TOKEN), Response({"nodes": [node()], "nextToken": "again"}),
        Response({"nodes": [node("doc2")], "nextToken": "again"})])
    with pytest.raises(DingTalkError, match="游标"):
        list(client.children("root1"))


@pytest.mark.parametrize("change", [{"permissionRole": None}, {"permissionRole": "ADMIN_UNKNOWN"}, {"nodeId": "wrong"}])
def test_invalid_node_permissions_or_identity_are_rejected(monkeypatch, change):
    client, _, _ = client_fixture(monkeypatch, [Response(TOKEN), Response({"node": node(**change)})])
    with pytest.raises(DingTalkError):
        client.node("doc1", "sync-user")


def test_workspace_must_belong_to_configured_corporation(monkeypatch):
    client, _, _ = client_fixture(monkeypatch, [Response(TOKEN), Response({"workspace": {
        "workspaceId": "ws1", "corpId": "another-corp", "rootNodeId": "root1", "permissionRole": "READER",
    }})])
    with pytest.raises(DingTalkError, match="企业"):
        client.workspace("ws1")


@pytest.mark.parametrize("data", [{"success": False, "result": {"data": []}}, {"success": True, "result": {}},
                                   {"success": True, "result": {"data": {}}}])
def test_document_api_does_not_accept_partial_or_failed_responses(monkeypatch, data):
    client, _, _ = client_fixture(monkeypatch, [Response(TOKEN), Response(data)])
    with pytest.raises(DingTalkError):
        client.blocks("doc1")


def test_renderer_preserves_headings_rich_text_lists_nested_content_and_tables():
    blocks = [
        {"blockType": "heading", "heading": {"text": "发布规范", "level": 2}},
        {"blockType": "paragraph", "paragraph": {}, "children": [
            {"elementType": "text", "properties": {"text": "请阅读"}},
            {"elementType": "link", "properties": {"href": "https://private.test/download.pdf"}, "children": [{"text": "审批说明"}]},
        ]},
        {"blockType": "callout", "callout": {}, "children": [paragraph("重要提示")]},
        {"blockType": "columns", "columns": {"size": 2}, "children": [paragraph("第一栏"), paragraph("第二栏")]},
        {"blockType": "orderedList", "orderedList": {"list": {"level": 1}}, "children": [{"text": "审核"}]},
        {"blockType": "blockquote", "blockquote": {"text": "引用规则"}},
        {"blockType": "table", "table": {"rolSize": 2, "colSize": 2, "cells": [["服务", "责任人"], ["A|B", "张三\n李四"]]}},
    ]
    text = DingTalkBlockRenderer().render(blocks)
    assert "## 发布规范" in text and "请阅读审批说明" in text
    assert "重要提示" in text and "第一栏" in text and "第二栏" in text
    assert "  1. 审核" in text and "> 引用规则" in text
    assert "| A\\|B | 张三<br>李四 |" in text
    assert "private.test" not in text


def test_renderer_supports_nested_table_rows_and_cells():
    blocks = [{"blockType": "table", "table": {"rolSize": 1, "colSize": 2}, "children": [
        {"blockType": "tableRow", "children": [
            {"blockType": "tableCell", "children": [paragraph("姓名")]},
            {"blockType": "tableCell", "children": [paragraph("电话")]},
        ]},
    ]}]
    assert "| 姓名 | 电话 |" in DingTalkBlockRenderer().render(blocks)


def test_renderer_reports_unsupported_content_without_fetching_images():
    renderer = DingTalkBlockRenderer()
    text = renderer.render([paragraph("正文", children=[{"elementType": "image", "properties": {"src": "http://127.0.0.1/"}}]),
                            {"blockType": "Undefined"}])
    assert text == "正文"
    assert renderer.unsupported == {"image": 1, "Undefined": 1}


@pytest.mark.parametrize("blocks", [[paragraph("one", id="same"), paragraph("two", id="same")],
    [{"blockType": "heading", "heading": {"level": 8}}],
    [{"blockType": "table", "table": {"rolSize": 2, "colSize": 2, "cells": [["incomplete"]]}}],
    [{"blockType": "paragraph", "paragraph": {"text": 123}}],
    [{"blockType": "paragraph", "children": "invalid"}], ["invalid"],
])
def test_renderer_rejects_malformed_and_incomplete_content(blocks):
    with pytest.raises(DingTalkError):
        DingTalkBlockRenderer().render(blocks)


def test_renderer_limits_size_depth_and_block_count():
    with pytest.raises(DingTalkError):
        DingTalkBlockRenderer(max_chars=3).render([paragraph("too long")])
    with pytest.raises(DingTalkError):
        DingTalkBlockRenderer(max_blocks=1).render([paragraph("one"), paragraph("two")])
    block = paragraph("deep")
    for _ in range(34):
        block = {"blockType": "callout", "children": [block]}
    with pytest.raises(DingTalkError):
        DingTalkBlockRenderer().render([block])


class Repository:
    def __init__(self):
        self.cursors, self.events = {}, []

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


class FakeClient:
    def __init__(self):
        self.nodes = {"doc1": node()}
        self.tree = {"root-ws1": ["doc1"], "root-ws2": []}
        self.roles = {("doc1", "user-a"): "READER", ("doc1", "user-b"): "NONE"}
        self.contents = {"doc1": [paragraph("Release verification requires engineering approval.")]}
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def workspace(self, workspace_id):
        self.calls.append(("workspace", workspace_id))
        return {"workspaceId": workspace_id, "corpId": "ding-corp", "rootNodeId": "root-" + workspace_id, "permissionRole": "READER"}

    def children(self, parent_id):
        self.calls.append(("children", parent_id))
        items = self.tree[parent_id]
        if isinstance(items, Exception):
            raise items
        return [copy.deepcopy(self.nodes[item]) for item in items]

    def node(self, node_id, operator_id):
        self.calls.append(("node", node_id, operator_id))
        if node_id not in self.nodes:
            raise DingTalkError("节点不存在", status=404, code="nodeNotExist")
        result = copy.deepcopy(self.nodes[node_id])
        if operator_id != "sync-user":
            role = self.roles.get((node_id, operator_id), "NONE")
            if isinstance(role, Exception):
                raise role
            result["permissionRole"] = role
        return result

    def blocks(self, node_id):
        self.calls.append(("blocks", node_id))
        value = self.contents[node_id]
        if isinstance(value, Exception):
            raise value
        return copy.deepcopy(value)


def source_fixture(monkeypatch, tmp_path, **overrides):
    path = tmp_path / "directory.json"
    path.write_text(json.dumps({"users": {
        "1001": {"dingtalk_union_id": "user-a", "departments": ["engineering"]},
        "1002": {"dingtalk_union_id": "user-b", "departments": ["hr"]},
    }}), encoding="utf-8")
    config = settings(GOV_SERVICE_AGENT_ACL_DIRECTORY_FILE=str(path), **overrides)
    source, client, repo = DingTalkSource(config), FakeClient(), Repository()
    monkeypatch.setattr(dingtalk, "DingTalkClient", lambda settings: client)
    return source, client, repo


def test_poll_is_idempotent_and_detects_content_only_and_permission_only_changes(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path)
    assert source.poll(repo) == 1
    assert source.poll(repo) == 0
    assert repo.events[-1].metadata["acl_tokens"] == ["user:1001"]
    client.contents["doc1"] = [paragraph("Updated procedure even with unchanged modifiedTime.")]
    assert source.poll(repo) == 1
    client.roles[("doc1", "user-a")] = "NONE"
    client.roles[("doc1", "user-b")] = "READER"
    assert source.poll(repo) == 1
    assert repo.events[-1].metadata["acl_tokens"] == ["user:1002"]
    assert [event.revision for event in repo.events] == [1, 2, 3]
    assert len({event.document_id for event in repo.events}) == 1
    assert "app-secret" not in json.dumps([event.model_dump() for event in repo.events])


def test_recursive_tree_reads_only_online_text_documents(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path)
    client.nodes.update({"folder": node("folder", type="FOLDER", hasChildren=True),
                         "doc2": node("doc2"), "pdf": node("pdf", category="DOCUMENT", extension="pdf"),
                         "sheet": node("sheet", extension="axls")})
    client.tree["root-ws1"] = ["folder", "sheet", "pdf"]
    client.tree["folder"] = ["doc1", "doc2"]
    client.contents["doc2"] = [paragraph("Second document")]
    assert source.poll(repo) == 2
    assert {event.metadata["dingtalk_node_id"] for event in repo.events} == {"doc1", "doc2"}
    assert not any(call == ("blocks", "pdf") or call == ("blocks", "sheet") for call in client.calls)
    assert repo.events[-1].metadata["acl_tokens"] == [ACL_DENY_ALL_TOKEN]


def test_delete_restore_and_moving_between_workspaces_keep_stable_identity(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path, GOV_SERVICE_AGENT_DINGTALK_WORKSPACE_IDS="ws1,ws2")
    source.poll(repo)
    original = client.nodes.pop("doc1")
    client.tree["root-ws1"] = []
    assert source.poll(repo) == 1 and repo.events[-1].operation == "delete"
    client.nodes["doc1"] = original | {"workspaceId": "ws2"}
    client.tree["root-ws2"] = ["doc1"]
    assert source.poll(repo) == 1 and repo.events[-1].operation == "upsert"
    assert repo.events[-1].metadata["dingtalk_workspace_id"] == "ws2"
    assert [event.revision for event in repo.events] == [1, 2, 3]
    assert len({event.document_id for event in repo.events}) == 1


def test_pagination_drift_does_not_delete_a_document_that_still_exists(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path)
    source.poll(repo)
    client.tree["root-ws1"] = []
    assert source.poll(repo) == 0
    assert len(repo.events) == 1


def test_moved_out_of_scope_document_is_removed(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path)
    source.poll(repo)
    client.tree["root-ws1"] = []
    client.nodes["doc1"]["workspaceId"] = "ws2"
    assert source.poll(repo) == 1
    assert repo.events[-1].operation == "delete"


def test_stopping_a_workspace_does_not_delete_its_historical_documents(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path)
    source.poll(repo)
    source.workspace_ids = {"ws2"}
    assert source.poll(repo) == 0
    assert len(repo.events) == 1


def test_explicit_document_type_change_removes_old_text(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path, GOV_SERVICE_AGENT_DINGTALK_WORKSPACE_IDS="",
                                        GOV_SERVICE_AGENT_DINGTALK_DOCUMENT_IDS="doc1")
    source.poll(repo)
    client.nodes["doc1"]["extension"] = "axls"
    assert source.poll(repo) == 1
    assert repo.events[-1].operation == "delete"


def test_lost_service_account_access_removes_cached_document(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path)
    source.poll(repo)
    client.nodes["doc1"]["permissionRole"] = "NONE"
    assert source.poll(repo) == 1
    assert repo.events[-1].operation == "delete"


def test_new_explicit_unsupported_document_is_not_silently_imported(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path, GOV_SERVICE_AGENT_DINGTALK_WORKSPACE_IDS="",
                                        GOV_SERVICE_AGENT_DINGTALK_DOCUMENT_IDS="doc1")
    client.nodes["doc1"]["extension"] = "pdf"
    client.nodes["doc1"]["category"] = "DOCUMENT"
    with pytest.raises(DingTalkError, match="adoc"):
        source.poll(repo)
    assert not repo.events


@pytest.mark.parametrize("failure", [DingTalkError("分页失败", status=503), DingTalkError("应用权限错误", status=403, code="missingScope")])
def test_incomplete_enumeration_cannot_advance_cursors_or_delete_data(monkeypatch, tmp_path, failure):
    source, client, repo = source_fixture(monkeypatch, tmp_path)
    source.poll(repo)
    before = dict(repo.cursors)
    client.tree["root-ws1"] = failure
    with pytest.raises(DingTalkError):
        source.poll(repo)
    assert repo.cursors == before and len(repo.events) == 1


def test_permission_api_failure_is_not_treated_as_public_access(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path)
    source.poll(repo)
    client.roles[("doc1", "user-b")] = DingTalkError("missing scope", status=403, code="missingScope")
    with pytest.raises(DingTalkError):
        source.poll(repo)
    assert len(repo.events) == 1
    client.roles[("doc1", "user-b")] = DingTalkError("user denied", status=403, code="permissionDenied")
    assert source.poll(repo) == 0


def test_explicit_document_ids_work_without_workspace_enumeration(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path, GOV_SERVICE_AGENT_DINGTALK_WORKSPACE_IDS="",
                                        GOV_SERVICE_AGENT_DINGTALK_DOCUMENT_IDS="doc1")
    assert source.poll(repo) == 1
    assert not any(call[0] == "children" for call in client.calls)
    assert ("workspace", "ws1") in client.calls


def test_failed_content_read_does_not_publish_title_only_as_a_success(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path)
    source.poll(repo)
    client.contents["doc1"] = DingTalkError("读取超时", status=503)
    with pytest.raises(DingTalkError):
        source.poll(repo)
    assert len(repo.events) == 1


def test_revision_race_rereads_content_before_committing(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path)
    original = repo.accept_page
    first = True

    def accept(key, expected, page):
        nonlocal first
        if first:
            first = False
            client.contents["doc1"] = [paragraph("Fresh content after cursor race")]
            return None
        return original(key, expected, page)

    monkeypatch.setattr(repo, "accept_page", accept)
    assert source.poll(repo) == 1
    assert "Fresh content" in repo.events[-1].content
    assert client.calls.count(("blocks", "doc1")) == 2


def test_document_modified_during_read_is_retried(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path)
    first = True
    original = client.blocks

    def blocks(node_id):
        nonlocal first
        old = original(node_id)
        if first:
            first = False
            client.nodes[node_id]["modifiedTimestamp"] += 1
            client.contents[node_id] = [paragraph("Fresh content after concurrent editing")]
        return old

    monkeypatch.setattr(client, "blocks", blocks)
    assert source.poll(repo) == 1
    assert "Fresh content" in repo.events[-1].content


def test_directory_loop_duplicate_and_size_limit_fail_without_writing(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path)
    client.tree["root-ws1"] = ["doc1", "doc1"]
    with pytest.raises(DingTalkError):
        source.poll(repo)
    assert not repo.events
    client.tree["root-ws1"] = ["doc1"]
    source.settings.dingtalk_max_nodes = 1
    with pytest.raises(DingTalkError):
        source.poll(repo)


def test_user_directory_reloads_and_acl_ceiling_only_restricts(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path, GOV_SERVICE_AGENT_DINGTALK_ACL_TOKENS="dept:engineering")
    client.roles[("doc1", "user-b")] = "READER"
    assert source.poll(repo) == 1
    assert repo.events[-1].metadata["acl_tokens"] == ["user:1001"]
    path = tmp_path / "directory.json"
    path.write_text(json.dumps({"users": {"1002": {"dingtalk_union_id": "user-b", "departments": ["hr"]}}}), encoding="utf-8")
    assert source.poll(repo) == 1
    assert repo.events[-1].metadata["acl_tokens"] == [ACL_DENY_ALL_TOKEN]


@pytest.mark.parametrize("contents", ['{"users":{"1":{},"1":{}}}',
    '{"users":{"1":{"dingtalk_union_id":"same"},"2":{"dingtalk_union_id":"same"}}}',
    '{"users":{"01":{"dingtalk_union_id":"user-a"}}}', '{"users":[]}'])
def test_invalid_or_ambiguous_user_mapping_is_rejected(tmp_path, contents):
    path = tmp_path / "bad.json"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(DingTalkError):
        mapped_users(settings(GOV_SERVICE_AGENT_ACL_DIRECTORY_FILE=str(path)), [])


def test_fixed_acl_requires_explicit_configuration():
    with pytest.raises(ValueError):
        DingTalkSource(settings(GOV_SERVICE_AGENT_DINGTALK_ACL_MODE="fixed"))
    source = DingTalkSource(settings(GOV_SERVICE_AGENT_DINGTALK_ACL_MODE="fixed", GOV_SERVICE_AGENT_DINGTALK_ACL_TOKENS="group:engineering"))
    assert source.ceiling == ["group:engineering"]
    with pytest.raises(ValueError):
        DingTalkSource(settings(GOV_SERVICE_AGENT_DINGTALK_ACL_MODE="fixed", GOV_SERVICE_AGENT_DINGTALK_ACL_TOKENS="all,group:engineering"))


def test_real_ingestion_applies_acl_and_updates_content_without_downloading_links(monkeypatch, tmp_path):
    source, client, repo = source_fixture(monkeypatch, tmp_path)
    client.contents["doc1"].append(paragraph("[external.pdf](http://127.0.0.1/private.pdf)"))
    source.poll(repo)

    def forbidden_download(*args, **kwargs):
        raise AssertionError("DingTalk online documents must not download arbitrary links")

    monkeypatch.setattr(AttachmentDownloader, "download", forbidden_download)
    workflow = SimpleNamespace(rag_engine=InMemoryRAGEngine(), audit_store=InMemoryAuditStore())
    result = process_document_index(repo.events[-1].job_payload(), workflow=workflow, settings=source.settings)
    assert result["chunks_indexed"] > 0
    allowed = workflow.rag_engine.retrieve("Release verification engineering approval", access_filter({}, ["all", "user:1001"]), top_k=10)
    denied = workflow.rag_engine.retrieve("Release verification engineering approval", access_filter({}, ["all", "user:1002"]), top_k=10)
    assert allowed.sources and not denied.sources
    assert all(source.chunk.source_url == "https://alidocs.dingtalk.com/i/nodes/doc1" for source in allowed.sources)
    client.roles[("doc1", "user-a")] = "NONE"
    client.roles[("doc1", "user-b")] = "READER"
    client.contents["doc1"] = [paragraph("Updated release verification requires security approval.")]
    source.poll(repo)
    process_document_index(repo.events[-1].job_payload(), workflow=workflow, settings=source.settings)
    chunks = workflow.rag_engine.get_document_chunks(repo.events[-1].document_id)
    assert all(chunk.metadata["acl_tokens"] == ["user:1002"] for chunk in chunks)
    assert any("security approval" in chunk.content for chunk in chunks)
    assert not any("engineering approval" in chunk.content for chunk in chunks)


def test_poll_once_worker_registers_dingtalk_without_loading_models(monkeypatch):
    from enterprise_kb_agent.indexing import worker

    config = settings(GOV_SERVICE_AGENT_DATABASE_URL="postgresql+psycopg://unused")
    calls = []
    monkeypatch.setattr(worker, "get_settings", lambda: config)
    monkeypatch.setattr(worker, "DingTalkSource", lambda config: SimpleNamespace(poll=lambda repo: calls.append("poll")))
    monkeypatch.setattr(worker, "create_engine", lambda *args, **kwargs: SimpleNamespace(dispose=lambda: calls.append("dispose")))
    monkeypatch.setattr(worker, "SyncRepository", lambda engine: object())
    monkeypatch.setattr(sys, "argv", ["worker", "--poll-once"])
    worker.main()
    assert calls == ["poll", "dispose"]
