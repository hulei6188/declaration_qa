from __future__ import annotations

from enterprise_kb_agent.core.domain import KnowledgeChunk
from enterprise_kb_agent.search.keyword import ElasticsearchKeywordIndex, elasticsearch_chunk_document, elasticsearch_filter_clauses


def test_elasticsearch_chunk_document_contains_filter_fields():
    chunk = KnowledgeChunk(
        id="chunk-1",
        doc_id="doc-1",
        parent_id="",
        chunk_type="child",
        title="居住证办理",
        content="需要申请表。",
        audit_node="材料初审",
        status="published",
        metadata={
            "region_code": "340000",
            "catalog_name": "户政",
            "item_name": "居住证办理",
        },
    )

    document = elasticsearch_chunk_document(chunk)

    assert document["region_code"] == "340000"
    assert document["catalog_name"] == "户政"
    assert document["item_name"] == "居住证办理"
    assert document["audit_node"] == "材料初审"
    assert document["status"] == "published"
    assert document["doc_status"] == "published"


def test_elasticsearch_chunk_document_keeps_only_ocr_previews_in_metadata():
    chunk = KnowledgeChunk(
        id="chunk-image",
        doc_id="doc-1",
        parent_id="",
        chunk_type="child",
        title="图片",
        content="图片 OCR 已拆分",
        metadata={"asset_text": "A" * 900, "ocr_text": "B" * 900, "visual_summary": "C" * 900},
    )

    metadata = elasticsearch_chunk_document(chunk)["metadata"]

    assert "asset_text" not in metadata
    assert "ocr_text" not in metadata
    assert "visual_summary" not in metadata
    assert metadata["asset_text_preview"] == "A" * 500
    assert metadata["ocr_text_preview"] == "B" * 500
    assert metadata["visual_summary_preview"] == "C" * 500


def test_elasticsearch_filter_clauses_push_down_supported_filters():
    clauses = elasticsearch_filter_clauses(
        {
            "biz_type": "residence_permit",
            "region_code": ["340000", "340000000000"],
            "item_name": "居住证办理",
            "audit_node": "材料初审",
            "doc_status": "published",
            "as_of": "2026-01-01",
        }
    )

    assert clauses == [
        {"term": {"chunk_type": "child"}},
        {"terms": {"region_code": ["340000", "340000000000"]}},
        {"term": {"item_name.keyword": "居住证办理"}},
        {"term": {"audit_node": "材料初审"}},
        {"term": {"status": "published"}},
    ]


def test_elasticsearch_bulk_payload_uses_sdk_client(monkeypatch):
    captured = {}

    class FakeIndices:
        def exists(self, *, index):
            captured["exists_index"] = index
            return True

        def put_mapping(self, *, index, properties):
            captured["put_mapping"] = {"index": index, "properties": properties}

    class FakeElasticsearch:
        def __init__(self, url, **kwargs):
            captured["client_url"] = url
            captured["client_kwargs"] = kwargs
            self.indices = FakeIndices()

    class FakeNotFoundError(Exception):
        pass

    def fake_bulk(client, actions, **kwargs):
        captured["bulk_client"] = client
        captured["bulk_actions"] = actions
        captured["bulk_kwargs"] = kwargs
        return 1, []

    monkeypatch.setattr(
        "enterprise_kb_agent.search.keyword.elasticsearch_keyword_index.import_elasticsearch",
        lambda: (FakeElasticsearch, FakeNotFoundError, fake_bulk),
    )
    index = ElasticsearchKeywordIndex(url="http://es.test", index_name="chunks")
    chunk = KnowledgeChunk(
        id="chunk-1",
        doc_id="doc-1",
        parent_id="",
        chunk_type="child",
        title="远程测试",
        content="申请表需要申请人自备。",
    )

    index.upsert_chunks([chunk])

    assert captured["client_url"] == "http://es.test"
    assert captured["client_kwargs"] == {"request_timeout": 10.0}
    assert captured["exists_index"] == "chunks"
    # 已存在的索引会被追加访问控制和组织维度的 keyword 映射。
    assert captured["put_mapping"] == {
        "index": "chunks",
        "properties": {
            "acl_tokens": {"type": "keyword"},
            "space": {"type": "keyword"},
            "department": {"type": "keyword"},
            "doc_type": {"type": "keyword"},
            "owner": {"type": "keyword"},
            "tags": {"type": "keyword"},
        },
    }
    assert captured["bulk_client"] is index._client
    assert captured["bulk_kwargs"] == {"refresh": True}
    assert captured["bulk_actions"] == [
        {
            "_op_type": "index",
            "_index": "chunks",
            "_id": "chunk-1",
            "_source": {
                "acl_tokens": ["all"],
                "space": "",
                "department": "",
                "doc_type": "",
                "owner": "",
                "tags": "",
                "doc_id": "doc-1",
                "chunk_type": "child",
                "title": "远程测试",
                "content": "申请表需要申请人自备。",
                "region_code": "",
                "region_key": "",
                "policy_version": "",
                "source_version": "",
                "catalog_name": "",
                "catalog_subitem_name": "",
                "item_code": "",
                "item_name": "",
                "item_type": "",
                "ssqd_code": "",
                "ssqd_id": "",
                "theme_code": "",
                "service_object": "",
                "audit_node": "",
                "status": "published",
                "doc_status": "published",
                "metadata": {},
            },
        }
    ]


def test_elasticsearch_search_many_uses_msearch(monkeypatch):
    captured = {}

    class FakeIndices:
        def exists(self, *, index):
            return True

        def put_mapping(self, *, index, properties):
            return None

    class FakeElasticsearch:
        def __init__(self, url, **kwargs):
            self.indices = FakeIndices()

        def msearch(self, **kwargs):
            captured["msearch_kwargs"] = kwargs
            return {
                "responses": [
                    {"hits": {"hits": [{"_id": "chunk-a", "_score": 4.0}, {"_id": "chunk-b", "_score": 2.0}]}},
                    {"hits": {"hits": [{"_id": "chunk-c", "_score": 3.0}]}},
                ]
            }

    class FakeNotFoundError(Exception):
        pass

    monkeypatch.setattr(
        "enterprise_kb_agent.search.keyword.elasticsearch_keyword_index.import_elasticsearch",
        lambda: (FakeElasticsearch, FakeNotFoundError, lambda client, actions, **kwargs: (0, [])),
    )
    index = ElasticsearchKeywordIndex(url="http://es.test", index_name="chunks")

    results = index.search_many(
        [
            {"index": 3, "query": "办理时限"},
            {"index": 5, "query": "申请材料"},
        ],
        {"item_name": "居住证办理"},
        [8, 4],
    )

    assert results == {
        3: [("chunk-a", 1.0), ("chunk-b", 0.5)],
        5: [("chunk-c", 1.0)],
    }
    assert captured["msearch_kwargs"]["searches"] == [
        {"index": "chunks"},
        {
            "size": 8,
            "_source": False,
            "query": {
                "bool": {
                    "must": [
                        {
                            "multi_match": {
                                "query": "办理时限",
                                "fields": ["content^3", "title^2", "item_name^2", "catalog_name"],
                                "type": "best_fields",
                            }
                        }
                    ],
                    "filter": [
                        {"term": {"chunk_type": "child"}},
                        {"term": {"item_name.keyword": "居住证办理"}},
                    ],
                }
            },
        },
        {"index": "chunks"},
        {
            "size": 4,
            "_source": False,
            "query": {
                "bool": {
                    "must": [
                        {
                            "multi_match": {
                                "query": "申请材料",
                                "fields": ["content^3", "title^2", "item_name^2", "catalog_name"],
                                "type": "best_fields",
                            }
                        }
                    ],
                    "filter": [
                        {"term": {"chunk_type": "child"}},
                        {"term": {"item_name.keyword": "居住证办理"}},
                    ],
                }
            },
        },
    ]
