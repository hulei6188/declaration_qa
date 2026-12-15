"""把企业内部知识库语料导入运行中的服务，并生成绑定了文档 ID 的评测数据集。

用法：
    python scripts/import_enterprise_kb.py --base-url http://127.0.0.1:8010

通过源事件导入，使用清单里的 revision 作为源版本号，缺省为 1。
文档 ID 由服务端生成，所以评测数据集必须在导入之后生成。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Protocol

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_DIR = ROOT / "materials" / "curated" / "enterprise_kb" / "internet-company-v1"
DEFAULT_CURATION = ROOT / "materials" / "evaluation" / "enterprise-kb-v1-curation.json"
DEFAULT_DATASET_OUT = ROOT / "materials" / "evaluation" / "enterprise-kb-v1.json"
EVENTS_PATH = "/api/declaration-qa/knowledge/sync/events"
ORGANIZATION_KEYS = ("space", "department", "doc_type", "owner", "tags", "acl_tokens")


class KnowledgeClient(Protocol):
    """导入所需的最小 HTTP 接口。"""

    def get(self, path: str) -> Any:
        """GET 并返回解析后的 JSON。"""

    def post(self, path: str, payload: dict[str, Any]) -> Any:
        """POST JSON 并返回解析后的 JSON。"""


class HttpKnowledgeClient:
    """基于 requests 的客户端。"""

    def __init__(self, base_url: str, *, api_key: str = "", timeout_seconds: float = 600.0) -> None:
        import requests

        self._session = requests.Session()
        if api_key:
            self._session.headers["X-Gov-Service-Agent-API-Key"] = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds

    def get(self, path: str) -> Any:
        response = self._session.get(self._base_url + path, timeout=self._timeout_seconds)
        response.raise_for_status()
        return response.json()

    def post(self, path: str, payload: dict[str, Any]) -> Any:
        response = self._session.post(self._base_url + path, json=payload, timeout=self._timeout_seconds)
        response.raise_for_status()
        return response.json()


def load_manifest(corpus_dir: Path) -> dict[str, Any]:
    """读取语料清单并校验每个文件都存在。"""
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    missing = [entry["file"] for entry in manifest["documents"] if not (corpus_dir / entry["file"]).is_file()]
    if missing:
        raise FileNotFoundError(f"Corpus files listed in manifest are missing: {missing}")
    return manifest


def document_payload(corpus: str, entry: dict[str, Any], content: str) -> dict[str, Any]:
    """构造语料源事件。"""
    return {
        "title": entry["title"],
        "content": content,
        "source": corpus,
        "external_id": entry["file"],
        "operation": "upsert",
        "revision": entry.get("revision", 1),
        "metadata": {
            "effective_start_time": entry.get("effective_start_time"),
            "corpus": corpus,
            "source_file": entry["file"],
            **{key: entry[key] for key in ORGANIZATION_KEYS if key in entry},
        },
    }


def import_corpus(client: KnowledgeClient, corpus_dir: Path) -> dict[str, Any]:
    """提交所有源事件，在生成评测数据前等候对应索引任务成功。"""
    manifest = load_manifest(corpus_dir)
    corpus = str(manifest["corpus"])
    document_ids = {}
    imported: list[str] = []
    skipped: list[str] = []
    pending = {}
    for entry in manifest["documents"]:
        source_file = entry["file"]
        content = (corpus_dir / source_file).read_text(encoding="utf-8")
        response = client.post(EVENTS_PATH, document_payload(corpus, entry, content))
        document_ids[source_file] = str(response["document_id"])
        pending[response["job_id"]] = source_file
        (skipped if response["duplicate"] else imported).append(source_file)
    deadline = time.monotonic() + 1800
    while pending:
        for job_id in list(pending):
            job = client.get(f"/api/declaration-qa/index-jobs/{job_id}")
            if job["status"] in {"failed", "cancelled"}:
                raise RuntimeError(f"{pending[job_id]} 同步失败，请检查索引任务 {job_id}")
            if job["status"] == "succeeded":
                if (job.get("payload") or {}).get("outcome") == "superseded":
                    raise RuntimeError(f"{pending[job_id]} 已有更新的源版本，请更新语料清单")
                pending.pop(job_id)
        if pending:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"等待索引超时，仍有 {len(pending)} 个任务未完成")
            time.sleep(2)
    return {"corpus": corpus, "imported": imported, "skipped": skipped, "document_ids": document_ids}


def build_dataset(curation: dict[str, Any], document_ids: dict[str, str]) -> dict[str, Any]:
    """把按文件名标注的题目绑定到真实文档 ID，输出评测数据集。"""
    cases = []
    for case in curation["cases"]:
        source_files = list(case.get("source_files") or [])
        forbidden_files = list(case.get("forbidden_source_files") or [])
        unknown = [name for name in [*source_files, *forbidden_files] if name not in document_ids]
        if unknown:
            raise KeyError(f"Case {case['id']} references documents that are not imported: {unknown}")
        cases.append(
            {
                "query": case["query"],
                "user_id": int(case["user_id"]),
                "case_type": "rag",
                "expected_doc_ids": [document_ids[name] for name in source_files],
                "expected_chunk_ids": list(case.get("expected_chunk_ids") or []),
                "expected_answer_keywords": list(case.get("answer_keywords") or []),
                "tags": [curation["name"], f"type:{case['type']}", f"case:{case['id']}"],
                "severity": "critical" if case["type"] == "permission" else "medium",
                "source_metadata": {
                    "case_id": case["id"],
                    "source_files": source_files,
                    "forbidden_source_files": forbidden_files,
                    "forbidden_doc_ids": [document_ids[name] for name in forbidden_files],
                    "retrieval_unit": "chunk",
                },
            }
        )
    return {
        "name": curation["name"],
        "description": curation.get("description", ""),
        "version": 1,
        "status": "draft",
        "source": "manual",
        "knowledge_revision": str(curation.get("corpus") or ""),
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--api-key", default=os.getenv("GOV_SERVICE_AGENT_INTERNAL_API_KEY", ""))
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--curation", type=Path, default=DEFAULT_CURATION)
    parser.add_argument("--dataset-out", type=Path, default=DEFAULT_DATASET_OUT)
    args = parser.parse_args()

    client = HttpKnowledgeClient(args.base_url, api_key=args.api_key)
    result = import_corpus(client, args.corpus_dir)
    print(f"imported {len(result['imported'])} documents, skipped {len(result['skipped'])} already present")

    curation = json.loads(args.curation.read_text(encoding="utf-8"))
    dataset = build_dataset(curation, result["document_ids"])
    args.dataset_out.write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(dataset['cases'])} evaluation cases to {args.dataset_out}")


if __name__ == "__main__":
    main()
