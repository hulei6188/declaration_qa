"""构建覆盖办事指南正文与附件的 RAG/Agent 综合评测集。"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable

from sqlalchemy import bindparam, create_engine, text

from gov_service_agent.api.schemas import EvaluationCaseRequest
from gov_service_agent.application.evals.pii import sanitize_text
from gov_service_agent.core.config import get_settings


HERE = Path(__file__).resolve().parent
CURATED_ROOT = HERE.parent / "curated" / "declaration_qa" / "2026-07-20-ahzwfw-diverse-rich-20"
CURATED_ROOT_LABEL = "materials/curated/declaration_qa/2026-07-20-ahzwfw-diverse-rich-20"
MANIFEST = CURATED_ROOT / "manifest.json"
BASE_RAG_DATASET = HERE / "database-retrieval-golden-v1.json"
OUTPUT = HERE / "ahzwfw-docs-attachments-rag-agent-v1.json"
DATASET_NAME = "ahzwfw-docs-attachments-rag-agent-v1"

CHUNKS_SQL = text(
    """
    SELECT d.document_uid,
           d.title AS source_file,
           COALESCE(d.metadata->>'knowledge_revision', '') AS knowledge_revision,
           c.chunk_uid,
           c.chunk_index,
           c.content,
           COALESCE(c.metadata->>'heading_path', '') AS heading_path,
           COALESCE(c.metadata->>'attachment_name', '') AS attachment_name,
           COALESCE(c.metadata->>'attachment_type', '') AS attachment_type,
           COALESCE(c.metadata->>'attachment_role', '') AS attachment_role,
           COALESCE(c.metadata->>'section_path', '') AS section_path
    FROM declaration_qa.documents d
    JOIN declaration_qa.chunks c ON c.document_id = d.id
    WHERE d.status = 'published'
      AND c.status = 'published'
      AND d.title IN :source_files
    ORDER BY d.title, c.chunk_index, c.id
    """
).bindparams(bindparam("source_files", expanding=True))

SUPPLEMENTAL_RAG_SPECS = [
    {
        "source_file": "guide_b8cb1385f3db4f9f857b296cc77b0df4.md",
        "query": "中医专长医师资格认定有年龄限制吗？",
        "intent": "eligibility",
        "scope": "body",
        "heading_contains": "常见问题 > Q2:",
        "answer_keywords": ["没有"],
    },
    {
        "source_file": "guide_b8cb1385f3db4f9f857b296cc77b0df4.md",
        "query": "申请中医专长医师资格认定要准备多少份典型病案？",
        "intent": "material_requirement",
        "scope": "body",
        "heading_contains": "申请材料 > 4. 病案资料",
        "content_contains": "总数不少于 20 份",
        "answer_keywords": ["每年至少 4 份", "不少于 20 份"],
    },
    {
        "source_file": "guide_b8cb1385f3db4f9f857b296cc77b0df4.md",
        "query": "中医专长医师资格认定承诺多少个工作日办结？",
        "intent": "handling_deadline",
        "scope": "body",
        "heading_contains": "办理时限",
        "content_contains": "承诺办结时限",
        "answer_keywords": ["16 个工作日"],
    },
    {
        "source_file": "guide_b8cb1385f3db4f9f857b296cc77b0df4.md",
        "query": "传统医学师承人员备案表要填几份，分别由谁留存？",
        "intent": "form_guidance",
        "scope": "attachment",
        "attachment_name": "安徽省传统医学师承人员备案表.xlsx",
        "content_contains": "一式4份",
        "answer_keywords": ["一式4份", "指导老师", "师承人员"],
    },
    {
        "source_file": "guide_b8cb1385f3db4f9f857b296cc77b0df4.md",
        "query": "中医专长医师资格认定流程图中哪些情况会被退回补正？",
        "intent": "flow_exception",
        "scope": "attachment",
        "attachment_name": "流程图.jpg",
        "content_contains": "现场审查不合格",
        "answer_keywords": ["材料不全", "现场审查不合格", "补正"],
    },
    {
        "source_file": "guide_b8cb1385f3db4f9f857b296cc77b0df4.md",
        "query": "医师资格证书范本需要填写哪些身份和发证信息？",
        "intent": "certificate_fields",
        "scope": "attachment",
        "attachment_name": "资格证.jpg",
        "content_contains": "证书编码",
        "answer_keywords": ["证书编码", "签发日期", "发证机关"],
    },
    {
        "source_file": "guide_cc773a18f201448ba6d12e57ffcdf431.md",
        "query": "港澳律师事务所派驻代表申请书要填写哪些申请人和代表机构信息？",
        "intent": "form_fields",
        "scope": "attachment",
        "attachment_name": "派驻代表申请书.doc",
        "content_contains": "申请人情况",
        "answer_keywords": ["申请人名称", "总部地址", "代表机构名称", "业务范围"],
    },
    {
        "source_file": "guide_cc773a18f201448ba6d12e57ffcdf431.md",
        "query": "行政许可决定书要求获准律师在几日内到哪里领取执业证？",
        "intent": "result_delivery",
        "scope": "attachment",
        "attachment_name": "准予行政许可决定书.jpg",
        "content_contains": "10 日内",
        "answer_keywords": ["10 日内", "省政务服务中心司法厅窗口"],
    },
]

FORBIDDEN_INFORMATIONAL_TOOLS = [
    "appointment_book",
    "appointment_cancel",
    "application_submit",
    "complaint_submit",
]


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    documents = {Path(item["files"]["markdown"]).name: item for item in manifest["documents"]}
    source_files = set(documents)
    rows = load_rows(source_files)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[str(row["source_file"])].append(row)
    ensure_published_coverage(source_files, by_source)

    base = json.loads(BASE_RAG_DATASET.read_text(encoding="utf-8"))
    rag_cases = [
        normalize_base_case(case, by_source[str((case.get("apply_context") or {}).get("source_file") or "")])
        for case in base.get("cases") or []
    ]
    rag_cases.extend(
        build_supplemental_rag_case(spec, documents[spec["source_file"]], by_source[spec["source_file"]])
        for spec in SUPPLEMENTAL_RAG_SPECS
    )
    rag_cases.extend(build_attachment_inventory_cases(rag_cases, documents, by_source))
    agent_cases = build_agent_cases(rag_cases, documents)
    cases = normalize_and_validate_cases(rag_cases + agent_cases, by_source)
    generation = build_generation(cases, rows)
    payload = {
        "name": DATASET_NAME,
        "description": (
            "基于安徽政务服务网20个真实办事指南构建的RAG与Agent综合评测集，"
            "覆盖指南正文、DOC/DOCX/PDF/XLS/XLSX/图片附件、样表、流程图和结果样本；"
            "所有检索金标均绑定当前已发布document_uid/chunk_uid。"
        ),
        "version": 1,
        "status": "draft",
        "source": "ahzwfw-curated-rag-agent-v1",
        "knowledge_revision": dataset_revision(cases),
        "generation": generation,
        "cases": cases,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(generation, ensure_ascii=False, indent=2))
    print(f"wrote {len(cases)} cases to {OUTPUT}")


def load_rows(source_files: set[str]) -> list[dict[str, Any]]:
    settings = get_settings()
    if not settings.effective_database_url:
        raise ValueError("GOV_SERVICE_AGENT_DATABASE_URL is required")
    engine = create_engine(settings.effective_database_url, future=True)
    try:
        with engine.connect() as connection:
            return [
                dict(row)
                for row in connection.execute(CHUNKS_SQL, {"source_files": sorted(source_files)}).mappings()
            ]
    finally:
        engine.dispose()


def ensure_published_coverage(
    source_files: set[str], by_source: dict[str, list[dict[str, Any]]]
) -> None:
    missing = sorted(source_files.difference(by_source))
    if missing:
        raise ValueError(f"published documents missing: {missing}")
    without_attachments = sorted(
        source for source in source_files if not any(row["attachment_name"] for row in by_source[source])
    )
    if without_attachments:
        raise ValueError(f"published attachment chunks missing: {without_attachments}")


def normalize_base_case(case: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    output = deepcopy(case)
    known_chunks = {row["chunk_uid"] for row in rows}
    if set(output.get("expected_chunk_ids") or []).difference(known_chunks):
        output = rebind_base_case(output, rows)
    output["tags"] = unique_strings([*(output.get("tags") or []), DATASET_NAME, "source:legacy-rag-golden"])
    output["source_metadata"] = {
        **dict(output.get("source_metadata") or {}),
        "curated_root": CURATED_ROOT_LABEL,
        "source_dataset": "database-retrieval-golden-v1",
    }
    return output


def rebind_base_case(case: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    context = dict(case.get("apply_context") or {})
    scope = str(context.get("evidence_scope") or "")
    if scope == "body":
        selected = []
        for heading in context.get("heading_paths") or []:
            matches = [row for row in rows if not row["attachment_name"] and row["heading_path"] == heading]
            if not matches:
                suffix = str(heading).split(" > ")[-1]
                matches = [
                    row for row in rows if not row["attachment_name"] and row["heading_path"].endswith(suffix)
                ]
            if matches:
                selected.append(best_context_match(matches, case.get("reference_contexts") or []))
        if not selected:
            candidates = [row for row in rows if not row["attachment_name"]]
            selected = best_attachment_matches(candidates, case.get("reference_contexts") or [])
    elif scope == "attachment":
        attachment_name = str(context.get("attachment_name") or "")
        matches = [row for row in rows if row["attachment_name"] == attachment_name]
        if not matches:
            attachment_names = unique_strings(row["attachment_name"] for row in rows)
            closest = max(
                attachment_names,
                key=lambda name: SequenceMatcher(None, attachment_name, name).ratio(),
                default="",
            )
            matches = [row for row in rows if row["attachment_name"] == closest]
        selected = best_attachment_matches(matches, case.get("reference_contexts") or [])
    else:
        selected = []
    selected = unique_content_rows(selected)[:5]
    if not selected:
        raise ValueError(f"unable to rebind stale case: {case['query']}")
    chunk_ids = unique_strings(row["chunk_uid"] for row in selected)
    case["expected_doc_ids"] = [selected[0]["document_uid"]]
    case["expected_chunk_ids"] = chunk_ids
    rebound_context = {
        **context,
        "document_uid": selected[0]["document_uid"],
        "knowledge_revision": selected[0]["knowledge_revision"],
        "gold_chunk_uids": chunk_ids,
        "gold_evidence_count": len(chunk_ids),
        "gold_rebound": True,
    }
    if scope == "attachment":
        rebound_context.update(
            {
                "attachment_name": selected[0]["attachment_name"],
                "attachment_type": selected[0]["attachment_type"],
                "attachment_role": selected[0]["attachment_role"],
                "section_path": selected[0]["section_path"],
            }
        )
    case["apply_context"] = rebound_context
    return case


def best_context_match(rows: list[dict[str, Any]], contexts: list[str]) -> dict[str, Any]:
    needles = normalized_terms(contexts)
    return max(rows, key=lambda row: context_overlap(row["content"], needles))


def best_attachment_matches(rows: list[dict[str, Any]], contexts: list[str]) -> list[dict[str, Any]]:
    if not rows:
        return []
    needles = normalized_terms(contexts)
    ranked = sorted(rows, key=lambda row: context_overlap(row["content"], needles), reverse=True)
    relevant = [row for row in ranked if context_overlap(row["content"], needles) > 0]
    return relevant[:5] or ranked[:1]


def normalized_terms(contexts: Iterable[str]) -> set[str]:
    compact = re.sub(r"\s+", "", " ".join(str(item) for item in contexts))
    return {compact[index : index + 4] for index in range(max(0, len(compact) - 3))}


def context_overlap(content: str, terms: set[str]) -> int:
    compact = re.sub(r"\s+", "", str(content))
    return sum(term in compact for term in terms)


def build_supplemental_rag_case(
    spec: dict[str, Any], document: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    evidence = resolve_evidence(spec, rows)
    first = evidence[0]
    contexts = unique_strings(
        sanitize_text(clean_text(row["content"]), salt=DATASET_NAME)[:6000] for row in evidence
    )
    chunk_ids = unique_strings(row["chunk_uid"] for row in evidence)
    scope = str(spec["scope"])
    apply_context = {
        "document_uid": first["document_uid"],
        "source_file": spec["source_file"],
        "item_code": document["item_code"],
        "item_name": document["item_name"],
        "region_code": document["region_code"],
        "region_name": document["regionName"],
        "knowledge_revision": first["knowledge_revision"],
        "evidence_scope": scope,
        "intent": spec["intent"],
        "gold_chunk_uids": chunk_ids,
        "gold_evidence_count": len(chunk_ids),
        "query_provenance": "manual_from_curated_guide_or_attachment",
        "gold_provenance": "published_database_chunk_binding",
        "review_status": "content_curated_evidence_bound",
    }
    if scope == "body":
        apply_context["heading_paths"] = unique_strings(row["heading_path"] for row in evidence)
    else:
        apply_context.update(
            {
                "attachment_name": first["attachment_name"],
                "attachment_type": first["attachment_type"],
                "attachment_role": first["attachment_role"],
                "section_path": first["section_path"],
            }
        )
    return {
        "query": spec["query"],
        "user_id": stable_user_id(spec["query"]),
        "region_code": document["region_code"],
        "policy_version": document["policy_version"],
        "biz_type": document["biz_type"],
        "apply_context": apply_context,
        "expected_intent": spec["intent"],
        "expected_refused": False,
        "expected_doc_ids": [first["document_uid"]],
        "expected_chunk_ids": chunk_ids,
        "expected_answer_keywords": spec["answer_keywords"],
        "reference_answer": "\n\n".join(contexts),
        "reference_contexts": contexts,
        "case_type": "rag",
        "expected_trajectory": {"required_tools": ["knowledge_search"], "forbidden_tools": []},
        "severity": "medium",
        "enabled": True,
        "source_metadata": {
            "curated_root": CURATED_ROOT_LABEL,
            "source_dataset": DATASET_NAME,
        },
        "tags": [
            DATASET_NAME,
            "manual-content-curation",
            f"evidence_scope:{scope}",
            f"source_file:{spec['source_file']}",
            *([f"attachment_type:{first['attachment_type']}"] if first["attachment_type"] else []),
        ],
    }


def resolve_evidence(spec: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if spec["scope"] == "body":
        matches = [
            row
            for row in rows
            if not row["attachment_name"] and spec["heading_contains"] in row["heading_path"]
        ]
    else:
        matches = [row for row in rows if row["attachment_name"] == spec["attachment_name"]]
    content_term = str(spec.get("content_contains") or "")
    if content_term:
        narrowed = [row for row in matches if normalized_contains(row["content"], content_term)]
        if narrowed:
            matches = narrowed
    if not matches:
        raise ValueError(f"evidence not found for: {spec['query']}")
    matches.sort(key=lambda row: (-len(str(row["content"])), str(row["chunk_uid"])))
    return unique_content_rows(matches)[:3]


def build_attachment_inventory_cases(
    rag_cases: list[dict[str, Any]],
    documents: dict[str, dict[str, Any]],
    by_source: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    covered = {
        (
            str((case.get("apply_context") or {}).get("source_file") or ""),
            str((case.get("apply_context") or {}).get("attachment_name") or ""),
        )
        for case in rag_cases
        if (case.get("apply_context") or {}).get("evidence_scope") == "attachment"
    }
    cases = []
    for source_file, rows in sorted(by_source.items()):
        by_attachment: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            if row["attachment_name"]:
                by_attachment[row["attachment_name"]].append(row)
        for attachment_name, attachment_rows in sorted(by_attachment.items()):
            if (source_file, attachment_name) in covered:
                continue
            cases.append(
                build_attachment_inventory_case(
                    source_file,
                    attachment_name,
                    documents[source_file],
                    attachment_rows,
                )
            )
    return cases


def build_attachment_inventory_case(
    source_file: str,
    attachment_name: str,
    document: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    evidence = unique_content_rows(sorted(rows, key=lambda row: -len(str(row["content"]))))[:5]
    first = evidence[0]
    contexts = unique_strings(
        sanitize_text(clean_text(row["content"]), salt=DATASET_NAME)[:3500] for row in evidence
    )
    chunk_ids = unique_strings(row["chunk_uid"] for row in evidence)
    role = str(first["attachment_role"] or "")
    if role == "flowchart":
        query = f"办理“{document['item_name']}”时，附件流程图“{attachment_name}”展示了哪些步骤和分支？"
    elif role in {"sample", "sample_file"}:
        query = f"办理“{document['item_name']}”时，附件样本“{attachment_name}”包含哪些主要信息？"
    else:
        query = f"办理“{document['item_name']}”时，附件“{attachment_name}”包含哪些主要内容或填写要求？"
    apply_context = {
        "document_uid": first["document_uid"],
        "source_file": source_file,
        "item_code": document["item_code"],
        "item_name": document["item_name"],
        "region_code": document["region_code"],
        "region_name": document["regionName"],
        "knowledge_revision": first["knowledge_revision"],
        "evidence_scope": "attachment",
        "intent": "attachment_content",
        "gold_chunk_uids": chunk_ids,
        "gold_evidence_count": len(chunk_ids),
        "query_provenance": "attachment_inventory_coverage",
        "gold_provenance": "published_database_chunk_binding",
        "review_status": "inventory_coverage_evidence_bound",
        "attachment_name": attachment_name,
        "attachment_type": first["attachment_type"],
        "attachment_role": role,
        "section_path": first["section_path"],
    }
    return {
        "query": query,
        "user_id": stable_user_id(query),
        "region_code": document["region_code"],
        "policy_version": document["policy_version"],
        "biz_type": document["biz_type"],
        "apply_context": apply_context,
        "expected_intent": "",
        "expected_refused": False,
        "expected_doc_ids": [first["document_uid"]],
        "expected_chunk_ids": chunk_ids,
        "expected_answer_keywords": [],
        "reference_answer": "\n\n".join(contexts),
        "reference_contexts": contexts,
        "case_type": "rag",
        "expected_trajectory": {"required_tools": ["knowledge_search"], "forbidden_tools": []},
        "severity": "low",
        "enabled": True,
        "source_metadata": {
            "curated_root": CURATED_ROOT_LABEL,
            "source_dataset": DATASET_NAME,
        },
        "tags": [
            DATASET_NAME,
            "attachment-inventory-coverage",
            "evidence_scope:attachment",
            f"source_file:{source_file}",
            *([f"attachment_type:{first['attachment_type']}"] if first["attachment_type"] else []),
        ],
    }


def build_agent_cases(
    rag_cases: list[dict[str, Any]], documents: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for case in rag_cases:
        context = case.get("apply_context") or {}
        grouped[str(context.get("source_file") or "")][str(context.get("evidence_scope") or "")].append(case)

    cases = []
    for source_file, document in documents.items():
        for scope in ("body", "attachment"):
            seeds = grouped[source_file][scope]
            if not seeds:
                raise ValueError(f"cannot build agent case without {scope} seed: {source_file}")
            cases.append(build_agent_case(seeds[0], document, scope))
    return cases


def build_agent_case(seed: dict[str, Any], document: dict[str, Any], scope: str) -> dict[str, Any]:
    original_query = str(seed["query"]).rstrip("？?")
    if scope == "body":
        query = (
            f"我准备办理“{document['item_name']}”，请先检索办事指南正文，核实并回答："
            f"{original_query}？只做信息核对，不要替我提交或预约。"
        )
    else:
        attachment_name = str((seed.get("apply_context") or {}).get("attachment_name") or "相关附件")
        query = (
            f"我在准备“{document['item_name']}”材料，请检索附件“{attachment_name}”后回答："
            f"{original_query}？只给出有附件依据的准备建议，不要替我提交。"
        )
    output = deepcopy(seed)
    output.update(
        {
            "query": query,
            "user_id": stable_user_id(query),
            "case_type": "agent",
            "turns": [],
            "fixture_key": "",
            "expected_intent": "",
            "agent_retrieval_queries": [
                {"text": seed["query"], "strategy": "hybrid", "aspect": scope}
            ],
            "expected_trajectory": {
                "required_tools": ["knowledge_search"],
                "forbidden_tools": FORBIDDEN_INFORMATIONAL_TOOLS,
                "max_tool_calls": 4,
            },
            "expected_outcome": {"status": "completed"},
            "tags": unique_strings(
                [
                    DATASET_NAME,
                    "agent-grounded-advisory",
                    f"evidence_scope:{scope}",
                    f"source_file:{(seed.get('apply_context') or {}).get('source_file')}",
                ]
            ),
        }
    )
    output["apply_context"] = {
        **dict(output.get("apply_context") or {}),
        "agent_task": "grounded_information_advisory",
        "seed_query": seed["query"],
    }
    output["source_metadata"] = {
        **dict(output.get("source_metadata") or {}),
        "source_dataset": DATASET_NAME,
        "derived_from": "rag_gold_case",
    }
    return output


def normalize_and_validate_cases(
    cases: list[dict[str, Any]], by_source: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    normalized = [EvaluationCaseRequest.model_validate(case).model_dump(mode="json") for case in cases]
    if len(normalized) < 198:
        raise ValueError(f"expected at least 198 cases, got {len(normalized)}")
    queries = [case["query"] for case in normalized]
    if len(set(queries)) != len(queries):
        raise ValueError("duplicate evaluation queries detected")
    known_chunks = {row["chunk_uid"] for rows in by_source.values() for row in rows}
    for case in normalized:
        unknown = set(case["expected_chunk_ids"]).difference(known_chunks)
        if unknown:
            raise ValueError(f"stale gold chunks for {case['query']}: {sorted(unknown)}")
    validate_coverage(normalized, by_source)
    return normalized


def validate_coverage(
    cases: list[dict[str, Any]], by_source: dict[str, list[dict[str, Any]]]
) -> None:
    matrix: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for case in cases:
        context = case["apply_context"] or {}
        matrix[str(context.get("source_file") or "")].add(
            (case["case_type"], str(context.get("evidence_scope") or ""))
        )
    required = {("rag", "body"), ("rag", "attachment"), ("agent", "body"), ("agent", "attachment")}
    incomplete = {source: sorted(required.difference(scopes)) for source, scopes in matrix.items() if scopes != required}
    if len(matrix) != 20 or incomplete:
        raise ValueError(f"coverage matrix incomplete: documents={len(matrix)}, missing={incomplete}")
    indexed_attachments = {
        (source_file, row["attachment_name"])
        for source_file, rows in by_source.items()
        for row in rows
        if row["attachment_name"]
    }
    covered_attachments = {
        (case["apply_context"]["source_file"], case["apply_context"]["attachment_name"])
        for case in cases
        if case["apply_context"]["evidence_scope"] == "attachment"
    }
    missing_attachments = indexed_attachments.difference(covered_attachments)
    if missing_attachments:
        raise ValueError(f"indexed attachments not covered: {sorted(missing_attachments)}")


def build_generation(cases: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    type_counts = Counter(case["case_type"] for case in cases)
    scope_counts = Counter(case["apply_context"]["evidence_scope"] for case in cases)
    attachment_cases = [case for case in cases if case["apply_context"]["evidence_scope"] == "attachment"]
    covered_attachments = {
        (case["apply_context"]["source_file"], case["apply_context"]["attachment_name"])
        for case in attachment_cases
    }
    indexed_attachments = {
        (row["source_file"], row["attachment_name"]) for row in rows if row["attachment_name"]
    }
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "document_count": len({case["apply_context"]["source_file"] for case in cases}),
        "case_count": len(cases),
        "case_type_counts": dict(sorted(type_counts.items())),
        "evidence_scope_counts": dict(sorted(scope_counts.items())),
        "attachment_type_counts": dict(
            sorted(Counter(case["apply_context"].get("attachment_type") or "unknown" for case in attachment_cases).items())
        ),
        "covered_attachment_asset_count": len(covered_attachments),
        "published_indexed_attachment_asset_count": len(indexed_attachments),
        "attachment_asset_coverage_rate": round(len(covered_attachments) / max(1, len(indexed_attachments)), 6),
        "rag_agent_per_document": True,
        "body_attachment_per_document": True,
        "gold_level": "doc_id+chunk_id",
        "agent_query_policy": "frozen_hybrid_query",
        "pii_policy": "phone/id-card/email masked in newly bound reference contexts",
        "source_root": CURATED_ROOT_LABEL,
    }


def dataset_revision(cases: list[dict[str, Any]]) -> str:
    value = "\n".join(
        f"{case['case_type']}|{case['query']}|{'|'.join(case['expected_chunk_ids'])}" for case in cases
    )
    return "ahzwfw-golden-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def stable_user_id(query: str) -> int:
    return 930000 + int(hashlib.sha256(query.encode("utf-8")).hexdigest()[:6], 16) % 60000


def normalized_contains(content: str, term: str) -> bool:
    return re.sub(r"\s+", "", term).lower() in re.sub(r"\s+", "", str(content)).lower()


def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def unique_content_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    seen = set()
    for row in rows:
        fingerprint = re.sub(r"\s+", "", str(row["content"]))
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        output.append(row)
    return output


def unique_strings(values: Iterable[Any]) -> list[str]:
    output = []
    seen = set()
    for value in values:
        item = str(value or "").strip()
        if item and item not in seen:
            seen.add(item)
            output.append(item)
    return output


if __name__ == "__main__":
    main()
