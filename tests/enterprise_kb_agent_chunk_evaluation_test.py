from math import log2
from types import SimpleNamespace

import pytest

from enterprise_kb_agent.application.evals.chunks import CHUNK_EVALUATOR_VERSION, chunk_contexts
from enterprise_kb_agent.application.evals.comparison import compare_runs
from enterprise_kb_agent.application.evals.evaluators import evaluate_retrieval
from enterprise_kb_agent.application.evals.gate import evaluate_gate
from enterprise_kb_agent.application.evals.runner import CaseExecution, EvaluationRunner, summarize_items
from enterprise_kb_agent.application.evals.candidates import validate_promoted_case
from enterprise_kb_agent.application.evals.online_monitor import source_contexts
from enterprise_kb_agent.application.evals.retrieval_ablation import run_retrieval_ablation


def sources(*ids):
    return [{"doc_id": "same-document", "chunk_id": value, "evidence_text": f"body {value}"} for value in ids]


def score(ids, gold, *, top_k=5):
    return evaluate_retrieval(sources(*ids), expected_doc_ids=["same-document"], expected_chunk_ids=gold, top_k=top_k)


def test_all_rank_metrics_use_chunks_even_when_every_hit_is_from_one_document():
    values, _, records = score(["wrong", "a", "b", "other", "last"], ["a", "b", "c"])
    assert values["retrieval_recall_at_5"] == pytest.approx(2 / 3, abs=1e-6)
    assert values["retrieval_recall_at_k"] == values["retrieval_recall_at_5"]
    assert values["retrieval_precision_at_k"] == 0.4
    assert values["retrieval_mrr_at_10"] == 0.5
    assert values["retrieval_hit_at_5"] == 1.0
    assert values["retrieval_duplicate_rate"] == 0
    assert all(record["evaluator_version"] == CHUNK_EVALUATOR_VERSION for record in records)
    assert records[0]["raw_result"]["matched_chunk_ids"]["5"] == ["a", "b"]


def test_duplicates_do_not_refill_top_k_or_inflate_precision_and_ndcg():
    values, _, _ = score(["a", "a", "x", "y", "z", "b"], ["a", "a", "b", "", " b "])
    assert values["retrieval_recall_at_5"] == 0.5
    assert values["retrieval_recall_at_10"] == 1.0
    assert values["retrieval_precision_at_k"] == 0.2
    assert values["retrieval_ndcg"] == pytest.approx(1 / (1 + 1 / log2(3)), abs=1e-6)
    assert values["retrieval_duplicate_rate"] == 0.2


def test_denominator_keeps_all_gold_chunks_including_more_than_k():
    values, _, _ = score([f"c{i}" for i in range(5)], [f"c{i}" for i in range(8)])
    assert values["retrieval_recall_at_5"] == 5 / 8
    assert values["retrieval_precision_at_k"] == 1


@pytest.mark.parametrize("ids", [[], ["wrong"], ["", ""]])
def test_no_correct_chunks_is_zero_for_every_relevance_metric(ids):
    values, failures, _ = score(ids, ["a", "b"])
    assert all(value == 0 for key, value in values.items() if key != "retrieval_duplicate_rate")
    assert failures == ["expected_evidence_not_retrieved"]


def test_document_only_gold_is_unavailable_and_cannot_satisfy_release_gate():
    values, failures, records = score(["a"], [])
    assert all(value is None for key, value in values.items() if key != "retrieval_duplicate_rate")
    assert failures == ["expected_chunk_ids_missing"]
    assert records[0]["raw_result"]["status"] == "not_applicable"
    metrics = summarize_items([{
        "rule_scores": values, "passed": True, "retrieval_evaluation": records[0]["raw_result"],
    }], ragas_requested=False)
    assert metrics["recall_at_k"] is None
    assert "expected_chunk_ids_missing" in evaluate_gate(metrics, failure_reasons=failures)["soft_failures"]


def test_recall_summary_is_macro_average_of_fractional_recalls_not_hit_rate():
    items = []
    for ids, gold in [(["a"], ["a", "b"]), (["a"], ["a", "b", "c", "d"]), (["a"], [])]:
        values, _, records = score(ids, gold)
        items.append({"rule_scores": values, "recall_hit": True, "retrieval_evaluation": records[0]["raw_result"]})
    metrics = summarize_items(items, ragas_requested=False)
    assert metrics["recall_at_5"] == metrics["recall_at_k"] == 0.375
    assert metrics["hit_at_k"] == 1
    assert metrics["retrieval_evaluation"]["evaluated_case_count"] == 2
    assert metrics["retrieval_evaluation"]["unlabeled_case_count"] == 1


def test_gate_checks_chunk_coverage_instead_of_any_hit():
    gate = evaluate_gate({"task_success_rate": 1, "retrieval_hit_at_k": 1, "retrieval_recall_at_k": 0.5}, failure_reasons=[])
    assert not gate["passed"]
    assert any(reason.startswith("retrieval_recall_at_k:") for reason in gate["soft_failures"])


def test_contexts_are_deduplicated_by_chunk_and_never_use_expanded_parent_text():
    evidence = sources("a", "a", "b")
    for source in evidence:
        source.update(evidence_text="whole parent document", metadata={
            "expanded_parent_chunk_id": "parent", "retrieved_chunk_text": "same text in two chunks",
        })
    expected = ["same text in two chunks", "same text in two chunks"]
    assert chunk_contexts(evidence, top_k=3) == expected
    assert source_contexts(evidence) == expected
    evidence[0]["metadata"].pop("retrieved_chunk_text")
    engine = SimpleNamespace(get_chunks_by_ids=lambda ids: [SimpleNamespace(id="a", content="original a")])
    assert chunk_contexts(evidence, top_k=3, rag_engine=engine) == ["original a", "same text in two chunks"]


def test_runner_persists_chunk_basis_and_passes_chunk_contexts_to_judge():
    captured = {}
    class Judge:
        def evaluate(self, **kwargs):
            captured.update(kwargs)
            return {"scores": {}, "status": {}, "records": []}
    runner = EvaluationRunner(workflow=SimpleNamespace(audit_store=object()), store=object(), judge=Judge())
    evidence = sources("a")
    evidence[0].update(evidence_text="entire document", metadata={"expanded_parent_chunk_id": "parent", "retrieved_chunk_text": "chunk a"})
    execution = CaseExecution(query="question", answer="answer", refused=False, intent="knowledge", audit_id="id",
                              sources=evidence, trajectory={}, human_confirmation={}, status="completed", elapsed_ms=1,
                              agent_retrieval_queries=[], retrieval_filter={})
    item, _ = runner.score_case({"case_id": "case", "expected_doc_ids": ["same-document"], "expected_chunk_ids": ["a", "b"]}, execution, top_k=5)
    assert item["rule_scores"]["retrieval_recall_at_5"] == 0.5
    assert item["retrieval_evaluation"]["expected_chunk_ids"] == ["a", "b"]
    assert item["retrieved_contexts"] == captured["contexts"] == ["chunk a"]


def test_all_ablation_variants_share_chunk_gold_and_no_document_fallback():
    class Hit:
        def payload(self):
            return sources("a")[0]
    engine = SimpleNamespace(retrieve_variants=lambda *args, **kwargs: {
        "variants": {variant: [Hit()] for variant in ("bm25", "vector", "rrf", "rrf_rerank")},
    })
    result, records = run_retrieval_ablation(engine, queries=[{"text": "test"}], filters={},
                                            expected_doc_ids=["same-document"], expected_chunk_ids=["a", "b"])
    assert all(value["metrics"]["retrieval_recall_at_5"] == 0.5 for value in result["variants"].values())
    assert all(record["raw_result"]["unit"] == "chunk" for record in records)


def test_new_chunk_metrics_are_not_compared_with_historical_document_metrics():
    result = compare_runs({"metrics": {"recall_at_5": 1.0, "task_success_rate": 1}}, {
        "metrics": {"recall_at_5": 0.5, "task_success_rate": 1,
                    "retrieval_evaluation": {"evaluator_version": CHUNK_EVALUATOR_VERSION}},
    })
    assert not result["retrieval_comparable"]
    assert result["excluded_metrics"] == ["recall_at_5"]
    assert "recall_at_5" not in result["metric_deltas"]


def test_retrieval_candidate_requires_chunk_gold():
    case = {"source_metadata": {"attribution_category": "retrieval_miss"},
            "expected_doc_ids": ["same-document"], "reference_answer": "answer"}
    with pytest.raises(ValueError, match="chunk ID"):
        validate_promoted_case(case)
    validate_promoted_case({**case, "expected_chunk_ids": ["a"]})
