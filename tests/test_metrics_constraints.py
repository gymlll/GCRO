from __future__ import annotations

from types import SimpleNamespace

import pytest

from gcro.evaluation.audit import (
    RELIABILITY_AUDIT_PROVENANCE_SCHEMA,
    make_reliability_audit_packet,
    seal_reliability_audit_provenance,
)
from gcro.evaluation.candidates import summarize_candidate_diversity
from gcro.evaluation.constraints import build_constraint_questions, summarize_constraint_behavior
from gcro.evaluation.kg_quality import evaluate_2wiki_gold_coverage
from gcro.evaluation.reliability import (
    evaluate_human_reliability_alignment,
    load_external_scores,
    summarize_four_point_reliability,
)
from gcro.evaluation.structural import evaluate_saved_answer
from gcro.io import stable_hash
from gcro.types import Candidate, ConstraintDecision


def _constraint_fixture() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    examples = [
        {"question_id": "q1", "answers": ["Paris"], "pred_constraint_policy": "entity_path"},
        {"question_id": "q2", "answers": ["yes"], "pred_constraint_policy": "comparison"},
        {"question_id": "q3", "answers": ["alpha"], "pred_constraint_policy": "soft_only"},
    ]
    answers = {
        "q1": ["Paris", "Paris", "London", "Berlin", "Rome"],
        "q2": ["no", "no", "unknown", "London", "maybe"],
        "q3": ["alpha", "beta", "gamma", "delta", "epsilon"],
    }
    candidates = [
        {
            "question_id": question_id,
            "candidate_index": index,
            "generation_round": 0,
            "method": "gcro",
            "answer": answer,
        }
        for question_id, values in answers.items()
        for index, answer in enumerate(values)
    ]
    decisions = [
        {
            "question_id": "q1",
            "candidate_index": index,
            "policy": "entity_path",
            "feasible": index in {0, 2},
            "conclusive": True,
        }
        for index in range(5)
    ] + [
        {
            "question_id": "q2",
            "candidate_index": index,
            "policy": "comparison",
            "feasible": False,
            "conclusive": True,
        }
        for index in range(5)
    ]
    predictions = [
        {"question_id": "q1", "method": "gcro", "regeneration_used": False, "fallback_used": False},
        {
            "question_id": "q2",
            "method": "gcro",
            "initial_empty": True,
            "regeneration_used": True,
            "fallback_used": True,
        },
        {"question_id": "q3", "method": "gcro", "regeneration_used": False, "fallback_used": False},
    ]
    return examples, candidates, decisions, predictions


def test_constraint_metrics_use_candidate_instances() -> None:
    examples, candidates, decisions, predictions = _constraint_fixture()
    questions = build_constraint_questions(examples, candidates, decisions, predictions)
    result = summarize_constraint_behavior(questions)["overall"]
    assert result["hard_constraint_rate"] == pytest.approx(2 / 3)
    assert result["gamma_all"] == pytest.approx(7 / 15)
    assert result["gamma_h_plus"] == pytest.approx(2 / 5)
    # Two identical correct Paris instances existed before filtering; one survived.
    assert result["rho_h_plus"] == pytest.approx(1 / 2)
    assert result["enrichment_h_plus"] == pytest.approx(1.25)
    assert result["gamma_unique_h_plus_sensitivity"] == pytest.approx(2 / 4)
    assert result["rho_unique_h_plus_sensitivity"] == 1.0
    assert result["enrichment_unique_h_plus_sensitivity"] == 2.0
    assert result["oracle_coverage"] == pytest.approx(2 / 3)
    assert result["oracle_retention"] == 1.0
    assert result["empty_rate"] == 0.5
    assert result["regeneration_rate"] == 0.5
    assert result["fallback_rate"] == 0.5


def test_candidate_diversity_deduplicates_only_for_sensitivity() -> None:
    _examples, candidates, _decisions, _predictions = _constraint_fixture()
    result = summarize_candidate_diversity(candidates)
    q1 = next(row for row in result["per_question"] if row["question_id"] == "q1")
    assert q1["candidate_instances"] == 5
    assert q1["distinct_normalized_answers"] == 4
    assert q1["distinct_normalized_answers_per_candidate"] == pytest.approx(0.8)
    assert q1["five_candidate_rarefied_distinct_normalized_answers"] == 4.0
    assert q1["five_candidate_rarefaction_scheme"] == "observed_n_equals_target_5"


def test_candidate_diversity_keeps_generation_replicates_separate() -> None:
    candidates = [
        {
            "question_id": "q1",
            "candidate_index": index,
            "method": "self_consistency",
            "replicate_id": replicate,
            "generation_seed": seed,
            "answer": answer,
        }
        for replicate, seed, answers in (
            ("generation_seed_42", 42, ["a", "a", "b", "b", "c"]),
            ("generation_seed_43", 43, ["a", "b", "c", "d", "e"]),
        )
        for index, answer in enumerate(answers)
    ]
    result = summarize_candidate_diversity(candidates)
    assert len(result["per_question"]) == 2
    summary = result["by_method"]["self_consistency"]
    assert summary["n_replicates"] == 2
    assert summary["mean_candidate_instances"] == 5.0
    assert summary["mean_distinct_normalized_answers"] == 4.0
    assert summary["mean_distinct_normalized_answers_per_candidate"] == 0.8
    assert summary["mean_five_candidate_rarefied_distinct_normalized_answers"] == 4.0


def test_tot_diversity_reports_raw_ratio_and_exact_five_of_six_rarefaction() -> None:
    candidates = [
        {
            "question_id": "q1",
            "candidate_index": index,
            "generation_round": 2,
            "method": "tot_5_request",
            "replicate_id": "generation_seed_42",
            "generation_seed": 42,
            "answer": answer,
        }
        for index, answer in enumerate(["a", "a", "b", "c", "d", "e"])
    ]
    result = summarize_candidate_diversity(candidates)
    row = result["per_question"][0]
    assert row["candidate_instances"] == 6
    assert row["distinct_normalized_answers"] == 5
    assert row["distinct_normalized_answers_per_candidate"] == pytest.approx(5 / 6)
    # Omitting either duplicate leaves five unique answers; omitting any of the
    # four singletons leaves four: (2*5 + 4*4) / 6 = 13/3.
    assert row["five_candidate_rarefied_distinct_normalized_answers"] == pytest.approx(13 / 3)
    assert row["five_candidate_rarefaction_scheme"] == "exact_leave_one_out_5_of_6"
    summary = result["by_method"]["tot_5_request"]
    assert summary["mean_five_candidate_rarefied_distinct_normalized_answers"] == pytest.approx(
        13 / 3
    )


def test_2wiki_automatic_metrics_report_only_recall_and_coverage() -> None:
    examples = [
        {
            "question_id": "w1",
            "gold_triples": [
                {"head": "A", "relation": "parent of", "tail": "B"},
                {"head": "B", "relation": "born in", "tail": "C"},
            ],
        }
    ]
    graphs = [
        {
            "question_id": "w1",
            "entities": [
                {"entity_id": "a", "canonical_name": "A", "aliases": []},
                {"entity_id": "b", "canonical_name": "B", "aliases": []},
            ],
            "triples": [
                {"head_id": "a", "head": "A", "relation": "parent_of", "tail_id": "b", "tail": "B"}
            ],
        }
    ]
    result = evaluate_2wiki_gold_coverage(examples, graphs)
    assert result["gold_reasoning_relation_recall_micro"] == 0.5
    assert result["reasoning_chain_coverage"] == 0.0
    assert result["entity_coverage_micro"] == pytest.approx(2 / 3)
    assert not any("precision" in key for key in result)


def test_reliability_four_point_and_fallback_are_separate() -> None:
    selected_ids = ["q1", "q2"]
    selection_ids_sha256 = stable_hash(selected_ids)
    selection_id_set_sha256 = stable_hash(sorted(selected_ids))
    rows = (
        [
            {
                "question_id": question_id,
                "observation_id": f"baseline-{question_id}",
                "report_point": "baseline_final",
                "method": "naive_rag",
                "external_evaluator": "MiniCheck-v1",
                "entailment_score": 0.2,
                "structural_violation": question_id == "q2",
                "structural_applicable": True,
                "fallback_used": False,
            }
            for question_id in ("q1", "q2")
        ]
        + [
            {
                "question_id": question_id,
                "observation_id": f"pre-{question_id}-{candidate_index}",
                "report_point": "gcro_pre_filter",
                "method": "gcro",
                "external_evaluator": "MiniCheck-v1",
                "entailment_score": 0.9 if candidate_index == 0 else 0.3,
                "structural_violation": candidate_index > 2,
                "structural_applicable": True,
                "fallback_used": question_id == "q2",
                "candidate_index": candidate_index,
            }
            for question_id in ("q1", "q2")
            for candidate_index in range(5)
        ]
        + [
            {
                "question_id": "q1",
                "observation_id": "nonfallback-q1",
                "report_point": "gcro_final_non_fallback",
                "method": "gcro",
                "external_evaluator": "MiniCheck-v1",
                "entailment_score": 0.9,
                "structural_violation": False,
                "structural_applicable": True,
                "fallback_used": False,
            },
            {
                "question_id": "q1",
                "observation_id": "all-q1",
                "report_point": "gcro_final_all",
                "method": "gcro",
                "external_evaluator": "MiniCheck-v1",
                "entailment_score": 0.9,
                "structural_violation": False,
                "structural_applicable": True,
                "fallback_used": False,
            },
            {
                "question_id": "q2",
                "observation_id": "all-q2",
                "report_point": "gcro_final_all",
                "method": "gcro",
                "external_evaluator": "MiniCheck-v1",
                "entailment_score": 0.2,
                "structural_violation": True,
                "structural_applicable": True,
                "fallback_used": True,
            },
            {
                "question_id": "q2",
                "observation_id": "fallback-q2",
                "report_point": "gcro_fallback",
                "method": "gcro",
                "external_evaluator": "MiniCheck-v1",
                "entailment_score": 0.2,
                "structural_violation": True,
                "structural_applicable": True,
                "fallback_used": True,
            },
        ]
    )
    for row in rows:
        row["structural_unresolved"] = False
        row["dataset"] = "hotpotqa"
        row["model_id"] = "test-model"
        row["retriever"] = "bm25"
        row["replicate_id"] = "deterministic"
        row["run_mode"] = "standard"
        row["selection"] = "test"
        row["selection_ids_sha256"] = selection_ids_sha256
        row["selection_id_set_sha256"] = selection_id_set_sha256
        row["generation_source_sha256"] = stable_hash(
            "baseline-source" if row["method"] == "naive_rag" else "gcro-source"
        )
        row["structural_graph_sha256"] = stable_hash("fixed-graph")
    rows[0]["structural_unresolved"] = True

    result = summarize_four_point_reliability(
        load_external_scores(rows),
        expected_question_ids=selected_ids,
        expected_selection_name="test",
        bootstrap_resamples=200,
        bootstrap_seed=7,
    )
    assert len(result["four_point"]) == 4
    assert len(result["fallback"]) == 1
    nonfallback = next(
        row for row in result["four_point"] if row["report_point"] == "gcro_final_non_fallback"
    )
    assert nonfallback["structural_violation_rate"] == 0.0
    assert (
        nonfallback["svr_status"] == "zero_by_construction_on_hard_applicable_subset_not_empirical"
    )
    baseline = next(row for row in result["four_point"] if row["report_point"] == "baseline_final")
    assert baseline["n_structural_unresolved"] == 1
    assert baseline["structural_unresolved_denominator_observations"] == 2
    assert baseline["structural_unresolved_rate_all"] == 0.5
    assert baseline["structural_unresolved_rate_hard_applicable"] == 0.5
    assert baseline["structural_violation_conclusive_hard_applicable_denominator_observations"] == 1
    comparison = result["paired_question_comparisons"][0]
    assert comparison["comparison_direction"] == "gcro_pre_filter_minus_baseline_final"
    assert comparison["paired_unit"] == "question_id"
    assert comparison["bootstrap_seed"] == 7
    assert comparison["n_questions"] == 2
    metrics = comparison["metrics"]
    assert metrics["groundedness_rate"][
        "delta_gcro_pre_filter_minus_baseline_final"
    ] == pytest.approx(0.2)
    assert metrics["unsupported_answer_rate"][
        "delta_gcro_pre_filter_minus_baseline_final"
    ] == pytest.approx(-0.2)
    assert metrics["structural_violation_rate_all"][
        "delta_gcro_pre_filter_minus_baseline_final"
    ] == pytest.approx(-0.1)
    assert metrics["groundedness_rate"]["favorable_delta_direction"] == "positive"
    assert metrics["structural_violation_rate_all"]["favorable_delta_direction"] == "negative"


def test_fail_closed_inconclusive_comparison_is_unresolved_not_violation() -> None:
    candidate = Candidate(
        question_id="q1",
        candidate_index=0,
        strategy="test",
        answer="unknown",
        normalized_answer="unknown",
    )
    decision = ConstraintDecision(
        question_id="q1",
        candidate_index=0,
        policy="comparison",
        feasible=False,
        conclusive=False,
    )

    class StubEngine:
        def evaluate(self, *_args: object) -> ConstraintDecision:
            return decision

    violation, applicable, unresolved, returned_decision = evaluate_saved_answer(
        candidate,
        SimpleNamespace(pred_constraint_policy="comparison"),
        SimpleNamespace(graph=None, query_graph=None, analysis=None),
        StubEngine(),
    )
    assert applicable
    assert unresolved
    assert not violation
    assert returned_decision is decision


def test_reliability_audit_exactly_joins_published_ids_in_order() -> None:
    score_ids = ["q1", "q2", "q3"]
    rows = [
        {
            "question_id": question_id,
            "observation_id": f"all-{question_id}",
            "report_point": "gcro_final_all",
            "method": "gcro",
            "external_evaluator": "MiniCheck-v1",
            "entailment_score": 0.8,
            "structural_violation": False,
            "structural_applicable": True,
            "structural_unresolved": False,
            "fallback_used": False,
            "dataset": "hotpotqa",
            "model_id": "test-model",
            "retriever": "bm25",
            "replicate_id": "deterministic",
            "run_mode": "standard",
            "selection": "test",
            "selection_ids_sha256": stable_hash(score_ids),
            "selection_id_set_sha256": stable_hash(sorted(score_ids)),
            "generation_source_sha256": stable_hash("gcro-source"),
            "structural_graph_sha256": stable_hash("fixed-graph"),
            "question": f"Question {question_id}",
            "answer": f"Answer {question_id}",
            "evidence": [f"Evidence {question_id}"],
        }
        for question_id in score_ids
    ]
    observations = load_external_scores(rows)
    _packet, key = make_reliability_audit_packet(
        observations,
        question_ids=["q3", "q1"],
        seed=42,
    )
    assert [row["question_id"] for row in key] == ["q3", "q1"]

    with pytest.raises(ValueError, match="exactly one score row"):
        make_reliability_audit_packet(
            observations,
            question_ids=["q3", "missing"],
            seed=42,
        )


def test_reliability_audit_provenance_binds_selection_source_and_seed() -> None:
    score_ids = ["q1"]
    selection_ids_sha256 = stable_hash(score_ids)
    selection_id_set_sha256 = stable_hash(sorted(score_ids))
    observations = load_external_scores(
        [
            {
                "question_id": "q1",
                "observation_id": "q1:gcro:deterministic:gcro_final_all",
                "report_point": "gcro_final_all",
                "method": "gcro",
                "external_evaluator": "MiniCheck-v1",
                "entailment_score": 0.8,
                "structural_violation": False,
                "structural_applicable": True,
                "structural_unresolved": False,
                "fallback_used": False,
                "dataset": "hotpotqa",
                "model_id": "test-model",
                "retriever": "bm25",
                "replicate_id": "deterministic",
                "run_mode": "standard",
                "selection": "test",
                "selection_ids_sha256": selection_ids_sha256,
                "selection_id_set_sha256": selection_id_set_sha256,
                "generation_source_sha256": stable_hash("gcro-source"),
                "structural_graph_sha256": stable_hash("fixed-graph"),
                "question": "Question q1",
                "answer": "Answer q1",
                "evidence": ["Evidence q1"],
            }
        ]
    )
    stratum = {
        name: getattr(observations[0], name)
        for name in (
            "dataset",
            "model_id",
            "retriever",
            "replicate_id",
            "run_mode",
            "evidence_scope",
            "external_evaluator",
            "entailment_threshold",
            "selection",
            "selection_ids_sha256",
            "selection_id_set_sha256",
            "generation_source_sha256",
            "structural_graph_sha256",
        )
    }
    provenance = {
        "schema_version": RELIABILITY_AUDIT_PROVENANCE_SCHEMA,
        "dataset": "hotpotqa",
        "score_selection_name": "test",
        "score_selection_ids_sha256": selection_ids_sha256,
        "score_selection_id_set_sha256": selection_id_set_sha256,
        "score_selection_artifact_sha256": stable_hash("score-selection-artifact"),
        "audit_selection_name": "reliability_human_audit",
        "audit_selection_ids_sha256": selection_ids_sha256,
        "audit_selection_id_set_sha256": selection_id_set_sha256,
        "audit_selection_artifact_sha256": stable_hash("audit-selection-artifact"),
        "external_scores_sha256": stable_hash("external-scores"),
        "report_point": "gcro_final_all",
        "method": "gcro",
        "sample_size": 1,
        "seed": 42,
        "stratum": stratum,
    }
    sealed = seal_reliability_audit_provenance(provenance)
    _packet, key = make_reliability_audit_packet(
        observations,
        question_ids=score_ids,
        seed=42,
        audit_provenance=sealed,
    )
    assert key[0]["audit_provenance"] == sealed

    with pytest.raises(ValueError, match="bind seed"):
        make_reliability_audit_packet(
            observations,
            question_ids=score_ids,
            seed=43,
            audit_provenance=sealed,
        )


def test_human_reliability_disagreement_requires_adjudication() -> None:
    row = {
        "blind_id": "REL-001",
        "human_supported": "yes",
        "human_annotator_2_supported": "no",
        "adjudicated_supported": "",
        "external_entailed": "yes",
    }
    with pytest.raises(ValueError, match="requires adjudication"):
        evaluate_human_reliability_alignment([row])
    result = evaluate_human_reliability_alignment([{**row, "adjudicated_supported": "yes"}])
    assert result["accuracy"] == 1.0
