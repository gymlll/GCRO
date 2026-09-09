from __future__ import annotations

import pytest

from gcro.io import stable_hash
from gcro.reporting.tidy import (
    NoiseRunInput,
    _incorrect_candidate_pass_rate,
    build_accuracy_cost_tidy_rows,
    build_noise_tidy_rows,
)


def _noise_question_result(question_id: str, rate: float) -> dict[str, object]:
    method = "gcro_noise_deletion_10pct"
    candidates = [
        {
            "question_id": question_id,
            "candidate_index": index,
            "strategy": f"strategy-{index}",
            "answer": "right" if index == 0 else f"wrong-{index}",
            "normalized_answer": "right" if index == 0 else f"wrong {index}",
            "generation_round": 0,
        }
        for index in range(5)
    ]
    decisions = [
        {
            "question_id": question_id,
            "candidate_index": index,
            "policy": "entity_path",
            "feasible": index == 0,
            "conclusive": True,
        }
        for index in range(5)
    ]
    return {
        "question_id": question_id,
        "graph_metadata": {
            "noise": "deletion",
            "noise_rate": rate,
            "actual_deletion_rate": rate,
            "requested_deletions": round(10 * rate),
            "actual_deletions": round(10 * rate),
            "removed_triple_ids": [
                f"{question_id}-removed-{index}" for index in range(round(10 * rate))
            ],
            "original_triples": 10,
            "allocation_protocol": "global_nested_edge_slots_v1",
            "global_original_triples": 20,
            "global_requested_operations": round(20 * rate),
            "allocation_order_hash": "frozen-allocation-order",
        },
        "result": {
            "question_id": question_id,
            "initial_candidates": candidates,
            "constraint_run": {
                "question_id": question_id,
                "policy": "entity_path",
                "initial_candidates": candidates,
                "initial_decisions": decisions,
                "initial_survivor_indices": [0],
                "regeneration_candidates": [],
                "regeneration_decisions": [],
                "selection_candidates": [candidates[0]],
                "empty_after_initial_filter": False,
                "regeneration_used": False,
                "fallback_used": False,
            },
            "scores": [],
            "prediction": {
                "question_id": question_id,
                "method": method,
                "model_id": "model",
                "answer": "right",
                "normalized_answer": "right",
                "selected_candidate_indices": [0],
                "fallback_used": False,
                "regeneration_used": False,
                "metadata": {
                    "dataset": "hotpotqa",
                    "retriever": "bm25",
                    "generation_seed": "deterministic",
                    "noise_kind": "deletion",
                    "noise_rate": rate,
                },
            },
        },
    }


def _noise_run(rate: float = 0.1) -> NoiseRunInput:
    method = "gcro_noise_deletion_10pct"
    question_ids = ("q1", "q2")
    question_results_sha256 = stable_hash(["noise-question-results", rate])
    graphs_sha256 = stable_hash(["noise-graphs", rate])
    selection_ids_sha256 = stable_hash(list(question_ids))
    selection_id_set_sha256 = stable_hash(sorted(question_ids))
    return NoiseRunInput(
        kind="deletion",
        requested_rate=rate,
        question_results=[
            _noise_question_result(question_id, rate) for question_id in question_ids
        ],
        qa_scores=[
            {
                "question_id": question_id,
                "method": method,
                "dataset": "hotpotqa",
                "model_id": "model",
                "retriever": "bm25",
                "replicate_id": "deterministic",
                "exact_match": 1.0,
                "token_f1": 1.0,
            }
            for question_id in question_ids
        ],
        reliability_responses=[
            {
                "question_id": question_id,
                "method": method,
                "dataset": "hotpotqa",
                "model_id": "model",
                "retriever": "bm25",
                "replicate_id": "deterministic",
                "report_point": "gcro_final_all",
                "run_mode": "graph_noise",
                "answer": "right",
                "external_evaluator": "MiniCheck-v1",
                "evidence_scope": "retrieved",
                "entailment_threshold": 0.5,
                "selection": "test",
                "selection_ids_sha256": selection_ids_sha256,
                "selection_id_set_sha256": selection_id_set_sha256,
                "generation_source_sha256": question_results_sha256,
                "structural_graph_sha256": graphs_sha256,
                "noise_kind": "deletion",
                "noise_rate": rate,
                "entailed": True,
                "structural_violation": False,
                "structural_applicable": True,
                "structural_unresolved": False,
            }
            for question_id in question_ids
        ],
        question_results_sha256=question_results_sha256,
        graphs_sha256=graphs_sha256,
    )


def _examples() -> list[dict[str, object]]:
    return [
        {
            "question_id": question_id,
            "dataset": "hotpotqa",
            "split": "test",
            "answers": ["right"],
            "pred_constraint_policy": "entity_path",
        }
        for question_id in ("q1", "q2")
    ]


def test_noise_tidy_builds_all_metric_families_with_clustered_ci() -> None:
    rows = build_noise_tidy_rows(
        [_noise_run()],
        examples=_examples(),
        expected_question_ids=["q1", "q2"],
        expected_grid=[("deletion", 0.1)],
        selection_name="test",
        resamples=10,
        confidence_level=0.95,
        seed=42,
    )
    by_metric = {row["metric"]: row for row in rows}
    assert by_metric["exact_match"]["estimate"] == 1.0
    assert by_metric["oracle_retention"]["estimate"] == 1.0
    assert by_metric["hard_candidate_pass_rate"]["estimate"] == 0.2
    assert by_metric["incorrect_candidate_pass_rate"]["estimate"] == 0.0
    assert by_metric["unsupported_answer_rate"]["estimate"] == 0.0
    assert by_metric["actual_perturbation_rate"]["estimate"] == 0.1
    assert all(row["bootstrap_unit"] == "question_id" for row in rows)


def test_noise_tidy_rejects_incomplete_frozen_grid() -> None:
    with pytest.raises(ValueError, match="complete frozen grid"):
        build_noise_tidy_rows(
            [_noise_run()],
            examples=_examples(),
            expected_question_ids=["q1", "q2"],
            expected_grid=[("deletion", 0.1), ("injection", 0.1)],
            selection_name="test",
            resamples=10,
            confidence_level=0.95,
            seed=42,
        )


def test_incorrect_candidate_pass_rate_requires_incorrect_hard_candidates() -> None:
    with pytest.raises(ValueError, match="no incorrect hard-policy candidates"):
        _incorrect_candidate_pass_rate(
            [
                {
                    "policy": "entity_path",
                    "unconstrained_correct": (True, True),
                    "constrained_correct": (True,),
                }
            ]
        )


def test_noise_tidy_rejects_reliability_for_a_different_answer() -> None:
    source = _noise_run()
    responses = [dict(row) for row in source.reliability_responses]
    responses[0] = {**responses[0], "answer": "different"}
    run = NoiseRunInput(
        kind=source.kind,
        requested_rate=source.requested_rate,
        question_results=source.question_results,
        qa_scores=source.qa_scores,
        reliability_responses=responses,
        question_results_sha256=source.question_results_sha256,
        graphs_sha256=source.graphs_sha256,
    )
    with pytest.raises(ValueError, match="not bound to the saved final answer"):
        build_noise_tidy_rows(
            [run],
            examples=_examples(),
            expected_question_ids=["q1", "q2"],
            expected_grid=[("deletion", 0.1)],
            selection_name="test",
            resamples=10,
            confidence_level=0.95,
            seed=42,
        )


def test_noise_tidy_rejects_reliability_for_a_different_source_cell() -> None:
    source = _noise_run()
    responses = [dict(row) for row in source.reliability_responses]
    responses[0] = {
        **responses[0],
        "generation_source_sha256": stable_hash("another-noise-cell"),
    }
    run = NoiseRunInput(
        kind=source.kind,
        requested_rate=source.requested_rate,
        question_results=source.question_results,
        qa_scores=source.qa_scores,
        reliability_responses=responses,
        question_results_sha256=source.question_results_sha256,
        graphs_sha256=source.graphs_sha256,
    )
    with pytest.raises(ValueError, match="generation_source_sha256"):
        build_noise_tidy_rows(
            [run],
            examples=_examples(),
            expected_question_ids=["q1", "q2"],
            expected_grid=[("deletion", 0.1)],
            selection_name="test",
            resamples=10,
            confidence_level=0.95,
            seed=42,
        )


def test_accuracy_cost_tidy_joins_full_context_and_question_ids() -> None:
    qa_rows = [
        {
            "question_id": question_id,
            "method": "gcro",
            "dataset": "hotpotqa",
            "model_id": "model",
            "retriever": "bm25",
            "replicate_id": "deterministic",
            "exact_match": score,
            "token_f1": score,
        }
        for question_id, score in (("q1", 1.0), ("q2", 0.0))
    ]
    usage_rows = [
        {
            "question_id": question_id,
            "method": "gcro",
            "dataset": "hotpotqa",
            "model_id": "model",
            "retriever": "bm25",
            "replicate_id": "deterministic",
            "stage": "candidate_generation",
            "calls": 2,
            "requests": 2,
            "completions": 2,
            "input_tokens": 10,
            "output_tokens": 5,
            "latency_seconds": 0.5,
        }
        for question_id in ("q1", "q2")
    ]
    rows = build_accuracy_cost_tidy_rows(
        qa_rows,
        usage_rows,
        expected_question_ids=["q1", "q2"],
        selection_name="test",
        cost_metrics=("requests_per_question", "input_tokens_per_question"),
        resamples=10,
        seed=42,
    )
    by_cost = {row["cost_metric"]: row for row in rows}
    assert by_cost["requests_per_question"]["cost_value"] == 2.0
    assert by_cost["input_tokens_per_question"]["cost_value"] == 10.0
    assert by_cost["requests_per_question"]["exact_match"] == 0.5

    mismatched = [{**row, "model_id": "other"} for row in usage_rows]
    with pytest.raises(ValueError, match="identical method/dataset/model"):
        build_accuracy_cost_tidy_rows(
            qa_rows,
            mismatched,
            expected_question_ids=["q1", "q2"],
            selection_name="test",
            resamples=10,
        )
