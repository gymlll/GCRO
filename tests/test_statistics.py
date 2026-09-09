from __future__ import annotations

from collections import Counter

import pytest

from gcro.evaluation.e2 import run_e2_study
from gcro.evaluation.scorer import evaluate_scorer_validity
from gcro.evaluation.statistics import (
    holm_bonferroni,
    paired_question_bootstrap,
    question_cluster_bootstrap,
)


def test_paired_bootstrap_uses_aligned_questions() -> None:
    result = paired_question_bootstrap(
        {"q1": 1.0, "q2": 1.0},
        {"q1": 0.0, "q2": 1.0},
        n_resamples=100,
        seed=7,
    )
    assert result.estimate == 0.5
    assert result.n_questions == 2
    with pytest.raises(ValueError, match="identical question IDs"):
        paired_question_bootstrap({"q1": 1.0}, {"q2": 1.0}, n_resamples=10)


def test_holm_step_down_and_monotone_adjusted_p_values() -> None:
    result = holm_bonferroni({"a": 0.01, "b": 0.03, "c": 0.04})
    assert result["a"]["rejected"] is True
    assert result["a"]["adjusted_p_value"] == pytest.approx(0.03)
    assert result["b"]["rejected"] is False
    assert result["b"]["adjusted_p_value"] == pytest.approx(0.06)
    assert result["c"]["rejected"] is False
    assert result["c"]["adjusted_p_value"] == pytest.approx(0.06)


def test_cluster_bootstrap_keeps_candidate_blocks_intact() -> None:
    rows = [
        {"question_id": question, "candidate_index": candidate, "value": candidate}
        for question in ("q1", "q2", "q3")
        for candidate in (0, 1)
    ]

    def statistic(sample: list[dict]) -> float:
        counts = Counter(row.get("__bootstrap_question_id", row["question_id"]) for row in sample)
        assert set(counts.values()) == {2}
        return sum(row["value"] for row in sample) / len(sample)

    result = question_cluster_bootstrap(rows, statistic, n_resamples=20, seed=3)
    assert result.estimate == 0.5
    assert result.effective_resamples == 20


def test_scorer_validity_is_clustered_and_held_out() -> None:
    rows = [
        {
            "question_id": question,
            "candidate_index": candidate,
            "split": "test",
            "correct": candidate == 0,
            "score": 0.9 if candidate == 0 else 0.1 - candidate * 0.01,
        }
        for question in ("q1", "q2", "q3", "q4")
        for candidate in range(5)
    ]
    result = evaluate_scorer_validity(rows, n_resamples=30, seed=5)
    assert result["roc_auc"]["estimate"] == 1.0
    assert result["oracle_gap"]["estimate"] == 0.0
    invalid = [dict(row, split="tune") for row in rows]
    with pytest.raises(ValueError, match="held-out test"):
        evaluate_scorer_validity(invalid, n_resamples=5)


def test_point_biserial_matches_pearson_for_binary_scores() -> None:
    rows = [
        {
            "question_id": question,
            "candidate_index": candidate,
            "split": "test",
            "correct": candidate == 0,
            "score": float(candidate == 0),
        }
        for question in ("q1", "q2", "q3")
        for candidate in range(5)
    ]
    result = evaluate_scorer_validity(rows, n_resamples=10, seed=8)
    assert result["point_biserial"]["estimate"] == pytest.approx(1.0)


def test_e2_rejects_half_protocol_before_fitting() -> None:
    rows = [
        {
            "question_id": "q1",
            "candidate_index": 0,
            "split": "test",
            "retriever": "bm25",
            "correct": True,
            "retrieval_features": {"bm25": 1.0},
            "graph_features": {"path": 1.0},
        }
    ]
    with pytest.raises(ValueError, match="all-or-nothing"):
        run_e2_study(rows, cluster_resamples=1, permutation_repeats=1)


def test_e2_rejects_shared_subset_smaller_than_published_selection_before_fitting() -> None:
    rows = [
        {
            "dataset": "fixture",
            "model_id": "fixture-model",
            "selection": "test",
            "question_id": "q1",
            "candidate_index": 0,
            "split": "test",
            "retriever": retriever,
            "correct": True,
            "retrieval_features": {"support": 1.0},
            "graph_features": {"path": 1.0},
        }
        for retriever in ("bm25", "bge_rerank")
    ]
    with pytest.raises(ValueError, match="exactly cover the published selection"):
        run_e2_study(
            rows,
            cluster_resamples=1,
            permutation_repeats=1,
            expected_question_ids=["q1", "q2"],
            expected_dataset="fixture",
            expected_model_id="fixture-model",
            expected_selection_name="test",
        )


def test_e2_rejects_wrong_requested_model_before_fitting() -> None:
    rows = [
        {
            "dataset": "fixture",
            "model_id": "wrong-model",
            "selection": "test",
            "question_id": "q1",
            "candidate_index": 0,
            "split": "test",
            "retriever": retriever,
            "correct": True,
            "retrieval_features": {"support": 1.0},
            "graph_features": {"path": 1.0},
        }
        for retriever in ("bm25", "bge_rerank")
    ]
    with pytest.raises(ValueError, match="model context"):
        run_e2_study(
            rows,
            cluster_resamples=1,
            permutation_repeats=1,
            expected_question_ids=["q1"],
            expected_dataset="fixture",
            expected_model_id="fixture-model",
            expected_selection_name="test",
        )
