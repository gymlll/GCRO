from __future__ import annotations

import pytest

from gcro.evaluation.reliability import (
    ReliabilityObservation,
    _paired_prefilter_comparison,
)


def _observation(
    question_id: str,
    *,
    point: str,
    method: str,
    replicate: str,
    entailed: bool,
    violation: bool = False,
    candidate_index: int | None = None,
) -> ReliabilityObservation:
    return ReliabilityObservation(
        question_id=question_id,
        observation_id=(f"{point}:{method}:{replicate}:{question_id}:{candidate_index}"),
        report_point=point,  # type: ignore[arg-type]
        method=method,
        external_evaluator="MiniCheck-v1",
        entailment_score=float(entailed),
        entailment_threshold=0.5,
        entailed=entailed,
        structural_violation=violation,
        structural_applicable=True,
        structural_unresolved=False,
        fallback_used=False,
        candidate_index=candidate_index,
        dataset="hotpotqa",
        model_id="test-model",
        retriever="bm25",
        replicate_id=replicate,
    )


def test_paired_reliability_averages_baseline_replicates_within_question() -> None:
    baseline = [
        _observation(
            question_id,
            point="baseline_final",
            method="self_consistency",
            replicate=replicate,
            entailed=entailed,
        )
        for replicate, outcomes in (
            ("generation_seed_42", (True, False)),
            ("generation_seed_43", (False, False)),
        )
        for question_id, entailed in zip(("q1", "q2"), outcomes, strict=True)
    ]
    prefilter = [
        _observation(
            question_id,
            point="gcro_pre_filter",
            method="gcro",
            replicate="deterministic",
            entailed=question_id == "q1",
            candidate_index=candidate_index,
        )
        for question_id in ("q1", "q2")
        for candidate_index in range(5)
    ]
    result = _paired_prefilter_comparison(
        baseline,
        prefilter,
        n_resamples=100,
        confidence_level=0.95,
        seed=13,
    )
    assert result["baseline_replicate_ids"] == [
        "generation_seed_42",
        "generation_seed_43",
    ]
    assert result["n_baseline_replicates"] == 2
    groundedness = result["metrics"]["groundedness_rate"]
    assert groundedness["baseline_final_question_mean"] == pytest.approx(0.25)
    assert groundedness["gcro_pre_filter_question_mean"] == pytest.approx(0.5)
    assert groundedness["delta_gcro_pre_filter_minus_baseline_final"] == pytest.approx(0.25)
