from __future__ import annotations

from types import SimpleNamespace

import pytest

from gcro.evaluation.ablations import ABLATION_VARIANT_TO_METHOD, evaluate_ablation_grid
from gcro.io import stable_hash
from scripts.validate_ablation_grid import _validate_score_manifest


def _grid_rows() -> tuple[list[dict[str, object]], dict[str, list[str]]]:
    selections = {
        "hotpotqa": ["h1", "h2"],
        "musique": ["m1", "m2"],
    }
    rows: list[dict[str, object]] = []
    for dataset, question_ids in selections.items():
        for variant, method in ABLATION_VARIANT_TO_METHOD.items():
            for index, question_id in enumerate(question_ids):
                full = variant == "full"
                rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "model_id": "llama3-8b-instruct",
                        "question_id": question_id,
                        "retriever": "bm25",
                        "replicate_id": "deterministic",
                        "generation_seed": "deterministic",
                        "selection": "test",
                        "selection_ids_sha256": stable_hash(question_ids),
                        "selection_id_set_sha256": stable_hash(sorted(question_ids)),
                        "generation_source_sha256": stable_hash([dataset, variant, question_id]),
                        "generation_source_stage": "ablation_predictions",
                        "split": "test",
                        "exact_match": float(full or index == 0),
                        "token_f1": 1.0 if full else 0.5 + 0.25 * index,
                    }
                )
    return rows, selections


def test_ablation_grid_is_question_paired_and_reports_full_minus_ablation() -> None:
    rows, selections = _grid_rows()
    result = evaluate_ablation_grid(
        rows,
        expected_question_ids=selections,
        expected_questions_per_dataset=2,
        n_resamples=100,
        seed=7,
    )
    assert result["design"]["comparison_direction"] == "full_minus_ablation"
    assert result["design"]["paired_unit"] == "question_id"
    assert len(result["datasets"]) == 2
    hotpot = next(row for row in result["datasets"] if row["dataset"] == "hotpotqa")
    comparison = hotpot["comparisons"]["no_hard_filter"]
    assert comparison["n_questions"] == 2
    assert comparison["bootstrap_seed"] == 7
    assert comparison["metrics"]["exact_match"]["delta_full_minus_ablation"] == pytest.approx(0.5)
    assert comparison["metrics"]["token_f1"]["delta_full_minus_ablation"] == pytest.approx(0.375)


def test_ablation_grid_rejects_missing_variant_and_context_drift() -> None:
    rows, selections = _grid_rows()
    missing = [
        row
        for row in rows
        if not (
            row["dataset"] == "hotpotqa"
            and row["method"] == ABLATION_VARIANT_TO_METHOD["no_graph_scoring"]
        )
    ]
    with pytest.raises(ValueError, match="all five variants"):
        evaluate_ablation_grid(
            missing,
            expected_question_ids=selections,
            expected_questions_per_dataset=2,
            n_resamples=10,
        )

    drifted = [dict(row) for row in rows]
    drifted[0]["retriever"] = "bge_rerank"
    with pytest.raises(ValueError, match="outside the frozen"):
        evaluate_ablation_grid(
            drifted,
            expected_question_ids=selections,
            expected_questions_per_dataset=2,
            n_resamples=10,
        )


def test_ablation_score_merge_manifest_requires_exact_five_sources() -> None:
    identity = [
        "dataset",
        "method",
        "model_id",
        "retriever",
        "replicate_id",
        "question_id",
    ]
    sources = {f"source-{index}": "evaluate_predictions_question_scores" for index in range(5)}
    manifest = SimpleNamespace(
        stage="merge_qa_question_scores",
        metadata={
            "identity_fields": identity,
            "source_stages": sources,
            "source_record_counts": {source: 1_000 for source in sources},
        },
    )
    _validate_score_manifest(manifest, expected_questions=1_000)
    manifest.metadata["source_stages"].pop("source-4")
    with pytest.raises(ValueError, match="exactly five"):
        _validate_score_manifest(manifest, expected_questions=1_000)
