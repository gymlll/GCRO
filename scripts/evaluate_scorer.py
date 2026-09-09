#!/usr/bin/env python3
"""Held-out candidate-score validity and optional weight sensitivity."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from gcro.data import IDSelection, load_id_selection
from gcro.evaluation.scorer import evaluate_scorer_validity, summarize_weight_sensitivity
from gcro.io import (
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_artifact,
    write_json,
)


def _validate_rows(
    rows: list[dict[str, Any]],
    selection: IDSelection,
    *,
    label: str,
    grouped_by_setting: bool = False,
) -> tuple[str, str, str]:
    if not rows:
        raise ValueError(f"{label} must not be empty")
    expected_ids = set(selection.question_ids)
    expected_order_hash = stable_hash(selection.question_ids)
    expected_set_hash = stable_hash(sorted(expected_ids))
    observed_ids = {str(row.get("question_id", "")) for row in rows}
    if observed_ids != expected_ids:
        raise ValueError(
            f"{label} must exactly cover the published test selection; "
            f"missing={sorted(expected_ids - observed_ids)[:5]}, "
            f"extra={sorted(observed_ids - expected_ids)[:5]}"
        )
    invalid_provenance = [
        str(row.get("question_id", ""))
        for row in rows
        if str(row.get("dataset", "")) != selection.dataset
        or str(row.get("split", "")) != selection.root_split
        or str(row.get("selection", "")) != selection.name
        or str(row.get("selection_ids_sha256", "")) != expected_order_hash
        or str(row.get("selection_id_set_sha256", "")) != expected_set_hash
    ]
    if invalid_provenance:
        raise ValueError(
            f"{label} contains rows not bound to the published selection; "
            f"first={invalid_provenance[:5]}"
        )
    contexts = {
        (
            str(row.get("dataset", "")),
            str(row.get("model_id", "")),
            str(row.get("retriever", "")),
        )
        for row in rows
    }
    if len(contexts) != 1 or any(not value for value in next(iter(contexts))):
        raise ValueError(f"{label} must contain one non-empty dataset/model/retriever context")
    if grouped_by_setting:
        ids_by_setting: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            setting = str(row.get("weight_setting", ""))
            if not setting:
                raise ValueError(f"{label} row lacks weight_setting")
            ids_by_setting[setting].add(str(row["question_id"]))
        incomplete = sorted(
            setting
            for setting, question_ids in ids_by_setting.items()
            if question_ids != expected_ids
        )
        if incomplete:
            raise ValueError(
                f"Every weight setting must cover the published selection; settings={incomplete}"
            )
    return next(iter(contexts))


def _default_artifact_path(output: Path) -> Path:
    return output.with_name(f"{output.stem}.artifact.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-scores", type=Path, required=True)
    parser.add_argument("--weight-sensitivity", type=Path)
    parser.add_argument(
        "--selection-ids",
        type=Path,
        required=True,
        help="Published held-out test ID selection covered by every analysis setting.",
    )
    parser.add_argument("--resamples", type=int, default=1_000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--artifact-output",
        type=Path,
        help="Manifest-backed one-row report (default: <output-stem>.artifact.jsonl).",
    )
    args = parser.parse_args()

    artifact_output = args.artifact_output or _default_artifact_path(args.output)
    input_paths = {args.candidate_scores.resolve(), args.selection_ids.resolve()}
    if args.weight_sensitivity:
        input_paths.add(args.weight_sensitivity.resolve())
    output_paths = {args.output.resolve(), artifact_output.resolve()}
    if len(output_paths) != 2 or input_paths & output_paths:
        raise ValueError("Summary/artifact outputs must be distinct from each other and all inputs")
    candidate_manifest = validate_artifact(args.candidate_scores)
    if candidate_manifest.stage != "build_candidate_analysis":
        raise ValueError(
            "Scorer validity requires a build_candidate_analysis artifact, not "
            f"{candidate_manifest.stage!r}"
        )
    selection = load_id_selection(args.selection_ids)
    if selection.root_split != "test":
        raise ValueError("Scorer validity requires a published held-out test selection")
    candidate_rows = list(iter_jsonl(args.candidate_scores))
    context = _validate_rows(candidate_rows, selection, label="Candidate-score artifact")
    result: dict[str, object] = {
        "held_out_validity": evaluate_scorer_validity(
            candidate_rows,
            n_resamples=args.resamples,
            confidence_level=args.confidence,
            seed=args.seed,
        ),
        "dataset": selection.dataset,
        "selection": selection.name,
        "selection_ids_sha256": stable_hash(selection.question_ids),
        "selection_id_set_sha256": stable_hash(sorted(selection.question_ids)),
        "model_id": context[1],
        "retriever": context[2],
        "held_out_test_only": True,
    }
    input_hashes = {
        "candidate_scores": candidate_manifest.output_sha256,
        "published_test_selection": file_sha256(args.selection_ids),
    }
    if args.weight_sensitivity:
        sensitivity_manifest = validate_artifact(args.weight_sensitivity)
        if sensitivity_manifest.stage != "build_weight_sensitivity_analysis":
            raise ValueError(
                "Candidate weight sensitivity requires a "
                "build_weight_sensitivity_analysis artifact, not "
                f"{sensitivity_manifest.stage!r}"
            )
        sensitivity_rows = list(iter_jsonl(args.weight_sensitivity))
        sensitivity_context = _validate_rows(
            sensitivity_rows,
            selection,
            label="Weight-sensitivity artifact",
            grouped_by_setting=True,
        )
        if sensitivity_context != context:
            raise ValueError(
                "Weight-sensitivity and primary candidate rows must use the same "
                "dataset/model/retriever context"
            )
        primary_labels = {
            (str(row["question_id"]), int(row["candidate_index"])): bool(row["correct"])
            for row in candidate_rows
        }
        if any(
            primary_labels.get(
                (str(row["question_id"]), int(row["candidate_index"]))
            )
            != bool(row["correct"])
            for row in sensitivity_rows
        ):
            raise ValueError(
                "Weight-sensitivity rows must preserve the primary candidate identities "
                "and correctness labels"
            )
        result["weight_sensitivity"] = summarize_weight_sensitivity(
            sensitivity_rows
        )
        input_hashes["weight_sensitivity"] = sensitivity_manifest.output_sha256

    report_manifest = write_artifact(
        artifact_output,
        [result],
        stage="evaluate_scorer_report",
        config={
            "dataset": selection.dataset,
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "selection_id_set_sha256": stable_hash(sorted(selection.question_ids)),
            "model_id": context[1],
            "retriever": context[2],
            "resamples": args.resamples,
            "confidence": args.confidence,
            "seed": args.seed,
            "includes_candidate_weight_sensitivity": bool(args.weight_sensitivity),
        },
        input_hashes=input_hashes,
        metadata={
            "published_test_selection_exact": True,
            "question_count": len(selection.question_ids),
        },
    )
    result["audit_artifact"] = str(artifact_output.resolve())
    result["audit_artifact_sha256"] = report_manifest.output_sha256
    result["input_hashes"] = input_hashes
    write_json(args.output, result)


if __name__ == "__main__":
    main()
