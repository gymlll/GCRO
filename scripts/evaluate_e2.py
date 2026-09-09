#!/usr/bin/env python3
"""Run the all-or-nothing BM25 and BGE+rerank E2 study."""

from __future__ import annotations

import argparse
from pathlib import Path

from gcro.data import load_id_selection
from gcro.evaluation.e2 import REQUIRED_RETRIEVERS, run_e2_study
from gcro.io import (
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_artifact,
    write_json,
)


def _default_artifact_path(output: Path) -> Path:
    return output.with_name(f"{output.stem}.artifact.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument(
        "--selection-ids",
        type=Path,
        required=True,
        help="Published held-out test IDs required in full on both retriever sides.",
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--regularization-c", type=float, default=1.0)
    parser.add_argument("--cluster-resamples", type=int, default=1_000)
    parser.add_argument("--permutation-repeats", type=int, default=100)
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--artifact-output",
        type=Path,
        help="Manifest-backed one-row report (default: <output-stem>.artifact.jsonl).",
    )
    args = parser.parse_args()

    if not args.model_id.strip():
        raise ValueError("--model-id must be non-empty")
    artifact_output = args.artifact_output or _default_artifact_path(args.output)
    output_paths = {args.output.resolve(), artifact_output.resolve()}
    input_paths = {args.features.resolve(), args.selection_ids.resolve()}
    if len(output_paths) != 2 or input_paths & output_paths:
        raise ValueError("Summary/artifact outputs must be distinct from each other and all inputs")
    features_manifest = validate_artifact(args.features)
    if features_manifest.stage != "merge_e2_candidate_analysis":
        raise ValueError(
            "E2 requires the manifest-backed BM25/BGE feature merge stage, not "
            f"{features_manifest.stage!r}"
        )
    merge_metadata = features_manifest.metadata or {}
    source_stages = merge_metadata.get("source_stages")
    source_counts = merge_metadata.get("source_record_counts")
    expected_identity = [
        "dataset",
        "model_id",
        "retriever",
        "question_id",
        "candidate_index",
    ]
    if (
        not isinstance(source_stages, dict)
        or len(source_stages) != 2
        or set(source_stages.values()) != {"build_candidate_analysis"}
        or not isinstance(source_counts, dict)
        or set(source_counts) != set(source_stages)
        or merge_metadata.get("identity_fields") != expected_identity
    ):
        raise ValueError(
            "E2 feature manifest is not the frozen two-source candidate-analysis merge"
        )
    selection = load_id_selection(args.selection_ids)
    if selection.root_split != "test":
        raise ValueError("E2 requires a published held-out test selection")
    expected_source_records = len(selection.question_ids) * 5
    if (
        set(features_manifest.input_hashes) != {"0", "0_manifest", "1", "1_manifest"}
        or any(int(value) != expected_source_records for value in source_counts.values())
        or features_manifest.record_count != expected_source_records * 2
    ):
        raise ValueError(
            "E2 merge does not contain exactly five candidates per test question per retriever"
        )
    selection_ids_sha256 = stable_hash(selection.question_ids)
    selection_id_set_sha256 = stable_hash(sorted(selection.question_ids))
    rows = list(iter_jsonl(args.features))
    invalid_provenance = [
        str(row.get("question_id", ""))
        for row in rows
        if str(row.get("dataset", "")) != selection.dataset
        or str(row.get("split", "")) != selection.root_split
        or str(row.get("model_id", "")) != args.model_id
        or str(row.get("selection", "")) != selection.name
        or str(row.get("selection_ids_sha256", "")) != selection_ids_sha256
        or str(row.get("selection_id_set_sha256", "")) != selection_id_set_sha256
    ]
    if invalid_provenance:
        raise ValueError(
            "E2 feature rows are not bound to the requested dataset/model/test selection; "
            f"first={invalid_provenance[:5]}"
        )
    result = run_e2_study(
        rows,
        folds=args.folds,
        c_value=args.regularization_c,
        cluster_resamples=args.cluster_resamples,
        permutation_repeats=args.permutation_repeats,
        calibration_bins=args.calibration_bins,
        seed=args.seed,
        expected_question_ids=selection.question_ids,
        expected_dataset=selection.dataset,
        expected_model_id=args.model_id,
        expected_selection_name=selection.name,
    )
    input_hashes = {
        "features": features_manifest.output_sha256,
        "published_test_selection": file_sha256(args.selection_ids),
    }
    report_manifest = write_artifact(
        artifact_output,
        [result],
        stage="evaluate_e2_report",
        config={
            "dataset": selection.dataset,
            "selection": selection.name,
            "selection_ids_sha256": selection_ids_sha256,
            "selection_id_set_sha256": selection_id_set_sha256,
            "model_id": args.model_id,
            "retrievers": list(REQUIRED_RETRIEVERS),
            "folds": args.folds,
            "regularization_c": args.regularization_c,
            "cluster_resamples": args.cluster_resamples,
            "permutation_repeats": args.permutation_repeats,
            "calibration_bins": args.calibration_bins,
            "seed": args.seed,
        },
        input_hashes=input_hashes,
        metadata={
            "published_test_selection_exact_per_retriever": True,
            "question_count_per_retriever": len(selection.question_ids),
            "all_or_nothing_bm25_bge_rerank": True,
        },
    )
    result["audit_artifact"] = str(artifact_output.resolve())
    result["audit_artifact_sha256"] = report_manifest.output_sha256
    result["input_hashes"] = input_hashes
    write_json(args.output, result)


if __name__ == "__main__":
    main()
