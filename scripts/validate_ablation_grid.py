#!/usr/bin/env python3
"""Validate the frozen ablation grid and publish Full-vs-ablation paired inference."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import IDSelection, load_id_selection
from gcro.evaluation.ablations import (
    ABLATION_VARIANT_TO_METHOD,
    evaluate_ablation_grid,
)
from gcro.io import (
    ArtifactManifest,
    ensure_distinct_output_paths,
    file_sha256,
    iter_jsonl,
    validate_artifact,
    write_json_artifact,
)


def _validate_score_manifest(manifest: ArtifactManifest, *, expected_questions: int) -> None:
    if manifest.stage != "merge_qa_question_scores":
        raise ValueError("Each ablation score input must be a merge_qa_question_scores artifact")
    metadata = manifest.metadata
    if not isinstance(metadata, Mapping):
        raise ValueError("Ablation score merge manifest lacks metadata")
    expected_identity = [
        "dataset",
        "method",
        "model_id",
        "retriever",
        "replicate_id",
        "question_id",
    ]
    if metadata.get("identity_fields") != expected_identity:
        raise ValueError("Ablation score merge must use the frozen method/question identity fields")
    source_stages = metadata.get("source_stages")
    source_counts = metadata.get("source_record_counts")
    if (
        not isinstance(source_stages, Mapping)
        or len(source_stages) != len(ABLATION_VARIANT_TO_METHOD)
        or set(source_stages.values()) != {"evaluate_predictions_question_scores"}
    ):
        raise ValueError(
            "Ablation score merge must contain exactly five evaluated variant artifacts"
        )
    if (
        not isinstance(source_counts, Mapping)
        or set(source_counts) != set(source_stages)
        or any(int(count) != expected_questions for count in source_counts.values())
    ):
        raise ValueError(
            "Every merged ablation variant must contain the complete test-1000 selection"
        )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores",
        action="append",
        type=Path,
        required=True,
        help="Repeat exactly once for each dataset's five-variant merged QA score artifact.",
    )
    parser.add_argument(
        "--selection-ids",
        action="append",
        type=Path,
        required=True,
        help="Repeat for the matching HotpotQA and MuSiQue published test ID files.",
    )
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if len(args.scores) != 2 or len(args.selection_ids) != 2:
        raise ValueError(
            "Frozen ablation validation requires exactly two score artifacts and two ID files"
        )
    ensure_distinct_output_paths(
        (args.output,),
        (*args.scores, *args.selection_ids, args.config, args.matrix_config),
    )
    resolved_inputs = [path.expanduser().resolve() for path in args.scores]
    resolved_selections = [path.expanduser().resolve() for path in args.selection_ids]
    if len(set(resolved_inputs)) != 2 or len(set(resolved_selections)) != 2:
        raise ValueError("Ablation score and selection inputs must be distinct")

    experiment = ExperimentConfig.from_files(args.config, args.matrix_config)
    block = experiment.require("experiment_matrix.ablations")
    frozen_datasets = ["hotpotqa", "musique"]
    frozen_variants = list(ABLATION_VARIANT_TO_METHOD)
    if (
        list(block.get("datasets", [])) != frozen_datasets
        or str(block.get("selection", "")) != "test"
        or str(block.get("retriever", "")) != "bm25"
        or list(block.get("backbones", [])) != ["llama3-8b-instruct"]
        or list(block.get("variants", [])) != frozen_variants
    ):
        raise ValueError(
            "experiment_matrix.ablations differs from the frozen "
            "HotpotQA+MuSiQue/five-variant/Llama-8B/BM25/test design"
        )

    selections: dict[str, IDSelection] = {}
    selection_paths: dict[str, Path] = {}
    for path in resolved_selections:
        selection = load_id_selection(path)
        if selection.dataset in selections:
            raise ValueError(f"Duplicate ablation selection dataset: {selection.dataset}")
        if selection.name != "test" or selection.root_split != "test":
            raise ValueError("Ablation ID files must be the published root test selections")
        selections[selection.dataset] = selection
        selection_paths[selection.dataset] = path
    if set(selections) != set(frozen_datasets):
        raise ValueError(
            f"Ablation selections must cover {frozen_datasets}; observed={sorted(selections)}"
        )

    expected_questions = 1_000
    all_rows: list[dict[str, object]] = []
    score_paths: dict[str, Path] = {}
    score_manifests: dict[str, ArtifactManifest] = {}
    score_manifest_hashes: dict[str, str] = {}
    for path in resolved_inputs:
        manifest = validate_artifact(path)
        _validate_score_manifest(manifest, expected_questions=expected_questions)
        rows = [dict(row) for row in iter_jsonl(path)]
        if len(rows) != int(manifest.record_count):
            raise ValueError(f"Ablation score manifest record count drift: {path}")
        datasets = {str(row.get("dataset", "")) for row in rows}
        if len(datasets) != 1:
            raise ValueError(f"Each ablation score artifact must contain one dataset: {path}")
        dataset = next(iter(datasets))
        if dataset in score_paths:
            raise ValueError(f"Duplicate ablation score dataset: {dataset}")
        score_paths[dataset] = path
        score_manifests[dataset] = manifest
        score_manifest_hashes[dataset] = file_sha256(
            path.with_suffix(path.suffix + ".manifest.json")
        )
        all_rows.extend(rows)
    if set(score_paths) != set(frozen_datasets):
        raise ValueError(
            f"Ablation scores must cover {frozen_datasets}; observed={sorted(score_paths)}"
        )

    resamples = int(experiment.require("statistics.paired_bootstrap_resamples"))
    confidence = float(experiment.require("statistics.confidence_level"))
    seed = int(experiment.require("seed"))
    alpha = float(experiment.get("statistics.alpha", 0.05))
    report = evaluate_ablation_grid(
        all_rows,
        expected_question_ids={
            dataset: selection.question_ids for dataset, selection in selections.items()
        },
        expected_questions_per_dataset=expected_questions,
        n_resamples=resamples,
        confidence_level=confidence,
        seed=seed,
        alpha=alpha,
    )

    input_hashes = {
        **{
            f"scores:{dataset}": score_manifests[dataset].output_sha256
            for dataset in frozen_datasets
        },
        **{
            f"scores_manifest:{dataset}": score_manifest_hashes[dataset]
            for dataset in frozen_datasets
        },
        **{
            f"selection_ids:{dataset}": file_sha256(selection_paths[dataset])
            for dataset in frozen_datasets
        },
        "config": file_sha256(args.config),
        "matrix_config": file_sha256(args.matrix_config),
    }
    for dataset in frozen_datasets:
        if (
            file_sha256(score_paths[dataset]) != input_hashes[f"scores:{dataset}"]
            or file_sha256(
                score_paths[dataset].with_suffix(score_paths[dataset].suffix + ".manifest.json")
            )
            != input_hashes[f"scores_manifest:{dataset}"]
            or file_sha256(selection_paths[dataset]) != input_hashes[f"selection_ids:{dataset}"]
        ):
            raise ValueError("Ablation inputs changed before report publication")
    write_json_artifact(
        args.output,
        report,
        stage="validate_ablation_grid",
        config={
            "config_hash": experiment.hash,
            "datasets": frozen_datasets,
            "selection": "test",
            "questions_per_dataset": expected_questions,
            "model_id": "llama3-8b-instruct",
            "retriever": "bm25",
            "variants": frozen_variants,
            "resamples": resamples,
            "confidence_level": confidence,
            "seed": seed,
            "alpha": alpha,
        },
        input_hashes=input_hashes,
        metadata={
            "grid_complete": True,
            "paired_unit": "question_id",
            "comparison_direction": "full_minus_ablation",
            "n_datasets": len(frozen_datasets),
            "n_variants": len(frozen_variants),
        },
        record_count=len(frozen_datasets),
    )


if __name__ == "__main__":
    main()
