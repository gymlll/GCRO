#!/usr/bin/env python3
"""Build the complete constraint-behaviour table from cached artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection
from gcro.evaluation.constraints import (
    build_constraint_questions,
    flatten_question_results,
    summarize_constraint_behavior,
)
from gcro.io import (
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_json_artifact,
)


def _metadata(row: Mapping[str, object]) -> Mapping[str, object]:
    value = row.get("metadata", {})
    return value if isinstance(value, Mapping) else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--selection-ids", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--retriever", required=True)
    parser.add_argument("--question-results", type=Path)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--method", default="gcro")
    parser.add_argument("--expected-candidates", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    experiment = ExperimentConfig.from_files(args.config, args.matrix_config)
    matrix = experiment.require("experiment_matrix.constraint_behavior")
    selection = load_id_selection(args.selection_ids)
    if (
        selection.dataset not in {str(value) for value in matrix["datasets"]}
        or selection.name != str(matrix["selection"])
        or selection.root_split != "test"
        or args.model_id not in {str(value) for value in matrix["backbones"]}
        or args.retriever != str(matrix["retriever"])
        or args.method != "gcro"
    ):
        raise ValueError(
            "Constraint behaviour context must match experiment_matrix.yaml: "
            f"selection={selection.dataset}/{selection.name}/{selection.root_split}, "
            f"model={args.model_id}, retriever={args.retriever}, method={args.method}"
        )
    frozen_candidates = int(experiment.require("generation.candidates_per_question"))
    if args.expected_candidates != frozen_candidates:
        raise ValueError(
            f"Constraint behaviour requires {frozen_candidates} indexed round-zero candidates"
        )
    examples_manifest = validate_artifact(args.examples)
    if examples_manifest.stage not in {"prepare_dataset", "materialize_selection"}:
        raise ValueError(f"Unexpected examples artifact stage: {examples_manifest.stage}")
    example_rows = list(iter_jsonl(args.examples))
    example_ids = [str(row.get("question_id", "")) for row in example_rows]
    if (
        example_ids != selection.question_ids
        or any(
            str(row.get("dataset", "")) != selection.dataset
            or str(row.get("split", "")) != selection.root_split
            for row in example_rows
        )
    ):
        raise ValueError("Constraint examples do not exactly match the published test selection")

    separate = (args.candidates, args.decisions, args.predictions)
    input_hashes = {
        "examples": file_sha256(args.examples),
        "examples_manifest": file_sha256(
            args.examples.with_suffix(args.examples.suffix + ".manifest.json")
        ),
        "selection_ids": file_sha256(args.selection_ids),
        "config": file_sha256(args.config),
        "matrix_config": file_sha256(args.matrix_config),
    }
    if args.question_results:
        if any(separate):
            raise ValueError("Use --question-results or the three separate artifacts, not both")
        result_manifest = validate_artifact(args.question_results)
        if result_manifest.stage != "run_gcro":
            raise ValueError(
                f"Main constraint table requires run_gcro results, got {result_manifest.stage!r}"
            )
        result_metadata = result_manifest.metadata or {}
        expected_manifest_context = {
            "dataset": selection.dataset,
            "selection": selection.name,
            "retriever": args.retriever,
            "model_id": args.model_id,
            "question_ids_hash": stable_hash(selection.question_ids),
        }
        if any(
            str(result_metadata.get(key, "")) != str(value)
            for key, value in expected_manifest_context.items()
        ):
            raise ValueError("GCRO result manifest does not match constraint-table context")
        candidates, decisions, predictions = flatten_question_results(
            iter_jsonl(args.question_results)
        )
        input_hashes.update(
            {
                "question_results": file_sha256(args.question_results),
                "question_results_manifest": file_sha256(
                    args.question_results.with_suffix(
                        args.question_results.suffix + ".manifest.json"
                    )
                ),
            }
        )
    else:
        if not all(separate):
            raise ValueError(
                "Supply --question-results or all of --candidates/--decisions/--predictions"
            )
        for label, path in zip(
            ("candidates", "decisions", "predictions"), separate, strict=True
        ):
            assert path is not None
            validate_artifact(path)
            input_hashes[label] = file_sha256(path)
            input_hashes[f"{label}_manifest"] = file_sha256(
                path.with_suffix(path.suffix + ".manifest.json")
            )
        candidates = list(iter_jsonl(args.candidates))  # type: ignore[arg-type]
        decisions = list(iter_jsonl(args.decisions))  # type: ignore[arg-type]
        predictions = list(iter_jsonl(args.predictions))  # type: ignore[arg-type]
    for prediction in predictions:
        metadata = _metadata(prediction)
        if (
            str(prediction.get("method", "")) != args.method
            or str(prediction.get("model_id", "")) != args.model_id
            or str(metadata.get("dataset", "")) != selection.dataset
            or str(metadata.get("split", "")) != selection.root_split
            or str(metadata.get("retriever", "")) != args.retriever
        ):
            raise ValueError("Constraint prediction rows mix or relabel experimental context")
    questions = build_constraint_questions(
        example_rows,
        candidates,
        decisions,
        predictions,
        method=args.method,
        expected_candidates=args.expected_candidates,
    )
    report = summarize_constraint_behavior(questions)
    report["context"] = {
        "dataset": selection.dataset,
        "selection": selection.name,
        "selection_ids_sha256": stable_hash(selection.question_ids),
        "selection_id_set_sha256": stable_hash(sorted(selection.question_ids)),
        "model_id": args.model_id,
        "retriever": args.retriever,
        "method": args.method,
    }
    write_json_artifact(
        args.output,
        report,
        stage="evaluate_constraints",
        config={
            "config_hash": experiment.hash,
            **report["context"],
            "expected_candidates": args.expected_candidates,
        },
        input_hashes=input_hashes,
        metadata={**report["context"], "n_questions": len(questions)},
    )


if __name__ == "__main__":
    main()
