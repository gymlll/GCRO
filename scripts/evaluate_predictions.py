#!/usr/bin/env python3
"""Evaluate final predictions with official short-answer EM/F1."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from gcro.data import load_id_selection
from gcro.evaluation.qa import evaluate_answer_rows
from gcro.io import (
    ensure_distinct_output_paths,
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_artifact,
    write_json_artifact,
)


def _field(row: dict[str, object], key: str, default: object = "") -> object:
    if key in row:
        return row[key]
    metadata = row.get("metadata", {})
    return metadata.get(key, default) if isinstance(metadata, dict) else default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--selection-ids",
        type=Path,
        required=True,
        help="Published ID selection that every method/replicate must match exactly.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scores-output", type=Path)
    args = parser.parse_args()

    score_output = args.scores_output or args.output.with_suffix(".scores.jsonl")
    ensure_distinct_output_paths(
        (args.output, score_output),
        (args.examples, args.predictions, args.selection_ids),
    )

    examples_manifest = validate_artifact(args.examples)
    predictions_manifest = validate_artifact(args.predictions)
    if examples_manifest.stage not in {"prepare_dataset", "materialize_selection"}:
        raise ValueError(f"Unexpected examples artifact stage: {examples_manifest.stage}")
    allowed_prediction_stages = {
        "gcro_predictions",
        "materialize_candidate_control_predictions",
        "run_baselines",
        "noise_predictions",
        "ablation_predictions",
    }
    if predictions_manifest.stage not in allowed_prediction_stages:
        raise ValueError(
            "Unsupported prediction artifact stage for QA evaluation: "
            f"{predictions_manifest.stage!r}"
        )
    generation_source_sha256 = predictions_manifest.output_sha256
    generation_source_stage = predictions_manifest.stage
    if predictions_manifest.stage == "gcro_predictions":
        generation_source_sha256 = str(
            predictions_manifest.input_hashes.get("question_results", "")
        )
        generation_source_stage = "run_gcro"
    elif predictions_manifest.stage == "materialize_candidate_control_predictions":
        generation_source_sha256 = str(
            predictions_manifest.input_hashes.get("candidate_source", "")
        )
        generation_source_stage = str(
            (predictions_manifest.metadata or {}).get("source_artifact_stage", "")
        )
    if len(generation_source_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in generation_source_sha256
    ):
        raise ValueError("Prediction manifest lacks the canonical generation-source SHA-256")
    if not generation_source_stage:
        raise ValueError("Prediction manifest lacks its canonical generation-source stage")
    selection = load_id_selection(args.selection_ids)
    selection_set = set(selection.question_ids)
    selection_set_sha256 = stable_hash(sorted(selection_set))
    prediction_artifact_metadata = predictions_manifest.metadata or {}
    declared_context = {
        "dataset": selection.dataset,
        "selection": selection.name,
        "question_ids_hash": stable_hash(selection.question_ids),
    }
    for key, expected in declared_context.items():
        if str(prediction_artifact_metadata.get(key, "")) != str(expected):
            raise ValueError(
                f"Prediction manifest {key} does not match published selection: "
                f"{prediction_artifact_metadata.get(key)!r} != {expected!r}"
            )
    manifest_model_id = str(prediction_artifact_metadata.get("model_id", "")).strip()
    manifest_retriever = str(prediction_artifact_metadata.get("retriever", "")).strip()
    if not manifest_model_id or not manifest_retriever:
        raise ValueError("Prediction manifest must declare one model_id and retriever")
    examples: dict[str, dict[str, object]] = {}
    for row in iter_jsonl(args.examples):
        question_id = str(row["question_id"])
        if question_id in examples:
            raise ValueError(f"Duplicate example question_id: {question_id}")
        examples[question_id] = row
    if set(examples) != selection_set:
        raise ValueError(
            "Examples must exactly match the published ID selection: "
            f"missing={sorted(selection_set - set(examples))[:5]}, "
            f"extra={sorted(set(examples) - selection_set)[:5]}"
        )
    if any(
        str(row.get("dataset", "")) != selection.dataset
        or str(row.get("split", "")) != selection.root_split
        for row in examples.values()
    ):
        raise ValueError("Example dataset/split does not match the published selection")
    groups: dict[tuple[str, str, str, str, str, str], list[dict[str, object]]] = defaultdict(list)
    prediction_metadata: dict[tuple[str, str, str, str, str, str, str], dict[str, object]] = {}
    for prediction in iter_jsonl(args.predictions):
        question_id = str(prediction["question_id"])
        if question_id not in examples:
            raise ValueError(f"Prediction has no matching example: {question_id}")
        example = examples[question_id]
        method = str(prediction.get("method", "")).strip()
        model_id = str(prediction.get("model_id", "")).strip()
        prediction_dataset = str(_field(prediction, "dataset", "")).strip()
        prediction_split = str(_field(prediction, "split", "")).strip()
        prediction_retriever = str(_field(prediction, "retriever", "")).strip()
        prediction_selection = str(_field(prediction, "selection", "")).strip()
        if not method or not model_id or model_id == "unknown" or not prediction_retriever:
            raise ValueError(f"Prediction {question_id} lacks method/model/retriever provenance")
        if (
            prediction_dataset != selection.dataset
            or prediction_split != selection.root_split
            or prediction_selection != selection.name
        ):
            raise ValueError(
                f"Prediction {question_id} dataset/split/selection provenance mismatch"
            )
        raw_generation_seed = _field(prediction, "generation_seed", "deterministic")
        generation_seed = (
            "deterministic"
            if raw_generation_seed is None or not str(raw_generation_seed).strip()
            else str(raw_generation_seed)
        )
        replicate_id = str(
            _field(
                prediction,
                "replicate_id",
                (
                    "deterministic"
                    if generation_seed == "deterministic"
                    else f"generation_seed_{generation_seed}"
                ),
            )
        )
        if not replicate_id.strip():
            raise ValueError(f"Prediction has empty replicate_id: {question_id}")
        key = (
            str(example.get("dataset", "unknown")),
            method,
            model_id,
            prediction_retriever,
            replicate_id,
            generation_seed,
        )
        groups[key].append(
            {
                "question_id": question_id,
                "answer": prediction.get("answer", ""),
                "answers": example.get("answers", []),
                "metadata": prediction.get("metadata", {}),
            }
        )
        prediction_metadata[(*key, question_id)] = {
            "retriever": _field(prediction, "retriever", "unknown"),
            "replicate_id": replicate_id,
            "generation_seed": generation_seed,
            "split": example.get("split", ""),
        }
    if not groups:
        raise ValueError("Prediction artifact contains no result groups")
    observed_models = {key[2] for key in groups}
    observed_retrievers = {key[3] for key in groups}
    if observed_models != {manifest_model_id} or observed_retrievers != {manifest_retriever}:
        raise ValueError(
            "Prediction rows disagree with manifest model/retriever: "
            f"models={sorted(observed_models)}, retrievers={sorted(observed_retrievers)}"
        )

    results: list[dict[str, object]] = []
    question_scores: list[dict[str, object]] = []
    for (
        dataset,
        method,
        model_id,
        retriever,
        replicate_id,
        generation_seed,
    ), rows in sorted(groups.items()):
        if dataset != selection.dataset:
            raise ValueError(
                f"Prediction dataset {dataset!r} does not match selection {selection.dataset!r}"
            )
        group_ids = [str(row["question_id"]) for row in rows]
        if len(group_ids) != len(set(group_ids)) or set(group_ids) != selection_set:
            raise ValueError(
                "Every prediction method/replicate must exactly match the published selection; "
                f"method={method}, replicate={replicate_id}, "
                f"missing={sorted(selection_set - set(group_ids))[:5]}, "
                f"extra={sorted(set(group_ids) - selection_set)[:5]}"
            )
        evaluation = evaluate_answer_rows(rows)
        results.append(
            {
                "dataset": dataset,
                "method": method,
                "model_id": model_id,
                "retriever": retriever,
                "replicate_id": replicate_id,
                "generation_seed": generation_seed,
                "selection": selection.name,
                "selection_ids_sha256": stable_hash(selection.question_ids),
                "selection_id_set_sha256": selection_set_sha256,
                "generation_source_sha256": generation_source_sha256,
                "generation_source_stage": generation_source_stage,
                **evaluation,
            }
        )
        for score in evaluation["scores"]:
            question_id = str(score["question_id"])
            metadata_key = (
                dataset,
                method,
                model_id,
                retriever,
                replicate_id,
                generation_seed,
                question_id,
            )
            question_scores.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "model_id": model_id,
                    "question_id": question_id,
                    "retriever": retriever,
                    "replicate_id": replicate_id,
                    "generation_seed": generation_seed,
                    "selection": selection.name,
                    "selection_ids_sha256": stable_hash(selection.question_ids),
                    "selection_id_set_sha256": selection_set_sha256,
                    "generation_source_sha256": generation_source_sha256,
                    "generation_source_stage": generation_source_stage,
                    "split": prediction_metadata[metadata_key]["split"],
                    "exact_match": score["exact_match"],
                    "token_f1": score["token_f1"],
                    "explicit_abstention_reason": score["explicit_abstention_reason"],
                    "prediction_outcome_metadata": score["prediction_outcome_metadata"],
                }
            )
    input_hashes = {
        "examples": file_sha256(args.examples),
        "predictions": file_sha256(args.predictions),
        "generation_source": generation_source_sha256,
        "selection_ids": file_sha256(args.selection_ids),
    }
    report = {
        "metric_protocol": (
            "SQuAD normalization + Hotpot categorical boundary; "
            "explicit native method_failure/native_no_answer receives EM=F1=0"
        ),
        "selection": selection.name,
        "selection_ids_sha256": stable_hash(selection.question_ids),
        "selection_id_set_sha256": selection_set_sha256,
        "groups": results,
    }
    write_json_artifact(
        args.output,
        report,
        stage="evaluate_predictions",
        config={
            "metric_protocol": "squad_hotpot_explicit_native_abstention_zero_v1",
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
        },
        input_hashes=input_hashes,
        metadata={
            "dataset": selection.dataset,
            "selection": selection.name,
            "selection_id_set_sha256": selection_set_sha256,
            "source_prediction_stage": predictions_manifest.stage,
            "generation_source_sha256": generation_source_sha256,
            "generation_source_stage": generation_source_stage,
            "n_groups": len(results),
        },
    )
    write_artifact(
        score_output,
        question_scores,
        stage="evaluate_predictions_question_scores",
        config={
            "metric_protocol": "squad_hotpot_explicit_native_abstention_zero_v1",
            "output": str(args.output.resolve()),
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "selection_id_set_sha256": selection_set_sha256,
        },
        input_hashes=input_hashes,
        metadata={
            "dataset": selection.dataset,
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "selection_id_set_sha256": selection_set_sha256,
            "source_prediction_stage": predictions_manifest.stage,
            "generation_source_sha256": generation_source_sha256,
            "generation_source_stage": generation_source_stage,
            "models": sorted({str(row["model_id"]) for row in question_scores}),
            "retrievers": sorted({str(row["retriever"]) for row in question_scores}),
            "methods": sorted({str(row["method"]) for row in question_scores}),
        },
    )


if __name__ == "__main__":
    main()
