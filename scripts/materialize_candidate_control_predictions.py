#!/usr/bin/env python3
"""Materialize paired no-graph or graph-score/no-filter predictions from cached candidates."""

from __future__ import annotations

import argparse
from pathlib import Path

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection
from gcro.data.serialization import load_prepared_examples
from gcro.experiments.core import load_candidates
from gcro.io import file_sha256, iter_jsonl, stable_hash, validate_artifact, write_artifact
from gcro.scoring import AnswerAggregator
from gcro.serde import question_result_from_dict
from gcro.types import CandidateScore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--mode",
        choices=("multi_prompt_no_graph", "graph_score_no_filter"),
        required=True,
    )
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument(
        "--selection-ids",
        type=Path,
        required=True,
        help="Published selection that the examples and source must match exactly.",
    )
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--question-results", type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--retriever", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.mode == "multi_prompt_no_graph":
        if args.candidates is None or args.question_results is not None:
            raise ValueError("No-graph mode requires only --candidates")
    elif args.question_results is None or args.candidates is not None:
        raise ValueError("Graph-score/no-filter mode requires only --question-results")

    config = ExperimentConfig.from_files(args.config)
    aggregation_cfg = config.require("scoring.aggregation")
    aggregator = AnswerAggregator(
        str(aggregation_cfg["rule"]),
        [str(value) for value in aggregation_cfg["tie_breakers"]],
    )
    examples_manifest = validate_artifact(args.examples)
    if examples_manifest.stage not in {"prepare_dataset", "materialize_selection"}:
        raise ValueError(f"Unexpected examples artifact stage: {examples_manifest.stage}")
    source_path = args.candidates or args.question_results
    assert source_path is not None
    source_manifest = validate_artifact(source_path)
    expected_source_stage = (
        "generate_candidates"
        if args.mode == "multi_prompt_no_graph"
        else "run_gcro"
    )
    if source_manifest.stage != expected_source_stage:
        raise ValueError(
            f"Unexpected candidate-control source stage: {source_manifest.stage}"
        )
    selection = load_id_selection(args.selection_ids)
    examples = load_prepared_examples(args.examples)
    observed_example_ids = [example.question_id for example in examples]
    if observed_example_ids != selection.question_ids:
        raise ValueError(
            "Candidate-control examples must be materialized in the exact published ID order"
        )
    if any(
        example.dataset != selection.dataset or example.split != selection.root_split
        for example in examples
    ):
        raise ValueError("Candidate-control examples do not match selection dataset/root split")
    source_metadata = source_manifest.metadata or {}
    expected_source_context = {
        "dataset": selection.dataset,
        "selection": selection.name,
        "retriever": args.retriever,
        "model_id": args.model_id,
        "question_ids_hash": stable_hash(selection.question_ids),
    }
    mismatched_source_context = {
        key: (source_metadata.get(key), value)
        for key, value in expected_source_context.items()
        if source_metadata.get(key) != value
    }
    if mismatched_source_context:
        raise ValueError(
            "Candidate-control source manifest context mismatch: "
            f"{mismatched_source_context}"
        )
    if args.mode == "multi_prompt_no_graph" and source_metadata.get(
        "candidate_mode"
    ) != "no_graph":
        raise ValueError("multi_prompt_no_graph requires a no_graph candidate artifact")
    example_by_id = {example.question_id: example for example in examples}
    candidates_by_id = load_candidates(args.candidates) if args.candidates else {}
    results_by_id = {}
    if args.question_results:
        for outer in iter_jsonl(args.question_results):
            raw = outer.get("result", outer)
            if not isinstance(raw, dict):
                raise ValueError("Question-result row must be an object")
            result = question_result_from_dict(raw)
            if result.question_id in results_by_id:
                raise ValueError(f"Duplicate question result: {result.question_id}")
            results_by_id[result.question_id] = result
    observed_ids = set(candidates_by_id) if args.candidates else set(results_by_id)
    if observed_ids != set(example_by_id):
        raise ValueError("Candidate-control input must exactly match example question IDs")

    predictions = []
    for question_id in [example.question_id for example in examples]:
        example = example_by_id[question_id]
        if args.mode == "multi_prompt_no_graph":
            candidates = candidates_by_id[question_id]
            if any(candidate.model_id != args.model_id for candidate in candidates):
                raise ValueError(
                    f"No-graph candidates have a different model for {question_id}"
                )
            # No-graph control has no graph scorer. Zero scores make the
            # preregistered vote and deterministic earliest-index tie breaker explicit.
            scores = [
                CandidateScore(
                    question_id=question_id,
                    candidate_index=candidate.candidate_index,
                    total=0.0,
                    rewards={},
                    penalties={},
                    feasible=True,
                )
                for candidate in candidates
            ]
        else:
            result = results_by_id[question_id]
            source_prediction = result.prediction
            if source_prediction.method != "gcro":
                raise ValueError(
                    f"Graph-score/no-filter source is not clean GCRO for {question_id}"
                )
            if source_prediction.model_id != args.model_id:
                raise ValueError(
                    f"GCRO source model mismatch for {question_id}: "
                    f"{source_prediction.model_id} != {args.model_id}"
                )
            source_metadata_row = source_prediction.metadata
            if (
                str(source_metadata_row.get("retriever", "")) != args.retriever
                or str(source_metadata_row.get("dataset", "")) != example.dataset
                or str(source_metadata_row.get("split", "")) != example.split
            ):
                raise ValueError(
                    f"GCRO source provenance mismatch for {question_id}"
                )
            candidates = result.initial_candidates
            scores = result.initial_scores
            if {candidate.candidate_index for candidate in candidates} != {
                score.candidate_index for score in scores
            }:
                raise ValueError(f"Initial candidates/scores differ for {question_id}")
        prediction = aggregator.aggregate(
            candidates,
            scores,
            method=args.mode,
            model_id=args.model_id,
        )
        prediction.metadata.update(
            {
                "dataset": example.dataset,
                "split": example.split,
                "retriever": args.retriever,
                "generation_seed": "deterministic",
                "paired_candidate_cache": True,
                "hard_filter_applied": False,
                "graph_scoring_applied": args.mode == "graph_score_no_filter",
                "selection": selection.name,
            }
        )
        prediction.metadata["replicate_id"] = "deterministic"
        predictions.append(prediction)

    source = source_path
    write_artifact(
        args.output,
        predictions,
        stage="materialize_candidate_control_predictions",
        config={
            "config_hash": config.hash,
            "mode": args.mode,
            "model_id": args.model_id,
            "retriever": args.retriever,
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
        },
        input_hashes={
            "examples": file_sha256(args.examples),
            "candidate_source": file_sha256(source),
            "selection_ids": file_sha256(args.selection_ids),
        },
        metadata={
            "new_model_calls": 0,
            "source_artifact_stage": source_manifest.stage,
            "generation_source_sha256": source_manifest.output_sha256,
            "round_zero_candidates_only": True,
            "aggregation_rule": str(aggregation_cfg["rule"]),
            "dataset": selection.dataset,
            "selection": selection.name,
            "retriever": args.retriever,
            "model_id": args.model_id,
            "question_ids_hash": stable_hash(selection.question_ids),
        },
    )


if __name__ == "__main__":
    main()
