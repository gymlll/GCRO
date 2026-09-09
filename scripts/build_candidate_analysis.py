#!/usr/bin/env python3
"""Build held-out scorer-validity and E2 feature rows from GCRO artifacts."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Mapping

from gcro.data import load_id_selection
from gcro.data.serialization import load_prepared_examples
from gcro.evaluation.qa import score_answer
from gcro.experiments.core import load_scorer_weights
from gcro.io import file_sha256, iter_jsonl, stable_hash, validate_artifact, write_artifact
from gcro.scoring import ScorerWeights
from gcro.serde import question_result_from_dict
from gcro.text import word_tokens


def _weight_setting(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    if not separator or not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError(
            "weight setting must have form LABEL=/path/to/weights.json"
        )
    return label.strip(), Path(path).expanduser().resolve()


def _indexed(rows: object, label: str, question_id: str) -> dict[int, Mapping[str, Any]]:
    if not isinstance(rows, list):
        raise ValueError(f"{label} must be a list for {question_id}")
    output: dict[int, Mapping[str, Any]] = {}
    for position, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"{label}[{position}] must be an object for {question_id}")
        index = int(row.get("candidate_index", position))
        if index in output:
            raise ValueError(f"Duplicate {label} candidate_index {index} for {question_id}")
        output[index] = row
    if set(output) != set(range(5)):
        raise ValueError(f"{label} must contain round-zero indices 0..4 for {question_id}")
    return output


def _score_with_weights(
    rewards: Mapping[str, object],
    penalties: Mapping[str, object],
    setting: ScorerWeights,
) -> float:
    return sum(setting.rewards[name] * float(value) for name, value in rewards.items()) - sum(
        setting.penalties[name] * float(value) for name, value in penalties.items()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--question-results", type=Path, required=True)
    parser.add_argument(
        "--selection-ids",
        type=Path,
        required=True,
        help="Published held-out test ID selection covered exactly by both inputs.",
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--retriever", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weight-setting", action="append", type=_weight_setting)
    parser.add_argument("--sensitivity-output", type=Path)
    args = parser.parse_args()

    if not args.model_id.strip() or not args.retriever.strip():
        raise ValueError("--model-id and --retriever must be non-empty")
    examples_manifest = validate_artifact(args.examples)
    results_manifest = validate_artifact(args.question_results)
    if examples_manifest.stage not in {"prepare_dataset", "materialize_selection"}:
        raise ValueError(
            f"Unsupported examples artifact stage: {examples_manifest.stage!r}"
        )
    if results_manifest.stage != "run_gcro":
        raise ValueError(
            f"Candidate analysis requires full GCRO question results, not "
            f"{results_manifest.stage!r}"
        )
    selection = load_id_selection(args.selection_ids)
    if selection.root_split != "test":
        raise ValueError("Candidate validity/E2 features require a published test selection")
    selection_ids_sha256 = stable_hash(selection.question_ids)
    selection_id_set_sha256 = stable_hash(sorted(selection.question_ids))

    examples = load_prepared_examples(args.examples)
    example_ids = [example.question_id for example in examples]
    if example_ids != selection.question_ids:
        raise ValueError(
            "Examples must match the published test selection exactly and in order; "
            f"missing={sorted(set(selection.question_ids) - set(example_ids))[:5]}, "
            f"extra={sorted(set(example_ids) - set(selection.question_ids))[:5]}"
        )
    if any(example.dataset != selection.dataset for example in examples):
        raise ValueError("Example dataset does not match the published ID selection")
    example_by_id = {example.question_id: example for example in examples}
    if any(example.split != selection.root_split for example in examples):
        raise ValueError("Candidate validity/E2 features must be built from held-out test examples")
    result_by_id: dict[str, Mapping[str, Any]] = {}
    result_ids: list[str] = []
    for outer in iter_jsonl(args.question_results):
        result = outer.get("result", outer)
        if not isinstance(result, Mapping):
            raise ValueError("Question-result row must be an object")
        question_id = str(result.get("question_id", outer.get("question_id", "")))
        if question_id in result_by_id:
            raise ValueError(f"Duplicate question result: {question_id}")
        parsed = question_result_from_dict(dict(result))
        prediction = parsed.prediction
        prediction_metadata = prediction.metadata
        if prediction.model_id != args.model_id:
            raise ValueError(
                f"Question-result model mismatch for {question_id}: "
                f"{prediction.model_id!r} != {args.model_id!r}"
            )
        if str(prediction_metadata.get("retriever", "")) != args.retriever:
            raise ValueError(
                f"Question-result retriever mismatch for {question_id}: "
                f"{prediction_metadata.get('retriever')!r} != {args.retriever!r}"
            )
        if (
            str(prediction_metadata.get("dataset", "")) != selection.dataset
            or str(prediction_metadata.get("split", "")) != selection.root_split
        ):
            raise ValueError(
                f"Question-result dataset/split does not match selection for {question_id}"
            )
        if any(candidate.model_id != args.model_id for candidate in parsed.initial_candidates):
            raise ValueError(f"Initial-candidate model mismatch for {question_id}")
        result_by_id[question_id] = result
        result_ids.append(question_id)
    if result_ids != selection.question_ids or set(result_by_id) != set(example_by_id):
        raise ValueError(
            "Question results must match the published test selection exactly and in order; "
            f"missing={sorted(set(example_by_id) - set(result_by_id))[:5]}, "
            f"extra={sorted(set(result_by_id) - set(example_by_id))[:5]}"
        )

    settings = {
        label: load_scorer_weights(path, require_test_free=True)
        for label, path in (args.weight_setting or [])
    }
    if len(settings) != len(args.weight_setting or []):
        raise ValueError("Weight-setting labels must be unique")
    if bool(settings) != bool(args.sensitivity_output):
        raise ValueError("Supply both --weight-setting and --sensitivity-output, or neither")

    primary_rows: list[dict[str, object]] = []
    sensitivity_rows: list[dict[str, object]] = []
    for question_id in selection.question_ids:
        example = example_by_id[question_id]
        result = result_by_id[question_id]
        candidates = _indexed(result.get("initial_candidates"), "initial_candidates", question_id)
        initial_scores = _indexed(result.get("initial_scores"), "initial_scores", question_id)
        constraint_run = result.get("constraint_run")
        if not isinstance(constraint_run, Mapping):
            raise ValueError(f"Missing constraint_run for {question_id}")
        decisions = _indexed(
            constraint_run.get("initial_decisions"), "initial_decisions", question_id
        )
        for index in range(5):
            candidate, score, decision = candidates[index], initial_scores[index], decisions[index]
            if int(candidate.get("generation_round", 0)) != 0:
                raise ValueError(
                    f"Initial candidate has nonzero generation round: {question_id}/{index}"
                )
            rewards, penalties = score.get("rewards"), score.get("penalties")
            if not isinstance(rewards, Mapping) or not isinstance(penalties, Mapping):
                raise ValueError(f"Initial score lacks feature mappings: {question_id}/{index}")
            answer = str(candidate.get("answer", ""))
            answer_score = score_answer(answer, example.answers)
            shortest = decision.get("shortest_path_length")
            shortest_value = 0.0 if shortest is None else 1.0 / (1.0 + int(shortest))
            base = {
                "dataset": example.dataset,
                "split": example.split,
                "model_id": args.model_id,
                "retriever": args.retriever,
                "selection": selection.name,
                "selection_ids_sha256": selection_ids_sha256,
                "selection_id_set_sha256": selection_id_set_sha256,
                "question_id": question_id,
                "candidate_index": index,
                "generation_round": 0,
                "strategy": candidate.get("strategy", ""),
                "answer": answer,
                "correct": bool(answer_score.exact_match),
                "token_f1": answer_score.token_f1,
                "score": float(score.get("total")),
                "rewards": dict(rewards),
                "penalties": dict(penalties),
                "feasible": bool(decision.get("feasible", False)),
                "constraint_conclusive": bool(decision.get("conclusive", False)),
                "retrieval_features": {
                    "document_support": float(rewards["document_support"]),
                    "evidence_citation": float(rewards["evidence_citation"]),
                    "answer_token_count_log1p": math.log1p(len(word_tokens(answer))),
                    "reasoning_token_count_log1p": math.log1p(
                        len(word_tokens(str(candidate.get("reasoning", ""))))
                    ),
                    "verbosity": float(penalties["verbosity"]),
                },
                "graph_features": {
                    "graph_coverage": float(rewards["graph_coverage"]),
                    "path_alignment": float(rewards["path_alignment"]),
                    "unsupported_entity": float(penalties["unsupported_entity"]),
                    "structural_inconsistency": float(penalties["structural_inconsistency"]),
                    "constraint_feasible": float(bool(decision.get("feasible", False))),
                    "constraint_conclusive": float(bool(decision.get("conclusive", False))),
                    "matched_entity_count_log1p": math.log1p(
                        len(decision.get("matched_entity_ids", []))
                    ),
                    "inverse_shortest_path_length": shortest_value,
                },
            }
            primary_rows.append(base)
            for label, weights in settings.items():
                sensitivity_rows.append(
                    {
                        **base,
                        "weight_setting": label,
                        "score": _score_with_weights(rewards, penalties, weights),
                    }
                )

    hashes = {
        "examples": examples_manifest.output_sha256,
        "question_results": results_manifest.output_sha256,
        "published_test_selection": file_sha256(args.selection_ids),
    }
    write_artifact(
        args.output,
        primary_rows,
        stage="build_candidate_analysis",
        config={
            "model_id": args.model_id,
            "retriever": args.retriever,
            "split": "test",
            "selection": selection.name,
            "selection_ids_sha256": selection_ids_sha256,
            "selection_id_set_sha256": selection_id_set_sha256,
            "feature_protocol": "candidate_analysis_v1",
        },
        input_hashes=hashes,
        metadata={
            "candidate_instances_per_question": 5,
            "scorer_validity_held_out": True,
            "published_test_selection_exact": True,
            "question_count": len(selection.question_ids),
            "e2_feature_partition": "retrieval/base features versus added graph features",
        },
    )
    if args.sensitivity_output:
        sensitivity_hashes = {
            **hashes,
            **{
                f"weights:{label}": file_sha256(path)
                for label, path in args.weight_setting or []
            },
        }
        write_artifact(
            args.sensitivity_output,
            sensitivity_rows,
            stage="build_weight_sensitivity_analysis",
            config={
                "settings": sorted(settings),
                "split": "test",
                "dataset": selection.dataset,
                "selection": selection.name,
                "selection_ids_sha256": selection_ids_sha256,
                "selection_id_set_sha256": selection_id_set_sha256,
                "model_id": args.model_id,
                "retriever": args.retriever,
            },
            input_hashes=sensitivity_hashes,
            metadata={
                "weights_tuned_without_test": True,
                "published_test_selection_exact": True,
                "question_count": len(selection.question_ids),
            },
        )


if __name__ == "__main__":
    main()
