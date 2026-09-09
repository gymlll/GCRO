#!/usr/bin/env python3
"""Re-score the frozen GCRO selection domain for end-to-end weight sensitivity."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection
from gcro.data.serialization import load_prepared_examples
from gcro.evaluation.qa import score_answer
from gcro.evaluation.statistics import paired_question_bootstrap
from gcro.experiments.core import load_scorer_weights
from gcro.io import (
    file_sha256,
    iter_jsonl,
    read_json,
    stable_hash,
    validate_artifact,
    write_artifact,
    write_json,
)
from gcro.pipeline import GCROQuestionResult
from gcro.scoring import AnswerAggregator
from gcro.serde import question_result_from_dict
from gcro.types import CandidateScore


def _weight_setting(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not label.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError(
            "weight setting must have form LABEL=/path/to/weights.json"
        )
    return label.strip(), Path(raw_path).expanduser().resolve()


def _validate_weight_artifact(path: Path) -> None:
    raw = read_json(path)
    if not isinstance(raw, dict):
        raise ValueError(f"Weight artifact must be a JSON object: {path}")
    sensitivity = raw.get("sensitivity") if isinstance(raw, dict) else None
    root_test_marker = raw.get("test_data_used")
    sensitivity_test_marker = (
        sensitivity.get("test_data_used") if isinstance(sensitivity, dict) else None
    )
    if root_test_marker is not False and sensitivity_test_marker is not False:
        raise ValueError(
            f"Weight artifact is not explicitly marked test-free: {path}"
        )


def _default_artifact_path(output: Path) -> Path:
    return output.with_name(f"{output.stem}.artifact.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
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
    parser.add_argument(
        "--weight-setting",
        action="append",
        type=_weight_setting,
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scores-output", type=Path, required=True)
    parser.add_argument(
        "--artifact-output",
        type=Path,
        help="Manifest-backed one-row report (default: <output-stem>.artifact.jsonl).",
    )
    parser.add_argument("--resamples", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    if not args.model_id.strip() or not args.retriever.strip():
        raise ValueError("--model-id and --retriever must be non-empty")
    artifact_output = args.artifact_output or _default_artifact_path(args.output)
    output_targets = {
        args.output.resolve(),
        args.scores_output.resolve(),
        artifact_output.resolve(),
    }
    if len(output_targets) != 3:
        raise ValueError("--output, --scores-output, and --artifact-output must be distinct")
    input_paths = {
        args.config.resolve(),
        args.examples.resolve(),
        args.question_results.resolve(),
        args.selection_ids.resolve(),
        *(path.resolve() for _label, path in args.weight_setting),
    }
    if input_paths & output_targets:
        raise ValueError("Weight-sensitivity outputs must differ from all inputs")
    config = ExperimentConfig.from_files(args.config)
    settings_list = list(args.weight_setting)
    labels = [label for label, _path in settings_list]
    if len(labels) != len(set(labels)):
        raise ValueError(f"Weight-setting labels must be unique: {labels}")
    if "tuned" not in labels:
        raise ValueError("One --weight-setting must be labeled 'tuned' as the reference")
    for _label, path in settings_list:
        _validate_weight_artifact(path)
    settings = {
        label: load_scorer_weights(path, require_test_free=True)
        for label, path in settings_list
    }

    examples_manifest = validate_artifact(args.examples)
    results_manifest = validate_artifact(args.question_results)
    if examples_manifest.stage not in {"prepare_dataset", "materialize_selection"}:
        raise ValueError(
            f"Unsupported examples artifact stage: {examples_manifest.stage!r}"
        )
    if results_manifest.stage != "run_gcro":
        raise ValueError(
            "System weight sensitivity requires full GCRO question results, not "
            f"{results_manifest.stage!r}"
        )
    selection = load_id_selection(args.selection_ids)
    if selection.root_split != "test":
        raise ValueError("Weight sensitivity requires a published held-out test selection")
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
    if any(example.split != selection.root_split for example in examples):
        raise ValueError("Weight sensitivity must use held-out test examples only")
    example_by_id = {example.question_id: example for example in examples}
    parsed_results: dict[str, GCROQuestionResult] = {}
    result_ids: list[str] = []
    for outer in iter_jsonl(args.question_results):
        raw = outer.get("result", outer)
        if not isinstance(raw, dict):
            raise ValueError("Question-result row must be an object")
        question_id = str(raw.get("question_id", outer.get("question_id", "")))
        if question_id in parsed_results:
            raise ValueError(f"Duplicate question result: {question_id}")
        result = question_result_from_dict(raw)
        prediction = result.prediction
        metadata = prediction.metadata
        if prediction.model_id != args.model_id:
            raise ValueError(
                f"Question-result model mismatch for {question_id}: "
                f"{prediction.model_id!r} != {args.model_id!r}"
            )
        if str(metadata.get("retriever", "")) != args.retriever:
            raise ValueError(
                f"Question-result retriever mismatch for {question_id}: "
                f"{metadata.get('retriever')!r} != {args.retriever!r}"
            )
        if (
            str(metadata.get("dataset", "")) != selection.dataset
            or str(metadata.get("split", "")) != selection.root_split
        ):
            raise ValueError(
                f"Question-result dataset/split does not match selection for {question_id}"
            )
        all_candidates = [
            *result.initial_candidates,
            *result.constraint_run.regeneration_candidates,
            *result.constraint_run.selection_candidates,
        ]
        if any(candidate.model_id != args.model_id for candidate in all_candidates):
            raise ValueError(f"Candidate model mismatch for {question_id}")
        parsed_results[question_id] = result
        result_ids.append(question_id)
    if result_ids != selection.question_ids or set(parsed_results) != set(example_by_id):
        raise ValueError(
            "Question results must match the published test selection exactly and in order: "
            f"missing={sorted(set(example_by_id) - set(parsed_results))[:5]}, "
            f"extra={sorted(set(parsed_results) - set(example_by_id))[:5]}"
        )

    aggregation_cfg = config.require("scoring.aggregation")
    aggregator = AnswerAggregator(
        str(aggregation_cfg["rule"]),
        [str(value) for value in aggregation_cfg["tie_breakers"]],
    )
    scores_by_setting: dict[str, dict[str, float]] = defaultdict(dict)
    f1_by_setting: dict[str, dict[str, float]] = defaultdict(dict)
    score_rows: list[dict[str, object]] = []
    for question_id in selection.question_ids:
        example = example_by_id[question_id]
        result = parsed_results[question_id]
        candidates = result.constraint_run.selection_candidates
        feature_scores = {score.candidate_index: score for score in result.scores}
        candidate_indices = {candidate.candidate_index for candidate in candidates}
        if set(feature_scores) != candidate_indices:
            raise ValueError(
                f"Stored scores do not match the formal selection domain for {question_id}"
            )
        for label, weights in settings.items():
            rescored: list[CandidateScore] = []
            for candidate in candidates:
                features = feature_scores[candidate.candidate_index]
                total = sum(
                    weights.rewards[name] * float(value)
                    for name, value in features.rewards.items()
                ) - sum(
                    weights.penalties[name] * float(value)
                    for name, value in features.penalties.items()
                )
                rescored.append(
                    CandidateScore(
                        question_id=question_id,
                        candidate_index=candidate.candidate_index,
                        total=total,
                        rewards=dict(features.rewards),
                        penalties=dict(features.penalties),
                        feasible=features.feasible,
                    )
                )
            prediction = aggregator.aggregate(
                candidates,
                rescored,
                method=f"gcro_weight_{label}",
                model_id=result.prediction.model_id,
                fallback_used=result.constraint_run.fallback_used,
                regeneration_used=result.constraint_run.regeneration_used,
            )
            answer_score = score_answer(prediction.answer, example.answers)
            scores_by_setting[label][question_id] = answer_score.exact_match
            f1_by_setting[label][question_id] = answer_score.token_f1
            score_rows.append(
                {
                    "dataset": example.dataset,
                    "split": example.split,
                    "question_id": question_id,
                    "model_id": args.model_id,
                    "retriever": args.retriever,
                    "selection": selection.name,
                    "selection_ids_sha256": selection_ids_sha256,
                    "selection_id_set_sha256": selection_id_set_sha256,
                    "weight_setting": label,
                    "answer": prediction.answer,
                    "selected_candidate_indices": prediction.selected_candidate_indices,
                    "exact_match": answer_score.exact_match,
                    "token_f1": answer_score.token_f1,
                    "fallback_used": result.constraint_run.fallback_used,
                    "regeneration_used": result.constraint_run.regeneration_used,
                    "selection_candidate_count": len(candidates),
                }
            )

    resamples = args.resamples or int(
        config.get("statistics.paired_bootstrap_resamples", 10_000)
    )
    seed = args.seed if args.seed is not None else int(config.require("seed"))
    summaries: list[dict[str, object]] = []
    for index, label in enumerate(labels):
        em = scores_by_setting[label]
        f1 = f1_by_setting[label]
        summary: dict[str, object] = {
            "weight_setting": label,
            "n_questions": len(em),
            "exact_match": mean(em.values()),
            "token_f1": mean(f1.values()),
        }
        if label != "tuned":
            summary["exact_match_delta_vs_tuned"] = asdict(
                paired_question_bootstrap(
                    em,
                    scores_by_setting["tuned"],
                    n_resamples=resamples,
                    confidence_level=float(config.get("statistics.confidence_level", 0.95)),
                    seed=seed + index,
                )
            )
            summary["token_f1_delta_vs_tuned"] = asdict(
                paired_question_bootstrap(
                    f1,
                    f1_by_setting["tuned"],
                    n_resamples=resamples,
                    confidence_level=float(config.get("statistics.confidence_level", 0.95)),
                    seed=seed + 10_000 + index,
                )
            )
        summaries.append(summary)

    hashes = {
        "examples": examples_manifest.output_sha256,
        "question_results": results_manifest.output_sha256,
        "published_test_selection": file_sha256(args.selection_ids),
        **{
            f"weights:{label}": file_sha256(path)
            for label, path in settings_list
        },
    }
    write_artifact(
        args.scores_output,
        score_rows,
        stage="evaluate_weight_sensitivity_system_scores",
        config={
            "config_hash": config.hash,
            "weight_settings": labels,
            "dataset": selection.dataset,
            "selection": selection.name,
            "selection_ids_sha256": selection_ids_sha256,
            "selection_id_set_sha256": selection_id_set_sha256,
            "model_id": args.model_id,
            "retriever": args.retriever,
            "selection_domain": "stored_post_constraint_selection_candidates",
        },
        input_hashes=hashes,
        metadata={
            "held_out_test_only": True,
            "published_test_selection_exact": True,
            "question_count": len(selection.question_ids),
            "formal_aggregation_replayed": True,
            "generation_or_filtering_reused_without_change": True,
        },
    )
    report: dict[str, object] = {
        "protocol": "end_to_end_rescoring_on_frozen_formal_gcro_selection_domain",
        "reference_setting": "tuned",
        "held_out_test_only": True,
        "dataset": selection.dataset,
        "selection": selection.name,
        "selection_ids_sha256": selection_ids_sha256,
        "selection_id_set_sha256": selection_id_set_sha256,
        "model_id": args.model_id,
        "retriever": args.retriever,
        "summaries": summaries,
        "question_scores": str(args.scores_output.resolve()),
        "question_scores_sha256": file_sha256(args.scores_output),
        "input_hashes": hashes,
    }
    report_manifest = write_artifact(
        artifact_output,
        [report],
        stage="evaluate_weight_sensitivity_system_report",
        config={
            "config_hash": config.hash,
            "dataset": selection.dataset,
            "selection": selection.name,
            "selection_ids_sha256": selection_ids_sha256,
            "selection_id_set_sha256": selection_id_set_sha256,
            "model_id": args.model_id,
            "retriever": args.retriever,
            "weight_settings": labels,
            "resamples": resamples,
            "seed": seed,
        },
        input_hashes={**hashes, "question_scores": file_sha256(args.scores_output)},
        metadata={
            "published_test_selection_exact": True,
            "question_count": len(selection.question_ids),
            "weights_tuned_without_test": True,
        },
    )
    report["audit_artifact"] = str(artifact_output.resolve())
    report["audit_artifact_sha256"] = report_manifest.output_sha256
    write_json(args.output, report)


if __name__ == "__main__":
    main()
