#!/usr/bin/env python3
"""Build the complete preregistered graph-noise tidy artifact with clustered CIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection
from gcro.io import file_sha256, iter_jsonl, stable_hash, validate_artifact, write_artifact
from gcro.reporting.tidy import NoiseRunInput, build_noise_tidy_rows


def _source(value: str) -> tuple[str, float, Path]:
    identity, separator, raw_path = value.partition("=")
    kind, colon, raw_rate = identity.partition(":")
    if not separator or not colon or kind not in {"deletion", "injection"}:
        raise argparse.ArgumentTypeError(
            "source must have form deletion:0.1=/path/to/artifact.jsonl"
        )
    try:
        rate = float(raw_rate)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid noise rate: {raw_rate!r}") from exc
    if not 0.0 <= rate <= 1.0 or not raw_path.strip():
        raise argparse.ArgumentTypeError("Noise rate must be in [0,1] and path cannot be empty")
    return kind, rate, Path(raw_path).expanduser().resolve()


def _indexed(
    values: list[tuple[str, float, Path]], *, label: str, expected_stage: str
) -> dict[tuple[str, float], Path]:
    output: dict[tuple[str, float], Path] = {}
    for kind, rate, path in values:
        key = (kind, round(rate, 12))
        if key in output:
            raise ValueError(f"Duplicate {label} source for {key}")
        manifest = validate_artifact(path)
        if manifest.stage != expected_stage:
            raise ValueError(
                f"Unexpected {label} artifact stage for {path}: "
                f"{manifest.stage!r} != {expected_stage!r}"
            )
        output[key] = path
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    parser.add_argument("--selection-ids", type=Path, required=True)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument(
        "--question-results",
        action="append",
        type=_source,
        required=True,
        help="Repeat for every configured KIND:RATE question_results.jsonl",
    )
    parser.add_argument(
        "--graphs",
        action="append",
        type=_source,
        required=True,
        help="Repeat for every configured KIND:RATE paired noise graphs.jsonl",
    )
    parser.add_argument(
        "--qa-scores",
        action="append",
        type=_source,
        required=True,
        help="Repeat for every configured KIND:RATE per-question QA score JSONL",
    )
    parser.add_argument(
        "--reliability-responses",
        action="append",
        type=_source,
        required=True,
        help="Repeat for every configured KIND:RATE external-NLI response JSONL",
    )
    parser.add_argument("--reliability-report-point", default="gcro_final_all")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    experiment = ExperimentConfig.from_files(args.config, args.matrix_config)
    matrix = experiment.require("experiment_matrix.graph_noise")
    selection_artifact_sha256 = file_sha256(args.selection_ids)
    selection = load_id_selection(args.selection_ids)
    configured_selection = str(matrix["selection"])
    datasets = [str(value) for value in matrix["datasets"]]
    if (
        selection.dataset not in datasets
        or selection.name != configured_selection
        or selection.root_split != "test"
    ):
        raise ValueError(
            "Noise tidy builder requires a configured published test selection; "
            f"observed={selection.dataset}/{selection.name}/{selection.root_split}"
        )
    examples_manifest = validate_artifact(args.examples)
    if examples_manifest.stage != "prepare_dataset":
        raise ValueError("Noise examples must come from the prepare_dataset artifact stage")
    if examples_manifest.input_hashes.get("id_selection") != selection_artifact_sha256:
        raise ValueError("Noise examples are not bound to --selection-ids")
    examples = list(iter_jsonl(args.examples))
    invalid_examples = [
        str(row.get("question_id", ""))
        for row in examples
        if str(row.get("dataset", "")) != selection.dataset
        or str(row.get("split", "")) != "test"
    ]
    if invalid_examples:
        raise ValueError(
            f"Noise examples are not all from {selection.dataset}/test: {invalid_examples[:5]}"
        )

    result_paths = _indexed(
        args.question_results,
        label="question-results",
        expected_stage="run_graph_noise",
    )
    graph_paths = _indexed(
        args.graphs,
        label="noise-graph",
        expected_stage="noise_graphs",
    )
    qa_paths = _indexed(
        args.qa_scores,
        label="QA-score",
        expected_stage="evaluate_predictions_question_scores",
    )
    reliability_paths = _indexed(
        args.reliability_responses,
        label="reliability-response",
        expected_stage="run_reliability_response_level",
    )
    expected_grid = {
        (str(kind), round(float(rate), 12))
        for kind in matrix["kinds"]
        for rate in matrix["rates"]
    }
    for label, paths in (
        ("question-results", result_paths),
        ("noise-graph", graph_paths),
        ("QA-score", qa_paths),
        ("reliability-response", reliability_paths),
    ):
        if set(paths) != expected_grid:
            raise ValueError(
                f"{label} sources do not cover the complete frozen noise grid; "
                f"missing={sorted(expected_grid - set(paths))}, "
                f"extra={sorted(set(paths) - expected_grid)}"
            )
    expected_selection_ids_sha256 = stable_hash(selection.question_ids)
    expected_selection_id_set_sha256 = stable_hash(sorted(selection.question_ids))
    for kind, rate in sorted(expected_grid):
        question_manifest = validate_artifact(result_paths[(kind, rate)])
        graph_manifest = validate_artifact(graph_paths[(kind, rate)])
        reliability_manifest = validate_artifact(reliability_paths[(kind, rate)])
        if question_manifest.input_hashes.get("prepared") != examples_manifest.output_sha256:
            raise ValueError(
                f"Noise question results for {kind}:{rate} use different prepared examples"
            )
        if question_manifest.input_hashes.get("id_selection") != selection_artifact_sha256:
            raise ValueError(
                f"Noise question results for {kind}:{rate} use a different selection"
            )
        if (
            graph_manifest.input_hashes.get("question_results")
            != question_manifest.output_sha256
        ):
            raise ValueError(
                f"Noise graphs for {kind}:{rate} are not derived from paired question results"
            )
        generation_retrieval_sha256 = question_manifest.input_hashes.get("retrieval")
        if (
            not generation_retrieval_sha256
            or reliability_manifest.input_hashes.get("retrieval")
            != generation_retrieval_sha256
        ):
            raise ValueError(
                f"Noise reliability for {kind}:{rate} uses different retrieved evidence"
            )
        expected_method = f"gcro_noise_{kind}_{round(rate * 100):02d}pct"
        expected_noise_context = [expected_method, kind, rate]
        reliability_metadata = reliability_manifest.metadata or {}
        expected_reliability_metadata: dict[str, object] = {
            "run_mode": "graph_noise",
            "dataset": selection.dataset,
            "root_split": selection.root_split,
            "selection": selection.name,
            "selection_ids_sha256": expected_selection_ids_sha256,
            "selection_id_set_sha256": expected_selection_id_set_sha256,
            "generation_source_sha256": question_manifest.output_sha256,
            "structural_graph_sha256": graph_manifest.output_sha256,
            "generation_retrieval_sha256": generation_retrieval_sha256,
            "noise_context": expected_noise_context,
        }
        for name, expected in expected_reliability_metadata.items():
            if reliability_metadata.get(name) != expected:
                raise ValueError(
                    f"Noise reliability manifest for {kind}:{rate} has incompatible {name}: "
                    f"{reliability_metadata.get(name)!r} != {expected!r}"
                )
        if (
            reliability_manifest.input_hashes.get("published_selection")
            != selection_artifact_sha256
        ):
            raise ValueError(
                f"Noise reliability artifact for {kind}:{rate} uses a different selection"
            )
    input_hashes = {
        "published_test_selection": selection_artifact_sha256,
        "examples": examples_manifest.output_sha256,
    }
    for label, paths in (
        ("question_results", result_paths),
        ("graphs", graph_paths),
        ("qa_scores", qa_paths),
        ("reliability_responses", reliability_paths),
    ):
        for (kind, rate), path in sorted(paths.items()):
            input_hashes[f"{label}:{kind}:{rate:.12g}"] = validate_artifact(
                path
            ).output_sha256
    runs = [
        NoiseRunInput(
            kind=kind,
            requested_rate=rate,
            question_results=list(iter_jsonl(result_paths[(kind, rate)])),
            qa_scores=list(iter_jsonl(qa_paths[(kind, rate)])),
            reliability_responses=list(iter_jsonl(reliability_paths[(kind, rate)])),
            question_results_sha256=validate_artifact(
                result_paths[(kind, rate)]
            ).output_sha256,
            graphs_sha256=validate_artifact(graph_paths[(kind, rate)]).output_sha256,
        )
        for kind, rate in sorted(expected_grid)
    ]
    rows = build_noise_tidy_rows(
        runs,
        examples=examples,
        expected_question_ids=selection.question_ids,
        expected_grid=sorted(expected_grid),
        selection_name=selection.name,
        resamples=int(experiment.require("statistics.clustered_bootstrap_resamples")),
        confidence_level=float(experiment.require("statistics.confidence_level")),
        seed=int(experiment.require("seed")),
        reliability_report_point=args.reliability_report_point,
    )
    current_input_hashes = {
        "published_test_selection": file_sha256(args.selection_ids),
        "examples": file_sha256(args.examples),
    }
    for label, paths in (
        ("question_results", result_paths),
        ("graphs", graph_paths),
        ("qa_scores", qa_paths),
        ("reliability_responses", reliability_paths),
    ):
        for (kind, rate), path in sorted(paths.items()):
            current_input_hashes[f"{label}:{kind}:{rate:.12g}"] = file_sha256(path)
    if current_input_hashes != input_hashes:
        raise ValueError("Noise-reporting source artifacts changed during aggregation")
    manifest = write_artifact(
        args.output,
        rows,
        stage="build_noise_tidy",
        config={
            "config_hash": experiment.hash,
            "dataset": selection.dataset,
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "grid": sorted([kind, rate] for kind, rate in expected_grid),
            "reliability_report_point": args.reliability_report_point,
            "bootstrap_resamples": int(
                experiment.require("statistics.clustered_bootstrap_resamples")
            ),
            "confidence_level": float(experiment.require("statistics.confidence_level")),
        },
        input_hashes=input_hashes,
        metadata={
            "question_ids_exactly_aligned": True,
            "constraint_metrics_reconstructed_from_question_results": True,
            "actual_perturbation_rate_source": "per-question graph_metadata",
            "bootstrap_unit": "question_id",
        },
    )
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "rows": len(rows),
                "output_sha256": manifest.output_sha256,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
