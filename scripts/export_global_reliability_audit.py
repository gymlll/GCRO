#!/usr/bin/env python3
"""Export one blinded, globally stratified 100-observation reliability audit."""

from __future__ import annotations

import argparse
from pathlib import Path

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection
from gcro.evaluation.reliability import ReliabilityObservation, load_external_scores
from gcro.evaluation.reliability_audit_global import (
    GLOBAL_RELIABILITY_AUDIT_SCHEMA,
    GLOBAL_RELIABILITY_REPORT_POINTS,
    GLOBAL_RELIABILITY_SAMPLING_PROTOCOL,
    build_global_reliability_audit,
    select_global_reliability_observations,
)
from gcro.io import file_sha256, iter_jsonl, validate_artifact, write_artifact


def _score_spec(value: str) -> tuple[str, str, Path]:
    label, separator, raw_path = value.partition("=")
    dataset, model_separator, model = label.partition(":")
    if not separator or not model_separator or not dataset or not model or not raw_path:
        raise argparse.ArgumentTypeError("score input must be DATASET:MODEL=PATH")
    return dataset, model, Path(raw_path).expanduser().resolve()


def _selection_spec(value: str) -> tuple[str, Path]:
    dataset, separator, raw_path = value.partition("=")
    if not separator or not dataset or not raw_path:
        raise argparse.ArgumentTypeError("selection input must be DATASET=PATH")
    return dataset, Path(raw_path).expanduser().resolve()


def _validated_inputs(
    experiment: ExperimentConfig,
    score_specs: list[tuple[str, str, Path]],
    selection_specs: list[tuple[str, Path]],
) -> tuple[
    list[ReliabilityObservation],
    dict[str, list[str]],
    dict[str, str],
    dict[str, str],
]:
    reliability = experiment.require("experiment_matrix.reliability")
    configured_report_points = tuple(
        str(value) for value in reliability["manual_audit_report_points"]
    )
    if configured_report_points != GLOBAL_RELIABILITY_REPORT_POINTS:
        raise ValueError("Matrix/global reliability audit report points disagree")
    if str(reliability["manual_audit_protocol"]) != GLOBAL_RELIABILITY_SAMPLING_PROTOCOL:
        raise ValueError("Matrix/global reliability audit protocols disagree")
    contexts = {
        (str(dataset), str(model))
        for dataset in reliability["datasets"]
        for model in reliability["backbones"]
    }
    score_paths: dict[tuple[str, str], Path] = {}
    for dataset, model, path in score_specs:
        if (dataset, model) in score_paths:
            raise ValueError(f"Duplicate reliability score input: {dataset}/{model}")
        score_paths[(dataset, model)] = path
    if set(score_paths) != contexts:
        raise ValueError(
            "Global reliability audit requires every configured dataset/backbone score artifact"
        )
    selections: dict[str, Path] = {}
    for dataset, path in selection_specs:
        if dataset in selections:
            raise ValueError(f"Duplicate reliability audit selection: {dataset}")
        selections[dataset] = path
    expected_datasets = {dataset for dataset, _model in contexts}
    if set(selections) != expected_datasets:
        raise ValueError("Global reliability audit requires one selection frame per dataset")

    observations: list[ReliabilityObservation] = []
    score_hashes: dict[str, str] = {}
    expected_selection = str(reliability["selection"])
    expected_retriever = str(experiment.require("experiment_matrix.primary_qa.retriever"))
    for context, path in sorted(score_paths.items()):
        manifest = validate_artifact(path)
        if manifest.stage != "merge_reliability_response_points":
            raise ValueError(f"Unexpected reliability score stage: {path}")
        metadata = manifest.metadata
        if not isinstance(metadata, dict) or metadata.get("identity_fields") != [
            "report_point",
            "observation_id",
        ]:
            raise ValueError(f"Reliability score artifact has an invalid merge identity: {path}")
        source_stages = metadata.get("source_stages")
        if (
            not isinstance(source_stages, dict)
            or not source_stages
            or any(value != "run_reliability_response_level" for value in source_stages.values())
        ):
            raise ValueError(f"Reliability score artifact mixes invalid source stages: {path}")
        rows = load_external_scores(iter_jsonl(path))
        if not rows or any(
            (row.dataset, row.model_id) != context
            or row.selection != expected_selection
            or row.retriever != expected_retriever
            or row.run_mode != "standard"
            or row.evidence_scope != "retrieved"
            for row in rows
        ):
            raise ValueError(f"Reliability score artifact mixes contexts: {path}")
        observations.extend(rows)
        score_hashes["|".join(context)] = manifest.output_sha256

    question_ids: dict[str, list[str]] = {}
    selection_hashes: dict[str, str] = {}
    expected_name = str(reliability["manual_audit_selection"])
    expected_total = int(reliability["manual_audit_total"])
    configured_total = int(experiment.require("reliability.human_audit_size"))
    if expected_total != configured_total:
        raise ValueError("Matrix/base reliability audit totals disagree")
    for dataset, path in sorted(selections.items()):
        selection = load_id_selection(path)
        if (
            selection.dataset != dataset
            or selection.name != expected_name
            or selection.root_split != "test"
            or selection.parent != str(reliability["selection"])
        ):
            raise ValueError(f"Invalid reliability audit sampling frame: {path}")
        question_ids[dataset] = selection.question_ids
        selection_hashes[dataset] = file_sha256(path)
    return observations, question_ids, score_hashes, selection_hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-scores", action="append", type=_score_spec, required=True)
    parser.add_argument(
        "--audit-selection-ids", action="append", type=_selection_spec, required=True
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    args = parser.parse_args()
    experiment = ExperimentConfig.from_files(args.config, args.matrix_config)
    observations, question_ids, score_hashes, selection_hashes = _validated_inputs(
        experiment, args.external_scores, args.audit_selection_ids
    )
    reliability = experiment.require("experiment_matrix.reliability")
    contexts = [
        (str(dataset), str(model))
        for dataset in reliability["datasets"]
        for model in reliability["backbones"]
    ]
    size = int(reliability["manual_audit_total"])
    seed = int(experiment.require("seed"))
    selected = select_global_reliability_observations(
        observations,
        audit_question_ids=question_ids,
        expected_contexts=contexts,
        size=size,
        seed=seed,
    )
    packet, key, provenance = build_global_reliability_audit(
        selected,
        size=size,
        seed=seed,
        score_hashes=score_hashes,
        selection_hashes=selection_hashes,
    )
    config = {
        "schema_version": GLOBAL_RELIABILITY_AUDIT_SCHEMA,
        "sampling_protocol": GLOBAL_RELIABILITY_SAMPLING_PROTOCOL,
        "sample_size_total": size,
        "seed": seed,
        "contexts": [list(value) for value in contexts],
        "report_points": list(GLOBAL_RELIABILITY_REPORT_POINTS),
    }
    input_hashes = {
        "config": file_sha256(args.config),
        "matrix_config": file_sha256(args.matrix_config),
        **{f"scores:{key}": value for key, value in score_hashes.items()},
        **{f"selection:{key}": value for key, value in selection_hashes.items()},
    }
    write_artifact(
        args.packet,
        packet,
        stage="export_global_reliability_audit_packet",
        config=config,
        input_hashes=input_hashes,
        metadata={"blinded": True, "sample_size_total": size},
    )
    write_artifact(
        args.key,
        key,
        stage="export_global_reliability_audit_key",
        config=config,
        input_hashes=input_hashes,
        metadata={"sealed": True, "provenance": provenance},
    )


if __name__ == "__main__":
    main()
