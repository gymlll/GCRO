#!/usr/bin/env python3
"""Export the published reliability subset as a blinded packet and sealed key."""

from __future__ import annotations

import argparse
from pathlib import Path

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection, selection_path
from gcro.evaluation.audit import (
    RELIABILITY_AUDIT_PROVENANCE_SCHEMA,
    make_reliability_audit_packet,
)
from gcro.evaluation.reliability import load_external_scores
from gcro.io import file_sha256, iter_jsonl, stable_hash, validate_artifact, write_artifact


def _validate_score_merge_manifest(manifest: object) -> None:
    stage = getattr(manifest, "stage", None)
    metadata = getattr(manifest, "metadata", None)
    if stage != "merge_reliability_response_points":
        raise ValueError(
            "Reliability audit scores must come from the "
            "merge_reliability_response_points artifact stage"
        )
    if not isinstance(metadata, dict):
        raise ValueError("Reliability score merge manifest lacks metadata")
    if metadata.get("identity_fields") != ["report_point", "observation_id"]:
        raise ValueError(
            "Reliability score merge must use identity fields "
            "report_point,observation_id"
        )
    source_stages = metadata.get("source_stages")
    if not isinstance(source_stages, dict) or not source_stages or any(
        stage != "run_reliability_response_level" for stage in source_stages.values()
    ):
        raise ValueError(
            "Reliability score merge may contain only response-level verifier artifacts"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-scores", type=Path, required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--selection")
    parser.add_argument("--report-point", default="gcro_final_all")
    parser.add_argument("--method", default="gcro")
    parser.add_argument("--model-id")
    parser.add_argument("--retriever")
    parser.add_argument("--replicate-id", default="deterministic")
    parser.add_argument("--evidence-scope", default="retrieved")
    parser.add_argument("--external-evaluator")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--entailment-threshold", type=float, default=0.5)
    args = parser.parse_args()

    frozen_audit_unit = {
        "report_point": "gcro_final_all",
        "method": "gcro",
        "replicate_id": "deterministic",
        "evidence_scope": "retrieved",
    }
    for name, expected in frozen_audit_unit.items():
        observed = getattr(args, name)
        if observed != expected:
            raise ValueError(
                f"The frozen reliability audit requires {name}={expected!r}; "
                f"got {observed!r}"
            )

    experiment = ExperimentConfig.from_files(args.config, args.matrix_config)
    configured_datasets = {
        str(value)
        for value in experiment.require("experiment_matrix.reliability.datasets")
    }
    if args.dataset not in configured_datasets:
        raise ValueError(
            f"Dataset {args.dataset!r} is not configured for reliability: "
            f"{sorted(configured_datasets)}"
        )
    configured_audit_selection = str(
        experiment.require("experiment_matrix.reliability.manual_audit_selection")
    )
    selection_name = args.selection or configured_audit_selection
    if selection_name != configured_audit_selection:
        raise ValueError(
            "The primary reliability audit must use the frozen configured selection "
            f"{configured_audit_selection!r}; got {selection_name!r}"
        )
    data_root = args.data_root or Path(experiment.require("paths.artifact_root")) / "data"
    ids_path = selection_path(data_root, args.dataset, selection_name)
    selection = load_id_selection(ids_path)
    score_selection_name = str(
        experiment.require("experiment_matrix.reliability.selection")
    )
    score_ids_path = selection_path(data_root, args.dataset, score_selection_name)
    score_selection = load_id_selection(score_ids_path)
    audit_selection_artifact_sha256 = file_sha256(ids_path)
    score_selection_artifact_sha256 = file_sha256(score_ids_path)
    expected_size = int(experiment.require("reliability.human_audit_size"))
    if selection.dataset != args.dataset or selection.name != selection_name:
        raise ValueError(
            "Published reliability selection metadata does not match the requested dataset/name"
        )
    if selection.root_split != "test" or selection.parent != score_selection.name:
        raise ValueError("Reliability human audit must be a published subset of the test split")
    if (
        score_selection.dataset != args.dataset
        or score_selection.name != score_selection_name
        or score_selection.root_split != "test"
    ):
        raise ValueError("Reliability score selection is not the configured published test split")
    if not set(selection.question_ids) <= set(score_selection.question_ids):
        raise ValueError("Reliability audit selection is not a subset of the score selection")
    if len(selection.question_ids) != expected_size:
        raise ValueError(
            f"Published selection contains {len(selection.question_ids)} IDs; "
            f"the frozen configuration requires {expected_size}"
        )
    external_manifest = validate_artifact(args.external_scores)
    _validate_score_merge_manifest(external_manifest)
    observations = load_external_scores(
        iter_jsonl(args.external_scores), default_threshold=args.entailment_threshold
    )
    if file_sha256(args.external_scores) != external_manifest.output_sha256:
        raise ValueError("Reliability external scores changed while the audit was being exported")
    score_ids_sha256 = stable_hash(score_selection.question_ids)
    score_id_set_sha256 = stable_hash(sorted(score_selection.question_ids))
    observations = [
        observation
        for observation in observations
        if observation.dataset == args.dataset
        and observation.report_point == args.report_point
        and observation.method == args.method
        and (args.model_id is None or observation.model_id == args.model_id)
        and (args.retriever is None or observation.retriever == args.retriever)
        and observation.replicate_id == args.replicate_id
        and observation.evidence_scope == args.evidence_scope
        and (
            args.external_evaluator is None
            or observation.external_evaluator == args.external_evaluator
        )
        and observation.entailment_threshold == args.entailment_threshold
    ]
    invalid_score_selection = [
        observation.observation_id
        for observation in observations
        if observation.selection != score_selection.name
        or observation.selection_ids_sha256 != score_ids_sha256
        or observation.selection_id_set_sha256 != score_id_set_sha256
    ]
    if invalid_score_selection:
        raise ValueError(
            "Reliability audit observations are not from the configured score selection: "
            f"{invalid_score_selection[:5]}"
        )
    selected_for_stratum = [
        observation
        for observation in observations
        if observation.question_id in set(selection.question_ids)
    ]
    stratum_fields = (
        "dataset",
        "model_id",
        "retriever",
        "replicate_id",
        "run_mode",
        "evidence_scope",
        "external_evaluator",
        "entailment_threshold",
        "selection",
        "selection_ids_sha256",
        "selection_id_set_sha256",
        "generation_source_sha256",
        "structural_graph_sha256",
    )
    strata = {
        tuple(getattr(observation, field) for field in stratum_fields)
        for observation in selected_for_stratum
    }
    if len(strata) != 1:
        raise ValueError(
            "Reliability audit requires one model/retriever/evaluator/source stratum; "
            f"observed={len(strata)}. Supply explicit stratum filters if needed."
        )
    stratum = dict(zip(stratum_fields, next(iter(strata)), strict=True))
    if stratum["run_mode"] != "standard":
        raise ValueError("The frozen reliability audit cannot use graph-noise scores")
    stratum_observations = [
        observation
        for observation in observations
        if all(getattr(observation, name) == expected for name, expected in stratum.items())
    ]
    stratum_question_ids = [
        observation.question_id for observation in stratum_observations
    ]
    if (
        len(stratum_question_ids) != len(set(stratum_question_ids))
        or set(stratum_question_ids) != set(score_selection.question_ids)
    ):
        raise ValueError(
            "The audited GCRO final-all stratum must exactly cover the configured score "
            "selection"
        )
    audit_provenance = {
        "schema_version": RELIABILITY_AUDIT_PROVENANCE_SCHEMA,
        "dataset": args.dataset,
        "score_selection_name": score_selection.name,
        "score_selection_ids_sha256": score_ids_sha256,
        "score_selection_id_set_sha256": score_id_set_sha256,
        "score_selection_artifact_sha256": score_selection_artifact_sha256,
        "audit_selection_name": selection.name,
        "audit_selection_ids_sha256": stable_hash(selection.question_ids),
        "audit_selection_id_set_sha256": stable_hash(sorted(selection.question_ids)),
        "audit_selection_artifact_sha256": audit_selection_artifact_sha256,
        "external_scores_sha256": external_manifest.output_sha256,
        "report_point": args.report_point,
        "method": args.method,
        "sample_size": len(selection.question_ids),
        "seed": args.seed,
        "stratum": stratum,
    }
    packet, key = make_reliability_audit_packet(
        stratum_observations,
        question_ids=selection.question_ids,
        report_point=args.report_point,
        method=args.method,
        seed=args.seed,
        audit_provenance=audit_provenance,
    )
    config = {
        "audit": "reliability",
        "dataset": args.dataset,
        "selection": selection_name,
        "score_selection": score_selection.name,
        "size": len(selection.question_ids),
        "report_point": args.report_point,
        "method": args.method,
        "seed": args.seed,
        "selection_mode": "published_question_ids_exact_join",
        "stratum": stratum,
    }
    inputs = {
        "external_scores": external_manifest.output_sha256,
        "score_selection": score_selection_artifact_sha256,
        "audit_selection": audit_selection_artifact_sha256,
    }
    if (
        file_sha256(score_ids_path) != score_selection_artifact_sha256
        or file_sha256(ids_path) != audit_selection_artifact_sha256
        or file_sha256(args.external_scores) != external_manifest.output_sha256
    ):
        raise ValueError("Reliability audit sources changed before artifact publication")
    write_artifact(
        args.packet,
        packet,
        stage="export_reliability_audit_packet",
        config=config,
        input_hashes=inputs,
        metadata={"blinded": True, "stratum": stratum},
    )
    write_artifact(
        args.key,
        key,
        stage="export_reliability_audit_key",
        config=config,
        input_hashes=inputs,
        metadata={
            "sealed": True,
            "audit_provenance_sha256": key[0]["audit_provenance"][
                "provenance_sha256"
            ],
        },
    )


if __name__ == "__main__":
    main()
