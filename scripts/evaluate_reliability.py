#!/usr/bin/env python3
"""Summarize precomputed external-NLI scores and optional human alignment."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection
from gcro.evaluation.audit import (
    RELIABILITY_AUDIT_PROVENANCE_SCHEMA,
    make_reliability_audit_packet,
    seal_reliability_audit_provenance,
)
from gcro.evaluation.reliability import (
    evaluate_human_reliability_alignment,
    load_external_scores,
    summarize_four_point_reliability,
)
from gcro.io import (
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_json_artifact,
)


def _validate_score_merge_manifest(manifest: object) -> None:
    stage = getattr(manifest, "stage", None)
    metadata = getattr(manifest, "metadata", None)
    if stage != "merge_reliability_response_points":
        raise ValueError(
            "Reliability evaluation scores must come from the "
            "merge_reliability_response_points artifact stage"
        )
    if not isinstance(metadata, dict):
        raise ValueError("Reliability score merge manifest lacks metadata")
    if metadata.get("identity_fields") != ["report_point", "observation_id"]:
        raise ValueError(
            "Reliability score merge must use identity fields report_point,observation_id"
        )
    source_stages = metadata.get("source_stages")
    if (
        not isinstance(source_stages, dict)
        or not source_stages
        or any(stage != "run_reliability_response_level" for stage in source_stages.values())
    ):
        raise ValueError(
            "Reliability score merge may contain only response-level verifier artifacts"
        )


def _join_annotations(
    annotation_rows: Sequence[Mapping[str, object]],
    key_rows: Sequence[Mapping[str, object]],
    replayed_packet: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    def index_rows(
        rows: Sequence[Mapping[str, object]], label: str
    ) -> dict[str, dict[str, object]]:
        output: dict[str, dict[str, object]] = {}
        for row in rows:
            blind_id = str(row.get("blind_id", ""))
            if not blind_id:
                raise ValueError(f"{label} row lacks blind_id")
            if blind_id in output:
                raise ValueError(f"Duplicate {label} blind_id: {blind_id}")
            output[blind_id] = dict(row)
        return output

    key_by_id = index_rows(key_rows, "audit key")
    annotation_by_id = index_rows(annotation_rows, "audit annotation")
    packet_by_id = index_rows(replayed_packet, "replayed audit packet")
    if set(key_by_id) != set(annotation_by_id):
        raise ValueError(
            "Audit annotations and sealed key must contain identical blind IDs; "
            f"missing_annotations={sorted(set(key_by_id) - set(annotation_by_id))[:5]}, "
            f"unknown_annotations={sorted(set(annotation_by_id) - set(key_by_id))[:5]}"
        )
    if set(key_by_id) != set(packet_by_id):
        raise ValueError("Replayed reliability packet and sealed key have different blind IDs")
    frozen_packet_fields = (
        "question",
        "retrieved_evidence",
        "answer_claim",
    )
    for blind_id, expected_packet_row in packet_by_id.items():
        annotation_row = annotation_by_id[blind_id]
        changed = [
            field
            for field in frozen_packet_fields
            if annotation_row.get(field) != expected_packet_row.get(field)
        ]
        if changed:
            raise ValueError(
                f"Reliability annotation row {blind_id} changed frozen packet fields: {changed}"
            )
    human_fields = (
        "human_supported",
        "human_annotator_2_supported",
        "adjudicated_supported",
    )
    return [
        {
            **key_row,
            **{
                field: annotation_by_id[str(key_row["blind_id"])].get(field, "")
                for field in human_fields
            },
        }
        for key_row in key_rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-scores", type=Path, required=True)
    parser.add_argument("--selection-ids", type=Path, required=True)
    parser.add_argument("--entailment-threshold", type=float, default=0.5)
    parser.add_argument("--audit-annotations", type=Path)
    parser.add_argument("--audit-key", type=Path)
    parser.add_argument("--audit-selection-ids", type=Path)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    parser.add_argument("--expected-audit-size", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    experiment = ExperimentConfig.from_files(args.config, args.matrix_config)
    selection = load_id_selection(args.selection_ids)
    selection_artifact_sha256 = file_sha256(args.selection_ids)
    configured_reliability = experiment.require("experiment_matrix.reliability")
    if selection.dataset not in {str(value) for value in configured_reliability["datasets"]}:
        raise ValueError(f"Dataset {selection.dataset!r} is not configured for reliability")
    if selection.name != str(configured_reliability["selection"]):
        raise ValueError(
            "Four-point reliability must use the configured published selection "
            f"{configured_reliability['selection']!r}; got {selection.name!r}"
        )
    if selection.root_split != "test":
        raise ValueError("Four-point reliability must be evaluated on a published test selection")
    external_manifest = validate_artifact(args.external_scores)
    _validate_score_merge_manifest(external_manifest)
    observations = load_external_scores(
        iter_jsonl(args.external_scores), default_threshold=args.entailment_threshold
    )
    if file_sha256(args.external_scores) != external_manifest.output_sha256:
        raise ValueError("Reliability external scores changed while they were being evaluated")
    invalid_datasets = [
        observation.observation_id
        for observation in observations
        if observation.dataset != selection.dataset
    ]
    if invalid_datasets:
        raise ValueError(f"Reliability score artifact mixes datasets: {invalid_datasets[:5]}")
    result = summarize_four_point_reliability(
        observations,
        expected_question_ids=selection.question_ids,
        expected_selection_name=selection.name,
        bootstrap_resamples=int(experiment.require("statistics.paired_bootstrap_resamples")),
        bootstrap_confidence_level=float(experiment.require("statistics.confidence_level")),
        bootstrap_seed=int(experiment.require("seed")),
    )
    audit_arguments = (
        args.audit_annotations,
        args.audit_key,
        args.audit_selection_ids,
    )
    if any(value is not None for value in audit_arguments) and not all(
        value is not None for value in audit_arguments
    ):
        raise ValueError(
            "--audit-annotations, --audit-key, and --audit-selection-ids must be supplied together"
        )
    input_hashes = {
        "external_scores": external_manifest.output_sha256,
        "score_selection": selection_artifact_sha256,
    }
    if args.audit_annotations and args.audit_key:
        assert args.audit_selection_ids is not None
        configured_audit_size = int(experiment.require("reliability.human_audit_size"))
        if (
            args.expected_audit_size is not None
            and args.expected_audit_size != configured_audit_size
        ):
            raise ValueError(
                "--expected-audit-size cannot override the frozen configured audit size; "
                f"configured={configured_audit_size}, got={args.expected_audit_size}"
            )
        expected_size = configured_audit_size
        if expected_size <= 0:
            raise ValueError("Expected reliability-audit size must be positive")
        audit_selection = load_id_selection(args.audit_selection_ids)
        audit_selection_artifact_sha256 = file_sha256(args.audit_selection_ids)
        configured_audit_selection = str(configured_reliability["manual_audit_selection"])
        if (
            audit_selection.dataset != selection.dataset
            or audit_selection.name != configured_audit_selection
            or audit_selection.root_split != "test"
            or audit_selection.parent != selection.name
            or not set(audit_selection.question_ids) <= set(selection.question_ids)
        ):
            raise ValueError(
                "Reliability audit selection is not the configured published test subset"
            )
        if len(audit_selection.question_ids) != expected_size:
            raise ValueError(
                "Reliability audit selection has the wrong frozen size; "
                f"found={len(audit_selection.question_ids)}, expected={expected_size}"
            )
        key_manifest = validate_artifact(args.audit_key)
        if key_manifest.stage != "export_reliability_audit_key":
            raise ValueError("--audit-key must come from the export_reliability_audit_key stage")
        expected_key_inputs = {
            "external_scores": external_manifest.output_sha256,
            "score_selection": selection_artifact_sha256,
            "audit_selection": audit_selection_artifact_sha256,
        }
        if key_manifest.input_hashes != expected_key_inputs:
            raise ValueError(
                "Reliability audit key was not exported from the supplied scores/selections"
            )
        key_rows = list(iter_jsonl(args.audit_key))
        if file_sha256(args.audit_key) != key_manifest.output_sha256:
            raise ValueError("Reliability audit key changed while it was being evaluated")
        if len(key_rows) != expected_size:
            raise ValueError(
                f"Reliability audit key has {len(key_rows)} rows; expected {expected_size}"
            )
        sealed_provenance: dict[str, object] | None = None
        for row in key_rows:
            raw_provenance = row.get("audit_provenance")
            if not isinstance(raw_provenance, Mapping):
                raise ValueError("Every reliability audit-key row needs audit_provenance")
            observed_provenance = seal_reliability_audit_provenance(raw_provenance)
            if dict(raw_provenance) != observed_provenance:
                raise ValueError("Reliability audit-key provenance hash is invalid")
            if sealed_provenance is None:
                sealed_provenance = observed_provenance
            elif sealed_provenance != observed_provenance:
                raise ValueError("Reliability audit-key rows mix provenance envelopes")
        assert sealed_provenance is not None
        expected_provenance_values = {
            "schema_version": RELIABILITY_AUDIT_PROVENANCE_SCHEMA,
            "dataset": selection.dataset,
            "score_selection_name": selection.name,
            "score_selection_ids_sha256": stable_hash(selection.question_ids),
            "score_selection_id_set_sha256": stable_hash(sorted(selection.question_ids)),
            "score_selection_artifact_sha256": selection_artifact_sha256,
            "audit_selection_name": audit_selection.name,
            "audit_selection_ids_sha256": stable_hash(audit_selection.question_ids),
            "audit_selection_id_set_sha256": stable_hash(sorted(audit_selection.question_ids)),
            "audit_selection_artifact_sha256": audit_selection_artifact_sha256,
            "external_scores_sha256": external_manifest.output_sha256,
            "report_point": "gcro_final_all",
            "method": "gcro",
            "sample_size": expected_size,
        }
        for name, expected in expected_provenance_values.items():
            if sealed_provenance.get(name) != expected:
                raise ValueError(
                    f"Reliability audit provenance has incompatible {name}: "
                    f"{sealed_provenance.get(name)!r} != {expected!r}"
                )
        raw_stratum = sealed_provenance["stratum"]
        assert isinstance(raw_stratum, Mapping)
        if (
            raw_stratum.get("replicate_id") != "deterministic"
            or raw_stratum.get("run_mode") != "standard"
            or raw_stratum.get("evidence_scope") != "retrieved"
        ):
            raise ValueError(
                "The frozen reliability audit requires the deterministic GCRO run "
                "with retrieved evidence"
            )
        report_point = str(sealed_provenance["report_point"])
        method = str(sealed_provenance["method"])
        filtered_observations = [
            observation
            for observation in observations
            if observation.report_point == report_point
            and observation.method == method
            and all(
                getattr(observation, name) == expected for name, expected in raw_stratum.items()
            )
        ]
        replayed_packet, replayed_key = make_reliability_audit_packet(
            filtered_observations,
            question_ids=audit_selection.question_ids,
            report_point=report_point,
            method=method,
            seed=int(cast(Any, sealed_provenance["seed"])),
            audit_provenance=sealed_provenance,
        )
        if replayed_key != key_rows:
            raise ValueError(
                "Reliability audit key does not replay from the supplied external-score artifact"
            )
        annotation_sha256 = file_sha256(args.audit_annotations)
        annotation_rows = list(iter_jsonl(args.audit_annotations))
        if file_sha256(args.audit_annotations) != annotation_sha256:
            raise ValueError(
                "Reliability audit annotations changed while they were being evaluated"
            )
        joined_annotations = _join_annotations(
            annotation_rows,
            key_rows,
            replayed_packet,
        )
        if len(joined_annotations) != expected_size:
            raise ValueError(
                "Reliability audit does not contain the frozen number of observations; "
                f"found={len(joined_annotations)}, expected={expected_size}"
            )
        result["human_alignment"] = evaluate_human_reliability_alignment(joined_annotations)
        input_hashes.update(
            {
                "audit_annotations": annotation_sha256,
                "audit_key": key_manifest.output_sha256,
                "audit_selection": audit_selection_artifact_sha256,
            }
        )
    if (
        file_sha256(args.external_scores) != external_manifest.output_sha256
        or file_sha256(args.selection_ids) != selection_artifact_sha256
    ):
        raise ValueError("Reliability evaluation sources changed before report publication")
    if args.audit_selection_ids is not None and (
        file_sha256(args.audit_selection_ids) != input_hashes.get("audit_selection")
    ):
        raise ValueError("Reliability audit selection changed before report publication")
    write_json_artifact(
        args.output,
        result,
        stage="evaluate_reliability",
        config={
            "config_hash": experiment.hash,
            "dataset": selection.dataset,
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "selection_id_set_sha256": stable_hash(sorted(selection.question_ids)),
            "entailment_threshold": args.entailment_threshold,
            "human_audit_included": args.audit_annotations is not None,
            "paired_bootstrap_resamples": int(
                experiment.require("statistics.paired_bootstrap_resamples")
            ),
            "paired_bootstrap_confidence_level": float(
                experiment.require("statistics.confidence_level")
            ),
            "paired_bootstrap_seed": int(experiment.require("seed")),
        },
        input_hashes=input_hashes,
        metadata={
            "artifact_format": "JSON object",
            "four_point_selection_exact": True,
            "paired_inference_unit": "question_id",
            "paired_comparison_direction": "gcro_pre_filter_minus_baseline_final",
            "audit_key_replayed": args.audit_annotations is not None,
        },
    )


if __name__ == "__main__":
    main()
