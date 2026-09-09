#!/usr/bin/env python3
"""Evaluate the completed global reliability audit against the sealed key."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from gcro.config import ExperimentConfig, default_config_path
from gcro.evaluation.reliability import evaluate_human_reliability_alignment
from gcro.evaluation.reliability_audit_global import (
    GLOBAL_RELIABILITY_AUDIT_SCHEMA,
    GLOBAL_RELIABILITY_REPORT_POINTS,
    GLOBAL_RELIABILITY_SAMPLING_PROTOCOL,
)
from gcro.io import (
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_json_artifact,
)


def _index(rows: Sequence[Mapping[str, object]], label: str) -> dict[str, Mapping[str, object]]:
    output: dict[str, Mapping[str, object]] = {}
    for row in rows:
        blind_id = str(row.get("blind_id", "")).strip()
        if not blind_id or blind_id in output:
            raise ValueError(f"{label} contains a missing or duplicate blind_id")
        output[blind_id] = row
    return output


def _joined_rows(
    packet_rows: Sequence[Mapping[str, object]],
    key_rows: Sequence[Mapping[str, object]],
    annotation_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    packets = _index(packet_rows, "packet")
    keys = _index(key_rows, "key")
    annotations = _index(annotation_rows, "annotations")
    if set(packets) != set(keys) or set(packets) != set(annotations):
        raise ValueError("Packet, key, and annotations must contain identical blind IDs")
    output: list[dict[str, object]] = []
    for blind_id in [str(row["blind_id"]) for row in packet_rows]:
        packet = packets[blind_id]
        annotation = annotations[blind_id]
        for field in ("question", "retrieved_evidence", "answer_claim"):
            if annotation.get(field) != packet.get(field):
                raise ValueError(f"Annotation {blind_id} changed frozen field {field}")
        first = str(annotation.get("human_supported", "")).strip()
        second = str(annotation.get("human_annotator_2_supported", "")).strip()
        adjudicated = str(annotation.get("adjudicated_supported", "")).strip()
        if not first or not second:
            raise ValueError(f"Reliability row {blind_id} requires two human labels")
        if first.casefold() != second.casefold() and not adjudicated:
            raise ValueError(f"Reliability disagreement {blind_id} requires adjudication")
        output.append(
            {
                **keys[blind_id],
                "human_supported": first,
                "human_annotator_2_supported": second,
                "adjudicated_supported": adjudicated,
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    args = parser.parse_args()
    experiment = ExperimentConfig.from_files(args.config, args.matrix_config)
    reliability = experiment.require("experiment_matrix.reliability")
    configured_report_points = tuple(
        str(value) for value in reliability["manual_audit_report_points"]
    )
    if configured_report_points != GLOBAL_RELIABILITY_REPORT_POINTS:
        raise ValueError("Matrix/global reliability audit report points disagree")
    if str(reliability["manual_audit_protocol"]) != GLOBAL_RELIABILITY_SAMPLING_PROTOCOL:
        raise ValueError("Matrix/global reliability audit protocols disagree")
    size = int(reliability["manual_audit_total"])
    contexts = [
        [str(dataset), str(model)]
        for dataset in reliability["datasets"]
        for model in reliability["backbones"]
    ]
    frozen_config = {
        "schema_version": GLOBAL_RELIABILITY_AUDIT_SCHEMA,
        "sampling_protocol": GLOBAL_RELIABILITY_SAMPLING_PROTOCOL,
        "sample_size_total": size,
        "seed": int(experiment.require("seed")),
        "contexts": contexts,
        "report_points": list(GLOBAL_RELIABILITY_REPORT_POINTS),
    }
    packet_manifest = validate_artifact(args.packet, expected_config=frozen_config)
    key_manifest = validate_artifact(args.key, expected_config=frozen_config)
    if packet_manifest.stage != "export_global_reliability_audit_packet":
        raise ValueError("Global reliability packet has the wrong artifact stage")
    if key_manifest.stage != "export_global_reliability_audit_key":
        raise ValueError("Global reliability key has the wrong artifact stage")
    if packet_manifest.input_hashes != key_manifest.input_hashes:
        raise ValueError("Global reliability packet/key provenance differs")
    expected_configuration_hashes = {
        "config": file_sha256(args.config),
        "matrix_config": file_sha256(args.matrix_config),
    }
    if any(
        packet_manifest.input_hashes.get(name) != digest
        for name, digest in expected_configuration_hashes.items()
    ):
        raise ValueError("Global reliability packet was exported under different configuration")
    packet_rows = list(iter_jsonl(args.packet))
    key_rows = list(iter_jsonl(args.key))
    annotation_rows = list(iter_jsonl(args.annotations))
    if len(packet_rows) != size or len(key_rows) != size:
        raise ValueError("Global reliability audit does not contain exactly 100 rows")
    provenances = [row.get("audit_provenance") for row in key_rows]
    if not provenances or any(value != provenances[0] for value in provenances):
        raise ValueError("Global reliability key does not contain one frozen provenance")
    provenance = provenances[0]
    if not isinstance(provenance, Mapping):
        raise ValueError("Global reliability key provenance is malformed")
    unsigned_provenance = dict(provenance)
    observed_provenance_hash = unsigned_provenance.pop("provenance_sha256", None)
    if observed_provenance_hash != stable_hash(unsigned_provenance):
        raise ValueError("Global reliability key provenance hash is invalid")
    selected_identities = [str(row.get("audit_identity", "")) for row in key_rows]
    if (
        not all(selected_identities)
        or len(selected_identities) != len(set(selected_identities))
        or provenance.get("selected_identities_sha256") != stable_hash(selected_identities)
    ):
        raise ValueError("Global reliability key identities do not match its provenance")
    expected_score_hashes = {
        key.removeprefix("scores:"): value
        for key, value in packet_manifest.input_hashes.items()
        if key.startswith("scores:")
    }
    expected_selection_hashes = {
        key.removeprefix("selection:"): value
        for key, value in packet_manifest.input_hashes.items()
        if key.startswith("selection:")
    }
    if provenance.get("score_artifact_hashes") != expected_score_hashes:
        raise ValueError("Global reliability score hashes do not match packet provenance")
    if provenance.get("audit_selection_hashes") != expected_selection_hashes:
        raise ValueError("Global reliability selection hashes do not match packet provenance")
    joined = _joined_rows(packet_rows, key_rows, annotation_rows)
    overall = evaluate_human_reliability_alignment(joined)
    if overall["n_double_human_annotated"] != size:
        raise ValueError("Global reliability audit is not completely double annotated")
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in joined:
        grouped[f"report_point:{row['report_point']}"].append(row)
        grouped[f"dataset:{row['dataset']}"].append(row)
        grouped[f"model:{row['model_id']}"].append(row)
    report = {
        "sample_size_total": size,
        "overall": overall,
        "subgroups": {
            name: evaluate_human_reliability_alignment(rows)
            for name, rows in sorted(grouped.items())
        },
        "sampling_provenance": provenance,
    }
    write_json_artifact(
        args.output,
        report,
        stage="evaluate_global_reliability_alignment",
        config={**frozen_config, "double_annotation_required": True},
        input_hashes={
            "packet": packet_manifest.output_sha256,
            "key": key_manifest.output_sha256,
            "annotations": file_sha256(args.annotations),
            **packet_manifest.input_hashes,
        },
        metadata={
            "human_annotations_included": True,
            "double_annotation_complete": True,
            "sample_size_total": size,
        },
    )


if __name__ == "__main__":
    main()
