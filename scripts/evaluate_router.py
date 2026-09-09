#!/usr/bin/env python3
"""Evaluate the frozen question-only router on annotated tune questions."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

from gcro.evaluation.routing import (
    ROUTER_AUDIT_CONFIG,
    build_router_audit_rows,
    evaluate_router_annotations,
)
from gcro.io import (
    file_sha256,
    iter_jsonl,
    validate_artifact,
    write_json_artifact,
)


def _index(rows: Sequence[Mapping[str, object]], label: str) -> dict[str, Mapping[str, object]]:
    indexed: dict[str, Mapping[str, object]] = {}
    for row in rows:
        question_id = str(row.get("question_id", "")).strip()
        if not question_id:
            raise ValueError(f"{label} row lacks question_id")
        if question_id in indexed:
            raise ValueError(f"Duplicate {label} question_id: {question_id}")
        indexed[question_id] = row
    return indexed


def _validate_annotations_against_packet(
    annotations: Sequence[Mapping[str, object]],
    packet: Sequence[Mapping[str, object]],
) -> None:
    annotation_by_id = _index(annotations, "router annotation")
    packet_by_id = _index(packet, "router packet")
    if set(annotation_by_id) != set(packet_by_id):
        raise ValueError("Router annotations and frozen packet must contain identical IDs")
    for question_id, frozen in packet_by_id.items():
        annotated = annotation_by_id[question_id]
        for field in ("question",):
            if annotated.get(field) != frozen.get(field):
                raise ValueError(
                    f"Router annotation {question_id} changed frozen packet field {field}"
                )
        first = str(annotated.get("annotator_1_route_label", "")).strip()
        second = str(annotated.get("annotator_2_route_label", "")).strip()
        adjudicated = str(annotated.get("adjudicated_route_label", "")).strip()
        if not first or not second:
            raise ValueError(f"Formal router audit requires two independent labels: {question_id}")
        if first != second and not adjudicated:
            raise ValueError(f"Router disagreement requires adjudication: {question_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, action="append", required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    example_hashes = {
        f"examples_{index}": file_sha256(path) for index, path in enumerate(args.examples)
    }
    for path in args.examples:
        manifest = validate_artifact(path)
        if manifest.stage != "prepare_dataset":
            raise ValueError(f"Router examples must be prepared datasets: {path}")
    packet_manifest = validate_artifact(args.packet, expected_config=ROUTER_AUDIT_CONFIG)
    key_manifest = validate_artifact(args.key, expected_config=ROUTER_AUDIT_CONFIG)
    if packet_manifest.stage != "export_router_audit_packet":
        raise ValueError("Router packet has the wrong artifact stage")
    if key_manifest.stage != "export_router_audit_key":
        raise ValueError("Router key has the wrong artifact stage")
    if (
        packet_manifest.input_hashes != example_hashes
        or key_manifest.input_hashes != example_hashes
    ):
        raise ValueError("Router packet/key are not bound to the exact supplied examples")

    examples = [row for path in args.examples for row in iter_jsonl(path)]
    expected_packet, expected_key = build_router_audit_rows(examples)
    packet = list(iter_jsonl(args.packet))
    key = list(iter_jsonl(args.key))
    if packet != expected_packet or key != expected_key:
        raise ValueError("Router packet/key do not replay exactly from the supplied examples")
    annotations = list(iter_jsonl(args.annotations))
    _validate_annotations_against_packet(annotations, packet)
    report = evaluate_router_annotations(examples, annotations)
    if report["n_double_annotated"] != len(expected_packet):
        raise ValueError("Formal router audit is not completely double annotated")

    input_hashes = {
        **example_hashes,
        "packet": packet_manifest.output_sha256,
        "key": key_manifest.output_sha256,
        "annotations": file_sha256(args.annotations),
        "packet_manifest": file_sha256(
            args.packet.with_suffix(args.packet.suffix + ".manifest.json")
        ),
        "key_manifest": file_sha256(args.key.with_suffix(args.key.suffix + ".manifest.json")),
    }
    write_json_artifact(
        args.output,
        report,
        stage="evaluate_router",
        config={
            **ROUTER_AUDIT_CONFIG,
            "question_count": len(expected_packet),
            "complete_double_annotation_required": True,
        },
        input_hashes=input_hashes,
        metadata={
            "human_annotations_included": True,
            "double_annotation_complete": True,
            "unresolved_disagreements": 0,
        },
    )


if __name__ == "__main__":
    main()
