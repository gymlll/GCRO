#!/usr/bin/env python3
"""Export a blinded 300--500 triple audit and sealed provenance key."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection
from gcro.evaluation.audit import (
    TRIPLE_AUDIT_PROVENANCE_SCHEMA,
    TRIPLE_AUDIT_SAMPLING_PROTOCOL,
    flatten_graph_triples,
    make_triple_audit_packet,
    seal_triple_audit_provenance,
)
from gcro.io import file_sha256, iter_jsonl, stable_hash, validate_artifact, write_artifact


def _graph_rows(rows: list[dict[str, Any]], dataset: str):
    for row in rows:
        existing = str(row.get("dataset", ""))
        if existing and existing != dataset:
            raise ValueError(
                f"Graph row dataset {existing!r} does not match requested dataset {dataset!r}"
            )
        yield {**row, "dataset": dataset}


def _graph_identity(row: Mapping[str, Any]) -> tuple[str, str]:
    graph = row.get("graph", row)
    if not isinstance(graph, Mapping):
        raise ValueError("Every graph-stage row requires a graph object")
    question_id = str(row.get("question_id", graph.get("question_id", ""))).strip()
    nested_question_id = str(graph.get("question_id", question_id)).strip()
    extractor_id = str(graph.get("extractor_id", "")).strip()
    if not question_id or nested_question_id != question_id or not extractor_id:
        raise ValueError("Graph-stage row has invalid question/extractor provenance")
    return question_id, extractor_id


def _validate_question_scope(
    graphs: list[dict[str, Any]],
    retrieval: list[dict[str, Any]],
    *,
    expected_question_ids: list[str],
    expected_extractor: str,
) -> None:
    graph_ids: list[str] = []
    extractors: set[str] = set()
    for row in graphs:
        question_id, extractor = _graph_identity(row)
        graph_ids.append(question_id)
        extractors.add(extractor)
    if len(graph_ids) != len(set(graph_ids)):
        raise ValueError("Graph artifact contains duplicate question IDs")
    expected = set(expected_question_ids)
    if set(graph_ids) != expected:
        raise ValueError(
            "Graph artifact must exactly match the published test IDs; "
            f"missing={sorted(expected - set(graph_ids))[:5]}, "
            f"extra={sorted(set(graph_ids) - expected)[:5]}"
        )
    if extractors != {expected_extractor}:
        raise ValueError(
            "Triple audit must use the configured fixed extractor only; "
            f"expected={expected_extractor!r}, observed={sorted(extractors)}"
        )
    retrieval_ids = {str(row.get("question_id", "")).strip() for row in retrieval}
    if "" in retrieval_ids or retrieval_ids != expected:
        raise ValueError(
            "Retrieval artifact must exactly cover the published test IDs; "
            f"missing={sorted(expected - retrieval_ids)[:5]}, "
            f"extra={sorted(retrieval_ids - expected)[:5]}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument(
        "--retrieval",
        type=Path,
        required=True,
        help="retrieval JSONL containing the actual source documents used for extraction",
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument(
        "--selection-ids",
        type=Path,
        required=True,
        help="Published test ID-selection JSON produced by prepare_data.py",
    )
    parser.add_argument("--dataset")
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    parser.add_argument("--size", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    experiment = ExperimentConfig.from_files(args.config, args.matrix_config)
    configured_datasets = [
        str(value) for value in experiment.require("experiment_matrix.kg_quality.datasets")
    ]
    if args.dataset is None:
        if len(configured_datasets) != 1:
            raise ValueError("--dataset is required when KG-quality config has multiple datasets")
        dataset = configured_datasets[0]
    else:
        dataset = args.dataset
    if dataset not in configured_datasets:
        raise ValueError(
            f"Dataset {dataset!r} is not configured for manual KG quality: {configured_datasets}"
        )
    configured_selection = str(experiment.require("experiment_matrix.kg_quality.selection"))
    configured_size = int(experiment.require("experiment_matrix.kg_quality.manual_triples"))
    configured_seed = int(experiment.require("seed"))
    if args.size is not None and args.size != configured_size:
        raise ValueError(
            f"--size cannot override frozen audit size {configured_size}; observed {args.size}"
        )
    if args.seed is not None and args.seed != configured_seed:
        raise ValueError(
            f"--seed cannot override frozen audit seed {configured_seed}; observed {args.seed}"
        )
    size = configured_size
    seed = configured_seed
    selection_artifact_sha256 = file_sha256(args.selection_ids)
    selection = load_id_selection(args.selection_ids)
    if (
        selection.dataset != dataset
        or selection.name != configured_selection
        or selection.root_split != "test"
    ):
        raise ValueError(
            "Triple audit requires the configured published test selection; "
            f"expected={dataset}/{configured_selection}/test, "
            f"observed={selection.dataset}/{selection.name}/{selection.root_split}"
        )
    graph_manifest = validate_artifact(args.graphs)
    retrieval_manifest = validate_artifact(args.retrieval)
    graph_artifact_sha256 = graph_manifest.output_sha256
    retrieval_artifact_sha256 = retrieval_manifest.output_sha256
    graph_rows = list(iter_jsonl(args.graphs))
    retrieval_rows = list(iter_jsonl(args.retrieval))
    extractor_id = str(experiment.require("kg.extractor_model"))
    _validate_question_scope(
        graph_rows,
        retrieval_rows,
        expected_question_ids=selection.question_ids,
        expected_extractor=extractor_id,
    )
    normalized_graph_rows = list(_graph_rows(graph_rows, dataset))
    provenance = seal_triple_audit_provenance(
        {
            "schema_version": TRIPLE_AUDIT_PROVENANCE_SCHEMA,
            "dataset": dataset,
            "selection_name": selection.name,
            "selection_root_split": selection.root_split,
            "selection_count": len(selection.question_ids),
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "selection_artifact_sha256": selection_artifact_sha256,
            "extractor_id": extractor_id,
            "graph_artifact_sha256": graph_artifact_sha256,
            "sample_size": size,
            "sampling_seed": seed,
            "sampling_protocol": TRIPLE_AUDIT_SAMPLING_PROTOCOL,
            "eligible_triple_count": len(flatten_graph_triples(normalized_graph_rows)),
        }
    )
    packet, key = make_triple_audit_packet(
        normalized_graph_rows,
        source_documents=retrieval_rows,
        size=size,
        seed=seed,
        provenance=provenance,
    )
    config = {
        "audit": "kg_triples",
        "dataset": dataset,
        "size": size,
        "seed": seed,
        "evidence_source": "joined_retrieval_document",
        "provenance": provenance,
    }
    inputs = {
        "graphs": graph_artifact_sha256,
        "retrieval": retrieval_artifact_sha256,
        "published_test_selection": selection_artifact_sha256,
    }
    current_inputs = {
        "graphs": file_sha256(args.graphs),
        "retrieval": file_sha256(args.retrieval),
        "published_test_selection": file_sha256(args.selection_ids),
    }
    if current_inputs != inputs:
        raise ValueError("Triple-audit source artifacts changed during export")
    write_artifact(
        args.packet,
        packet,
        stage="export_triple_audit_packet",
        config=config,
        input_hashes=inputs,
        metadata={"sealed_provenance_sha256": provenance["provenance_sha256"]},
    )
    write_artifact(
        args.key,
        key,
        stage="export_triple_audit_key",
        config=config,
        input_hashes=inputs,
        metadata={"sealed_provenance": provenance},
    )


if __name__ == "__main__":
    main()
