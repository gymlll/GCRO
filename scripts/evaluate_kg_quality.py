#!/usr/bin/env python3
"""Evaluate 2Wiki automatic coverage and optional human triple labels."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection
from gcro.evaluation.audit import (
    TRIPLE_AUDIT_PROVENANCE_SCHEMA,
    TRIPLE_AUDIT_SAMPLING_PROTOCOL,
    flatten_graph_triples,
    join_triple_audit_annotations,
    select_triple_audit_rows,
    validate_triple_audit_key,
)
from gcro.evaluation.kg_quality import (
    evaluate_2wiki_gold_coverage,
    evaluate_document_extraction_outcomes,
    evaluate_query_analysis_outcomes,
    evaluate_triple_annotations,
)
from gcro.io import (
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_json_artifact,
)


def _normalized_graph_rows(
    rows: list[dict[str, Any]],
    *,
    dataset: str,
    expected_question_ids: list[str],
    expected_extractor: str,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    observed_ids: list[str] = []
    observed_extractors: set[str] = set()
    for row in rows:
        graph = row.get("graph", row)
        if not isinstance(graph, Mapping):
            raise ValueError("Every graph-stage row requires a graph object")
        question_id = str(row.get("question_id", graph.get("question_id", ""))).strip()
        nested_id = str(graph.get("question_id", question_id)).strip()
        extractor_id = str(graph.get("extractor_id", "")).strip()
        row_dataset = str(row.get("dataset", graph.get("dataset", ""))).strip()
        if not question_id or nested_id != question_id or not extractor_id:
            raise ValueError("Graph-stage row has invalid question/extractor provenance")
        if row_dataset and row_dataset != dataset:
            raise ValueError(f"Graph row dataset {row_dataset!r} does not match {dataset!r}")
        observed_ids.append(question_id)
        observed_extractors.add(extractor_id)
        output.append({**row, "dataset": dataset})
    if len(observed_ids) != len(set(observed_ids)):
        raise ValueError("Graph artifact contains duplicate question IDs")
    expected = set(expected_question_ids)
    observed = set(observed_ids)
    if observed != expected:
        raise ValueError(
            "Graph artifact must exactly match the published test IDs; "
            f"missing={sorted(expected - observed)[:5]}, extra={sorted(observed - expected)[:5]}"
        )
    if observed_extractors != {expected_extractor}:
        raise ValueError(
            "Graph artifact does not use exactly the configured fixed extractor; "
            f"expected={expected_extractor!r}, observed={sorted(observed_extractors)}"
        )
    return output


def _validate_example_scope(
    rows: list[dict[str, Any]], *, dataset: str, expected_question_ids: list[str]
) -> None:
    ids = [str(row.get("question_id", "")).strip() for row in rows]
    if "" in ids or len(ids) != len(set(ids)):
        raise ValueError("Examples contain missing or duplicate question IDs")
    expected = set(expected_question_ids)
    if set(ids) != expected:
        raise ValueError(
            "Examples must exactly match the published test IDs; "
            f"missing={sorted(expected - set(ids))[:5]}, extra={sorted(set(ids) - expected)[:5]}"
        )
    invalid = [
        row.get("question_id")
        for row in rows
        if str(row.get("dataset", "")) != dataset or str(row.get("split", "")) != "test"
    ]
    if invalid:
        raise ValueError(f"Examples are not all from {dataset}/test: {invalid[:5]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--audit-key", type=Path, required=True)
    parser.add_argument("--selection-ids", type=Path, required=True)
    parser.add_argument("--dataset")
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
        raise ValueError(f"Dataset {dataset!r} is not configured for KG-quality evaluation")
    configured_selection = str(experiment.require("experiment_matrix.kg_quality.selection"))
    configured_size = int(experiment.require("experiment_matrix.kg_quality.manual_triples"))
    if args.expected_audit_size is not None and args.expected_audit_size != configured_size:
        raise ValueError(
            "--expected-audit-size cannot override the configured frozen audit size; "
            f"configured={configured_size}, observed={args.expected_audit_size}"
        )
    selection_artifact_sha256 = file_sha256(args.selection_ids)
    selection = load_id_selection(args.selection_ids)
    if (
        selection.dataset != dataset
        or selection.name != configured_selection
        or selection.root_split != "test"
    ):
        raise ValueError(
            "KG-quality evaluation requires the configured published test selection; "
            f"expected={dataset}/{configured_selection}/test, "
            f"observed={selection.dataset}/{selection.name}/{selection.root_split}"
        )
    examples_manifest = validate_artifact(args.examples)
    graphs_manifest = validate_artifact(args.graphs)
    key_manifest = validate_artifact(args.audit_key)
    if examples_manifest.stage != "prepare_dataset":
        raise ValueError(f"Unexpected KG-quality examples stage: {examples_manifest.stage}")
    if graphs_manifest.stage != "extract_kg":
        raise ValueError(f"Unexpected KG-quality graph stage: {graphs_manifest.stage}")
    if key_manifest.stage != "export_triple_audit_key":
        raise ValueError(f"Unexpected triple-audit key stage: {key_manifest.stage}")
    source_hashes = {
        "examples": examples_manifest.output_sha256,
        "graphs": graphs_manifest.output_sha256,
        "audit_key": key_manifest.output_sha256,
        "published_test_selection": selection_artifact_sha256,
    }
    examples = list(iter_jsonl(args.examples))
    _validate_example_scope(
        examples,
        dataset=dataset,
        expected_question_ids=selection.question_ids,
    )
    extractor_id = str(experiment.require("kg.extractor_model"))
    graphs = _normalized_graph_rows(
        list(iter_jsonl(args.graphs)),
        dataset=dataset,
        expected_question_ids=selection.question_ids,
        expected_extractor=extractor_id,
    )
    key_candidates = list(iter_jsonl(args.audit_key))
    if not key_candidates or not isinstance(key_candidates[0].get("audit_provenance"), Mapping):
        raise ValueError("Sealed triple-audit key does not contain audit provenance")
    expected_provenance = {
        "schema_version": TRIPLE_AUDIT_PROVENANCE_SCHEMA,
        "dataset": dataset,
        "selection_name": selection.name,
        "selection_root_split": selection.root_split,
        "selection_count": len(selection.question_ids),
        "selection_ids_sha256": stable_hash(selection.question_ids),
        "selection_artifact_sha256": selection_artifact_sha256,
        "extractor_id": extractor_id,
        "graph_artifact_sha256": graphs_manifest.output_sha256,
        "sample_size": configured_size,
        "sampling_seed": int(experiment.require("seed")),
        "sampling_protocol": TRIPLE_AUDIT_SAMPLING_PROTOCOL,
        "eligible_triple_count": len(flatten_graph_triples(graphs)),
    }
    replayed_audit_rows = select_triple_audit_rows(
        graphs,
        size=configured_size,
        seed=int(experiment.require("seed")),
    )
    key_rows, sealed_provenance = validate_triple_audit_key(
        key_candidates,
        expected_provenance=expected_provenance,
        expected_question_ids=selection.question_ids,
        expected_audit_rows=replayed_audit_rows,
    )
    result: dict[str, object] = {
        "automatic_2wiki": evaluate_2wiki_gold_coverage(examples, graphs),
        "document_extraction_outcomes": evaluate_document_extraction_outcomes(graphs),
        "query_analysis_outcomes": evaluate_query_analysis_outcomes(graphs),
        "triple_audit_provenance": sealed_provenance,
        "input_hashes": source_hashes,
    }
    if args.annotations:
        annotation_sha256 = file_sha256(args.annotations)
        annotations = join_triple_audit_annotations(iter_jsonl(args.annotations), key_rows)
        manual = evaluate_triple_annotations(annotations)
        overall = manual["overall"]
        if not isinstance(overall, Mapping):
            raise ValueError("Manual triple audit has malformed overall results")
        if (
            manual.get("n_rows") != configured_size
            or overall.get("n_double_annotated") != configured_size
            or overall.get("n_unresolved_disagreements") != 0
            or overall.get("n_consensus_or_adjudicated") != configured_size
            or overall.get("adjudicated_triple_precision") is None
        ):
            raise ValueError(
                "Formal manual triple audit requires exactly 500 fully double-annotated "
                "rows with every disagreement adjudicated"
            )
        result["manual_triple_audit"] = manual
        result["input_hashes"] = {
            **source_hashes,
            "annotations": annotation_sha256,
        }
        if file_sha256(args.annotations) != annotation_sha256:
            raise ValueError("Triple annotations changed during KG-quality evaluation")
    current_source_hashes = {
        "examples": file_sha256(args.examples),
        "graphs": file_sha256(args.graphs),
        "audit_key": file_sha256(args.audit_key),
        "published_test_selection": file_sha256(args.selection_ids),
    }
    if current_source_hashes != source_hashes:
        raise ValueError("KG-quality source artifacts changed during evaluation")
    raw_output_input_hashes = result.get("input_hashes")
    if not isinstance(raw_output_input_hashes, Mapping):
        raise ValueError("KG-quality result is missing its input-hash mapping")
    output_input_hashes = {
        str(key): str(value) for key, value in raw_output_input_hashes.items()
    }
    output_input_hashes.update(
        {
            "config": file_sha256(args.config),
            "matrix_config": file_sha256(args.matrix_config),
            "examples_manifest": file_sha256(
                args.examples.with_suffix(args.examples.suffix + ".manifest.json")
            ),
            "graphs_manifest": file_sha256(
                args.graphs.with_suffix(args.graphs.suffix + ".manifest.json")
            ),
            "audit_key_manifest": file_sha256(
                args.audit_key.with_suffix(args.audit_key.suffix + ".manifest.json")
            ),
        }
    )
    manual_included = args.annotations is not None
    write_json_artifact(
        args.output,
        result,
        stage=(
            "evaluate_kg_human_precision" if manual_included else "evaluate_kg_quality_automatic"
        ),
        config={
            "config_hash": experiment.hash,
            "dataset": dataset,
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "extractor_id": extractor_id,
            "manual_audit_size": configured_size,
        },
        input_hashes=output_input_hashes,
        metadata={
            "dataset": dataset,
            "selection": selection.name,
            "question_ids_hash": stable_hash(selection.question_ids),
            "extractor_id": extractor_id,
            "manual_annotations_included": manual_included,
            "manual_audit_complete": manual_included,
        },
    )


if __name__ == "__main__":
    main()
