#!/usr/bin/env python3
"""Compose cached GCRO-family stages into a provenance-closed cost ledger."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection
from gcro.io import (
    ensure_distinct_output_paths,
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_artifact,
)

COMMON_SOURCE_STAGES = {
    "kg": "extract_kg_usage",
    "candidates": "generate_candidates_usage",
    "regeneration": "generate_restricted_regeneration_candidates_usage",
    "retrieval": "retrieval_bge_rerank_usage",
}
METHOD_CONTRACTS: dict[str, dict[str, Any]] = {
    "gcro": {
        "result_stage": "run_gcro",
        "result_selection_hash_key": "id_selection",
        "required_components": {"kg", "candidates", "regeneration", "selection"},
        "selection_stage": "gcro_runtime_usage",
        "selection_result_hash_key": "question_results",
        "result_input_keys": {
            "kg": "graphs",
            "candidates": "candidates",
            "regeneration": "regeneration_candidates",
            "retrieval": "retrieval",
        },
    },
    "graph_score_no_filter": {
        "result_stage": "run_baselines",
        "result_selection_hash_key": "selection_ids",
        "required_components": {"kg", "candidates", "selection"},
        "selection_stage": "run_baselines_usage_ledger",
        "selection_result_hash_key": "baseline_results",
        "result_input_keys": {
            "kg": "gcro_executor_graphs",
            "candidates": "gcro_executor_candidates",
            "retrieval": "gcro_executor_retrieval",
        },
    },
}
USAGE_LINK_KEYS = {
    "kg": "graphs",
    "candidates": "candidates",
    "regeneration": "regeneration_records",
    "retrieval": "retrieval",
}
GRAPH_SCORE_SELECTION_COMPONENT = "graph_scoring_aggregation_no_filter_component"


def _is_kg_component(component: str, row: Mapping[str, object]) -> bool:
    label = component.casefold().replace("-", "_")
    stage = str(row.get("stage", "")).casefold().replace("-", "_")
    return (
        label in {"kg", "graph", "extract_kg", "graph_extraction"}
        or "kg" in label
        or stage
        in {
            "kg_extraction",
            "kg_extraction_repair",
            "query_analysis",
            "query_analysis_repair",
        }
    )


def _source(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not label.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError(
            "source must have form COMPONENT=/path/to/usage.jsonl"
        )
    return label.strip(), Path(raw_path).expanduser().resolve()


def _field(row: Mapping[str, object], key: str) -> object | None:
    if key in row:
        return row[key]
    metadata = row.get("metadata", {})
    return metadata.get(key) if isinstance(metadata, dict) else None


def _require_context(
    observed: Mapping[str, object],
    expected: Mapping[str, object],
    *,
    label: str,
) -> None:
    mismatches = {
        key: (observed.get(key), value)
        for key, value in expected.items()
        if observed.get(key) != value
    }
    if mismatches:
        raise ValueError(f"{label} context mismatch: {mismatches}")


def _validate_graph_score_result_rows(
    rows: list[dict[str, Any]],
    *,
    question_ids: list[str],
    dataset: str,
    split: str,
    selection: str,
    model_id: str,
    retriever: str,
    executor_hashes: Mapping[str, str],
) -> None:
    if len(rows) != len(question_ids):
        raise ValueError(
            "Formal graph_score_no_filter cost requires exactly one result per published ID"
        )
    observed_ids = [str(row.get("question_id", "")) for row in rows]
    if observed_ids != question_ids:
        raise ValueError(
            "graph_score_no_filter result rows must follow the exact published ID order"
        )
    for row in rows:
        question_id = str(row.get("question_id", ""))
        expected_row = {
            "method": "graph_score_no_filter",
            "registry_method": "graph_score_no_filter",
            "dataset": dataset,
            "split": split,
            "selection": selection,
            "model_id": model_id,
            "retriever": retriever,
            "replicate_id": "deterministic",
            "generation_seed": None,
        }
        _require_context(row, expected_row, label=f"baseline result {question_id}")
        metadata = row.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"Baseline result metadata must be an object for {question_id}")
        intervention = metadata.get("intervention")
        if intervention != {
            "use_graph_conditioned_prompts": True,
            "use_graph_scoring": True,
            "apply_hard_filtering": False,
        }:
            raise ValueError(
                f"Baseline result is not the registered no-filter intervention: {question_id}"
            )
        if (
            metadata.get("artifact_backed") is not True
            or metadata.get("upstream_usage_must_be_composed") is not True
            or metadata.get("selection_wall_clock_component")
            != GRAPH_SCORE_SELECTION_COMPONENT
            or metadata.get("selection_wall_clock_measurement")
            != "fresh_artifact_replay"
        ):
            raise ValueError(
                f"graph_score_no_filter result is not a fresh artifact replay: {question_id}"
            )
        wall_clock = metadata.get("selection_wall_clock_seconds")
        if (
            isinstance(wall_clock, bool)
            or not isinstance(wall_clock, (int, float))
            or not math.isfinite(float(wall_clock))
            or float(wall_clock) < 0
        ):
            raise ValueError(f"Invalid graph-score selection wall time for {question_id}")
        row_executor_hashes = metadata.get("artifact_input_hashes")
        if not isinstance(row_executor_hashes, dict):
            raise ValueError(f"Missing executor input hashes for {question_id}")
        for name, expected_hash in executor_hashes.items():
            if row_executor_hashes.get(name) != expected_hash:
                raise ValueError(
                    f"Executor input hash drift for {question_id}/{name}: "
                    f"{row_executor_hashes.get(name)!r} != {expected_hash!r}"
                )


def _validate_gcro_result_rows(
    rows: list[dict[str, Any]],
    *,
    question_ids: list[str],
    dataset: str,
    split: str,
    selection: str,
    model_id: str,
    retriever: str,
) -> None:
    if len(rows) != len(question_ids):
        raise ValueError("GCRO result artifact must contain exactly one row per published ID")
    observed_ids = [str(row.get("question_id", "")) for row in rows]
    if observed_ids != question_ids:
        raise ValueError("GCRO result rows must follow the exact published ID order")
    for row in rows:
        question_id = str(row.get("question_id", ""))
        prediction = row.get("prediction")
        if not isinstance(prediction, dict):
            raise ValueError(f"GCRO result has no prediction object for {question_id}")
        if prediction.get("method") != "gcro" or prediction.get("model_id") != model_id:
            raise ValueError(f"GCRO result method/model mismatch for {question_id}")
        metadata = prediction.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"GCRO prediction metadata must be an object for {question_id}")
        _require_context(
            metadata,
            {
                "dataset": dataset,
                "split": split,
                "selection": selection,
                "retriever": retriever,
                "replicate_id": "deterministic",
            },
            label=f"GCRO prediction {question_id}",
        )


def _validate_results(
    *,
    method: str,
    results_path: Path,
    results_manifest: Any,
    selection: Any,
    reasoning_model_id: str,
    retriever: str,
    selection_ids_path: Path,
) -> dict[str, str]:
    contract = METHOD_CONTRACTS[method]
    if results_manifest.stage != contract["result_stage"]:
        raise ValueError(
            f"--question-results for {method} requires stage "
            f"{contract['result_stage']!r}; observed={results_manifest.stage!r}"
        )
    if results_manifest.input_hashes.get(
        str(contract["result_selection_hash_key"])
    ) != file_sha256(selection_ids_path):
        raise ValueError("Result artifact is not bound to --selection-ids")
    result_metadata = results_manifest.metadata or {}
    expected_manifest_context: dict[str, object] = {
        "dataset": selection.dataset,
        "selection": selection.name,
        "retriever": retriever,
        "model_id": reasoning_model_id,
        "question_ids_hash": stable_hash(selection.question_ids),
    }
    if method == "graph_score_no_filter":
        expected_manifest_context["root_split"] = selection.root_split
    _require_context(
        result_metadata,
        expected_manifest_context,
        label=f"{method} result manifest",
    )
    rows = list(iter_jsonl(results_path))
    if results_manifest.record_count != len(rows):
        raise ValueError("Result manifest record_count does not match its JSONL rows")
    if method == "graph_score_no_filter":
        executor_hashes: dict[str, str] = {}
        for name in ("graphs", "candidates", "retrieval"):
            digest = results_manifest.input_hashes.get(f"gcro_executor_{name}")
            if not digest:
                raise ValueError(
                    f"run_baselines result lacks gcro_executor_{name} provenance"
                )
            executor_hashes[name] = digest
        if results_manifest.input_hashes.get("retrieval") != executor_hashes["retrieval"]:
            raise ValueError(
                "Public baseline evidence and the artifact executor use different retrieval files"
            )
        _validate_graph_score_result_rows(
            rows,
            question_ids=selection.question_ids,
            dataset=selection.dataset,
            split=selection.root_split,
            selection=selection.name,
            model_id=reasoning_model_id,
            retriever=retriever,
            executor_hashes=executor_hashes,
        )
        return executor_hashes
    _validate_gcro_result_rows(
        rows,
        question_ids=selection.question_ids,
        dataset=selection.dataset,
        split=selection.root_split,
        selection=selection.name,
        model_id=reasoning_model_id,
        retriever=retriever,
    )
    return {}


def _validate_nonnegative_integer(
    row: Mapping[str, object], field: str, *, path: Path, question_id: str
) -> int:
    value = row.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid {field} in {path} for {question_id}: {value!r}")
    return value


def _validate_graph_score_selection_marker(
    row: Mapping[str, object], *, path: Path, question_id: str
) -> None:
    if row.get("stage") != GRAPH_SCORE_SELECTION_COMPONENT:
        raise ValueError(
            f"Unexpected graph-score selection component in {path} for {question_id}"
        )
    for field in ("calls", "requests", "completions", "input_tokens", "output_tokens"):
        if row.get(field) != 0:
            raise ValueError(
                f"Fresh graph-score selection marker must have {field}=0 for {question_id}"
            )
    if row.get("latency_seconds") != 0.0:
        raise ValueError(
            f"Fresh graph-score selection marker must have model latency=0 for {question_id}"
        )
    wall_clock = _field(row, "component_wall_clock_seconds")
    if (
        isinstance(wall_clock, bool)
        or not isinstance(wall_clock, (int, float))
        or not math.isfinite(float(wall_clock))
        or float(wall_clock) < 0
    ):
        raise ValueError(f"Invalid fresh graph-score wall-clock marker for {question_id}")
    if (
        _field(row, "wall_clock_component") != GRAPH_SCORE_SELECTION_COMPONENT
        or _field(row, "selection_wall_clock_measurement")
        != "fresh_artifact_replay"
        or _field(row, "artifact_backed") is not True
    ):
        raise ValueError(
            f"Selection ledger is not a fresh artifact replay for {question_id}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", type=_source, required=True)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--selection-ids",
        type=Path,
        required=True,
        help="Published test ID selection covered exactly by every component ledger.",
    )
    parser.add_argument(
        "--question-results",
        type=Path,
        required=True,
        help=(
            "Exact run_gcro result for gcro, or the single-method fresh run_baselines "
            "artifact replay for graph_score_no_filter."
        ),
    )
    parser.add_argument(
        "--method",
        choices=tuple(METHOD_CONTRACTS),
        default="gcro",
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--reasoning-model-id", required=True)
    parser.add_argument("--retriever", required=True)
    parser.add_argument("--replicate-id", default="deterministic")
    parser.add_argument(
        "--kg-cost-policy",
        choices=("charge_full_per_backbone", "shared_report_separately"),
        default="charge_full_per_backbone",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ensure_distinct_output_paths(
        (args.output,),
        (
            args.config,
            args.selection_ids,
            args.question_results,
            *(path for _, path in args.source),
        ),
    )

    config = ExperimentConfig.from_files(args.config)
    selection = load_id_selection(args.selection_ids)
    selection_set = set(selection.question_ids)
    if selection.root_split != "test":
        raise ValueError("Cost composition requires a selection rooted in held-out test")
    if args.dataset != selection.dataset:
        raise ValueError("--dataset does not match --selection-ids")
    if args.replicate_id != "deterministic":
        raise ValueError("GCRO-family cost composition requires replicate_id=deterministic")
    primary_retriever = str(config.require("retrieval.primary.name"))
    robustness_retriever = str(config.require("retrieval.robustness.name"))
    if args.retriever not in {primary_retriever, robustness_retriever}:
        raise ValueError(f"Unsupported frozen retriever for cost composition: {args.retriever}")

    results_manifest = validate_artifact(args.question_results)
    executor_hashes = _validate_results(
        method=args.method,
        results_path=args.question_results,
        results_manifest=results_manifest,
        selection=selection,
        reasoning_model_id=args.reasoning_model_id,
        retriever=args.retriever,
        selection_ids_path=args.selection_ids,
    )

    labels = [label for label, _ in args.source]
    if len(labels) != len(set(labels)):
        raise ValueError(f"Usage source labels must be unique: {labels}")
    missing_files = [str(path) for _, path in args.source if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(f"Usage source files are missing: {missing_files}")
    contract = METHOD_CONTRACTS[args.method]
    required_components = set(contract["required_components"])
    allowed_components = required_components | {"retrieval"}
    unknown_labels = set(labels) - allowed_components
    missing_labels = required_components - set(labels)
    if unknown_labels or missing_labels:
        raise ValueError(
            f"Cost sources for {args.method} violate the frozen component set; "
            f"unknown={sorted(unknown_labels)}, missing={sorted(missing_labels)}"
        )
    has_retrieval_ledger = "retrieval" in labels
    if (args.retriever == robustness_retriever) != has_retrieval_ledger:
        raise ValueError(
            "A retrieval usage source is required exactly for the BGE+reranker condition"
        )

    source_stage_by_component = {
        **COMMON_SOURCE_STAGES,
        "selection": str(contract["selection_stage"]),
    }
    rows: list[dict[str, object]] = []
    question_ids_by_component: dict[str, set[str]] = {}
    row_counts_by_component: dict[str, Counter[str]] = {}
    expected_result_hash = file_sha256(args.question_results)
    for component, path in args.source:
        manifest = validate_artifact(path)
        expected_stage = source_stage_by_component[component]
        if manifest.stage != expected_stage:
            raise ValueError(
                f"Usage component {component!r} requires stage {expected_stage!r}; "
                f"observed={manifest.stage!r}"
            )
        if component == "selection":
            link_key = str(contract["selection_result_hash_key"])
            linked_hash = manifest.input_hashes.get(link_key)
            expected_linked_hash = expected_result_hash
            if args.method == "graph_score_no_filter":
                for name, digest in executor_hashes.items():
                    if manifest.input_hashes.get(f"gcro_executor_{name}") != digest:
                        raise ValueError(
                            f"Selection ledger executor hash drift for {name}"
                        )
        else:
            result_input_key = dict(contract["result_input_keys"])[component]
            linked_hash = manifest.input_hashes.get(USAGE_LINK_KEYS[component])
            expected_linked_hash = results_manifest.input_hashes.get(result_input_key)
        if not expected_linked_hash or linked_hash != expected_linked_hash:
            raise ValueError(
                f"Usage component {component!r} is outside the exact {args.method} hash chain: "
                f"usage_link={linked_hash!r}, result_link={expected_linked_hash!r}"
            )

        component_ids: set[str] = set()
        component_counts: Counter[str] = Counter()
        for raw in iter_jsonl(path):
            question_id = str(raw.get("question_id", "")).strip()
            if not question_id:
                raise ValueError(f"Usage row in {path} is not attributed to a question")
            if question_id not in selection_set:
                raise ValueError(f"Usage row in {path} is outside the published selection")
            _validate_nonnegative_integer(raw, "calls", path=path, question_id=question_id)
            _validate_nonnegative_integer(raw, "requests", path=path, question_id=question_id)
            _validate_nonnegative_integer(raw, "completions", path=path, question_id=question_id)
            component_ids.add(question_id)
            component_counts[question_id] += 1
            metadata = raw.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError(
                    f"Usage metadata must be an object in {path} for {question_id}"
                )
            source_dataset = str(_field(raw, "dataset") or "")
            source_retriever = str(_field(raw, "retriever") or "")
            source_replicate_id = str(_field(raw, "replicate_id") or "")
            source_selection = str(_field(raw, "selection") or "")
            source_method = str(raw.get("method", ""))
            if (
                source_dataset != args.dataset
                or source_retriever != args.retriever
                or source_replicate_id != args.replicate_id
                or source_selection != selection.name
            ):
                raise ValueError(
                    f"Usage source context mismatch in {path} for {question_id}: "
                    f"dataset={source_dataset!r}, retriever={source_retriever!r}, "
                    f"replicate={source_replicate_id!r}, selection={source_selection!r}"
                )
            expected_source_method = (
                "bge_rerank"
                if component == "retrieval"
                else (args.method if component == "selection" else "gcro")
            )
            if source_method != expected_source_method:
                raise ValueError(
                    f"Usage method mismatch in {path} for {question_id}: "
                    f"{source_method!r} != {expected_source_method!r}"
                )
            is_kg = _is_kg_component(component, raw)
            source_model_id = str(raw.get("model_id", ""))
            if component == "kg":
                allowed_source_models = {str(config.require("kg.extractor_model"))}
            elif component == "retrieval":
                allowed_source_models = {
                    str(config.require("retrieval.robustness.embedding_model")),
                    str(config.require("retrieval.robustness.reranker_model")),
                }
            else:
                allowed_source_models = {args.reasoning_model_id}
            if source_model_id not in allowed_source_models:
                raise ValueError(
                    f"Unexpected source model in {path} for {question_id}: "
                    f"{source_model_id!r} not in {sorted(allowed_source_models)}"
                )
            if (component == "kg") != is_kg:
                raise ValueError(
                    f"Component/stage semantics disagree for {component}/{question_id}"
                )
            if component == "selection" and args.method == "graph_score_no_filter":
                _validate_graph_score_selection_marker(
                    raw,
                    path=path,
                    question_id=question_id,
                )

            allocated_method = args.method
            allocated_model_id = args.reasoning_model_id
            allocated_replicate_id = args.replicate_id
            allocation = "charged_to_reasoning_backbone"
            if is_kg and args.kg_cost_policy == "shared_report_separately":
                allocated_method = f"{args.method}__shared_kg"
                allocated_model_id = source_model_id
                allocated_replicate_id = "shared_fixed_extractor"
                allocation = "reported_as_shared_fixed_extractor"
            rows.append(
                {
                    **raw,
                    "method": allocated_method,
                    "dataset": args.dataset,
                    "split": selection.root_split,
                    "selection": selection.name,
                    "retriever": args.retriever,
                    "model_id": allocated_model_id,
                    "reasoning_model_id": args.reasoning_model_id,
                    "source_model_id": source_model_id,
                    "source_method": source_method,
                    "source_dataset": source_dataset,
                    "source_retriever": source_retriever,
                    "source_replicate_id": source_replicate_id,
                    "source_selection": source_selection,
                    "source_artifact_stage": manifest.stage,
                    "source_artifact_sha256": manifest.output_sha256,
                    "replicate_id": allocated_replicate_id,
                    "cost_allocation": allocation,
                    "generation_source_sha256": results_manifest.output_sha256,
                    "generation_source_stage": results_manifest.stage,
                    "metadata": {
                        **metadata,
                        "component": component,
                        "dataset": args.dataset,
                        "split": selection.root_split,
                        "selection": selection.name,
                        "retriever": args.retriever,
                        "reasoning_model_id": args.reasoning_model_id,
                        "source_model_id": source_model_id,
                        "source_method": source_method,
                        "source_dataset": source_dataset,
                        "source_retriever": source_retriever,
                        "source_replicate_id": source_replicate_id,
                        "source_selection": source_selection,
                        "source_artifact_stage": manifest.stage,
                        "source_artifact_sha256": manifest.output_sha256,
                        "replicate_id": allocated_replicate_id,
                        "cost_allocation": allocation,
                        "generation_source_sha256": results_manifest.output_sha256,
                        "generation_source_stage": results_manifest.stage,
                        "is_fixed_kg_cost": is_kg,
                        "kg_cost_policy": args.kg_cost_policy,
                    },
                }
            )
        question_ids_by_component[component] = component_ids
        row_counts_by_component[component] = component_counts
    if not rows:
        raise ValueError("The supplied usage sources contain no rows")
    for component, question_ids in sorted(question_ids_by_component.items()):
        if question_ids != selection_set:
            raise ValueError(
                f"Usage component {component!r} does not exactly cover the published IDs; "
                f"missing={sorted(selection_set - question_ids)[:5]}, "
                f"extra={sorted(question_ids - selection_set)[:5]}"
            )
    if args.method == "graph_score_no_filter":
        selection_counts = row_counts_by_component["selection"]
        non_singletons = {
            question_id: selection_counts[question_id]
            for question_id in selection.question_ids
            if selection_counts[question_id] != 1
        }
        if non_singletons:
            raise ValueError(
                "Fresh graph-score selection usage requires exactly one wall-clock marker per "
                f"published ID: {dict(list(non_singletons.items())[:5])}"
            )

    write_artifact(
        args.output,
        rows,
        stage="compose_usage_ledger",
        config={
            "method": args.method,
            "dataset": args.dataset,
            "reasoning_model_id": args.reasoning_model_id,
            "retriever": args.retriever,
            "replicate_id": args.replicate_id,
            "kg_cost_policy": args.kg_cost_policy,
            "components": labels,
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "result_stage": results_manifest.stage,
        },
        input_hashes={
            **{label: file_sha256(path) for label, path in args.source},
            **{
                f"{label}_manifest": file_sha256(
                    path.with_suffix(path.suffix + ".manifest.json")
                )
                for label, path in args.source
            },
            "selection_ids": file_sha256(args.selection_ids),
            "question_results": expected_result_hash,
            "generation_source": results_manifest.output_sha256,
            "question_results_manifest": file_sha256(
                args.question_results.with_suffix(
                    args.question_results.suffix + ".manifest.json"
                )
            ),
            "config": file_sha256(args.config),
        },
        metadata={
            "question_coverage_by_component": {
                label: len(question_ids_by_component[label]) for label in labels
            },
            "row_count_by_component": {
                label: sum(row_counts_by_component[label].values()) for label in labels
            },
            "all_question_ids": len(set().union(*question_ids_by_component.values())),
            "dataset": selection.dataset,
            "method": args.method,
            "root_split": selection.root_split,
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "selection_id_set_sha256": stable_hash(sorted(selection_set)),
            "question_ids_hash": stable_hash(selection.question_ids),
            "retriever": args.retriever,
            "reasoning_model_id": args.reasoning_model_id,
            "source_stages": {
                label: source_stage_by_component[label] for label in labels
            },
            "result_artifact_stage": results_manifest.stage,
            "result_artifact_sha256": results_manifest.output_sha256,
            "complete_system_cost_ledger": True,
            "graph_score_selection_measurement": (
                "fresh_artifact_replay"
                if args.method == "graph_score_no_filter"
                else None
            ),
            "kg_cost_policy_definition": (
                "KG rows are assigned to the reasoning backbone in every composed ledger"
                if args.kg_cost_policy == "charge_full_per_backbone"
                else "KG rows use a separate <method>__shared_kg cost group and source model ID"
            ),
        },
    )


if __name__ == "__main__":
    main()
