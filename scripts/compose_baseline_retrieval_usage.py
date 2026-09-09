#!/usr/bin/env python3
"""Compose ordinary baseline generation with shared BGE retrieval usage.

The cached BGE embed/rerank work is charged once to every method/replicate
whose answers consume that retrieval artifact.  This keeps the system boundary
identical to the GCRO-family cost ledgers without issuing any new model calls.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gcro.config import default_config_path
from gcro.data import load_id_selection
from gcro.io import (
    ensure_distinct_output_paths,
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_artifact,
)

COMPOSITION_KIND = "baseline_plus_shared_retrieval_v1"


def _manifest_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def _field(row: Mapping[str, object], name: str) -> object | None:
    if name in row:
        return row[name]
    metadata = row.get("metadata")
    return metadata.get(name) if isinstance(metadata, Mapping) else None


def _require_context(
    observed: Mapping[str, object],
    expected: Mapping[str, object],
    *,
    label: str,
) -> None:
    mismatches = {
        key: {"observed": _field(observed, key), "expected": value}
        for key, value in expected.items()
        if _field(observed, key) != value
    }
    if mismatches:
        raise ValueError(f"{label} context mismatch: {mismatches}")


def _valid_count(row: Mapping[str, object], name: str, *, label: str) -> None:
    value = row.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} has invalid {name}: {value!r}")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--baseline-usage", type=Path, required=True)
    parser.add_argument("--retrieval-usage", type=Path, required=True)
    parser.add_argument("--selection-ids", type=Path, required=True)
    parser.add_argument("--method", action="append", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--reasoning-model-id", required=True)
    parser.add_argument("--retriever", required=True)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if args.retriever != "bge_rerank":
        raise ValueError("Ordinary retrieval-cost composition is reserved for bge_rerank")
    methods = [str(value).strip() for value in args.method]
    if not methods or any(not value for value in methods) or len(methods) != len(set(methods)):
        raise ValueError("--method must list unique non-empty ordinary baseline methods")
    forbidden = {"gcro", "graph_score_no_filter"} & set(methods)
    if forbidden:
        raise ValueError(f"GCRO-family methods require compose_usage_ledger.py: {forbidden}")

    inputs = (
        args.baseline_results,
        args.baseline_usage,
        args.retrieval_usage,
        args.selection_ids,
        args.config,
    )
    ensure_distinct_output_paths((args.output,), inputs)
    selection = load_id_selection(args.selection_ids)
    if (
        selection.dataset != args.dataset
        or selection.root_split != "test"
        or not selection.question_ids
    ):
        raise ValueError("Baseline retrieval-cost composition requires one held-out test selection")
    selection_ids = set(selection.question_ids)
    selection_file_sha = file_sha256(args.selection_ids)

    result_manifest = validate_artifact(args.baseline_results)
    usage_manifest = validate_artifact(args.baseline_usage)
    retrieval_manifest = validate_artifact(args.retrieval_usage)
    if result_manifest.stage != "run_baselines":
        raise ValueError("--baseline-results must be a run_baselines artifact")
    if usage_manifest.stage != "run_baselines_usage_ledger":
        raise ValueError("--baseline-usage must be a run_baselines_usage_ledger artifact")
    if retrieval_manifest.stage != "retrieval_bge_rerank_usage":
        raise ValueError("--retrieval-usage must be a retrieval_bge_rerank_usage artifact")
    result_sha = result_manifest.output_sha256
    if (
        result_manifest.input_hashes.get("selection_ids") != selection_file_sha
        or usage_manifest.input_hashes.get("selection_ids") != selection_file_sha
        or retrieval_manifest.input_hashes.get("id_selection") != selection_file_sha
        or usage_manifest.input_hashes.get("baseline_results") != result_sha
        or usage_manifest.input_hashes.get("generation_source") != result_sha
    ):
        raise ValueError("Baseline/retrieval ledgers do not share the exact selection/result chain")
    retrieval_artifact_sha = result_manifest.input_hashes.get("retrieval")
    if (
        not retrieval_artifact_sha
        or retrieval_manifest.input_hashes.get("retrieval") != retrieval_artifact_sha
    ):
        raise ValueError("Baseline generation and retrieval usage reference different BGE caches")
    common_context = {
        "dataset": args.dataset,
        "selection": selection.name,
        "retriever": args.retriever,
        "model_id": args.reasoning_model_id,
    }
    _require_context(result_manifest.metadata or {}, common_context, label="result manifest")
    _require_context(usage_manifest.metadata or {}, common_context, label="usage manifest")
    usage_metadata = usage_manifest.metadata or {}
    if (
        usage_metadata.get("complete_system_cost_ledger") is not False
        or usage_metadata.get("artifact_backed_methods_requiring_composition")
        or usage_metadata.get("external_cost_components_requiring_composition")
        != ["shared_bge_embedding_and_reranking"]
    ):
        raise ValueError(
            "Ordinary BGE baseline ledger must explicitly require only shared retrieval "
            "cost composition"
        )

    result_rows = [dict(row) for row in iter_jsonl(args.baseline_results)]
    usage_rows = [dict(row) for row in iter_jsonl(args.baseline_usage)]
    retrieval_rows = [dict(row) for row in iter_jsonl(args.retrieval_usage)]
    if (
        len(result_rows) != result_manifest.record_count
        or len(usage_rows) != usage_manifest.record_count
        or len(retrieval_rows) != retrieval_manifest.record_count
    ):
        raise ValueError("A source row count differs from its manifest")

    contexts_by_question: dict[str, dict[tuple[str, str], object]] = defaultdict(dict)
    for row in result_rows:
        question_id = str(row.get("question_id", ""))
        method = str(row.get("method", ""))
        replicate = str(row.get("replicate_id", ""))
        if question_id not in selection_ids or method not in methods or not replicate:
            raise ValueError("Baseline result is outside the declared method/selection grid")
        _require_context(row, common_context, label=f"result/{question_id}/{method}/{replicate}")
        key = (method, replicate)
        if key in contexts_by_question[question_id]:
            raise ValueError(f"Duplicate baseline result context: {question_id}/{key}")
        contexts_by_question[question_id][key] = row.get("generation_seed")
    if set(contexts_by_question) != selection_ids:
        raise ValueError("Baseline results do not cover every published question")
    reference_contexts = set(contexts_by_question[selection.question_ids[0]])
    if {method for method, _replicate in reference_contexts} != set(methods) or any(
        set(contexts) != reference_contexts for contexts in contexts_by_question.values()
    ):
        raise ValueError("Baseline result method/replicate grid differs across questions")

    usage_contexts: set[tuple[str, str, str]] = set()
    normalized_usage: list[dict[str, object]] = []
    for row in usage_rows:
        question_id = str(row.get("question_id", ""))
        method = str(_field(row, "method") or "")
        replicate = str(_field(row, "replicate_id") or "")
        key = (method, replicate)
        if question_id not in contexts_by_question or key not in contexts_by_question[question_id]:
            raise ValueError("Baseline usage row is outside its result method/replicate grid")
        _require_context(row, common_context, label=f"usage/{question_id}/{method}/{replicate}")
        for field in ("calls", "requests", "completions"):
            _valid_count(row, field, label=f"usage/{question_id}/{method}/{replicate}")
        if _field(row, "generation_source_sha256") != result_sha:
            raise ValueError("Baseline usage row is not bound to its generation result")
        metadata = row.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ValueError("Baseline usage metadata must be an object")
        normalized_usage.append(
            {
                **row,
                "component": "baseline_generation",
                "cost_allocation": "direct_method_generation",
                "metadata": {
                    **metadata,
                    "component": "baseline_generation",
                    "cost_allocation": "direct_method_generation",
                },
            }
        )
        usage_contexts.add((question_id, method, replicate))
    expected_usage_contexts = {
        (question_id, method, replicate)
        for question_id, contexts in contexts_by_question.items()
        for method, replicate in contexts
    }
    if usage_contexts != expected_usage_contexts:
        raise ValueError("Baseline generation usage lacks at least one method/replicate/question")

    retrieval_by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in retrieval_rows:
        question_id = str(row.get("question_id", ""))
        if question_id not in selection_ids:
            raise ValueError("Retrieval usage row is outside the published selection")
        if (
            _field(row, "dataset") != args.dataset
            or _field(row, "selection") != selection.name
            or _field(row, "retriever") != args.retriever
            or row.get("method") != "bge_rerank"
            or row.get("stage") not in {"embedding", "reranking"}
        ):
            raise ValueError("BGE retrieval usage context or operation kind is invalid")
        for field in ("calls", "requests", "completions"):
            _valid_count(row, field, label=f"retrieval/{question_id}")
        retrieval_by_question[question_id].append(row)
    if set(retrieval_by_question) != selection_ids or any(
        {str(row["stage"]) for row in rows} != {"embedding", "reranking"}
        for rows in retrieval_by_question.values()
    ):
        raise ValueError("BGE retrieval usage must provide embedding and reranking for every ID")

    allocated_retrieval: list[dict[str, object]] = []
    for question_id in selection.question_ids:
        for method, replicate in sorted(contexts_by_question[question_id]):
            generation_seed = contexts_by_question[question_id][(method, replicate)]
            for source in retrieval_by_question[question_id]:
                source_metadata = source.get("metadata")
                if not isinstance(source_metadata, Mapping):
                    raise ValueError("BGE retrieval usage metadata must be an object")
                source_model = str(source.get("model_id", ""))
                allocated_retrieval.append(
                    {
                        **source,
                        "dataset": args.dataset,
                        "split": selection.root_split,
                        "selection": selection.name,
                        "retriever": args.retriever,
                        "method": method,
                        "model_id": args.reasoning_model_id,
                        "reasoning_model_id": args.reasoning_model_id,
                        "source_method": "bge_rerank",
                        "source_model_id": source_model,
                        "source_artifact_stage": retrieval_manifest.stage,
                        "source_artifact_sha256": retrieval_manifest.output_sha256,
                        "replicate_id": replicate,
                        "generation_seed": generation_seed,
                        "generation_source_sha256": result_sha,
                        "generation_source_stage": "run_baselines",
                        "component": "retrieval",
                        "cost_allocation": "shared_retrieval_charged_per_method_replicate",
                        "metadata": {
                            **source_metadata,
                            "dataset": args.dataset,
                            "split": selection.root_split,
                            "selection": selection.name,
                            "retriever": args.retriever,
                            "method": method,
                            "model_id": args.reasoning_model_id,
                            "reasoning_model_id": args.reasoning_model_id,
                            "source_method": "bge_rerank",
                            "source_model_id": source_model,
                            "source_artifact_stage": retrieval_manifest.stage,
                            "source_artifact_sha256": retrieval_manifest.output_sha256,
                            "replicate_id": replicate,
                            "generation_seed": generation_seed,
                            "generation_source_sha256": result_sha,
                            "generation_source_stage": "run_baselines",
                            "component": "retrieval",
                            "cost_allocation": ("shared_retrieval_charged_per_method_replicate"),
                        },
                    }
                )

    input_hashes = {
        "baseline_usage": usage_manifest.output_sha256,
        "baseline_usage_manifest": file_sha256(_manifest_path(args.baseline_usage)),
        "retrieval_usage": retrieval_manifest.output_sha256,
        "retrieval_usage_manifest": file_sha256(_manifest_path(args.retrieval_usage)),
        "selection_ids": selection_file_sha,
        "question_results": result_sha,
        "question_results_manifest": file_sha256(_manifest_path(args.baseline_results)),
        "generation_source": result_sha,
        "config": file_sha256(args.config),
    }
    write_artifact(
        args.output,
        [*normalized_usage, *allocated_retrieval],
        stage="compose_usage_ledger",
        config={
            "composition_kind": COMPOSITION_KIND,
            "dataset": args.dataset,
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "reasoning_model_id": args.reasoning_model_id,
            "retriever": args.retriever,
            "methods": methods,
            "retrieval_cost_policy": "charge_once_per_method_replicate",
        },
        input_hashes=input_hashes,
        metadata={
            "composition_kind": COMPOSITION_KIND,
            "dataset": args.dataset,
            "selection": selection.name,
            "root_split": selection.root_split,
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "selection_id_set_sha256": stable_hash(sorted(selection.question_ids)),
            "question_ids_hash": stable_hash(selection.question_ids),
            "reasoning_model_id": args.reasoning_model_id,
            "model_id": args.reasoning_model_id,
            "retriever": args.retriever,
            "methods": methods,
            "source_stages": {
                "baseline": "run_baselines_usage_ledger",
                "retrieval": "retrieval_bge_rerank_usage",
            },
            "retrieval_cost_policy": "charge_once_per_method_replicate",
            "result_artifact_stage": "run_baselines",
            "result_artifact_sha256": result_sha,
            "complete_system_cost_ledger": True,
            "baseline_generation_rows": len(normalized_usage),
            "allocated_retrieval_rows": len(allocated_retrieval),
            "expected_method_replicate_contexts": len(reference_contexts),
        },
    )


if __name__ == "__main__":
    main()
