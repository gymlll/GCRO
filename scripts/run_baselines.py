#!/usr/bin/env python3
"""Run any preregistered baseline through the common gold-free interface.

No model implementation is selected implicitly.  Without ``--gateway-factory`` the local
``UserModelAdapter`` is used and model-dependent methods fail closed, as intended until deployment
details are supplied.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gcro.baselines import (
    CANONICAL_METHODS,
    BaselineDependencies,
    BaselineInput,
    BaselineResult,
    ContractOfficialBaselineAdapter,
    SubprocessJSONTransport,
    ToTConfig,
    build_baseline,
    group_retrieval_hits,
    project_baseline_input,
)
from gcro.baselines.registry import canonical_method_name
from gcro.concurrency import ordered_parallel_map, parallelism_metadata, positive_worker_count
from gcro.data import load_id_selection
from gcro.io import file_sha256, iter_jsonl, stable_hash, validate_artifact, write_artifact
from gcro.models.user_adapter import UserModelAdapter


@dataclass(slots=True, frozen=True)
class _BaselineUnit:
    """One canonical question/method/replicate checkpoint transaction."""

    item: BaselineInput
    method: str
    generation_seed: int | None
    replicate_id: str
    checkpoint_identity: Mapping[str, Any]
    checkpoint_path: Path | None


@dataclass(slots=True, frozen=True)
class _BaselineUnitResult:
    unit: _BaselineUnit
    result_row: dict[str, Any]
    usage_rows: list[dict[str, Any]]
    candidate_rows: list[dict[str, Any]]
    reused_checkpoint: bool


def _load_factory(spec: str | None, default: Any) -> Any:
    if spec is None:
        return default
    module_name, separator, attribute_name = spec.partition(":")
    if not separator or not module_name or not attribute_name:
        raise ValueError(f"Factory must have form module.path:callable, got {spec!r}")
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute_name)
    if not callable(factory):
        raise TypeError(f"Configured factory is not callable: {spec}")
    return factory()


def _official_adapters(path: Path | None) -> dict[str, ContractOfficialBaselineAdapter]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, Mapping):
        raise ValueError("External adapter config must be a JSON object keyed by method")
    adapters: dict[str, ContractOfficialBaselineAdapter] = {}
    for supplied_name, value in raw.items():
        method = canonical_method_name(str(supplied_name))
        if not (method.startswith("graphrag_") or method.startswith("lightrag_")):
            raise ValueError(f"External command is only valid for graph baselines, got {method}")
        if not isinstance(value, Mapping):
            raise ValueError(f"External config for {method} must be an object")
        command = value.get("command")
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(part, str) and part for part in command)
        ):
            raise ValueError(f"External config {method}.command must be a non-empty string list")
        timeout = value.get("timeout_seconds", 3600.0)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError(f"External config {method}.timeout_seconds must be numeric")
        environment = value.get("environment")
        if environment is not None and (
            not isinstance(environment, Mapping)
            or not all(
                isinstance(key, str) and isinstance(item, str) for key, item in environment.items()
            )
        ):
            raise ValueError(f"External config {method}.environment must map strings to strings")
        adapters[method] = ContractOfficialBaselineAdapter(
            transport=SubprocessJSONTransport(
                command=tuple(command),
                timeout_seconds=float(timeout),
                environment=None if environment is None else dict(environment),
            )
        )
    return adapters


def _unique_methods(values: list[str]) -> list[str]:
    output: list[str] = []
    for value in values:
        method = canonical_method_name(value)
        if method in output:
            raise ValueError(f"Baseline method was requested more than once: {method}")
        output.append(method)
    return output


def _parse_seeds(value: str) -> tuple[int, int, int]:
    try:
        seeds = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Generation seeds must be comma-separated integers"
        ) from exc
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise argparse.ArgumentTypeError("This stochastic method requires three distinct seeds")
    return seeds  # type: ignore[return-value]


def _default_usage_path(output: Path) -> Path:
    if output.suffix:
        return output.with_name(f"{output.stem}.usage{output.suffix}")
    return output.with_name(f"{output.name}.usage.jsonl")


def _default_candidates_path(output: Path) -> Path:
    if output.suffix:
        return output.with_name(f"{output.stem}.candidates{output.suffix}")
    return output.with_name(f"{output.name}.candidates.jsonl")


def _run_config(
    args: argparse.Namespace,
    methods: list[str],
    *,
    gcro_executor_input_hashes: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "methods": methods,
        "model_id": args.model_id,
        "deterministic_seed": args.deterministic_seed,
        "self_consistency_seeds": list(args.self_consistency_seeds),
        "tot_seeds": list(args.tot_seeds),
        "max_output_tokens": args.max_output_tokens,
        "max_json_repairs": args.max_json_repairs,
        "retrieval_top_k": args.retrieval_top_k,
        "tot": {
            "depth": args.tot_depth,
            "samples_per_parent": args.tot_samples_per_parent,
            "beam_width": args.tot_beam_width,
            "generation_temperature": args.tot_generation_temperature,
            "evaluation_temperature": args.tot_evaluation_temperature,
            "document_scope": args.tot_document_scope,
            "maximum_http_requests": args.tot_maximum_http_requests,
        },
        "gateway_factory": args.gateway_factory or "gcro.models.user_adapter.UserModelAdapter",
        "batched_gateway_factory": args.batched_gateway_factory,
        "gcro_executor_factory": args.gcro_executor_factory,
        "gcro_executor_input_hashes": dict(gcro_executor_input_hashes),
        "official_adapter_config_path": (
            None if args.official_adapter_config is None else str(args.official_adapter_config)
        ),
        "retrieval_path": None if args.retrieval is None else str(args.retrieval),
    }


def _executor_input_hashes(executor: Any) -> dict[str, str]:
    raw = getattr(executor, "input_hashes", None)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping) or not all(
        isinstance(key, str)
        and key.strip()
        and isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
        for key, value in raw.items()
    ):
        raise ValueError(
            "GCRO executor input_hashes must map non-empty names to lowercase SHA-256 digests"
        )
    return dict(raw)


def _dependencies_from_args(
    args: argparse.Namespace,
) -> tuple[BaselineDependencies, dict[str, str]]:
    """Construct one worker-local dependency bundle and expose executor provenance."""

    gateway = _load_factory(
        args.gateway_factory,
        UserModelAdapter() if args.gateway_factory is None else None,
    )
    batched_gateway = _load_factory(args.batched_gateway_factory, None)
    gcro_executor = _load_factory(args.gcro_executor_factory, None)
    dependencies_kwargs: dict[str, Any] = {
        "gateway": gateway,
        "model_id": args.model_id,
        "batched_gateway": batched_gateway,
        "official_adapters": _official_adapters(args.official_adapter_config),
        "deterministic_seed": args.deterministic_seed,
        "max_output_tokens": args.max_output_tokens,
        "max_json_repairs": args.max_json_repairs,
        "tot_config": ToTConfig(
            depth=args.tot_depth,
            samples_per_parent=args.tot_samples_per_parent,
            beam_width=args.tot_beam_width,
            generation_temperature=args.tot_generation_temperature,
            evaluation_temperature=args.tot_evaluation_temperature,
            max_output_tokens=args.max_output_tokens,
            document_scope=args.tot_document_scope,
            maximum_http_requests=args.tot_maximum_http_requests,
        ),
    }
    if gcro_executor is not None:
        dependencies_kwargs["gcro_executor"] = gcro_executor
    return BaselineDependencies(**dependencies_kwargs), _executor_input_hashes(gcro_executor)


def _validate_parallel_official_workspace_flags(
    methods: list[str],
    dependencies: BaselineDependencies,
    *,
    workers: int,
) -> None:
    """Require the pinned workers' explicit per-request workspace root in parallel runs."""

    if workers == 1:
        return
    official_methods = [
        method
        for method in methods
        if method.startswith("graphrag_") or method.startswith("lightrag_")
    ]
    for method in official_methods:
        adapter = dependencies.official_adapters.get(method)
        if adapter is None:
            # The normal fail-closed unconfigured adapter will report the
            # missing method when its canonical unit executes.
            continue
        if not isinstance(adapter, ContractOfficialBaselineAdapter) or not isinstance(
            adapter.transport, SubprocessJSONTransport
        ):
            raise ValueError(
                f"Parallel official baseline {method} requires the isolated subprocess adapter"
            )
        command = adapter.transport.command
        roots: list[str] = []
        for index, part in enumerate(command):
            if part == "--workspace-root":
                if index + 1 >= len(command) or not command[index + 1].strip():
                    raise ValueError(f"{method} has an empty --workspace-root argument")
                roots.append(command[index + 1])
            elif part.startswith("--workspace-root="):
                roots.append(part.partition("=")[2])
        if len(roots) != 1 or not roots[0].strip():
            raise ValueError(
                f"Parallel official baseline {method} must declare exactly one "
                "--workspace-root; the worker creates method/question-keyed directories"
            )


def _checkpoint_path(directory: Path, identity: Mapping[str, Any]) -> Path:
    return directory / f"{stable_hash(identity)}.jsonl"


def _load_checkpoint(
    path: Path,
    *,
    checkpoint_config: Mapping[str, Any],
    identity: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    validate_artifact(path, expected_config=checkpoint_config)
    rows = list(iter_jsonl(path))
    if len(rows) != 1 or rows[0].get("identity") != dict(identity):
        raise ValueError(f"Malformed or misidentified baseline checkpoint: {path}")
    row = rows[0]
    result = row.get("result")
    usage = row.get("usage")
    candidates = row.get("candidates")
    if (
        not isinstance(result, dict)
        or not isinstance(usage, list)
        or not isinstance(candidates, list)
    ):
        raise ValueError(f"Malformed baseline checkpoint payload: {path}")
    if not all(isinstance(usage_row, dict) for usage_row in usage):
        raise ValueError(f"Malformed usage rows in checkpoint: {path}")
    if not all(isinstance(candidate, dict) for candidate in candidates):
        raise ValueError(f"Malformed candidate rows in checkpoint: {path}")
    result_metadata = result.get("metadata")
    if isinstance(result_metadata, dict) and result_metadata.get("artifact_backed") is True:
        method = str(result.get("method", ""))
        expected_component = {
            "gcro": "constraint_scoring_aggregation_component",
            "full_gcro": "constraint_scoring_aggregation_component",
            "graph_score_no_filter": "graph_scoring_aggregation_no_filter_component",
        }.get(method)
        if expected_component is None or len(usage) != 1:
            raise ValueError(
                f"Artifact-backed checkpoint lacks exactly one selection marker: {path}"
            )
        marker = usage[0]
        marker_metadata = marker.get("metadata")
        if (
            marker.get("stage") != expected_component
            or marker.get("calls") != 0
            or marker.get("requests") != 0
            or marker.get("completions") != 0
            or marker.get("input_tokens") != 0
            or marker.get("output_tokens") != 0
            or marker.get("latency_seconds") != 0.0
            or not isinstance(marker_metadata, dict)
            or marker_metadata.get("selection_wall_clock_measurement") != "fresh_artifact_replay"
        ):
            raise ValueError(f"Artifact-backed checkpoint has an invalid selection marker: {path}")
    return result, usage, candidates


def _sum_optional_trace_values(values: list[int | None]) -> int | None:
    if any(value is None for value in values):
        return None
    return sum(int(value) for value in values)


def _usage_rows(
    *,
    result: BaselineResult,
    item: BaselineInput,
    registry_method: str,
    replicate_id: str,
    selection_name: str,
    root_split: str,
) -> list[dict[str, Any]]:
    """Flatten true traces and retain separately measured zero-call replay wall time."""

    traces = tuple(result.usage.traces)
    if not traces:
        zero_total = (
            result.usage.requests == 0
            and result.usage.completions == 0
            and result.usage.input_tokens in {None, 0}
            and result.usage.output_tokens in {None, 0}
            and result.usage.latency_seconds == 0.0
        )
        if zero_total:
            if result.metadata.get("artifact_backed") is True:
                expected_component_by_method = {
                    "gcro": "constraint_scoring_aggregation_component",
                    "full_gcro": "constraint_scoring_aggregation_component",
                    "graph_score_no_filter": ("graph_scoring_aggregation_no_filter_component"),
                }
                expected_component = expected_component_by_method.get(result.method)
                if expected_component is None:
                    raise ValueError(
                        "Artifact-backed zero-call usage is supported only for full_gcro and "
                        "graph_score_no_filter"
                    )
                component = result.metadata.get("selection_wall_clock_component")
                wall_clock = result.metadata.get("selection_wall_clock_seconds")
                measurement = result.metadata.get("selection_wall_clock_measurement")
                if component != expected_component:
                    raise ValueError(
                        f"{result.method} artifact replay reported an unexpected selection "
                        f"component: {component!r} != {expected_component!r}"
                    )
                if (
                    isinstance(wall_clock, bool)
                    or not isinstance(wall_clock, (int, float))
                    or not math.isfinite(float(wall_clock))
                    or wall_clock < 0
                ):
                    raise ValueError(
                        f"{result.method} artifact replay lacks measured wall-clock time"
                    )
                if measurement != "fresh_artifact_replay":
                    raise ValueError(
                        f"{result.method} selection timing was not measured by a fresh replay"
                    )
                wall_clock_value = float(wall_clock)
                return [
                    {
                        "question_id": item.question_id,
                        "method": result.method,
                        "registry_method": registry_method,
                        "dataset": item.dataset,
                        "split": root_split,
                        "selection": selection_name,
                        "model_id": result.model_id,
                        "retriever": result.retriever,
                        "replicate_id": replicate_id,
                        "generation_seed": result.generation_seed,
                        "trace_index": 0,
                        "request_id": (f"fresh-artifact-replay:{result.method}:{item.question_id}"),
                        "stage": component,
                        "calls": 0,
                        "requests": 0,
                        "completions": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "latency_seconds": 0.0,
                        "component_wall_clock_seconds": wall_clock_value,
                        "cache_hit": False,
                        "pool_hash": result.pool_hash,
                        "evidence_hash": result.evidence_hash,
                        "ranked_evidence_hash": item.ranked_evidence_hash,
                        "question_pool_hash": item.question_pool_hash,
                        "metadata": {
                            "dataset": item.dataset,
                            "split": root_split,
                            "selection": selection_name,
                            "retriever": item.retriever,
                            "replicate_id": replicate_id,
                            "component_wall_clock_seconds": wall_clock_value,
                            "wall_clock_component": component,
                            "selection_wall_clock_measurement": ("fresh_artifact_replay"),
                            "artifact_backed": True,
                            "upstream_usage_must_be_composed": True,
                            "model_call_counts_are_zero": True,
                        },
                    }
                ]
            # A genuinely empty non-artifact method has no observed stage to record.
            return []
        raise ValueError(
            f"{result.method} has non-zero usage but no traces; the cost ledger cannot invent a "
            "total stage"
        )
    for trace_index, trace in enumerate(traces):
        if not isinstance(trace.request_id, str) or not trace.request_id.strip():
            raise ValueError(f"{result.method} usage trace {trace_index} has no request_id")
        if not isinstance(trace.stage, str) or not trace.stage.strip():
            raise ValueError(f"{result.method} usage trace {trace_index} has no real stage")
        if trace.requests < 0 or trace.completions < 0 or trace.latency_seconds < 0:
            raise ValueError(f"{result.method} usage trace {trace_index} has negative usage")
        for field_name in ("input_tokens", "output_tokens"):
            value = getattr(trace, field_name)
            if value is not None and value < 0:
                raise ValueError(
                    f"{result.method} usage trace {trace_index} has negative {field_name}"
                )

    reconstructed = {
        "requests": sum(trace.requests for trace in traces),
        "completions": sum(trace.completions for trace in traces),
        "input_tokens": _sum_optional_trace_values([trace.input_tokens for trace in traces]),
        "output_tokens": _sum_optional_trace_values([trace.output_tokens for trace in traces]),
    }
    expected = {
        "requests": result.usage.requests,
        "completions": result.usage.completions,
        "input_tokens": result.usage.input_tokens,
        "output_tokens": result.usage.output_tokens,
    }
    if reconstructed != expected:
        raise ValueError(
            f"{result.method} usage traces do not reconstruct the declared total: "
            f"traces={reconstructed}, total={expected}"
        )
    trace_latency = sum(trace.latency_seconds for trace in traces)
    if abs(trace_latency - result.usage.latency_seconds) > 1e-6:
        raise ValueError(
            f"{result.method} usage trace latency does not reconstruct the declared total"
        )

    rows: list[dict[str, Any]] = []
    for trace_index, trace in enumerate(traces):
        rows.append(
            {
                "question_id": item.question_id,
                "method": result.method,
                "registry_method": registry_method,
                "dataset": item.dataset,
                "split": root_split,
                "selection": selection_name,
                "model_id": result.model_id,
                "retriever": result.retriever,
                "replicate_id": replicate_id,
                "generation_seed": result.generation_seed,
                "trace_index": trace_index,
                "request_id": trace.request_id,
                "stage": trace.stage,
                "calls": trace.requests,
                "requests": trace.requests,
                "completions": trace.completions,
                "input_tokens": trace.input_tokens,
                "output_tokens": trace.output_tokens,
                "latency_seconds": trace.latency_seconds,
                "cache_hit": False,
                "pool_hash": result.pool_hash,
                "evidence_hash": result.evidence_hash,
                "ranked_evidence_hash": item.ranked_evidence_hash,
                "question_pool_hash": item.question_pool_hash,
                "metadata": {
                    **dict(trace.metadata),
                    "dataset": item.dataset,
                    "split": root_split,
                    "selection": selection_name,
                    "retriever": item.retriever,
                    "replicate_id": replicate_id,
                    "request_and_completion_counts_are_distinct": True,
                    "sampled_trajectory_count": result.metadata.get("sampled_trajectory_count"),
                },
            }
        )
    return rows


def _published_method(registry_method: str) -> str:
    """Map a construction registry name onto the frozen result-table label."""

    return "gcro" if registry_method == "full_gcro" else registry_method


def _execute_unit(
    unit: _BaselineUnit,
    dependencies: BaselineDependencies,
    *,
    model_id: str,
    selection_name: str,
    root_split: str,
) -> _BaselineUnitResult:
    """Execute and validate one isolated question/method/replicate unit."""

    baseline = build_baseline(
        unit.method,
        dependencies,
        generation_seed=unit.generation_seed,
    )
    method_started = time.perf_counter()
    result = baseline.run(unit.item)
    method_wall_clock_seconds = time.perf_counter() - method_started
    expected_method = _published_method(unit.method)
    if (
        result.question_id != unit.item.question_id
        or result.method != expected_method
        or result.model_id != model_id
        or result.retriever != unit.item.retriever
    ):
        raise ValueError(
            "Baseline result identity/context differs from its requested run: "
            f"question={result.question_id!r}, method={result.method!r}, "
            f"model={result.model_id!r}, retriever={result.retriever!r}"
        )
    result_row = {
        **result.to_dict(),
        "registry_method": unit.method,
        "dataset": unit.item.dataset,
        "split": root_split,
        "selection": selection_name,
        "replicate_id": unit.replicate_id,
        "ranked_evidence_hash": unit.item.ranked_evidence_hash,
    }
    usage_rows = _usage_rows(
        result=result,
        item=unit.item,
        registry_method=unit.method,
        replicate_id=unit.replicate_id,
        selection_name=selection_name,
        root_split=root_split,
    )
    if result.metadata.get("artifact_backed") is not True:
        component = "baseline_method_end_to_end"
        usage_rows.append(
            {
                "question_id": unit.item.question_id,
                "method": result.method,
                "registry_method": unit.method,
                "dataset": unit.item.dataset,
                "split": root_split,
                "selection": selection_name,
                "model_id": result.model_id,
                "retriever": result.retriever,
                "replicate_id": unit.replicate_id,
                "generation_seed": result.generation_seed,
                "trace_index": len(usage_rows),
                "request_id": (
                    f"method-wall-clock:{result.method}:{unit.replicate_id}:{unit.item.question_id}"
                ),
                "stage": component,
                "calls": 0,
                "requests": 0,
                "completions": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "latency_seconds": 0.0,
                "component_wall_clock_seconds": method_wall_clock_seconds,
                "cache_hit": False,
                "pool_hash": result.pool_hash,
                "evidence_hash": result.evidence_hash,
                "ranked_evidence_hash": unit.item.ranked_evidence_hash,
                "question_pool_hash": unit.item.question_pool_hash,
                "metadata": {
                    "dataset": unit.item.dataset,
                    "split": root_split,
                    "selection": selection_name,
                    "retriever": result.retriever,
                    "replicate_id": unit.replicate_id,
                    "component_wall_clock_seconds": method_wall_clock_seconds,
                    "wall_clock_component": component,
                    "wall_clock_measurement": "fresh_method_execution",
                    "includes_provider_queue_and_method_overhead": True,
                    "model_call_counts_are_zero": True,
                },
            }
        )
    candidate_rows: list[dict[str, Any]] = []
    for candidate in result.candidates:
        if candidate.candidate_index is None:
            raise ValueError(
                f"{result.method} returned candidate {candidate.candidate_id!r} "
                "without candidate_index; flat diversity rows require stable identity"
            )
        candidate_rows.append(
            {
                "question_id": unit.item.question_id,
                "dataset": unit.item.dataset,
                "split": root_split,
                "selection": selection_name,
                "method": result.method,
                "registry_method": unit.method,
                "model_id": result.model_id,
                "retriever": result.retriever,
                "replicate_id": unit.replicate_id,
                "generation_seed": result.generation_seed,
                "candidate_id": candidate.candidate_id,
                "candidate_index": candidate.candidate_index,
                "generation_round": candidate.generation_round,
                "strategy": candidate.strategy,
                "parent_id": candidate.parent_id,
                "answer": candidate.answer,
                "normalized_answer": candidate.normalized_answer,
                "raw_text": candidate.raw_text,
                "pool_hash": result.pool_hash,
                "question_pool_hash": unit.item.question_pool_hash,
                "evidence_hash": result.evidence_hash,
                "ranked_evidence_hash": unit.item.ranked_evidence_hash,
                "selected": candidate.candidate_id in result.selected_candidate_ids,
                "metadata": {
                    **dict(candidate.metadata),
                    "dataset": unit.item.dataset,
                    "split": root_split,
                    "selection": selection_name,
                    "retriever": result.retriever,
                    "replicate_id": unit.replicate_id,
                },
            }
        )
    return _BaselineUnitResult(
        unit=unit,
        result_row=result_row,
        usage_rows=usage_rows,
        candidate_rows=candidate_rows,
        reused_checkpoint=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run gold-free baselines; model transports remain user-supplied."
    )
    parser.add_argument("--input", type=Path, required=True, help="Prepared question JSONL")
    parser.add_argument(
        "--selection-ids",
        type=Path,
        required=True,
        help="Published ID selection matched exactly and in order by --input.",
    )
    parser.add_argument(
        "--retrieval",
        type=Path,
        help="Canonical one-hit-per-row retrieval JSONL, joined strictly by question_id",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--usage-output",
        type=Path,
        help="Flat cost ledger; defaults to <output-stem>.usage.jsonl",
    )
    parser.add_argument(
        "--candidates-output",
        type=Path,
        help="Flat candidate ledger; defaults to <output-stem>.candidates.jsonl",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Optional atomic question/method/replicate checkpoints for long runs",
    )
    parser.add_argument(
        "--resume-checkpoints",
        action="store_true",
        help="Reuse validated completed units from --checkpoint-dir",
    )
    parser.add_argument(
        "--method",
        action="append",
        required=True,
        help=f"Repeat as needed. Canonical methods: {', '.join(CANONICAL_METHODS)}",
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--gateway-factory", help="module.path:zero_arg_factory")
    parser.add_argument(
        "--batched-gateway-factory",
        help="Native-n gateway factory required for strict five-request ToT",
    )
    parser.add_argument("--gcro-executor-factory", help="module.path:zero_arg_factory")
    parser.add_argument(
        "--official-adapter-config",
        type=Path,
        help="JSON mapping graph baseline names to argv-list subprocess commands",
    )
    parser.add_argument("--deterministic-seed", type=int, default=42)
    parser.add_argument("--self-consistency-seeds", type=_parse_seeds, default=(42, 43, 44))
    parser.add_argument(
        "--tot-seeds",
        type=_parse_seeds,
        default=(42, 43, 44),
        help="Exactly three generation seeds for each stochastic ToT method",
    )
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument(
        "--max-json-repairs",
        type=int,
        default=1,
        help="Shared no-graph/GCRO candidate JSON repair cap",
    )
    parser.add_argument("--retrieval-top-k", type=int, default=5)
    parser.add_argument("--tot-depth", type=int, default=2)
    parser.add_argument("--tot-samples-per-parent", type=int, default=3)
    parser.add_argument("--tot-beam-width", type=int, default=2)
    parser.add_argument("--tot-generation-temperature", type=float, default=0.7)
    parser.add_argument("--tot-evaluation-temperature", type=float, default=0.0)
    parser.add_argument("--tot-document-scope", choices=("evidence", "pool"), default="evidence")
    parser.add_argument("--tot-maximum-http-requests", type=int)
    parser.add_argument(
        "--workers",
        type=positive_worker_count,
        default=1,
        help=(
            "Concurrent question/method/replicate units (default: 1). Dependencies are "
            "worker-local and this scheduling-only option is excluded from scientific hashes."
        ),
    )
    args = parser.parse_args()

    if args.max_output_tokens <= 0:
        raise ValueError("--max-output-tokens must be positive")
    if args.max_json_repairs < 0:
        raise ValueError("--max-json-repairs cannot be negative")
    if args.retrieval_top_k <= 0:
        raise ValueError("--retrieval-top-k must be positive")
    usage_output = args.usage_output or _default_usage_path(args.output)
    candidates_output = args.candidates_output or _default_candidates_path(args.output)
    output_paths = [args.output.resolve(), usage_output.resolve(), candidates_output.resolve()]
    if len(set(output_paths)) != len(output_paths):
        raise ValueError("Main, usage, and candidate output paths must all differ")
    if args.resume_checkpoints and args.checkpoint_dir is None:
        raise ValueError("--resume-checkpoints requires --checkpoint-dir")
    if args.checkpoint_dir is not None:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        existing_checkpoints = list(args.checkpoint_dir.glob("*.jsonl"))
        if existing_checkpoints and not args.resume_checkpoints:
            raise ValueError(
                "Checkpoint directory already contains units; pass --resume-checkpoints or use "
                "a fresh directory"
            )
    methods = _unique_methods(args.method)
    prototype_dependencies, gcro_executor_input_hashes = _dependencies_from_args(args)
    _validate_parallel_official_workspace_flags(
        methods,
        prototype_dependencies,
        workers=args.workers,
    )

    input_manifest = validate_artifact(args.input)
    if input_manifest.stage not in {"prepare_dataset", "materialize_selection"}:
        raise ValueError(f"Unexpected baseline input artifact stage: {input_manifest.stage}")
    selection = load_id_selection(args.selection_ids)
    selection_artifact_sha256 = file_sha256(args.selection_ids)
    selection_input_key = (
        "ids" if input_manifest.stage == "materialize_selection" else "id_selection"
    )
    if input_manifest.input_hashes.get(selection_input_key) != selection_artifact_sha256:
        raise ValueError("Baseline input manifest is not bound to --selection-ids")
    if args.retrieval is not None:
        retrieval_manifest = validate_artifact(args.retrieval)
    else:
        retrieval_manifest = None
    input_rows = list(iter_jsonl(args.input))
    if not input_rows:
        raise ValueError("Baseline input contains no questions")
    input_question_ids = [str(row.get("question_id", "")) for row in input_rows]
    if any(not question_id for question_id in input_question_ids):
        raise ValueError("Every input row requires question_id")
    if len(input_question_ids) != len(set(input_question_ids)):
        raise ValueError("Baseline input contains duplicate question IDs")
    if input_question_ids != selection.question_ids:
        raise ValueError("Baseline input must preserve the exact published selection order")
    if any(
        str(row.get("dataset", "")) != selection.dataset
        or str(row.get("split", "")) != selection.root_split
        for row in input_rows
    ):
        raise ValueError("Baseline input dataset/split does not match the published selection")
    retrieval_by_question = (
        group_retrieval_hits(
            iter_jsonl(args.retrieval),
            maximum_hits_per_question=args.retrieval_top_k,
        )
        if args.retrieval is not None
        else None
    )
    if retrieval_by_question is not None:
        missing = sorted(set(input_question_ids) - set(retrieval_by_question))
        extra = sorted(set(retrieval_by_question) - set(input_question_ids))
        if missing or extra:
            raise ValueError(
                "Prepared/retrieval question-ID sets differ: "
                f"missing_retrieval={missing[:5]}, extra_retrieval={extra[:5]}"
            )
        observed_retrievers = {evidence.retriever for evidence in retrieval_by_question.values()}
        if len(observed_retrievers) != 1:
            raise ValueError("Baseline retrieval artifact mixes retriever contexts")
        expected_retrieval_stage = f"retrieval_{next(iter(observed_retrievers))}"
        if retrieval_manifest is None or retrieval_manifest.stage != expected_retrieval_stage:
            raise ValueError(
                "Baseline retrieval manifest stage does not match its row-level retriever"
            )
        if retrieval_manifest.input_hashes.get("id_selection") != selection_artifact_sha256:
            raise ValueError("Baseline retrieval manifest is not bound to --selection-ids")

    run_config = _run_config(
        args,
        methods,
        gcro_executor_input_hashes=gcro_executor_input_hashes,
    )
    run_config.update(
        {
            "dataset": selection.dataset,
            "selection": selection.name,
            "root_split": selection.root_split,
            "selection_ids_sha256": stable_hash(selection.question_ids),
        }
    )
    input_hashes = {
        "questions": file_sha256(args.input),
        "selection_ids": file_sha256(args.selection_ids),
    }
    if args.retrieval is not None:
        input_hashes["retrieval"] = file_sha256(args.retrieval)
    if args.official_adapter_config is not None:
        input_hashes["official_adapter_config"] = file_sha256(args.official_adapter_config)
    input_hashes.update(
        {f"gcro_executor_{name}": digest for name, digest in gcro_executor_input_hashes.items()}
    )
    checkpoint_config = {"run_config": run_config, "input_hashes": input_hashes}

    units: list[_BaselineUnit] = []
    official_workspace_identities: set[tuple[str, str]] = set()
    for input_row in input_rows:
        question_id = str(input_row["question_id"])
        item = project_baseline_input(
            input_row,
            evidence_override=(
                None
                if retrieval_by_question is None
                else retrieval_by_question[question_id].documents
            ),
            retriever_override=(
                None
                if retrieval_by_question is None
                else retrieval_by_question[question_id].retriever
            ),
        )
        for method in methods:
            seeds: tuple[int | None, ...] = (
                tuple(args.self_consistency_seeds)
                if method == "self_consistency"
                else (
                    tuple(args.tot_seeds)
                    if method in {"tot_official_structure", "tot_5_request"}
                    else (None,)
                )
            )
            for generation_seed in seeds:
                replicate_id = (
                    "deterministic"
                    if generation_seed is None
                    else f"generation_seed_{generation_seed}"
                )
                checkpoint_identity = {
                    "question_id": item.question_id,
                    "method": method,
                    "replicate_id": replicate_id,
                    "generation_seed": generation_seed,
                }
                checkpoint_path = (
                    None
                    if args.checkpoint_dir is None
                    else _checkpoint_path(args.checkpoint_dir, checkpoint_identity)
                )
                unit = _BaselineUnit(
                    item=item,
                    method=method,
                    generation_seed=generation_seed,
                    replicate_id=replicate_id,
                    checkpoint_identity=checkpoint_identity,
                    checkpoint_path=checkpoint_path,
                )
                units.append(unit)
                if method.startswith("graphrag_") or method.startswith("lightrag_"):
                    documents = (
                        item.pool_documents
                        if method.endswith("_adapted")
                        else item.evidence_documents
                    )
                    workspace_identity = (
                        method,
                        item.isolated_workspace_key(documents, namespace=method),
                    )
                    if workspace_identity in official_workspace_identities:
                        raise ValueError(
                            "Official baseline units would share a per-question workspace: "
                            f"{workspace_identity}"
                        )
                    official_workspace_identities.add(workspace_identity)

    checkpoint_paths = [unit.checkpoint_path for unit in units if unit.checkpoint_path is not None]
    if len(checkpoint_paths) != len(set(checkpoint_paths)):
        raise ValueError("Baseline checkpoint paths collide across canonical units")

    worker_state = threading.local()
    dependency_lock = threading.Lock()
    prototype_pool = [prototype_dependencies]
    claimed_component_ids: set[tuple[str, int]] = set()

    def dependencies_for_worker() -> BaselineDependencies:
        existing = getattr(worker_state, "dependencies", None)
        if existing is not None:
            return existing
        with dependency_lock:
            dependencies = prototype_pool.pop() if prototype_pool else None
        if dependencies is None:
            dependencies, observed_hashes = _dependencies_from_args(args)
            if observed_hashes != gcro_executor_input_hashes:
                raise ValueError(
                    "Worker-local GCRO executor provenance differs from the frozen run"
                )
        components: list[tuple[str, object]] = [("gateway", dependencies.gateway)]
        if dependencies.batched_gateway is not None:
            components.append(("batched_gateway", dependencies.batched_gateway))
        if args.gcro_executor_factory is not None:
            components.append(("gcro_executor", dependencies.gcro_executor))
        components.extend(
            (f"official_adapter:{method}", adapter)
            for method, adapter in dependencies.official_adapters.items()
        )
        with dependency_lock:
            reused = [
                label
                for label, component in components
                if (label, id(component)) in claimed_component_ids
            ]
            if reused:
                raise ValueError(
                    "A dependency factory returned an object already owned by another "
                    f"baseline worker: {sorted(reused)}"
                )
            claimed_component_ids.update((label, id(component)) for label, component in components)
        worker_state.dependencies = dependencies
        return dependencies

    def execute_or_load(unit: _BaselineUnit) -> _BaselineUnitResult:
        if (
            args.resume_checkpoints
            and unit.checkpoint_path is not None
            and unit.checkpoint_path.exists()
        ):
            result_row, usage_rows, candidate_rows = _load_checkpoint(
                unit.checkpoint_path,
                checkpoint_config=checkpoint_config,
                identity=unit.checkpoint_identity,
            )
            return _BaselineUnitResult(
                unit=unit,
                result_row=result_row,
                usage_rows=usage_rows,
                candidate_rows=candidate_rows,
                reused_checkpoint=True,
            )
        return _execute_unit(
            unit,
            dependencies_for_worker(),
            model_id=args.model_id,
            selection_name=selection.name,
            root_split=selection.root_split,
        )

    execution_metadata = parallelism_metadata(
        args.workers,
        parallel_unit="question_method_replicate",
        checkpoint_commit_order="frozen_question_method_replicate",
    )
    records: list[dict[str, Any]] = []
    usage_records: list[dict[str, Any]] = []
    candidate_records: list[dict[str, Any]] = []
    reused_checkpoints = 0
    processed_units = 0
    for unit_result in ordered_parallel_map(
        execute_or_load,
        units,
        workers=args.workers,
        thread_name_prefix="gcro-baselines",
    ):
        records.append(unit_result.result_row)
        usage_records.extend(unit_result.usage_rows)
        candidate_records.extend(unit_result.candidate_rows)
        if unit_result.reused_checkpoint:
            reused_checkpoints += 1
            continue
        processed_units += 1
        if unit_result.unit.checkpoint_path is not None:
            write_artifact(
                unit_result.unit.checkpoint_path,
                [
                    {
                        "identity": dict(unit_result.unit.checkpoint_identity),
                        "result": unit_result.result_row,
                        "usage": unit_result.usage_rows,
                        "candidates": unit_result.candidate_rows,
                    }
                ],
                stage="run_baselines_checkpoint",
                config=checkpoint_config,
                input_hashes=input_hashes,
                metadata={
                    "atomic_unit": "question_method_replicate",
                    **execution_metadata,
                },
            )
    result_identities = [
        (row["question_id"], row["method"], row["replicate_id"]) for row in records
    ]
    if len(result_identities) != len(set(result_identities)):
        raise ValueError("Baseline result identities collide across methods or stochastic seeds")
    candidate_identities = [
        (
            row["question_id"],
            row["method"],
            row["replicate_id"],
            row["generation_round"],
            row["candidate_index"],
            row["candidate_id"],
        )
        for row in candidate_records
    ]
    if len(candidate_identities) != len(set(candidate_identities)):
        raise ValueError("Flat candidate identities collide across methods or stochastic seeds")
    usage_identities = [
        (
            row["question_id"],
            row["method"],
            row["replicate_id"],
            row["trace_index"],
            row["request_id"],
            row["stage"],
        )
        for row in usage_records
    ]
    if len(usage_identities) != len(set(usage_identities)):
        raise ValueError("Flat usage trace identities collide across methods or stochastic seeds")
    record_retrievers = {str(row["retriever"]) for row in records}
    if len(record_retrievers) != 1 or not next(iter(record_retrievers)).strip():
        raise ValueError(f"Baseline run mixes retriever contexts: {sorted(record_retrievers)}")
    run_retriever = next(iter(record_retrievers))
    artifact_backed_methods = sorted(
        {
            str(row["method"])
            for row in records
            if isinstance(row.get("metadata"), dict)
            and row["metadata"].get("artifact_backed") is True
        }
    )
    external_cost_components = (
        ["shared_bge_embedding_and_reranking"] if run_retriever == "bge_rerank" else []
    )
    results_manifest = write_artifact(
        args.output,
        records,
        stage="run_baselines",
        config=run_config,
        input_hashes=input_hashes,
        metadata={
            "gold_free_projection": True,
            "record_count": len(records),
            "dataset": selection.dataset,
            "selection": selection.name,
            "root_split": selection.root_split,
            "model_id": args.model_id,
            "retriever": run_retriever,
            "question_ids_hash": stable_hash(selection.question_ids),
            "canonical_unit_count": len(units),
            "processed_this_invocation": processed_units,
            "reused_checkpoints": reused_checkpoints,
            **execution_metadata,
        },
    )
    for usage_row in usage_records:
        usage_row["generation_source_sha256"] = results_manifest.output_sha256
        usage_row["generation_source_stage"] = "run_baselines"
        usage_metadata = usage_row.get("metadata")
        if not isinstance(usage_metadata, dict):
            raise ValueError("Baseline usage row metadata must be an object")
        usage_metadata["generation_source_sha256"] = results_manifest.output_sha256
        usage_metadata["generation_source_stage"] = "run_baselines"
    write_artifact(
        usage_output,
        usage_records,
        stage="run_baselines_usage_ledger",
        config=run_config,
        input_hashes={
            **input_hashes,
            "baseline_results": file_sha256(args.output),
            "generation_source": results_manifest.output_sha256,
        },
        metadata={
            "ledger_granularity": "question_method_replicate_trace",
            "calls_field_definition": "physical_requests",
            "preserves_completion_count": True,
            "synthetic_total_rows": False,
            "record_count": len(usage_records),
            "dataset": selection.dataset,
            "selection": selection.name,
            "root_split": selection.root_split,
            "model_id": args.model_id,
            "retriever": run_retriever,
            "question_ids_hash": stable_hash(selection.question_ids),
            "baseline_results_sha256": results_manifest.output_sha256,
            "generation_source_sha256": results_manifest.output_sha256,
            "artifact_backed_methods_requiring_composition": artifact_backed_methods,
            "external_cost_components_requiring_composition": external_cost_components,
            "complete_system_cost_ledger": not (
                artifact_backed_methods or external_cost_components
            ),
            "canonical_unit_count": len(units),
            "processed_this_invocation": processed_units,
            "reused_checkpoints": reused_checkpoints,
            **execution_metadata,
        },
    )
    write_artifact(
        candidates_output,
        candidate_records,
        stage="run_baselines_candidates",
        config=run_config,
        input_hashes=input_hashes,
        metadata={
            "ledger_granularity": "question_method_replicate_candidate",
            "candidate_identity": [
                "question_id",
                "method",
                "replicate_id",
                "generation_round",
                "candidate_index",
                "candidate_id",
            ],
            "record_count": len(candidate_records),
            "dataset": selection.dataset,
            "selection": selection.name,
            "root_split": selection.root_split,
            "model_id": args.model_id,
            "retriever": run_retriever,
            "question_ids_hash": stable_hash(selection.question_ids),
            "canonical_unit_count": len(units),
            "processed_this_invocation": processed_units,
            "reused_checkpoints": reused_checkpoints,
            **execution_metadata,
        },
    )


if __name__ == "__main__":
    main()
