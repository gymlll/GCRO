#!/usr/bin/env python3
"""Cross-validate the four synthetic official-worker smoke records."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

METHODS = {
    "graphrag_adapted": {
        "family": "graphrag",
        "setting": "adapted",
        "ids": ["smoke-france", "smoke-germany"],
        "query_key": "query_method",
        "query_value": "global",
        "index_api": "graphrag.api.build_index",
        "query_api": "graphrag.api.global_search",
    },
    "graphrag_controlled": {
        "family": "graphrag",
        "setting": "controlled",
        "ids": ["smoke-france"],
        "query_key": "query_method",
        "query_value": "global",
        "index_api": "graphrag.api.build_index",
        "query_api": "graphrag.api.global_search",
    },
    "lightrag_adapted": {
        "family": "lightrag",
        "setting": "adapted",
        "ids": ["smoke-france", "smoke-germany"],
        "query_key": "query_mode",
        "query_value": "mix",
        "index_api": "LightRAG.ainsert",
        "query_api": "LightRAG.aquery_llm (the complete API underlying aquery)",
    },
    "lightrag_controlled": {
        "family": "lightrag",
        "setting": "controlled",
        "ids": ["smoke-france"],
        "query_key": "query_mode",
        "query_value": "mix",
        "index_api": "LightRAG.ainsert",
        "query_api": "LightRAG.aquery_llm (the complete API underlying aquery)",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected JSON object: {path}")
    return value


def _workspace_roots(adapter_config: dict[str, Any]) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    for method, expected in METHODS.items():
        spec = adapter_config.get(method)
        if not isinstance(spec, dict) or not isinstance(spec.get("command"), list):
            raise RuntimeError(f"Adapter config lacks command for {method}")
        command = spec["command"]
        try:
            root = Path(command[command.index("--workspace-root") + 1]).resolve()
        except (ValueError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Adapter command lacks workspace root for {method}") from exc
        family = str(expected["family"])
        if roots.setdefault(family, root) != root:
            raise RuntimeError(f"{family} methods do not share their declared family root")
    return roots


def _validate_usage(method: str, usage: dict[str, Any]) -> None:
    traces = usage.get("traces")
    if not isinstance(traces, list) or [row.get("stage") for row in traces] != [
        "official_indexing",
        "official_online_query",
    ]:
        raise RuntimeError(f"{method} has invalid phase traces")
    for field in ("requests", "completions", "input_tokens", "output_tokens"):
        values = [row.get(field) for row in traces]
        if not all(isinstance(value, int) and value >= 0 for value in values):
            raise RuntimeError(f"{method} has invalid measured {field}")
        if usage.get(field) != sum(values):
            raise RuntimeError(f"{method} total {field} does not equal phase sum")
    if usage["requests"] != usage["completions"]:
        raise RuntimeError(f"{method} has an incomplete provider response")
    if not all(row["requests"] > 0 for row in traces):
        raise RuntimeError(f"{method} has an unexercised official phase")
    latency_sum = sum(float(row["latency_seconds"]) for row in traces)
    if abs(float(usage["latency_seconds"]) - latency_sum) > 1e-9:
        raise RuntimeError(f"{method} total latency does not equal phase sum")
    for row in traces:
        metadata = row.get("metadata")
        if not isinstance(metadata, dict) or metadata.get("latency_semantics") != (
            "summed_provider_response_elapsed_seconds"
        ):
            raise RuntimeError(f"{method} changed provider-latency semantics")
        phase_wall_clock = metadata.get("official_phase_wall_clock_seconds")
        if (
            isinstance(phase_wall_clock, bool)
            or not isinstance(phase_wall_clock, (int, float))
            or phase_wall_clock < 0
        ):
            raise RuntimeError(f"{method} omitted phase wall-clock audit evidence")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--adapter-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    results_dir = args.results_dir.expanduser().resolve()
    adapter_path = args.adapter_config.expanduser().resolve()
    adapter_hash = _sha256(adapter_path)
    adapter_config = _read_object(adapter_path)
    roots = _workspace_roots(adapter_config)
    workspaces: set[Path] = set()
    summaries: dict[str, Any] = {}
    pool_hashes: set[str] = set()

    for method, expected in METHODS.items():
        path = results_dir / f"{method}.json"
        record = _read_object(path)
        if record.get("kind") != "synthetic_non_experimental_official_worker_smoke":
            raise RuntimeError(f"{method} record is not marked non-experimental smoke")
        if record.get("adapter_config_sha256") != adapter_hash:
            raise RuntimeError(f"{method} adapter hash mismatch")
        result = record.get("result")
        if not isinstance(result, dict):
            raise RuntimeError(f"{method} result is not an object")
        metadata = result.get("metadata")
        usage = result.get("usage")
        evidence = record.get("workspace_evidence")
        if not all(isinstance(value, dict) for value in (metadata, usage, evidence)):
            raise RuntimeError(f"{method} omitted metadata, usage, or evidence")
        if result.get("method") != method or result.get("model_id") != "llama3-8b-instruct":
            raise RuntimeError(f"{method} changed method/model identity")
        if str(result.get("answer", "")).casefold() != "paris":
            raise RuntimeError(f"{method} failed the exact fabricated short answer")
        metadata = result.get("metadata", {})
        if metadata.get("answer_format_protocol") != "native_query_short_answer_json_v1":
            raise RuntimeError(f"{method} omitted the short-answer adaptation protocol")
        budgets = metadata.get("provider_chat_budgets", [])
        final_budgets = [row for row in budgets if row.get("stage") == "final_answer"]
        if len(final_budgets) != 1 or final_budgets[0].get("max_output_tokens") != 256:
            raise RuntimeError(f"{method} final answer did not retain the common 256-token cap")
        if any(
            row.get("max_output_tokens") != 4096
            for row in budgets
            if row.get("stage") != "final_answer"
        ):
            raise RuntimeError(f"{method} native intermediate budget differs from 4096")
        expected_ids = expected["ids"]
        if metadata.get("indexed_document_ids") != expected_ids:
            raise RuntimeError(f"{method} indexed the wrong scope")
        if metadata.get("setting") != expected["setting"]:
            raise RuntimeError(f"{method} changed setting")
        if metadata.get(expected["query_key"]) != expected["query_value"]:
            raise RuntimeError(f"{method} changed native query mode")
        if metadata.get("official_index_api") != expected["index_api"]:
            raise RuntimeError(f"{method} changed official index API")
        if metadata.get("official_query_api") != expected["query_api"]:
            raise RuntimeError(f"{method} changed official query API")
        if not set(metadata.get("used_document_ids", [])) <= set(expected_ids):
            raise RuntimeError(f"{method} has out-of-scope native provenance")
        workspace = Path(str(metadata.get("workspace", ""))).resolve()
        family_root = roots[str(expected["family"])]
        if not workspace.is_relative_to(family_root) or workspace in workspaces:
            raise RuntimeError(f"{method} workspace is not uniquely isolated")
        workspaces.add(workspace)
        for label in ("request", "runtime"):
            manifest_path = Path(str(evidence.get(f"{label}_manifest_path", ""))).resolve()
            if not manifest_path.is_file() or not manifest_path.is_relative_to(workspace):
                raise RuntimeError(f"{method} has invalid {label} manifest path")
            if _sha256(manifest_path) != evidence.get(f"{label}_manifest_sha256"):
                raise RuntimeError(f"{method} {label} manifest hash mismatch")
            if _read_object(manifest_path) != evidence.get(f"{label}_manifest"):
                raise RuntimeError(f"{method} embedded {label} manifest differs from disk")
        runtime_manifest = evidence["runtime_manifest"]
        if (
            runtime_manifest.get("model_id") != "llama3-8b-instruct"
            or runtime_manifest.get("provider_max_output_tokens") != 256
            or runtime_manifest.get("provider_retry_attempts") != 0
        ):
            raise RuntimeError(f"{method} changed frozen provider identity/budget")
        _validate_usage(method, usage)
        pool_hashes.add(str(result.get("pool_hash")))
        summaries[method] = {
            "result_path": str(path),
            "result_sha256": _sha256(path),
            "workspace": str(workspace),
            "indexed_document_ids": expected_ids,
            "used_document_ids": metadata.get("used_document_ids"),
            "answer": result.get("answer"),
            "model_id": result.get("model_id"),
            "native_query": expected["query_value"],
            "requests": usage["requests"],
            "completions": usage["completions"],
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "latency_seconds": usage["latency_seconds"],
            "phase_usage": [
                {
                    key: trace[key]
                    for key in (
                        "stage",
                        "requests",
                        "completions",
                        "input_tokens",
                        "output_tokens",
                        "latency_seconds",
                    )
                }
                for trace in usage["traces"]
            ],
        }

    if len(pool_hashes) != 1:
        raise RuntimeError("The four methods did not receive the same synthetic question pool")
    if len(workspaces) != len(METHODS):
        raise RuntimeError("The four method workspaces are not unique")
    summary = {
        "kind": "synthetic_non_experimental_official_worker_smoke_validation",
        "status": "passed",
        "adapter_config": str(adapter_path),
        "adapter_config_sha256": adapter_hash,
        "common_pool_sha256": next(iter(pool_hashes)),
        "checks": {
            "all_answers_contain_expected_paris": True,
            "all_model_ids_exact": True,
            "all_phase_usage_reconstructs_totals": True,
            "all_provider_requests_completed": True,
            "all_workspace_manifest_hashes_match": True,
            "four_unique_workspaces": True,
            "graphrag_native_query": "global",
            "lightrag_native_query": "mix",
            "adapted_document_count": 2,
            "controlled_document_count": 1,
            "formal_benchmark_rows_used": 0,
        },
        "methods": summaries,
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
