#!/usr/bin/env python3
"""Run one fabricated end-to-end item through a pinned official graph worker.

The diagnostic exercises the same ContractOfficialBaselineAdapter, one-shot worker,
author indexing API, and author query API used by formal runs. It uses no benchmark
row or gold annotation and writes to a dedicated smoke workspace/output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from gcro.baselines import (
    AuthorReleasedGraphBaseline,
    BaselineDocument,
    BaselineInput,
    ContractOfficialBaselineAdapter,
    SubprocessJSONTransport,
)
from gcro.io import file_sha256

METHODS = {
    "graphrag_adapted": ("graphrag", "adapted"),
    "graphrag_controlled": ("graphrag", "controlled"),
    "lightrag_adapted": ("lightrag", "adapted"),
    "lightrag_controlled": ("lightrag", "controlled"),
}


def _adapter(config_path: Path, method: str) -> ContractOfficialBaselineAdapter:
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict) or not isinstance(config.get(method), dict):
        raise ValueError(f"Adapter config has no object for {method}")
    spec = config[method]
    command = spec.get("command")
    environment = spec.get("environment")
    timeout = spec.get("timeout_seconds")
    if (
        not isinstance(command, list)
        or not command
        or not all(isinstance(value, str) and value for value in command)
    ):
        raise ValueError(f"Invalid command for {method}")
    if not isinstance(environment, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in environment.items()
    ):
        raise ValueError(f"Invalid environment for {method}")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError(f"Invalid timeout for {method}")
    return ContractOfficialBaselineAdapter(
        SubprocessJSONTransport(
            command=tuple(command),
            timeout_seconds=float(timeout),
            environment=environment,
        )
    )


def _item(case: str = "capital_france") -> BaselineInput:
    if case == "bridge_minimal_empty":
        document = BaselineDocument(
            document_id="smoke-bridge",
            title="Willow Bridge",
            text="The Willow Bridge opened in 1994. It crosses the Cedar River.",
            rank=1,
        )
        return BaselineInput(
            question_id="official-worker-smoke-minimal-bridge",
            question="In what year did the Willow Bridge open?",
            pool_documents=(document,),
            evidence_documents=(document,),
            dataset="synthetic_smoke_only",
            retriever="fixed_smoke_rank",
        )
    if case == "bridge_year":
        relevant = BaselineDocument(
            document_id="smoke-bridge",
            title="Willow Bridge",
            text=(
                "The Willow Bridge opened in 1994. Willow Bridge is located in Cedar City. "
                "Cedar City is a city in Canada. The bridge crosses the Cedar River."
            ),
            rank=1,
        )
        distractor = BaselineDocument(
            document_id="smoke-park",
            title="Oak Park",
            text="Oak Park opened in 2008. The park is in Pine City.",
            rank=2,
        )
        return BaselineInput(
            question_id="official-worker-smoke-bridge-year",
            question="In what year did the Willow Bridge open?",
            pool_documents=(relevant, distractor),
            evidence_documents=(relevant,),
            dataset="synthetic_smoke_only",
            retriever="fixed_smoke_rank",
        )
    relevant = BaselineDocument(
        document_id="smoke-france",
        title="France",
        text="Paris is the capital city of France. The city stands on the River Seine.",
        rank=1,
    )
    distractor = BaselineDocument(
        document_id="smoke-germany",
        title="Germany",
        text="Berlin is the capital city of Germany.",
        rank=2,
    )
    return BaselineInput(
        question_id="official-worker-smoke-capital-france",
        question="What is the capital city of France?",
        pool_documents=(relevant, distractor),
        evidence_documents=(relevant,),
        dataset="synthetic_smoke_only",
        retriever="fixed_smoke_rank",
    )


def _validate_result(method: str, result: Any, case: str = "capital_france") -> None:
    family, setting = METHODS[method]
    item = _item(case)
    documents = item.pool_documents if setting == "adapted" else item.evidence_documents
    expected_ids = [document.document_id for document in documents]
    if result.method != method or result.model_id != "llama3-8b-instruct":
        raise RuntimeError("Official result changed method/model identity")
    expected_answer = "paris" if case == "capital_france" else "1994"
    native_abstention = (
        result.metadata.get("native_no_answer") is True
        or result.metadata.get("method_failure") is True
    )
    if result.answer.casefold() != expected_answer and not (
        case != "capital_france" and native_abstention and result.answer == "unknown"
    ):
        raise RuntimeError(f"{method} did not return exactly the short answer {expected_answer}")
    raw = result.metadata.get("native_raw_response")
    if not isinstance(raw, str) or not result.candidates or result.candidates[0].raw_text != raw:
        raise RuntimeError(f"{method} omitted the complete native final response")
    if result.metadata.get("answer_format_protocol") != "native_query_short_answer_json_v1":
        raise RuntimeError(f"{method} did not record the frozen short-answer format")
    if result.metadata.get("indexed_document_ids") != expected_ids:
        raise RuntimeError(
            f"{method} indexed the wrong document scope: "
            f"{result.metadata.get('indexed_document_ids')}"
        )
    if not set(result.metadata.get("used_document_ids", [])) <= set(expected_ids):
        raise RuntimeError(f"{method} returned out-of-scope provenance")
    if result.metadata.get("setting") != setting:
        raise RuntimeError(f"{method} changed its setting")
    if family == "graphrag" and result.metadata.get("query_method") != "global":
        raise RuntimeError("GraphRAG smoke did not use global_search")
    if family == "lightrag" and result.metadata.get("query_mode") != "mix":
        raise RuntimeError("LightRAG smoke did not use mix mode")
    if result.metadata.get("native_graph_construction_used") is False:
        raise RuntimeError(f"{method} disabled native graph construction")
    traces = result.usage.traces
    if [trace.stage for trace in traces] != [
        "official_indexing",
        "official_online_query",
    ]:
        raise RuntimeError(f"{method} returned the wrong phase trace order")
    for trace in traces:
        skipped_query = (
            result.metadata.get("method_failure") is True and trace.stage == "official_online_query"
        )
        if not skipped_query and (trace.requests < 1 or trace.completions < 1):
            raise RuntimeError(f"{method} has an unmeasured provider phase")
        if trace.input_tokens is None or trace.output_tokens is None:
            raise RuntimeError(f"{method} omitted service token usage")
        if trace.metadata.get("latency_semantics") != ("summed_provider_response_elapsed_seconds"):
            raise RuntimeError(f"{method} changed provider-latency semantics")
        phase_wall_clock = trace.metadata.get("official_phase_wall_clock_seconds")
        if (
            isinstance(phase_wall_clock, bool)
            or not isinstance(phase_wall_clock, (int, float))
            or phase_wall_clock < 0
        ):
            raise RuntimeError(f"{method} omitted official phase wall-clock audit evidence")


def _workspace_evidence(method: str, result: Any) -> dict[str, Any]:
    family, _ = METHODS[method]
    workspace = Path(str(result.metadata.get("workspace", ""))).resolve()
    request_path = workspace / "gcro_request_manifest.json"
    runtime_path = workspace / "gcro_official_runtime_manifest.json"
    evidence: dict[str, Any] = {}
    for label, path in (("request", request_path), ("runtime", runtime_path)):
        if not path.is_file():
            raise RuntimeError(f"{method} omitted {label} manifest: {path}")
        evidence[f"{label}_manifest_path"] = str(path)
        evidence[f"{label}_manifest_sha256"] = file_sha256(path)
        with path.open("r", encoding="utf-8") as handle:
            evidence[f"{label}_manifest"] = json.load(handle)
    runtime_manifest = evidence["runtime_manifest"]
    if runtime_manifest.get("family") != family:
        raise RuntimeError(f"{method} runtime manifest changed family")
    if runtime_manifest.get("model_id") != "llama3-8b-instruct":
        raise RuntimeError(f"{method} runtime manifest changed model")
    if runtime_manifest.get("provider_max_output_tokens") != 256:
        raise RuntimeError(f"{method} runtime manifest changed provider token cap")
    if runtime_manifest.get("provider_retry_attempts") != 0:
        raise RuntimeError(f"{method} runtime manifest enabled provider retries")
    if runtime_manifest.get("provider_max_output_tokens_scope") != "final_answer_only":
        raise RuntimeError("Common 256-token budget must apply only to the final answer")
    if runtime_manifest.get("intermediate_output_tokens") != 4096:
        raise RuntimeError("Native intermediate output budget changed")
    budgets = result.metadata.get("provider_chat_budgets", [])
    final = [row for row in budgets if row["stage"] == "final_answer"]
    intermediate = [row for row in budgets if row["stage"] != "final_answer"]
    native_abstention = (
        result.metadata.get("native_no_answer") is True
        or result.metadata.get("method_failure") is True
    )
    if (not native_abstention and len(final) != 1) or any(
        row["max_output_tokens"] != 256 for row in final
    ):
        raise RuntimeError("Native query must make exactly one final answer call capped at 256")
    if not intermediate or any(row["max_output_tokens"] != 4096 for row in intermediate):
        raise RuntimeError("Native indexing/map/keyword calls must retain the larger budget")
    if family == "graphrag":
        if runtime_manifest.get("community_report_wire_schema_modified") is not False:
            raise RuntimeError("Native community report schema must remain unchanged")
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--adapter-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--case",
        choices=("capital_france", "bridge_year", "bridge_minimal_empty"),
        default="capital_france",
    )
    args = parser.parse_args()

    family, setting = METHODS[args.method]
    adapter_path = args.adapter_config.expanduser().resolve()
    baseline = AuthorReleasedGraphBaseline(
        family=family,
        setting=setting,
        adapter=_adapter(adapter_path, args.method),
        model_id="llama3-8b-instruct",
        temperature=0.0,
        max_output_tokens=256,
        seed=42,
    )
    result = baseline.run(_item(args.case))
    _validate_result(args.method, result, args.case)
    workspace_evidence = _workspace_evidence(args.method, result)
    record = {
        "kind": "synthetic_non_experimental_official_worker_smoke",
        "synthetic_case": args.case,
        "adapter_config": str(adapter_path),
        "adapter_config_sha256": file_sha256(adapter_path),
        "input_scope": (
            "two_document_complete_synthetic_pool"
            if setting == "adapted"
            else "one_document_common_synthetic_evidence"
        ),
        "workspace_evidence": workspace_evidence,
        "result": result.to_dict(),
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    print(json.dumps(record, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
