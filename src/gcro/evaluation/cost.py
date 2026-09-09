"""Transparent aggregation of the model-call usage ledger."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from typing import Any

from .statistics import percentile


def _mapping(record: object) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    if is_dataclass(record):
        return asdict(record)
    raise TypeError(f"Expected a mapping or dataclass, got {type(record).__name__}")


def _field(record: Mapping[str, Any], name: str, default: object = "unknown") -> object:
    if name in record:
        return record[name]
    metadata = record.get("metadata", {})
    if isinstance(metadata, Mapping) and name in metadata:
        return metadata[name]
    return default


def _is_kg_stage(stage: str) -> bool:
    normalized = stage.lower().replace("-", "_")
    return normalized in {
        "kg",
        "kg_extraction",
        "extract_kg",
        "graph_extraction",
        "query_analysis",
        "query_analysis_repair",
    } or ("extract" in normalized and ("kg" in normalized or "graph" in normalized))


def _is_regeneration_stage(stage: str) -> bool:
    normalized = stage.lower().replace("-", "_")
    return "regenerat" in normalized or normalized == "restricted_generation"


def _has_unmeasured_failed_attempt_tokens(record: Mapping[str, Any]) -> bool:
    """Return whether physical retries exist without token accounting for each attempt."""

    requests = int(_field(record, "requests", record.get("calls", 0)))
    raw_completions = _field(record, "completions", None)
    retry_count = 0
    transport = _field(record, "transport", {})
    if isinstance(transport, Mapping):
        raw_retry_count = transport.get("retry_count", 0)
        if isinstance(raw_retry_count, int) and not isinstance(raw_retry_count, bool):
            retry_count = raw_retry_count
    if (
        raw_completions is not None
        and _field(record, "output_tokens_semantics", None) != "non_generative_zero"
    ):
        retry_count = max(retry_count, requests - int(raw_completions))
    if retry_count <= 0:
        return False
    return _field(record, "failed_attempt_token_usage_available", False) is not True


def summarize_usage_ledger(
    records: Iterable[object],
    *,
    group_fields: Sequence[str] = ("method",),
) -> dict[str, object]:
    """Aggregate calls/tokens/latency without fabricating missing cost values.

    Token and monetary per-question values are returned only when every
    positive-call row in a group reports the corresponding measurement.
    Observed totals and coverage are always retained.  ``model_latency`` is the
    sum of provider-response elapsed times and is not mislabeled as end-to-end wall time.
    """

    rows = [dict(_mapping(record)) for record in records]
    if not rows:
        raise ValueError("Usage aggregation requires at least one ledger record")
    if not group_fields or len(group_fields) != len(set(group_fields)):
        raise ValueError("group_fields must be a non-empty sequence of unique field names")
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if "question_id" not in row or "calls" not in row or "latency_seconds" not in row:
            raise ValueError("Usage rows require question_id, calls, and latency_seconds")
        if not str(row["question_id"]).strip():
            raise ValueError("Every usage row must be attributed to a non-empty question_id")
        calls = int(row["calls"])
        if float(row["calls"]) != calls or calls < 0:
            raise ValueError(f"Usage calls must be a non-negative integer, got {row['calls']}")
        latency = float(row["latency_seconds"])
        if not math.isfinite(latency) or latency < 0:
            raise ValueError(
                f"Usage latency must be finite and non-negative, got {row['latency_seconds']}"
            )
        raw_requests = _field(row, "requests", None)
        if raw_requests is not None:
            requests = int(raw_requests)
            if float(raw_requests) != requests or requests < 0:
                raise ValueError(
                    f"Usage requests must be a non-negative integer, got {raw_requests}"
                )
            if requests != calls:
                raise ValueError(
                    "calls is the compatibility alias for physical requests and must agree "
                    f"when both are supplied; calls={calls}, requests={requests}"
                )
        raw_completions = _field(row, "completions", None)
        if raw_completions is not None:
            completions = int(raw_completions)
            if float(raw_completions) != completions or completions < 0:
                raise ValueError(
                    f"Usage completions must be a non-negative integer, got {raw_completions}"
                )
        key = tuple(str(_field(row, field)) for field in group_fields)
        groups[key].append(row)

    summaries: list[dict[str, object]] = []
    for key, group in sorted(groups.items()):
        question_ids = sorted({str(row["question_id"]) for row in group})
        n_questions = len(question_ids)
        total_calls = sum(int(row["calls"]) for row in group)
        total_requests = sum(int(_field(row, "requests", row["calls"])) for row in group)
        positive_call_rows = [row for row in group if int(row["calls"]) > 0]
        rows_with_unmeasured_retry_tokens = [
            row for row in positive_call_rows if _has_unmeasured_failed_attempt_tokens(row)
        ]
        all_physical_attempt_tokens_measured = not rows_with_unmeasured_retry_tokens
        completion_rows = [
            row for row in positive_call_rows if _field(row, "completions", None) is not None
        ]
        completions_observed = sum(int(_field(row, "completions", 0)) for row in completion_rows)
        completions_complete = len(completion_rows) == len(positive_call_rows)

        def measured_sum(
            field: str,
            selected_rows: Sequence[Mapping[str, Any]] | None = None,
            *,
            default_rows: tuple[Mapping[str, Any], ...] = tuple(positive_call_rows),
        ) -> tuple[float, int, bool]:
            selected_rows = default_rows if selected_rows is None else selected_rows
            measured = [row for row in selected_rows if _field(row, field, None) is not None]
            values = [float(_field(row, field, 0.0)) for row in measured]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite {field} in usage ledger")
            if any(value < 0 for value in values):
                raise ValueError(f"Negative {field} in usage ledger")
            if field.endswith("_tokens") and any(value != int(value) for value in values):
                raise ValueError(f"Non-integer {field} in usage ledger")
            return sum(values), len(measured), len(measured) == len(selected_rows)

        input_total, input_rows, input_complete = measured_sum("input_tokens")
        output_total, output_rows, output_complete = measured_sum("output_tokens")
        api_total, api_rows, api_complete = measured_sum("cost_usd")
        gpu_total, gpu_rows, gpu_complete = measured_sum("gpu_cost_usd")
        input_complete = input_complete and all_physical_attempt_tokens_measured
        output_complete = output_complete and all_physical_attempt_tokens_measured
        api_complete = api_complete and all_physical_attempt_tokens_measured
        gpu_complete = gpu_complete and all_physical_attempt_tokens_measured
        total_model_latency = sum(float(row["latency_seconds"]) for row in group)
        kg_rows = [row for row in positive_call_rows if _is_kg_stage(str(row.get("stage", "")))]
        kg_input_total, kg_input_rows, kg_input_complete = measured_sum("input_tokens", kg_rows)
        kg_output_total, kg_output_rows, kg_output_complete = measured_sum("output_tokens", kg_rows)
        kg_api_total, kg_api_rows, kg_api_complete = measured_sum("cost_usd", kg_rows)
        kg_gpu_total, kg_gpu_rows, kg_gpu_complete = measured_sum("gpu_cost_usd", kg_rows)
        kg_attempt_tokens_complete = not any(
            _has_unmeasured_failed_attempt_tokens(row) for row in kg_rows
        )
        kg_input_complete = kg_input_complete and kg_attempt_tokens_complete
        kg_output_complete = kg_output_complete and kg_attempt_tokens_complete
        kg_api_complete = kg_api_complete and kg_attempt_tokens_complete
        kg_gpu_complete = kg_gpu_complete and kg_attempt_tokens_complete
        kg_latency_total = sum(float(row["latency_seconds"]) for row in kg_rows)
        kg_measurements_present = bool(kg_rows)

        per_question_latency: dict[str, float] = defaultdict(float)
        for row in group:
            per_question_latency[str(row["question_id"])] += float(row["latency_seconds"])
        latency_values = list(per_question_latency.values())
        end_to_end_by_question: dict[str, float] = {}
        for row in group:
            value = _field(row, "end_to_end_latency_seconds", None)
            if value is None:
                continue
            question_id = str(row["question_id"])
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0:
                raise ValueError(
                    f"Invalid end-to-end latency for question {question_id}: {numeric}"
                )
            if (
                question_id in end_to_end_by_question
                and end_to_end_by_question[question_id] != numeric
            ):
                raise ValueError(f"Conflicting end-to-end latency for question {question_id}")
            end_to_end_by_question[question_id] = numeric
        end_to_end_values = list(end_to_end_by_question.values())
        component_wall_clock_by_question: dict[str, float] = defaultdict(float)
        component_wall_clock_rows = 0
        for row in group:
            value = _field(row, "component_wall_clock_seconds", None)
            if value is None:
                continue
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0:
                raise ValueError(
                    f"Invalid component wall-clock value for {row['question_id']}: {numeric}"
                )
            component_wall_clock_by_question[str(row["question_id"])] += numeric
            component_wall_clock_rows += 1
        component_wall_clock_values = list(component_wall_clock_by_question.values())

        summary: dict[str, object] = {
            **{field: value for field, value in zip(group_fields, key, strict=True)},
            "n_questions": n_questions,
            "ledger_rows": len(group),
            "llm_calls_total": total_calls,
            "llm_calls_per_question": total_calls / n_questions,
            "requests_total": total_requests,
            "requests_per_question": total_requests / n_questions,
            "requests_field_definition": (
                "physical provider requests; calls is the validated compatibility alias"
            ),
            "rows_with_unmeasured_failed_attempt_tokens": len(rows_with_unmeasured_retry_tokens),
            "all_physical_attempt_tokens_measured": all_physical_attempt_tokens_measured,
            "completions_observed_total": completions_observed,
            "completion_row_coverage": len(completion_rows) / max(1, len(positive_call_rows)),
            "completions_total": (
                completions_observed if positive_call_rows and completions_complete else None
            ),
            "completions_per_question": (
                completions_observed / n_questions
                if positive_call_rows and completions_complete
                else None
            ),
            "kg_extraction_calls_total": sum(
                int(row["calls"]) for row in group if _is_kg_stage(str(row.get("stage", "")))
            ),
            "kg_extraction_calls_per_question": sum(
                int(row["calls"]) for row in group if _is_kg_stage(str(row.get("stage", "")))
            )
            / n_questions,
            "kg_extraction_input_tokens_observed_total": int(kg_input_total),
            "kg_extraction_input_tokens_per_question": (
                kg_input_total / n_questions
                if kg_measurements_present and kg_input_complete
                else None
            ),
            "kg_extraction_output_tokens_observed_total": int(kg_output_total),
            "kg_extraction_output_tokens_per_question": (
                kg_output_total / n_questions
                if kg_measurements_present and kg_output_complete
                else None
            ),
            "kg_extraction_model_latency_seconds_total": kg_latency_total,
            "kg_extraction_model_latency_seconds_per_question": kg_latency_total / n_questions,
            "kg_extraction_api_cost_usd_observed_total": kg_api_total if kg_api_rows else None,
            "kg_extraction_api_cost_usd_per_question": (
                kg_api_total / n_questions if kg_measurements_present and kg_api_complete else None
            ),
            "kg_extraction_gpu_cost_usd_observed_total": kg_gpu_total if kg_gpu_rows else None,
            "kg_extraction_gpu_cost_usd_per_question": (
                kg_gpu_total / n_questions if kg_measurements_present and kg_gpu_complete else None
            ),
            "kg_extraction_measurement_status": (
                "recorded_positive_call_rows"
                if kg_measurements_present
                else "no_positive_call_rows_in_group"
            ),
            "kg_extraction_token_measurement_rows": {
                "input": kg_input_rows,
                "output": kg_output_rows,
            },
            "regeneration_calls_total": sum(
                int(row["calls"])
                for row in group
                if _is_regeneration_stage(str(row.get("stage", "")))
            ),
            "regeneration_calls_per_question": sum(
                int(row["calls"])
                for row in group
                if _is_regeneration_stage(str(row.get("stage", "")))
            )
            / n_questions,
            "input_tokens_observed_total": int(input_total),
            "input_token_row_coverage": input_rows / max(1, len(positive_call_rows)),
            "input_tokens_per_question": (
                input_total / n_questions if positive_call_rows and input_complete else None
            ),
            "output_tokens_observed_total": int(output_total),
            "output_token_row_coverage": output_rows / max(1, len(positive_call_rows)),
            "output_tokens_per_question": (
                output_total / n_questions if positive_call_rows and output_complete else None
            ),
            "model_latency_seconds_total": total_model_latency,
            "model_latency_seconds_per_question": total_model_latency / n_questions,
            "model_latency_seconds_p50_per_question": percentile(latency_values, 0.50),
            "model_latency_seconds_p95_per_question": percentile(latency_values, 0.95),
            "end_to_end_latency_seconds_per_question": (
                sum(end_to_end_values) / len(end_to_end_values) if end_to_end_values else None
            ),
            "end_to_end_latency_measurements": len(end_to_end_values),
            "end_to_end_latency_question_coverage": len(end_to_end_values) / n_questions,
            "pipeline_wall_clock_seconds_total": sum(component_wall_clock_values),
            "pipeline_wall_clock_seconds_per_question": (
                sum(component_wall_clock_values) / n_questions
                if component_wall_clock_values
                else None
            ),
            "pipeline_wall_clock_seconds_p50_per_question": (
                percentile(component_wall_clock_values, 0.50)
                if component_wall_clock_values
                else None
            ),
            "pipeline_wall_clock_seconds_p95_per_question": (
                percentile(component_wall_clock_values, 0.95)
                if component_wall_clock_values
                else None
            ),
            "pipeline_wall_clock_question_coverage": (
                len(component_wall_clock_by_question) / n_questions
            ),
            "pipeline_wall_clock_component_rows": component_wall_clock_rows,
            "api_cost_usd_observed_total": api_total if api_rows else None,
            "api_cost_row_coverage": api_rows / max(1, len(positive_call_rows)),
            "api_cost_usd_per_question": (
                api_total / n_questions if positive_call_rows and api_complete else None
            ),
            "gpu_cost_usd_observed_total": gpu_total if gpu_rows else None,
            "gpu_cost_row_coverage": gpu_rows / max(1, len(positive_call_rows)),
            "gpu_cost_usd_per_question": (
                gpu_total / n_questions if positive_call_rows and gpu_complete else None
            ),
            "cache_hit_rows": sum(bool(row.get("cache_hit", False)) for row in group),
        }
        summaries.append(summary)
    return {
        "group_fields": list(group_fields),
        "groups": summaries,
        "latency_definition": (
            "model_latency is summed provider-response elapsed time (and may exceed wall-clock "
            "under concurrency); end_to_end latency is reported only "
            "when explicitly logged; pipeline_wall_clock sums explicitly timed stage components"
        ),
        "missingness_policy": (
            "per-question completion/token/currency values are null unless all positive-request "
            "rows and every physical retry attempt are measured"
        ),
        "shared_kg_cost_policy": (
            "fixed-extractor KG cost is reported explicitly; any amortization across "
            "backbones must be labeled"
        ),
    }
