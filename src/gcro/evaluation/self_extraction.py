"""Paired effect analysis for the conditional Gate-3 self-extraction diagnostic.

The diagnostic changes only the graph extractor while retaining the Qwen2.5-32B
reasoning backbone, BM25 retrieval, and the exact same HotpotQA questions.  This
module is deliberately artifact-agnostic; the CLI validates the complete
manifest chain before passing question-level scores here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import mean

from ..io import stable_hash
from .statistics import paired_question_bootstrap

DIAGNOSTIC_PROTOCOL_VERSION = "gate3_self_extraction_paired_v1"
DIAGNOSTIC_METRICS = ("exact_match", "token_f1")
GCRO_METHOD = "gcro"
CONTROL_METHOD = "multi_prompt_no_graph"


def _required_text(row: Mapping[str, object], field: str) -> str:
    value = str(row.get(field, "")).strip()
    if not value:
        raise ValueError(f"Diagnostic score row requires non-empty {field}")
    return value


def _metric(row: Mapping[str, object], field: str, *, identity: str) -> float:
    raw = row.get(field)
    if isinstance(raw, bool):
        raise ValueError(f"Boolean {field} is invalid for {identity}")
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid {field} for {identity}") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{field} must be finite in [0, 1] for {identity}: {value}")
    return value


def _numeric_report_value(report: Mapping[str, object], field: str) -> float:
    value = report.get(field)
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"Bootstrap report unexpectedly contains non-numeric {field}")
    return float(value)


def _index_method_scores(
    rows: Sequence[Mapping[str, object]],
    *,
    method: str,
    expected_question_ids: Sequence[str],
    dataset: str,
    selection: str,
    model_id: str,
    retriever: str,
    root_split: str,
    deterministic_seed: int,
) -> dict[str, dict[str, float]]:
    """Extract one deterministic method and fail closed on its full context."""

    expected_ids = [str(question_id) for question_id in expected_question_ids]
    if not expected_ids or len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Expected diagnostic question IDs must be non-empty and unique")
    ordered_hash = stable_hash(expected_ids)
    set_hash = stable_hash(sorted(expected_ids))
    indexed: dict[str, dict[str, float]] = {}
    for row in rows:
        if str(row.get("method", "")).strip() != method:
            continue
        question_id = _required_text(row, "question_id")
        identity = f"{selection}/{method}/{question_id}"
        observed = {
            "dataset": _required_text(row, "dataset"),
            "selection": _required_text(row, "selection"),
            "model_id": _required_text(row, "model_id"),
            "retriever": _required_text(row, "retriever"),
            "split": _required_text(row, "split"),
            "replicate_id": _required_text(row, "replicate_id"),
        }
        expected = {
            "dataset": dataset,
            "selection": selection,
            "model_id": model_id,
            "retriever": retriever,
            "split": root_split,
            "replicate_id": "deterministic",
        }
        if observed != expected:
            raise ValueError(
                f"Diagnostic score context drift for {identity}: "
                f"observed={observed}, expected={expected}"
            )
        generation_seed = row.get("generation_seed", "deterministic")
        if generation_seed is not None and str(generation_seed) not in {
            "",
            "deterministic",
            str(deterministic_seed),
        }:
            raise ValueError(
                f"Diagnostic deterministic generation seed drift for {identity}: "
                f"{generation_seed!r}"
            )
        if (
            str(row.get("selection_ids_sha256", "")) != ordered_hash
            or str(row.get("selection_id_set_sha256", "")) != set_hash
        ):
            raise ValueError(f"Diagnostic score is not bound to published IDs: {identity}")
        _required_text(row, "generation_source_sha256")
        _required_text(row, "generation_source_stage")
        if question_id in indexed:
            raise ValueError(f"Duplicate diagnostic score row: {identity}")
        indexed[question_id] = {
            metric: _metric(row, metric, identity=identity) for metric in DIAGNOSTIC_METRICS
        }

    observed_ids = set(indexed)
    expected_id_set = set(expected_ids)
    if observed_ids != expected_id_set:
        raise ValueError(
            f"{selection}/{method} does not exactly cover the diagnostic IDs; "
            f"missing={sorted(expected_id_set - observed_ids)[:5]}, "
            f"extra={sorted(observed_ids - expected_id_set)[:5]}"
        )
    return indexed


def _paired_metric_report(
    scores_a: Mapping[str, Mapping[str, float]],
    scores_b: Mapping[str, Mapping[str, float]],
    *,
    metric: str,
    n_resamples: int,
    confidence_level: float,
    seed: int,
    mean_a_label: str,
    mean_b_label: str,
    estimate_label: str,
) -> dict[str, object]:
    values_a = {question_id: values[metric] for question_id, values in scores_a.items()}
    values_b = {question_id: values[metric] for question_id, values in scores_b.items()}
    result = paired_question_bootstrap(
        values_a,
        values_b,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )
    return {
        mean_a_label: mean(values_a.values()),
        mean_b_label: mean(values_b.values()),
        estimate_label: result.estimate,
        "ci_lower": result.ci_lower,
        "ci_upper": result.ci_upper,
        "p_value_two_sided": result.p_value_two_sided,
        "n_questions": result.n_questions,
        "requested_resamples": result.requested_resamples,
        "effective_resamples": result.effective_resamples,
        "confidence_level": result.confidence_level,
        "seed": result.seed,
    }


def evaluate_self_extraction_diagnostic(
    fixed_gcro_rows: Sequence[Mapping[str, object]],
    self_gcro_rows: Sequence[Mapping[str, object]],
    *,
    question_ids: Sequence[str],
    fixed_selection: str,
    self_selection: str,
    dataset: str = "hotpotqa",
    model_id: str = "qwen2.5-32b-instruct",
    retriever: str = "bm25",
    root_split: str = "tune",
    fixed_extractor: str = "qwen2.5-7b-instruct",
    self_extractor: str = "qwen2.5-32b-instruct",
    fixed_control_rows: Sequence[Mapping[str, object]] | None = None,
    self_control_rows: Sequence[Mapping[str, object]] | None = None,
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
    control_drift_tolerance: float = 0.005,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Estimate self-minus-fixed effects and optional no-graph difference-in-differences."""

    if len(question_ids) != 300:
        raise ValueError(
            f"Gate-3 self-extraction diagnostic requires exactly 300 IDs; got {len(question_ids)}"
        )
    if fixed_selection != "gate_hotpotqa" or self_selection != "self_extraction_diagnostic":
        raise ValueError(
            "Diagnostic selection labels must remain gate_hotpotqa and self_extraction_diagnostic"
        )
    if dataset != "hotpotqa" or model_id != "qwen2.5-32b-instruct" or retriever != "bm25":
        raise ValueError("Diagnostic context must remain HotpotQA/Qwen2.5-32B/BM25")
    if root_split != "tune":
        raise ValueError("Gate-3 diagnostic must remain isolated to the tune split")
    if fixed_extractor != "qwen2.5-7b-instruct" or self_extractor != model_id:
        raise ValueError(
            "Diagnostic must compare fixed-Qwen7 extraction with self-Qwen32 extraction"
        )
    if n_resamples <= 0 or not 0.0 < confidence_level < 1.0:
        raise ValueError("Invalid bootstrap settings")
    if not 0.0 <= control_drift_tolerance <= 1.0:
        raise ValueError("control_drift_tolerance must be in [0, 1]")
    if (fixed_control_rows is None) != (self_control_rows is None):
        raise ValueError("No-graph controls must be supplied for both extractor arms or neither")

    fixed = _index_method_scores(
        fixed_gcro_rows,
        method=GCRO_METHOD,
        expected_question_ids=question_ids,
        dataset=dataset,
        selection=fixed_selection,
        model_id=model_id,
        retriever=retriever,
        root_split=root_split,
        deterministic_seed=seed,
    )
    self_extracted = _index_method_scores(
        self_gcro_rows,
        method=GCRO_METHOD,
        expected_question_ids=question_ids,
        dataset=dataset,
        selection=self_selection,
        model_id=model_id,
        retriever=retriever,
        root_split=root_split,
        deterministic_seed=seed,
    )

    direct_effect = {
        metric: _paired_metric_report(
            self_extracted,
            fixed,
            metric=metric,
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            seed=seed + metric_index,
            mean_a_label="self_extractor_mean",
            mean_b_label="fixed_extractor_mean",
            estimate_label="delta_self_minus_fixed",
        )
        for metric_index, metric in enumerate(DIAGNOSTIC_METRICS)
    }

    fixed_control: dict[str, dict[str, float]] | None = None
    self_control: dict[str, dict[str, float]] | None = None
    control_drift: dict[str, object] | None = None
    difference_in_differences: dict[str, object] | None = None
    if fixed_control_rows is not None and self_control_rows is not None:
        fixed_control = _index_method_scores(
            fixed_control_rows,
            method=CONTROL_METHOD,
            expected_question_ids=question_ids,
            dataset=dataset,
            selection=fixed_selection,
            model_id=model_id,
            retriever=retriever,
            root_split=root_split,
            deterministic_seed=seed,
        )
        self_control = _index_method_scores(
            self_control_rows,
            method=CONTROL_METHOD,
            expected_question_ids=question_ids,
            dataset=dataset,
            selection=self_selection,
            model_id=model_id,
            retriever=retriever,
            root_split=root_split,
            deterministic_seed=seed,
        )
        drift_metrics: dict[str, object] = {}
        did_metrics: dict[str, object] = {}
        for metric_index, metric in enumerate(DIAGNOSTIC_METRICS):
            drift = _paired_metric_report(
                self_control,
                fixed_control,
                metric=metric,
                n_resamples=n_resamples,
                confidence_level=confidence_level,
                seed=seed + 100 + metric_index,
                mean_a_label="self_arm_control_mean",
                mean_b_label="fixed_arm_control_mean",
                estimate_label="delta_self_minus_fixed_control",
            )
            estimate = _numeric_report_value(drift, "delta_self_minus_fixed_control")
            ci_lower = _numeric_report_value(drift, "ci_lower")
            ci_upper = _numeric_report_value(drift, "ci_upper")
            within_tolerance = abs(estimate) <= control_drift_tolerance
            ci_contains_zero = ci_lower <= 0.0 <= ci_upper
            drift.update(
                {
                    "practical_tolerance": control_drift_tolerance,
                    "within_practical_tolerance": within_tolerance,
                    "ci_contains_zero": ci_contains_zero,
                    "drift_detected": not (within_tolerance and ci_contains_zero),
                }
            )
            drift_metrics[metric] = drift

            self_gap = {
                question_id: {
                    metric: self_extracted[question_id][metric] - self_control[question_id][metric]
                }
                for question_id in question_ids
            }
            fixed_gap = {
                question_id: {
                    metric: fixed[question_id][metric] - fixed_control[question_id][metric]
                }
                for question_id in question_ids
            }
            did_metrics[metric] = _paired_metric_report(
                self_gap,
                fixed_gap,
                metric=metric,
                n_resamples=n_resamples,
                confidence_level=confidence_level,
                seed=seed + 200 + metric_index,
                mean_a_label="self_arm_gcro_minus_control_mean",
                mean_b_label="fixed_arm_gcro_minus_control_mean",
                estimate_label="difference_in_differences",
            )
        any_drift = any(
            bool(metric_report["drift_detected"])
            for metric_report in drift_metrics.values()
            if isinstance(metric_report, Mapping)
        )
        control_drift = {
            "comparison_direction": "self_arm_control_minus_fixed_arm_control",
            "status": "drift_detected" if any_drift else "no_detectable_drift",
            "metrics": drift_metrics,
        }
        difference_in_differences = {
            "estimand": "(self_gcro-self_control)-(fixed_gcro-fixed_control)",
            "interpretation": (
                "caution_control_drift_detected" if any_drift else "controls_stable"
            ),
            "metrics": did_metrics,
        }

    question_effects: list[dict[str, object]] = []
    for question_id in question_ids:
        row: dict[str, object] = {
            "question_id": question_id,
            "dataset": dataset,
            "root_split": root_split,
            "model_id": model_id,
            "retriever": retriever,
            "fixed_selection": fixed_selection,
            "self_selection": self_selection,
            "fixed_extractor": fixed_extractor,
            "self_extractor": self_extractor,
        }
        for metric in DIAGNOSTIC_METRICS:
            fixed_value = fixed[question_id][metric]
            self_value = self_extracted[question_id][metric]
            row[f"fixed_gcro_{metric}"] = fixed_value
            row[f"self_gcro_{metric}"] = self_value
            row[f"direct_delta_{metric}"] = self_value - fixed_value
            if fixed_control is not None and self_control is not None:
                fixed_control_value = fixed_control[question_id][metric]
                self_control_value = self_control[question_id][metric]
                row[f"fixed_control_{metric}"] = fixed_control_value
                row[f"self_control_{metric}"] = self_control_value
                row[f"control_drift_{metric}"] = self_control_value - fixed_control_value
                row[f"difference_in_differences_{metric}"] = (self_value - self_control_value) - (
                    fixed_value - fixed_control_value
                )
        question_effects.append(row)

    report: dict[str, object] = {
        "protocol_version": DIAGNOSTIC_PROTOCOL_VERSION,
        "design": {
            "trigger": "gate3_decision.status == diagnose",
            "role": "conditional_diagnostic_only_does_not_redefine_gate_status",
            "dataset": dataset,
            "root_split": root_split,
            "n_questions": len(question_ids),
            "paired_unit": "question_id",
            "identical_ordered_ids_across_arms": True,
            "reasoning_model_id": model_id,
            "retriever": retriever,
            "fixed_extractor": fixed_extractor,
            "self_extractor": self_extractor,
            "fixed_selection": fixed_selection,
            "self_selection": self_selection,
            "ordered_question_ids_sha256": stable_hash(list(question_ids)),
            "question_id_set_sha256": stable_hash(sorted(question_ids)),
            "metrics": list(DIAGNOSTIC_METRICS),
            "comparison_direction": "self_extractor_minus_fixed_extractor",
            "bootstrap_resamples": n_resamples,
            "confidence_level": confidence_level,
            "bootstrap_seed": seed,
        },
        "direct_effect": direct_effect,
        "dual_no_graph_controls_available": fixed_control is not None,
        "control_drift": control_drift,
        "difference_in_differences": difference_in_differences,
    }
    return report, question_effects
