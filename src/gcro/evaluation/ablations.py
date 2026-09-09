"""Validation and paired inference for the frozen component-ablation grid."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import mean

from ..io import stable_hash
from .statistics import holm_bonferroni, paired_question_bootstrap

ABLATION_VARIANT_TO_METHOD: dict[str, str] = {
    "full": "gcro",
    "no_hard_filter": "graph_score_no_filter",
    "no_path_information": "gcro_no_path_information",
    "no_graph_scoring": "gcro_no_graph_scoring",
    "no_candidate_aggregation": "gcro_no_candidate_aggregation",
}
ABLATION_METRICS = ("exact_match", "token_f1")


def _required_text(row: Mapping[str, object], name: str) -> str:
    value = str(row.get(name, "")).strip()
    if not value:
        raise ValueError(f"Ablation score row requires non-empty {name}")
    return value


def evaluate_ablation_grid(
    rows: Sequence[Mapping[str, object]],
    *,
    expected_question_ids: Mapping[str, Sequence[str]],
    expected_selection_name: str = "test",
    expected_model_id: str = "llama3-8b-instruct",
    expected_retriever: str = "bm25",
    expected_questions_per_dataset: int = 1_000,
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, object]:
    """Fail closed on the complete grid and compare Full with every ablation.

    The score rows are the manifest-backed outputs of ``evaluate_predictions``.
    Each Full-minus-ablation bootstrap samples aligned question IDs, so the
    paired unit remains a question for both EM and token F1.
    """

    expected_datasets = set(expected_question_ids)
    if expected_datasets != {"hotpotqa", "musique"}:
        raise ValueError("Frozen ablation grid requires exactly HotpotQA and MuSiQue selections")
    if not expected_selection_name.strip():
        raise ValueError("Expected ablation selection name cannot be empty")
    selected_ids: dict[str, list[str]] = {}
    for dataset, raw_ids in expected_question_ids.items():
        ids = [str(question_id) for question_id in raw_ids]
        if len(ids) != expected_questions_per_dataset:
            raise ValueError(
                f"Ablation selection {dataset} has {len(ids)} questions; "
                f"expected {expected_questions_per_dataset}"
            )
        if len(ids) != len(set(ids)):
            raise ValueError(f"Ablation selection {dataset} contains duplicate IDs")
        selected_ids[dataset] = ids

    expected_methods = set(ABLATION_VARIANT_TO_METHOD.values())
    indexed: dict[tuple[str, str, str], dict[str, float]] = {}
    observed_methods: dict[str, set[str]] = defaultdict(set)
    for raw in rows:
        row = dict(raw)
        dataset = _required_text(row, "dataset")
        method = _required_text(row, "method")
        question_id = _required_text(row, "question_id")
        model_id = _required_text(row, "model_id")
        retriever = _required_text(row, "retriever")
        selection = _required_text(row, "selection")
        split = _required_text(row, "split")
        replicate_id = _required_text(row, "replicate_id")
        generation_source_stage = _required_text(row, "generation_source_stage")
        if dataset not in expected_datasets:
            raise ValueError(f"Unexpected ablation dataset: {dataset}")
        if method not in expected_methods:
            raise ValueError(f"Unexpected ablation method: {method}")
        if (
            model_id != expected_model_id
            or retriever != expected_retriever
            or selection != expected_selection_name
            or split != "test"
        ):
            raise ValueError(
                "Ablation score row is outside the frozen model/retriever/test context: "
                f"dataset={dataset}, method={method}, model={model_id}, "
                f"retriever={retriever}, selection={selection}, split={split}"
            )
        if replicate_id != "deterministic":
            raise ValueError("Ablation methods require one deterministic replicate")
        generation_seed = row.get("generation_seed", "deterministic")
        if generation_seed is not None and str(generation_seed) not in {
            "",
            "deterministic",
            str(seed),
        }:
            raise ValueError(f"Ablation deterministic generation seed drift: {generation_seed!r}")
        if generation_source_stage != "ablation_predictions":
            raise ValueError(
                "Ablation statistics may only consume scores derived from ablation_predictions"
            )
        ids = selected_ids[dataset]
        expected_ordered_hash = stable_hash(ids)
        expected_set_hash = stable_hash(sorted(ids))
        if (
            str(row.get("selection_ids_sha256", "")) != expected_ordered_hash
            or str(row.get("selection_id_set_sha256", "")) != expected_set_hash
        ):
            raise ValueError(f"Ablation score row is not bound to the published {dataset} IDs")
        metric_values: dict[str, float] = {}
        for metric in ABLATION_METRICS:
            raw_value = row.get(metric)
            if isinstance(raw_value, bool):
                raise ValueError(f"Boolean {metric} is invalid for {dataset}/{question_id}")
            try:
                value = float(raw_value)  # type: ignore[arg-type]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Missing or invalid {metric} for {dataset}/{method}/{question_id}"
                ) from exc
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"Ablation metric {metric} must be finite in [0, 1], got {value}")
            metric_values[metric] = value
        identity = (dataset, method, question_id)
        if identity in indexed:
            raise ValueError(f"Duplicate ablation score row: {identity}")
        indexed[identity] = metric_values
        observed_methods[dataset].add(method)

    dataset_reports: list[dict[str, object]] = []
    for dataset in sorted(expected_datasets):
        ids = selected_ids[dataset]
        id_set = set(ids)
        if observed_methods.get(dataset, set()) != expected_methods:
            raise ValueError(
                f"Ablation grid for {dataset} must contain all five variants; "
                f"expected={sorted(expected_methods)}, "
                f"observed={sorted(observed_methods.get(dataset, set()))}"
            )
        scores: dict[str, dict[str, dict[str, float]]] = {}
        group_means: dict[str, dict[str, float]] = {}
        for variant, method in ABLATION_VARIANT_TO_METHOD.items():
            method_ids = {
                question_id
                for candidate_dataset, candidate_method, question_id in indexed
                if candidate_dataset == dataset and candidate_method == method
            }
            if method_ids != id_set:
                raise ValueError(
                    f"Ablation {dataset}/{variant} does not exactly cover test IDs; "
                    f"missing={sorted(id_set - method_ids)[:5]}, "
                    f"extra={sorted(method_ids - id_set)[:5]}"
                )
            scores[variant] = {
                metric: {
                    question_id: indexed[(dataset, method, question_id)][metric]
                    for question_id in ids
                }
                for metric in ABLATION_METRICS
            }
            group_means[variant] = {
                metric: mean(scores[variant][metric].values()) for metric in ABLATION_METRICS
            }

        comparisons: dict[str, dict[str, object]] = {}
        raw_p_values: dict[str, dict[str, float]] = {metric: {} for metric in ABLATION_METRICS}
        for variant, method in ABLATION_VARIANT_TO_METHOD.items():
            if variant == "full":
                continue
            metric_reports: dict[str, dict[str, object]] = {}
            for metric in ABLATION_METRICS:
                result = paired_question_bootstrap(
                    scores["full"][metric],
                    scores[variant][metric],
                    n_resamples=n_resamples,
                    confidence_level=confidence_level,
                    seed=seed,
                )
                metric_reports[metric] = {
                    "full_mean": group_means["full"][metric],
                    "ablation_mean": group_means[variant][metric],
                    "delta_full_minus_ablation": result.estimate,
                    "ci_lower": result.ci_lower,
                    "ci_upper": result.ci_upper,
                    "p_value_two_sided": result.p_value_two_sided,
                    "favorable_delta_direction": "positive",
                }
                assert result.p_value_two_sided is not None
                raw_p_values[metric][variant] = result.p_value_two_sided
            comparisons[variant] = {
                "full_method": ABLATION_VARIANT_TO_METHOD["full"],
                "ablation_method": method,
                "comparison_direction": "full_minus_ablation",
                "paired_unit": "question_id",
                "n_questions": len(ids),
                "bootstrap_seed": seed,
                "bootstrap_resamples": n_resamples,
                "confidence_level": confidence_level,
                "metrics": metric_reports,
            }
        dataset_reports.append(
            {
                "dataset": dataset,
                "selection": expected_selection_name,
                "selection_ids_sha256": stable_hash(ids),
                "selection_id_set_sha256": stable_hash(sorted(ids)),
                "n_questions": len(ids),
                "group_means": group_means,
                "comparisons": comparisons,
                "holm_bonferroni_by_metric": {
                    metric: holm_bonferroni(p_values, alpha=alpha)
                    for metric, p_values in raw_p_values.items()
                },
            }
        )

    expected_row_count = (
        len(expected_datasets) * len(ABLATION_VARIANT_TO_METHOD) * expected_questions_per_dataset
    )
    if len(indexed) != expected_row_count or len(rows) != expected_row_count:
        raise ValueError(
            f"Frozen ablation grid requires {expected_row_count} unique score rows; "
            f"observed={len(indexed)}"
        )
    return {
        "design": {
            "datasets": sorted(expected_datasets),
            "selection": expected_selection_name,
            "questions_per_dataset": expected_questions_per_dataset,
            "model_id": expected_model_id,
            "retriever": expected_retriever,
            "variants": list(ABLATION_VARIANT_TO_METHOD),
            "variant_methods": dict(ABLATION_VARIANT_TO_METHOD),
            "metrics": list(ABLATION_METRICS),
            "comparison_direction": "full_minus_ablation",
            "paired_unit": "question_id",
            "bootstrap_resamples": n_resamples,
            "confidence_level": confidence_level,
            "bootstrap_seed": seed,
            "multiple_comparison": "holm_bonferroni_within_dataset_and_metric",
            "alpha": alpha,
        },
        "datasets": dataset_reports,
    }
