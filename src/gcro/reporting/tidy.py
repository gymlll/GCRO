"""Strict, question-aligned builders for preregistered result figures."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any

from ..evaluation.constraints import (
    build_constraint_questions,
    flatten_question_results,
)
from ..evaluation.cost import summarize_usage_ledger
from ..evaluation.qa import score_answer
from ..evaluation.statistics import BootstrapResult, question_cluster_bootstrap
from ..io import stable_hash


ContextKey = tuple[str, str, str, str, str]
NoiseKey = tuple[str, float]


@dataclass(slots=True, frozen=True)
class NoiseRunInput:
    kind: str
    requested_rate: float
    question_results: Sequence[Mapping[str, Any]]
    qa_scores: Sequence[Mapping[str, Any]]
    reliability_responses: Sequence[Mapping[str, Any]]
    question_results_sha256: str
    graphs_sha256: str


_COST_LABELS = {
    "requests_per_question": "Physical LLM requests per question",
    "completions_per_question": "LLM completions per question",
    "input_tokens_per_question": "Input tokens per question",
    "output_tokens_per_question": "Output tokens per question",
    "model_latency_seconds_per_question": "Summed model latency (seconds/question)",
    "pipeline_wall_clock_seconds_per_question": "Pipeline wall clock (seconds/question)",
    "end_to_end_latency_seconds_per_question": "End-to-end latency (seconds/question)",
    "api_cost_usd_per_question": "API cost (USD/question)",
    "gpu_cost_usd_per_question": "GPU cost (USD/question)",
}


def available_accuracy_cost_metrics() -> tuple[str, ...]:
    return tuple(_COST_LABELS)


def _field(row: Mapping[str, Any], name: str, default: object = None) -> object:
    if name in row:
        return row[name]
    metadata = row.get("metadata", {})
    if isinstance(metadata, Mapping) and name in metadata:
        return metadata[name]
    return default


def _replicate_id(row: Mapping[str, Any]) -> str:
    explicit = _field(row, "replicate_id")
    if explicit is not None and str(explicit).strip():
        return str(explicit)
    seed = _field(row, "generation_seed")
    if seed is None:
        return ""
    if str(seed) == "deterministic":
        return "deterministic"
    return f"generation_seed_{seed}"


def _context(row: Mapping[str, Any], *, label: str) -> ContextKey:
    values = (
        str(_field(row, "method", "")).strip(),
        str(_field(row, "dataset", "")).strip(),
        str(_field(row, "model_id", "")).strip(),
        str(_field(row, "retriever", "")).strip(),
        _replicate_id(row),
    )
    if not all(values):
        raise ValueError(f"{label} lacks method/dataset/model/retriever/replicate context")
    return values


def _question_id(row: Mapping[str, Any], label: str) -> str:
    question_id = str(row.get("question_id", "")).strip()
    if not question_id:
        raise ValueError(f"{label} lacks question_id")
    return question_id


def _validate_exact_ids(observed: Sequence[str], expected: Sequence[str], *, label: str) -> None:
    if len(observed) != len(set(observed)):
        raise ValueError(f"{label} contains duplicate question IDs")
    observed_set = set(observed)
    expected_set = set(expected)
    if observed_set != expected_set:
        raise ValueError(
            f"{label} must exactly match the published selection; "
            f"missing={sorted(expected_set - observed_set)[:5]}, "
            f"extra={sorted(observed_set - expected_set)[:5]}"
        )


def _bootstrap(
    rows: Sequence[Mapping[str, Any]],
    statistic: Callable[[Sequence[Mapping[str, Any]]], float],
    *,
    resamples: int,
    confidence_level: float,
    seed: int,
) -> BootstrapResult:
    return question_cluster_bootstrap(
        rows,
        statistic,
        n_resamples=resamples,
        confidence_level=confidence_level,
        seed=seed,
    )


def _metric_seed(base_seed: int, *parts: object) -> int:
    return base_seed + int(stable_hash(list(parts))[:8], 16)


def _mean(name: str) -> Callable[[Sequence[Mapping[str, Any]]], float]:
    def statistic(rows: Sequence[Mapping[str, Any]]) -> float:
        return mean(float(row[name]) for row in rows)

    return statistic


def _hard_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if str(row["policy"]) in {"entity_path", "comparison"}]


def _hard_candidate_pass_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    hard = _hard_rows(rows)
    denominator = sum(len(row["unconstrained_answers"]) for row in hard)
    if denominator == 0:
        raise ValueError("Hard candidate pass rate has no applicable candidates")
    return sum(len(row["constrained_answers"]) for row in hard) / denominator


def _incorrect_candidate_pass_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    hard = _hard_rows(rows)
    denominator = sum(
        sum(not bool(correct) for correct in row["unconstrained_correct"]) for row in hard
    )
    if denominator == 0:
        raise ValueError("Incorrect candidate pass rate has no incorrect hard-policy candidates")
    numerator = sum(
        sum(not bool(correct) for correct in row["constrained_correct"]) for row in hard
    )
    return numerator / denominator


def _oracle_retention(rows: Sequence[Mapping[str, Any]]) -> float:
    eligible = [
        row
        for row in _hard_rows(rows)
        if any(bool(value) for value in row["unconstrained_correct"])
    ]
    if not eligible:
        raise ValueError("Oracle retention has no hard-policy oracle-positive questions")
    return mean(any(bool(value) for value in row["constrained_correct"]) for row in eligible)


def _hard_boolean_rate(name: str) -> Callable[[Sequence[Mapping[str, Any]]], float]:
    def statistic(rows: Sequence[Mapping[str, Any]]) -> float:
        hard = _hard_rows(rows)
        if not hard:
            raise ValueError(f"{name} has no hard-policy questions")
        return mean(bool(row[name]) for row in hard)

    return statistic


def _reliability_rate(
    *, numerator: Callable[[Mapping[str, Any]], bool], applicable_only: bool = False
) -> Callable[[Sequence[Mapping[str, Any]]], float]:
    def statistic(rows: Sequence[Mapping[str, Any]]) -> float:
        selected = (
            [row for row in rows if bool(row["structural_applicable"])]
            if applicable_only
            else list(rows)
        )
        if not selected:
            raise ValueError("Reliability metric has no applicable observations")
        return mean(numerator(row) for row in selected)

    return statistic


def _noise_result_rows(
    source: NoiseRunInput,
    *,
    expected_question_ids: Sequence[str],
) -> tuple[list[dict[str, Any]], ContextKey, list[dict[str, object]]]:
    results: list[dict[str, Any]] = []
    actual_rows: list[dict[str, object]] = []
    contexts: set[ContextKey] = set()
    observed_ids: list[str] = []
    actual_field = "actual_deletion_rate" if source.kind == "deletion" else "actual_injection_rate"
    requested_count_field = (
        "requested_deletions" if source.kind == "deletion" else "requested_injections"
    )
    actual_count_field = "actual_deletions" if source.kind == "deletion" else "actual_injections"
    operation_ids_field = (
        "removed_triple_ids" if source.kind == "deletion" else "injected_triple_ids"
    )
    for outer_raw in source.question_results:
        outer = dict(outer_raw)
        result = outer.get("result", outer)
        if not isinstance(result, Mapping):
            raise ValueError("Noise question result must be an object")
        question_id = _question_id(outer, "noise question result")
        if str(result.get("question_id", question_id)) != question_id:
            raise ValueError(f"Noise result contains mixed question IDs for {question_id}")
        prediction = result.get("prediction")
        if not isinstance(prediction, Mapping):
            raise ValueError(f"Noise result {question_id} lacks prediction")
        context = _context(prediction, label=f"noise prediction {question_id}")
        contexts.add(context)
        observed_ids.append(question_id)
        if str(_field(prediction, "noise_kind", "")) != source.kind:
            raise ValueError(f"Noise kind mismatch for {question_id}")
        if abs(float(_field(prediction, "noise_rate", -1.0)) - source.requested_rate) > 1e-12:
            raise ValueError(f"Requested noise rate mismatch for {question_id}")
        graph_metadata = outer.get("graph_metadata")
        if not isinstance(graph_metadata, Mapping):
            raise ValueError(f"Noise result {question_id} lacks graph_metadata")
        if str(graph_metadata.get("noise", "")) != source.kind:
            raise ValueError(f"Graph noise kind mismatch for {question_id}")
        if abs(float(graph_metadata.get("noise_rate", -1.0)) - source.requested_rate) > 1e-12:
            raise ValueError(f"Graph requested noise rate mismatch for {question_id}")
        if graph_metadata.get("allocation_protocol") != "global_nested_edge_slots_v1":
            raise ValueError(
                f"Noise result {question_id} was not generated by the frozen global allocator"
            )
        required_fields = {
            actual_field,
            requested_count_field,
            actual_count_field,
            operation_ids_field,
            "original_triples",
            "global_original_triples",
            "global_requested_operations",
            "allocation_order_hash",
        }
        missing_fields = required_fields - set(graph_metadata)
        if missing_fields:
            raise ValueError(
                f"Noise result {question_id} lacks allocation fields: {sorted(missing_fields)}"
            )
        original_count = int(graph_metadata["original_triples"])
        requested_count = int(graph_metadata[requested_count_field])
        actual_count = int(graph_metadata[actual_count_field])
        operation_ids = graph_metadata[operation_ids_field]
        if (
            original_count < 0
            or requested_count < 0
            or actual_count < 0
            or not isinstance(operation_ids, list)
            or len(operation_ids) != len(set(str(value) for value in operation_ids))
            or actual_count != len(operation_ids)
            or actual_count != requested_count
        ):
            raise ValueError(f"Invalid realized noise allocation for {question_id}")
        actual_rate = float(graph_metadata[actual_field])
        if not 0.0 <= actual_rate <= 1.0:
            raise ValueError(f"Invalid achieved perturbation rate for {question_id}: {actual_rate}")
        expected_actual_rate = actual_count / original_count if original_count else 0.0
        if abs(actual_rate - expected_actual_rate) > 1e-12:
            raise ValueError(f"Noise count/rate mismatch for {question_id}")
        results.append(outer)
        actual_rows.append(
            {
                "question_id": question_id,
                "value": actual_rate,
                "original_count": original_count,
                "requested_count": requested_count,
                "actual_count": actual_count,
                "operation_ids": [str(value) for value in operation_ids],
                "global_original_triples": int(graph_metadata["global_original_triples"]),
                "global_requested_operations": int(graph_metadata["global_requested_operations"]),
                "allocation_order_hash": str(graph_metadata["allocation_order_hash"]),
            }
        )
    _validate_exact_ids(observed_ids, expected_question_ids, label="noise question results")
    if len(contexts) != 1:
        raise ValueError(f"Noise result artifact mixes contexts: {sorted(contexts)}")
    return results, next(iter(contexts)), actual_rows


def _aligned_qa_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_question_ids: Sequence[str],
    expected_context: ContextKey,
) -> list[dict[str, Any]]:
    output = [dict(row) for row in rows]
    ids = [_question_id(row, "noise QA score") for row in output]
    _validate_exact_ids(ids, expected_question_ids, label="noise QA scores")
    contexts = {_context(row, label="noise QA score") for row in output}
    if contexts != {expected_context}:
        raise ValueError(
            "Noise QA context does not match question results: "
            f"{sorted(contexts)} != {expected_context}"
        )
    for row in output:
        for field in ("exact_match", "token_f1"):
            value = float(row[field])
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"Noise QA field {field} is outside [0,1]")
    return output


def _aligned_reliability_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_question_ids: Sequence[str],
    expected_context: ContextKey,
    report_point: str,
    noise_kind: str,
    noise_rate: float,
    selection_name: str,
    selection_ids_sha256: str,
    selection_id_set_sha256: str,
    generation_source_sha256: str,
    structural_graph_sha256: str,
) -> list[dict[str, Any]]:
    output = [dict(row) for row in rows]
    unexpected_points = sorted(
        {
            str(row.get("report_point", ""))
            for row in output
            if str(row.get("report_point", "")) != report_point
        }
    )
    if unexpected_points:
        raise ValueError(
            "One noise reliability artifact must contain only the requested report point; "
            f"unexpected={unexpected_points}"
        )
    ids = [_question_id(row, "noise reliability response") for row in output]
    _validate_exact_ids(ids, expected_question_ids, label="noise reliability responses")
    contexts = {_context(row, label="noise reliability response") for row in output}
    if contexts != {expected_context}:
        raise ValueError(
            "Noise reliability context does not match question results: "
            f"{sorted(contexts)} != {expected_context}"
        )
    evaluation_contexts: set[tuple[str, str, float]] = set()
    for row in output:
        evaluator = str(_field(row, "external_evaluator", "")).strip()
        evidence_scope = str(_field(row, "evidence_scope", "")).strip()
        raw_threshold = _field(row, "entailment_threshold", None)
        if isinstance(raw_threshold, bool) or raw_threshold is None:
            raise ValueError("Noise reliability row has invalid entailment threshold")
        try:
            threshold = float(raw_threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError("Noise reliability row has invalid entailment threshold") from exc
        evaluation_contexts.add((evaluator, evidence_scope, threshold))
    if len(evaluation_contexts) != 1 or not all(next(iter(evaluation_contexts))[:2]):
        raise ValueError(
            "Noise reliability responses mix or omit evaluator/evidence/threshold context"
        )
    if not 0.0 <= next(iter(evaluation_contexts))[2] <= 1.0:
        raise ValueError("Noise reliability entailment threshold is outside [0,1]")
    expected_provenance: dict[str, object] = {
        "run_mode": "graph_noise",
        "noise_kind": noise_kind,
        "selection": selection_name,
        "selection_ids_sha256": selection_ids_sha256,
        "selection_id_set_sha256": selection_id_set_sha256,
        "generation_source_sha256": generation_source_sha256,
        "structural_graph_sha256": structural_graph_sha256,
    }
    for row in output:
        for name, expected in expected_provenance.items():
            if _field(row, name, None) != expected:
                raise ValueError(
                    f"Noise reliability row has incompatible {name}: "
                    f"{_field(row, name, None)!r} != {expected!r}"
                )
        raw_rate = _field(row, "noise_rate", None)
        if isinstance(raw_rate, bool) or raw_rate is None:
            raise ValueError("Noise reliability row has invalid noise_rate provenance")
        try:
            observed_rate = float(raw_rate)
        except (TypeError, ValueError) as exc:
            raise ValueError("Noise reliability row has invalid noise_rate provenance") from exc
        if abs(observed_rate - noise_rate) > 1e-12:
            raise ValueError("Noise reliability row belongs to a different requested noise rate")
        for field in (
            "entailed",
            "structural_violation",
            "structural_applicable",
            "structural_unresolved",
        ):
            if not isinstance(row.get(field), bool):
                raise ValueError(f"Noise reliability row requires Boolean {field}")
        if row["structural_violation"] and row["structural_unresolved"]:
            raise ValueError("Structural violation and unresolved cannot both be true")
        if not row["structural_applicable"] and (
            row["structural_violation"] or row["structural_unresolved"]
        ):
            raise ValueError(
                "Non-applicable noise reliability rows cannot be violated or unresolved"
            )
    return output


def _validate_noise_measurement_alignment(
    result_rows: Sequence[Mapping[str, Any]],
    qa_rows: Sequence[Mapping[str, Any]],
    reliability_rows: Sequence[Mapping[str, Any]],
    example_rows: Sequence[Mapping[str, Any]],
) -> None:
    qa_by_id = {str(row["question_id"]): row for row in qa_rows}
    reliability_by_id = {str(row["question_id"]): row for row in reliability_rows}
    example_by_id = {str(row["question_id"]): row for row in example_rows}
    for outer in result_rows:
        question_id = str(outer["question_id"])
        result = outer.get("result", outer)
        if not isinstance(result, Mapping) or not isinstance(result.get("prediction"), Mapping):
            raise ValueError(f"Noise result {question_id} lacks a prediction object")
        prediction = result["prediction"]
        answer = prediction.get("answer")
        if not isinstance(answer, str):
            raise ValueError(f"Noise prediction {question_id} lacks a string answer")
        references = example_by_id[question_id].get("answers", [])
        if isinstance(references, str):
            references = [references]
        if not isinstance(references, Sequence) or not references:
            raise ValueError(f"Noise example {question_id} lacks reference answers")
        score = score_answer(answer, [str(value) for value in references])
        qa_row = qa_by_id[question_id]
        if (
            abs(float(qa_row["exact_match"]) - score.exact_match) > 1e-12
            or abs(float(qa_row["token_f1"]) - score.token_f1) > 1e-12
        ):
            raise ValueError(f"Noise QA scores do not match the saved prediction for {question_id}")
        reliability_answer = reliability_by_id[question_id].get("answer")
        if not isinstance(reliability_answer, str) or reliability_answer != answer:
            raise ValueError(
                "Noise reliability response is not bound to the saved final answer for "
                f"{question_id}"
            )


def build_noise_tidy_rows(
    runs: Sequence[NoiseRunInput],
    *,
    examples: Sequence[Mapping[str, Any]],
    expected_question_ids: Sequence[str],
    expected_grid: Sequence[NoiseKey],
    selection_name: str,
    resamples: int,
    confidence_level: float,
    seed: int,
    reliability_report_point: str = "gcro_final_all",
) -> list[dict[str, object]]:
    """Build long-form noise metrics with question-clustered confidence intervals."""

    expected_ids = [str(value) for value in expected_question_ids]
    if not expected_ids or len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Published noise selection is empty or duplicated")
    if not selection_name.strip():
        raise ValueError("Published noise selection name cannot be empty")
    if reliability_report_point != "gcro_final_all":
        raise ValueError("Frozen graph-noise reliability reporting requires gcro_final_all")
    selection_ids_sha256 = stable_hash(expected_ids)
    selection_id_set_sha256 = stable_hash(sorted(expected_ids))
    example_rows = [dict(row) for row in examples]
    _validate_exact_ids(
        [_question_id(row, "noise example") for row in example_rows],
        expected_ids,
        label="noise examples",
    )
    normalized_expected = {(str(kind), round(float(rate), 12)) for kind, rate in expected_grid}
    if not normalized_expected or len(normalized_expected) != len(expected_grid):
        raise ValueError("Frozen noise grid is empty or contains duplicate kind/rate cells")
    if any(
        kind not in {"deletion", "injection"} or not 0.0 <= rate <= 1.0
        for kind, rate in normalized_expected
    ):
        raise ValueError("Frozen noise grid contains an invalid kind or rate")
    normalized_observed = {
        (source.kind, round(float(source.requested_rate), 12)) for source in runs
    }
    if len(normalized_observed) != len(runs):
        raise ValueError("Noise input contains a duplicate kind/rate run")
    if normalized_observed != normalized_expected:
        raise ValueError(
            "Noise runs do not cover the complete frozen grid; "
            f"missing={sorted(normalized_expected - normalized_observed)}, "
            f"extra={sorted(normalized_observed - normalized_expected)}"
        )

    rows_out: list[dict[str, object]] = []
    shared_context: tuple[str, str, str, str] | None = None
    achieved_by_kind: dict[str, dict[float, float]] = defaultdict(dict)
    operations_by_kind_rate: dict[str, dict[float, dict[str, set[str]]]] = defaultdict(dict)
    allocation_hash_by_kind: dict[str, str] = {}
    for source in sorted(runs, key=lambda value: (value.kind, value.requested_rate)):
        result_rows, context, actual_rows = _noise_result_rows(
            source, expected_question_ids=expected_ids
        )
        method, dataset, model_id, retriever, replicate_id = context
        expected_method = f"gcro_noise_{source.kind}_{round(source.requested_rate * 100):02d}pct"
        if method != expected_method or replicate_id != "deterministic":
            raise ValueError(
                "Noise reporting requires the deterministic frozen method identity; "
                f"observed={method}/{replicate_id}, expected={expected_method}/deterministic"
            )
        for name, digest in (
            ("question_results_sha256", source.question_results_sha256),
            ("graphs_sha256", source.graphs_sha256),
        ):
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ValueError(f"Noise run has invalid {name}")
        invalid_example_context = [
            str(row["question_id"])
            for row in example_rows
            if str(row.get("dataset", "")) != dataset or str(row.get("split", "")) != "test"
        ]
        if invalid_example_context:
            raise ValueError(
                "Noise examples do not match the run dataset/test provenance: "
                f"{invalid_example_context[:5]}"
            )
        comparison_context = (dataset, model_id, retriever, replicate_id)
        if shared_context is None:
            shared_context = comparison_context
        elif shared_context != comparison_context:
            raise ValueError(
                "Noise grid mixes dataset/model/retriever/replicate contexts: "
                f"{shared_context} != {comparison_context}"
            )
        qa_rows = _aligned_qa_rows(
            source.qa_scores,
            expected_question_ids=expected_ids,
            expected_context=context,
        )
        reliability_rows = _aligned_reliability_rows(
            source.reliability_responses,
            expected_question_ids=expected_ids,
            expected_context=context,
            report_point=reliability_report_point,
            noise_kind=source.kind,
            noise_rate=source.requested_rate,
            selection_name=selection_name,
            selection_ids_sha256=selection_ids_sha256,
            selection_id_set_sha256=selection_id_set_sha256,
            generation_source_sha256=source.question_results_sha256,
            structural_graph_sha256=source.graphs_sha256,
        )
        _validate_noise_measurement_alignment(
            result_rows,
            qa_rows,
            reliability_rows,
            example_rows,
        )
        external_evaluator = str(_field(reliability_rows[0], "external_evaluator", ""))
        evidence_scope = str(_field(reliability_rows[0], "evidence_scope", ""))
        entailment_threshold = float(_field(reliability_rows[0], "entailment_threshold", -1.0))
        candidates, decisions, predictions = flatten_question_results(result_rows)
        constraint_questions = build_constraint_questions(
            example_rows,
            candidates,
            decisions,
            predictions,
            method=method,
            expected_candidates=5,
        )
        constraint_rows = [asdict(question) for question in constraint_questions]
        metric_specs: list[
            tuple[str, Sequence[Mapping[str, Any]], Callable[[Sequence[Mapping[str, Any]]], float]]
        ] = [
            ("exact_match", qa_rows, _mean("exact_match")),
            ("token_f1", qa_rows, _mean("token_f1")),
            ("actual_perturbation_rate", actual_rows, _mean("value")),
            ("hard_candidate_pass_rate", constraint_rows, _hard_candidate_pass_rate),
            (
                "incorrect_candidate_pass_rate",
                constraint_rows,
                _incorrect_candidate_pass_rate,
            ),
            ("oracle_retention", constraint_rows, _oracle_retention),
            ("empty_rate_hard", constraint_rows, _hard_boolean_rate("initial_empty")),
            ("regeneration_rate_hard", constraint_rows, _hard_boolean_rate("regeneration_used")),
            ("fallback_rate_hard", constraint_rows, _hard_boolean_rate("fallback_used")),
            (
                "groundedness_rate",
                reliability_rows,
                _reliability_rate(numerator=lambda row: bool(row["entailed"])),
            ),
            (
                "unsupported_answer_rate",
                reliability_rows,
                _reliability_rate(numerator=lambda row: not bool(row["entailed"])),
            ),
            (
                "structural_violation_rate_all",
                reliability_rows,
                _reliability_rate(numerator=lambda row: bool(row["structural_violation"])),
            ),
            (
                "structural_violation_rate_hard_applicable",
                reliability_rows,
                _reliability_rate(
                    numerator=lambda row: bool(row["structural_violation"]),
                    applicable_only=True,
                ),
            ),
            (
                "structural_unresolved_rate_hard_applicable",
                reliability_rows,
                _reliability_rate(
                    numerator=lambda row: bool(row["structural_unresolved"]),
                    applicable_only=True,
                ),
            ),
        ]
        global_original_values = {int(row["global_original_triples"]) for row in actual_rows}
        global_requested_values = {int(row["global_requested_operations"]) for row in actual_rows}
        allocation_hashes = {str(row["allocation_order_hash"]) for row in actual_rows}
        total_original = sum(int(row["original_count"]) for row in actual_rows)
        total_requested = sum(int(row["requested_count"]) for row in actual_rows)
        total_actual = sum(int(row["actual_count"]) for row in actual_rows)
        expected_total = round(total_original * source.requested_rate)
        if (
            global_original_values != {total_original}
            or global_requested_values != {expected_total}
            or total_requested != expected_total
            or total_actual != expected_total
            or len(allocation_hashes) != 1
        ):
            raise ValueError(
                "Noise artifacts do not realize the globally rounded requested level: "
                f"kind={source.kind}, rate={source.requested_rate}, "
                f"expected={expected_total}, requested={total_requested}, actual={total_actual}"
            )
        allocation_hash = next(iter(allocation_hashes))
        previous_hash = allocation_hash_by_kind.setdefault(source.kind, allocation_hash)
        if previous_hash != allocation_hash:
            raise ValueError(f"Noise levels for {source.kind} use different allocation orders")
        actual_rate = mean(float(row["value"]) for row in actual_rows)
        aggregate_actual_rate = total_actual / total_original if total_original else 0.0
        achieved_by_kind[source.kind][source.requested_rate] = aggregate_actual_rate
        operations_by_kind_rate[source.kind][source.requested_rate] = {
            str(row["question_id"]): set(row["operation_ids"]) for row in actual_rows
        }
        for metric, metric_rows, statistic in metric_specs:
            bootstrap = _bootstrap(
                metric_rows,
                statistic,
                resamples=resamples,
                confidence_level=confidence_level,
                seed=_metric_seed(seed, source.kind, source.requested_rate, metric),
            )
            rows_out.append(
                {
                    "dataset": dataset,
                    "selection": selection_name,
                    "method": method,
                    "model_id": model_id,
                    "retriever": retriever,
                    "replicate_id": replicate_id,
                    "run_mode": "graph_noise",
                    "selection_ids_sha256": selection_ids_sha256,
                    "selection_id_set_sha256": selection_id_set_sha256,
                    "generation_source_sha256": source.question_results_sha256,
                    "structural_graph_sha256": source.graphs_sha256,
                    "external_evaluator": external_evaluator,
                    "evidence_scope": evidence_scope,
                    "entailment_threshold": entailment_threshold,
                    "noise_kind": source.kind,
                    "noise_rate": source.requested_rate,
                    "actual_perturbation_rate": actual_rate,
                    "aggregate_actual_perturbation_rate": aggregate_actual_rate,
                    "global_original_triples": total_original,
                    "global_requested_operations": expected_total,
                    "allocation_protocol": "global_nested_edge_slots_v1",
                    "allocation_order_hash": allocation_hash,
                    "metric": metric,
                    **asdict(bootstrap),
                    "bootstrap_unit": "question_id",
                }
            )
    for kind, by_rate in sorted(achieved_by_kind.items()):
        ordered_rates = sorted(by_rate)
        for previous_rate, current_rate in zip(ordered_rates, ordered_rates[1:], strict=False):
            if by_rate[current_rate] <= by_rate[previous_rate]:
                raise ValueError(
                    f"Achieved {kind} noise levels are not strictly separated: "
                    f"{previous_rate}->{by_rate[previous_rate]}, "
                    f"{current_rate}->{by_rate[current_rate]}"
                )
            previous_operations = operations_by_kind_rate[kind][previous_rate]
            current_operations = operations_by_kind_rate[kind][current_rate]
            for question_id in expected_ids:
                if not previous_operations[question_id] <= current_operations[question_id]:
                    raise ValueError(
                        f"Higher {kind} noise is not a nested superset for {question_id}"
                    )
        if 0.0 in by_rate and by_rate[0.0] != 0.0:
            raise ValueError(f"Zero-percent {kind} condition contains perturbations")
    return rows_out


def build_accuracy_cost_tidy_rows(
    qa_scores: Sequence[Mapping[str, Any]],
    usage_rows: Sequence[Mapping[str, Any]],
    *,
    expected_question_ids: Sequence[str],
    selection_name: str,
    cost_metrics: Sequence[str] = ("requests_per_question",),
    resamples: int = 1_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Strictly join QA and raw cost ledgers by full experimental context."""

    unknown_metrics = sorted(set(cost_metrics) - set(_COST_LABELS))
    if unknown_metrics or not cost_metrics:
        raise ValueError(f"Unknown or empty accuracy-cost metrics: {unknown_metrics}")
    if len(cost_metrics) != len(set(cost_metrics)):
        raise ValueError("Accuracy-cost metric list contains duplicates")
    if not selection_name.strip():
        raise ValueError("Published accuracy-cost selection name cannot be empty")
    expected_ids = [str(value) for value in expected_question_ids]
    if not expected_ids or len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Published accuracy-cost selection is empty or duplicated")

    qa_groups: dict[ContextKey, list[dict[str, Any]]] = defaultdict(list)
    qa_identities: set[tuple[ContextKey, str]] = set()
    for raw in qa_scores:
        row = dict(raw)
        context = _context(row, label="QA score")
        question_id = _question_id(row, "QA score")
        identity = (context, question_id)
        if identity in qa_identities:
            raise ValueError(f"Duplicate QA context/question row: {identity}")
        qa_identities.add(identity)
        for field in ("exact_match", "token_f1"):
            value = float(row[field])
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"QA score {field} is outside [0,1]")
        qa_groups[context].append(row)

    usage_groups: dict[ContextKey, list[dict[str, Any]]] = defaultdict(list)
    for raw in usage_rows:
        row = dict(raw)
        context = _context(row, label="usage row")
        _question_id(row, "usage row")
        usage_groups[context].append(row)
    if set(qa_groups) != set(usage_groups):
        raise ValueError(
            "QA and cost ledgers must contain identical method/dataset/model/retriever/replicate "
            f"groups; missing_usage={sorted(set(qa_groups) - set(usage_groups))}, "
            f"missing_qa={sorted(set(usage_groups) - set(qa_groups))}"
        )

    output: list[dict[str, object]] = []
    group_fields = ("method", "dataset", "model_id", "retriever", "replicate_id")
    for context in sorted(qa_groups):
        method, dataset, model_id, retriever, replicate_id = context
        question_rows = qa_groups[context]
        qa_ids = [_question_id(row, "QA score") for row in question_rows]
        usage_ids = sorted({_question_id(row, "usage row") for row in usage_groups[context]})
        _validate_exact_ids(qa_ids, expected_ids, label=f"QA group {context}")
        _validate_exact_ids(usage_ids, expected_ids, label=f"usage group {context}")
        cost_report = summarize_usage_ledger(usage_groups[context], group_fields=group_fields)
        if len(cost_report["groups"]) != 1:
            raise ValueError(f"Cost summarizer split one strict context unexpectedly: {context}")
        cost = cost_report["groups"][0]
        em_bootstrap = _bootstrap(
            question_rows,
            _mean("exact_match"),
            resamples=resamples,
            confidence_level=confidence_level,
            seed=_metric_seed(seed, *context, "exact_match"),
        )
        f1_bootstrap = _bootstrap(
            question_rows,
            _mean("token_f1"),
            resamples=resamples,
            confidence_level=confidence_level,
            seed=_metric_seed(seed, *context, "token_f1"),
        )
        for cost_metric in cost_metrics:
            raw_cost = cost.get(cost_metric)
            output.append(
                {
                    "method": method,
                    "dataset": dataset,
                    "model_id": model_id,
                    "retriever": retriever,
                    "replicate_id": replicate_id,
                    "selection": selection_name,
                    "n_questions": len(expected_ids),
                    "exact_match": em_bootstrap.estimate,
                    "exact_match_ci_lower": em_bootstrap.ci_lower,
                    "exact_match_ci_upper": em_bootstrap.ci_upper,
                    "token_f1": f1_bootstrap.estimate,
                    "token_f1_ci_lower": f1_bootstrap.ci_lower,
                    "token_f1_ci_upper": f1_bootstrap.ci_upper,
                    "cost_metric": cost_metric,
                    "cost_value": None if raw_cost is None else float(raw_cost),
                    "cost_available": raw_cost is not None,
                    "cost_label": _COST_LABELS[cost_metric],
                    "bootstrap_unit": "question_id",
                }
            )
    if not output:
        raise ValueError("Accuracy-cost builder received no complete experimental groups")
    return output
