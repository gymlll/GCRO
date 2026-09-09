"""Independent external-NLI reliability evaluation and human agreement."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from statistics import mean
from typing import Any, Literal, Protocol, cast

from ..io import stable_hash
from .kg_quality import cohen_kappa, parse_binary_label
from .statistics import paired_question_bootstrap

ReportPoint = Literal[
    "baseline_final",
    "gcro_pre_filter",
    "gcro_final_non_fallback",
    "gcro_final_all",
    "gcro_fallback",
]

FOUR_POINT_ORDER: tuple[str, ...] = (
    "baseline_final",
    "gcro_pre_filter",
    "gcro_final_non_fallback",
    "gcro_final_all",
)
_ALLOWED_POINTS = frozenset((*FOUR_POINT_ORDER, "gcro_fallback"))
_DISALLOWED_EVALUATOR_FRAGMENTS = (
    "token_overlap",
    "graph_coverage",
    "gcro_scorer",
    "surrogate_score",
)
_EVIDENCE_SCOPES = frozenset({"retrieved", "gold_evidence", "allowed_pool"})


class ExternalReliabilityScorer(Protocol):
    """Transport-neutral protocol; no evaluator model is connected here."""

    @property
    def scorer_id(self) -> str: ...

    def score(self, evidence: Sequence[str], claim: str) -> float: ...


def _mapping(record: object) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    if is_dataclass(record):
        return asdict(cast(Any, record))
    raise TypeError(f"Expected a mapping or dataclass, got {type(record).__name__}")


@dataclass(slots=True, frozen=True)
class ReliabilityObservation:
    question_id: str
    observation_id: str
    report_point: ReportPoint
    method: str
    external_evaluator: str
    entailment_score: float
    entailment_threshold: float
    entailed: bool
    structural_violation: bool
    structural_applicable: bool
    structural_unresolved: bool
    fallback_used: bool
    candidate_index: int | None = None
    question: str = ""
    answer: str = ""
    evidence: tuple[str, ...] = ()
    evidence_scope: str = "retrieved"
    dataset: str = ""
    model_id: str = ""
    retriever: str = ""
    replicate_id: str = "deterministic"
    run_mode: str = "standard"
    selection: str = ""
    selection_ids_sha256: str = ""
    selection_id_set_sha256: str = ""
    generation_source_sha256: str = ""
    structural_graph_sha256: str = ""


def _field(row: Mapping[str, Any], name: str, default: object = "") -> object:
    if name in row:
        return row[name]
    metadata = row.get("metadata", {})
    if isinstance(metadata, Mapping) and name in metadata:
        return metadata[name]
    return default


def load_external_scores(
    rows: Iterable[object],
    *,
    default_threshold: float = 0.5,
) -> list[ReliabilityObservation]:
    """Validate and load scores produced by MiniCheck/AlignScore-like tools.

    This function only reads already-produced scores.  It intentionally does
    not instantiate or call an external model.
    """

    output: list[ReliabilityObservation] = []
    seen: set[str] = set()
    for index, raw in enumerate(rows):
        row = _mapping(raw)
        question_id = str(row["question_id"]).strip()
        if not question_id:
            raise ValueError("Reliability rows require a non-empty question_id")
        report_point = str(row["report_point"])
        if report_point not in _ALLOWED_POINTS:
            raise ValueError(f"Unknown reliability report_point: {report_point}")
        evaluator = str(row.get("external_evaluator", row.get("evaluator", ""))).strip()
        if not evaluator:
            raise ValueError(f"Missing external evaluator ID for {question_id}")
        evaluator_lower = evaluator.casefold()
        if any(fragment in evaluator_lower for fragment in _DISALLOWED_EVALUATOR_FRAGMENTS):
            raise ValueError(f"Reliability evaluator is not independent: {evaluator}")
        raw_score = row["entailment_score"]
        if isinstance(raw_score, bool):
            raise ValueError(f"Boolean entailment score is invalid for {question_id}")
        score = float(raw_score)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"Entailment score must be in [0, 1], got {score}")
        raw_threshold = row.get("entailment_threshold", default_threshold)
        if isinstance(raw_threshold, bool):
            raise ValueError(f"Boolean entailment threshold is invalid for {question_id}")
        threshold = float(raw_threshold)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Invalid entailment threshold: {threshold}")
        if "structural_violation" not in row:
            raise ValueError(
                f"Reliability row {question_id} must explicitly record structural_violation"
            )
        explicit_entailed = parse_binary_label(row.get("entailed"))
        # Match MiniCheck's upstream standard-model decision rule and the
        # sentence-level runner exactly: support requires a strict threshold
        # exceedance, not equality.
        threshold_decision = score > threshold
        if explicit_entailed is not None and explicit_entailed != threshold_decision:
            raise ValueError(
                f"Reliability row {question_id} has an entailed label inconsistent with "
                "its score/threshold"
            )
        entailed = threshold_decision
        structural_violation = parse_binary_label(row.get("structural_violation"))
        if structural_violation is None:
            raise ValueError(f"Missing structural_violation value for {question_id}")
        structural_applicable = parse_binary_label(_field(row, "structural_applicable", None))
        if structural_applicable is None:
            raise ValueError(
                f"Reliability row {question_id} must explicitly record structural_applicable"
            )
        if not structural_applicable and structural_violation:
            raise ValueError(
                f"Non-applicable soft-only row {question_id} cannot be a structural violation"
            )
        structural_unresolved = parse_binary_label(_field(row, "structural_unresolved", None))
        if structural_unresolved is None:
            raise ValueError(
                f"Reliability row {question_id} must explicitly record structural_unresolved"
            )
        if not structural_applicable and structural_unresolved:
            raise ValueError(
                f"Non-applicable soft-only row {question_id} cannot be structurally unresolved"
            )
        if structural_violation and structural_unresolved:
            raise ValueError(
                f"Reliability row {question_id} cannot be both a conclusive structural "
                "violation and structurally unresolved"
            )
        fallback_used = parse_binary_label(row.get("fallback_used"))
        if report_point.startswith("gcro_") and fallback_used is None:
            raise ValueError(
                f"GCRO reliability row {question_id} must explicitly record fallback_used"
            )
        if report_point == "gcro_final_non_fallback" and fallback_used is not False:
            raise ValueError("gcro_final_non_fallback requires fallback_used=false")
        if report_point == "gcro_fallback" and fallback_used is not True:
            raise ValueError("gcro_fallback requires fallback_used=true")
        raw_evidence = row.get("evidence", row.get("retrieved_evidence", []))
        evidence = (
            (str(raw_evidence),)
            if isinstance(raw_evidence, str)
            else tuple(str(value) for value in raw_evidence)
        )
        evidence_scope = str(_field(row, "evidence_scope", "retrieved"))
        if evidence_scope not in _EVIDENCE_SCOPES:
            raise ValueError(f"Unknown reliability evidence_scope: {evidence_scope}")
        raw_candidate_index = _field(row, "candidate_index", None)
        if isinstance(raw_candidate_index, bool):
            raise ValueError(f"Boolean candidate_index is invalid for {question_id}")
        candidate_index = (
            None if raw_candidate_index is None else int(cast(Any, raw_candidate_index))
        )
        if candidate_index is not None and candidate_index < 0:
            raise ValueError(f"Negative candidate_index is invalid for {question_id}")
        if report_point == "gcro_pre_filter" and candidate_index is None:
            raise ValueError(f"Pre-filter reliability row {question_id} requires candidate_index")
        observation_id = str(
            row.get(
                "observation_id",
                f"{question_id}:{report_point}:{row.get('method', 'gcro')}:"
                f"{row.get('candidate_index', index)}",
            )
        )
        if not observation_id.strip():
            raise ValueError(f"Reliability row {question_id} has an empty observation_id")
        if observation_id in seen:
            raise ValueError(f"Duplicate reliability observation_id: {observation_id}")
        seen.add(observation_id)
        method = str(row.get("method", "")).strip()
        if not method:
            raise ValueError(f"Reliability row {question_id} requires a non-empty method")
        provenance = {
            name: str(_field(row, name, "")).strip()
            for name in (
                "dataset",
                "model_id",
                "retriever",
                "replicate_id",
                "run_mode",
                "selection",
                "selection_ids_sha256",
                "selection_id_set_sha256",
                "generation_source_sha256",
                "structural_graph_sha256",
            )
        }
        missing_provenance = [name for name, value in provenance.items() if not value]
        if missing_provenance:
            raise ValueError(
                f"Reliability row {question_id} lacks provenance fields: {missing_provenance}"
            )
        if provenance["run_mode"] not in {"standard", "graph_noise"}:
            raise ValueError(f"Reliability row {question_id} has invalid run_mode provenance")
        for name in (
            "selection_ids_sha256",
            "selection_id_set_sha256",
            "generation_source_sha256",
            "structural_graph_sha256",
        ):
            digest = provenance[name]
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ValueError(
                    f"Reliability row {question_id} has invalid SHA-256 provenance {name}"
                )
        output.append(
            ReliabilityObservation(
                question_id=question_id,
                observation_id=observation_id,
                report_point=report_point,  # type: ignore[arg-type]
                method=method,
                external_evaluator=evaluator,
                entailment_score=score,
                entailment_threshold=threshold,
                entailed=entailed,
                structural_violation=structural_violation,
                structural_applicable=structural_applicable,
                structural_unresolved=structural_unresolved,
                fallback_used=False if fallback_used is None else fallback_used,
                candidate_index=candidate_index,
                question=str(row.get("question", "")),
                answer=str(row.get("answer", "")),
                evidence=evidence,
                evidence_scope=evidence_scope,
                dataset=provenance["dataset"],
                model_id=provenance["model_id"],
                retriever=provenance["retriever"],
                replicate_id=provenance["replicate_id"],
                run_mode=provenance["run_mode"],
                selection=provenance["selection"],
                selection_ids_sha256=provenance["selection_ids_sha256"],
                selection_id_set_sha256=provenance["selection_id_set_sha256"],
                generation_source_sha256=provenance["generation_source_sha256"],
                structural_graph_sha256=provenance["structural_graph_sha256"],
            )
        )
    if not output:
        raise ValueError("No external reliability scores were supplied")
    return output


def _summarize_group(rows: Sequence[ReliabilityObservation]) -> dict[str, object]:
    point = rows[0].report_point
    replicate_ids = {row.replicate_id for row in rows}
    if len(replicate_ids) != 1:
        raise ValueError("Reliability summary group mixes generation replicates")
    thresholds = {row.entailment_threshold for row in rows}
    if len(thresholds) != 1:
        raise ValueError("Reliability summary group mixes entailment thresholds")
    selection_contexts = {
        (
            row.selection,
            row.run_mode,
            row.selection_ids_sha256,
            row.selection_id_set_sha256,
            row.generation_source_sha256,
            row.structural_graph_sha256,
        )
        for row in rows
    }
    if len(selection_contexts) != 1:
        raise ValueError("Reliability summary group mixes selection/source provenance")
    if point != "gcro_pre_filter":
        question_ids = [row.question_id for row in rows]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError(
                f"Final-answer reliability group {point}/{rows[0].method} contains "
                "duplicate question IDs (possibly pooled stochastic replicates)"
            )
    if point == "gcro_final_non_fallback":
        if any(row.fallback_used for row in rows):
            raise ValueError("Non-fallback final group contains fallback observations")
        if any(row.structural_violation for row in rows):
            raise ValueError("Non-fallback GCRO final SVR must be zero by construction")
        if any(row.structural_unresolved for row in rows):
            raise ValueError(
                "Non-fallback GCRO final answers cannot contain unresolved hard decisions"
            )
    applicable = [row for row in rows if row.structural_applicable]
    unresolved = [row for row in rows if row.structural_unresolved]
    conclusive_applicable = [row for row in applicable if not row.structural_unresolved]
    violation_rate_all = mean(row.structural_violation for row in rows)
    violation_rate_applicable = (
        mean(row.structural_violation for row in applicable) if applicable else None
    )
    violation_rate_conclusive_applicable = (
        mean(row.structural_violation for row in conclusive_applicable)
        if conclusive_applicable
        else None
    )
    unresolved_rate_all = mean(row.structural_unresolved for row in rows)
    unresolved_rate_applicable = (
        mean(row.structural_unresolved for row in applicable) if applicable else None
    )
    return {
        "report_point": point,
        "method": rows[0].method,
        "replicate_id": rows[0].replicate_id,
        "run_mode": rows[0].run_mode,
        "selection": rows[0].selection,
        "selection_ids_sha256": rows[0].selection_ids_sha256,
        "selection_id_set_sha256": rows[0].selection_id_set_sha256,
        "generation_source_sha256": rows[0].generation_source_sha256,
        "structural_graph_sha256": rows[0].structural_graph_sha256,
        "dataset": rows[0].dataset,
        "model_id": rows[0].model_id,
        "retriever": rows[0].retriever,
        "evidence_scope": rows[0].evidence_scope,
        "external_evaluator": rows[0].external_evaluator,
        "entailment_threshold": rows[0].entailment_threshold,
        "n_observations": len(rows),
        "n_questions": len({row.question_id for row in rows}),
        "analysis_unit": "candidate_instance" if point == "gcro_pre_filter" else "final_answer",
        "mean_external_entailment_score": mean(row.entailment_score for row in rows),
        "groundedness_rate": mean(row.entailed for row in rows),
        "unsupported_answer_rate": mean(not row.entailed for row in rows),
        "structural_violation_rate": violation_rate_all,
        "structural_violation_rate_all": violation_rate_all,
        "structural_violation_all_denominator_observations": len(rows),
        "n_structural_applicable": len(applicable),
        "structural_applicable_denominator_observations": len(applicable),
        "n_structural_applicable_questions": len({row.question_id for row in applicable}),
        "structural_applicable_observation_rate": len(applicable) / len(rows),
        "structural_violation_rate_hard_applicable": violation_rate_applicable,
        "structural_violation_hard_applicable_denominator_observations": len(applicable),
        "n_structural_conclusive_applicable": len(conclusive_applicable),
        "structural_violation_rate_conclusive_hard_applicable": (
            violation_rate_conclusive_applicable
        ),
        "structural_violation_conclusive_hard_applicable_denominator_observations": (
            len(conclusive_applicable)
        ),
        "n_structural_unresolved": len(unresolved),
        "n_structural_unresolved_questions": len({row.question_id for row in unresolved}),
        "structural_unresolved_denominator_observations": len(rows),
        "structural_unresolved_hard_applicable_denominator_observations": len(applicable),
        "structural_unresolved_rate": unresolved_rate_all,
        "structural_unresolved_rate_all": unresolved_rate_all,
        "structural_unresolved_rate_hard_applicable": unresolved_rate_applicable,
        "structural_unverifiable_rate_all": unresolved_rate_all,
        "structural_unverifiable_rate_hard_applicable": unresolved_rate_applicable,
        "svr_status": (
            "zero_by_construction_on_hard_applicable_subset_not_empirical"
            if point == "gcro_final_non_fallback"
            else "empirical_on_hard_applicable_subset"
        ),
    }


def _question_metric_means(
    rows: Sequence[ReliabilityObservation],
) -> dict[str, dict[str, float]]:
    """Aggregate candidate-level reliability outcomes within each question.

    Baseline-final groups contain one observation per question, while GCRO's
    pre-filter point contains exactly five.  Performing this aggregation before
    resampling keeps the question, rather than the candidate, as the inferential
    unit.
    """

    by_question: dict[str, list[ReliabilityObservation]] = defaultdict(list)
    for row in rows:
        by_question[row.question_id].append(row)
    return {
        "groundedness_rate": {
            question_id: mean(float(row.entailed) for row in question_rows)
            for question_id, question_rows in sorted(by_question.items())
        },
        "unsupported_answer_rate": {
            question_id: mean(float(not row.entailed) for row in question_rows)
            for question_id, question_rows in sorted(by_question.items())
        },
        "structural_violation_rate_all": {
            question_id: mean(float(row.structural_violation) for row in question_rows)
            for question_id, question_rows in sorted(by_question.items())
        },
    }


def _paired_prefilter_comparison(
    baseline_rows: Sequence[ReliabilityObservation],
    prefilter_rows: Sequence[ReliabilityObservation],
    *,
    n_resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, object]:
    """Compare question-aggregated GCRO candidates with one baseline-final run."""

    baseline_scores = _question_metric_means(baseline_rows)
    prefilter_scores = _question_metric_means(prefilter_rows)
    metrics: dict[str, dict[str, object]] = {}
    favorable_direction = {
        "groundedness_rate": "positive",
        "unsupported_answer_rate": "negative",
        "structural_violation_rate_all": "negative",
    }
    for metric in (
        "groundedness_rate",
        "unsupported_answer_rate",
        "structural_violation_rate_all",
    ):
        bootstrap = paired_question_bootstrap(
            prefilter_scores[metric],
            baseline_scores[metric],
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            seed=seed,
        )
        metrics[metric] = {
            "baseline_final_question_mean": mean(baseline_scores[metric].values()),
            "gcro_pre_filter_question_mean": mean(prefilter_scores[metric].values()),
            "delta_gcro_pre_filter_minus_baseline_final": bootstrap.estimate,
            "ci_lower": bootstrap.ci_lower,
            "ci_upper": bootstrap.ci_upper,
            "p_value_two_sided": bootstrap.p_value_two_sided,
            "favorable_delta_direction": favorable_direction[metric],
        }
    first = baseline_rows[0]
    return {
        "dataset": first.dataset,
        "model_id": first.model_id,
        "retriever": first.retriever,
        "evidence_scope": first.evidence_scope,
        "external_evaluator": first.external_evaluator,
        "entailment_threshold": first.entailment_threshold,
        "baseline_method": first.method,
        "baseline_replicate_ids": sorted({row.replicate_id for row in baseline_rows}),
        "n_baseline_replicates": len({row.replicate_id for row in baseline_rows}),
        "gcro_method": prefilter_rows[0].method,
        "gcro_replicate_id": prefilter_rows[0].replicate_id,
        "comparison_direction": "gcro_pre_filter_minus_baseline_final",
        "paired_unit": "question_id",
        "baseline_question_aggregation": ("mean over final-answer replicates within each question"),
        "gcro_question_aggregation": "mean over exactly five pre-filter candidates",
        "svr_definition": "structural_violation_rate_all (all-observation denominator)",
        "n_questions": len(baseline_scores["groundedness_rate"]),
        "bootstrap_resamples": n_resamples,
        "confidence_level": confidence_level,
        "bootstrap_seed": seed,
        "metrics": metrics,
    }


def summarize_four_point_reliability(
    observations: Sequence[ReliabilityObservation],
    *,
    expected_question_ids: Sequence[str],
    expected_selection_name: str,
    expected_prefilter_candidates: int = 5,
    bootstrap_resamples: int = 10_000,
    bootstrap_confidence_level: float = 0.95,
    bootstrap_seed: int = 42,
) -> dict[str, object]:
    """Produce the required four-point table plus a separate fallback SVR row."""

    if not observations:
        raise ValueError("Reliability summary requires observations")
    expected_ids = [str(question_id) for question_id in expected_question_ids]
    if not expected_ids or len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Published reliability selection is empty or duplicated")
    if not expected_selection_name.strip():
        raise ValueError("Published reliability selection name is empty")
    expected_ids_sha256 = stable_hash(expected_ids)
    expected_id_set_sha256 = stable_hash(sorted(expected_ids))
    expected_id_set = set(expected_ids)
    invalid_selection_rows = [
        row.observation_id
        for row in observations
        if row.selection != expected_selection_name
        or row.run_mode != "standard"
        or row.selection_ids_sha256 != expected_ids_sha256
        or row.selection_id_set_sha256 != expected_id_set_sha256
        or row.question_id not in expected_id_set
    ]
    if invalid_selection_rows:
        raise ValueError(
            "Reliability observations are not bound to the published selection: "
            f"{invalid_selection_rows[:5]}"
        )
    evaluators = sorted({row.external_evaluator for row in observations})
    applicability_by_question: dict[tuple[str, str], set[bool]] = defaultdict(set)
    for row in observations:
        applicability_by_question[(row.dataset, row.question_id)].add(row.structural_applicable)
    inconsistent_applicability = sorted(
        identity for identity, values in applicability_by_question.items() if len(values) != 1
    )
    if inconsistent_applicability:
        raise ValueError(
            "structural_applicable changes across reliability observations for questions: "
            f"{inconsistent_applicability[:5]}"
        )
    contexts: dict[tuple[str, str, str, str, str, float], list[ReliabilityObservation]] = (
        defaultdict(list)
    )
    for row in observations:
        contexts[
            (
                row.dataset,
                row.model_id,
                row.retriever,
                row.external_evaluator,
                row.evidence_scope,
                row.entailment_threshold,
            )
        ].append(row)

    four_point: list[dict[str, object]] = []
    fallback: list[dict[str, object]] = []
    paired_question_comparisons: list[dict[str, object]] = []
    for context, context_rows in sorted(contexts.items()):
        structural_graphs = {row.structural_graph_sha256 for row in context_rows}
        if len(structural_graphs) != 1:
            raise ValueError(f"Reliability stratum {context} mixes structural-evaluation graphs")
        groups: dict[tuple[str, str, str], list[ReliabilityObservation]] = defaultdict(list)
        for row in context_rows:
            groups[(row.report_point, row.method, row.replicate_id)].append(row)
        expected_gcro_run = {("gcro", "deterministic")}
        for point in (
            "gcro_pre_filter",
            "gcro_final_non_fallback",
            "gcro_final_all",
        ):
            observed_runs = {
                (method, replicate_id)
                for candidate_point, method, replicate_id in groups
                if candidate_point == point
            }
            if observed_runs != expected_gcro_run:
                raise ValueError(
                    "Standard four-point reliability requires exactly one deterministic GCRO "
                    f"group at {point}; observed={sorted(observed_runs)} in {context}"
                )
        fallback_runs = {
            (method, replicate_id)
            for candidate_point, method, replicate_id in groups
            if candidate_point == "gcro_fallback"
        }
        if fallback_runs not in (set(), expected_gcro_run):
            raise ValueError(
                "GCRO fallback reliability may contain only the deterministic standard run; "
                f"observed={sorted(fallback_runs)} in {context}"
            )
        for point in FOUR_POINT_ORDER:
            point_groups = sorted(
                (
                    ((method, replicate_id), rows)
                    for (candidate_point, method, replicate_id), rows in groups.items()
                    if candidate_point == point
                ),
                key=lambda item: item[0],
            )
            if not point_groups:
                raise ValueError(
                    f"Required reliability report point {point} is missing in stratum {context}"
                )
            four_point.extend(_summarize_group(rows) for _identity, rows in point_groups)

        gcro_runs = {
            (method, replicate_id)
            for (point, method, replicate_id) in groups
            if point == "gcro_final_all"
        }
        if gcro_runs != {("gcro", "deterministic")}:
            raise ValueError(
                "Standard four-point reliability requires exactly one deterministic GCRO run "
                f"per stratum; observed={sorted(gcro_runs)} in {context}"
            )
        for method, replicate_id in sorted(gcro_runs):
            all_rows = groups[("gcro_final_all", method, replicate_id)]
            all_ids = [row.question_id for row in all_rows]
            if len(all_ids) != len(set(all_ids)):
                raise ValueError(
                    f"Duplicate GCRO final-all questions for {context}/{method}/{replicate_id}"
                )
            if set(all_ids) != expected_id_set:
                raise ValueError(
                    "GCRO final-all rows do not exactly match the published selection for "
                    f"{context}/{method}/{replicate_id}; "
                    f"missing={sorted(expected_id_set - set(all_ids))[:5]}, "
                    f"extra={sorted(set(all_ids) - set(expected_ids))[:5]}"
                )
            nonfallback_ids = {row.question_id for row in all_rows if not row.fallback_used}
            fallback_ids = {row.question_id for row in all_rows if row.fallback_used}
            observed_nonfallback = {
                row.question_id
                for row in groups.get(("gcro_final_non_fallback", method, replicate_id), [])
            }
            observed_fallback = {
                row.question_id for row in groups.get(("gcro_fallback", method, replicate_id), [])
            }
            if observed_nonfallback != nonfallback_ids:
                raise ValueError(
                    "Non-fallback final rows do not match final-all flags for "
                    f"{context}/{method}/{replicate_id}"
                )
            if observed_fallback != fallback_ids:
                raise ValueError(
                    f"Fallback rows do not match final-all flags for "
                    f"{context}/{method}/{replicate_id}"
                )
            gcro_point_rows = [
                row
                for point in (
                    "gcro_pre_filter",
                    "gcro_final_non_fallback",
                    "gcro_final_all",
                    "gcro_fallback",
                )
                for row in groups.get((point, method, replicate_id), [])
            ]
            gcro_sources = {
                (row.generation_source_sha256, row.structural_graph_sha256)
                for row in gcro_point_rows
            }
            if len(gcro_sources) != 1:
                raise ValueError(
                    "GCRO reliability report points mix generation or structural-graph sources "
                    f"for {context}/{method}/{replicate_id}"
                )
            all_by_id = {row.question_id: row for row in all_rows}
            for subset_point in ("gcro_final_non_fallback", "gcro_fallback"):
                for subset_row in groups.get((subset_point, method, replicate_id), []):
                    all_row = all_by_id[subset_row.question_id]
                    subset_signature = (
                        subset_row.question,
                        subset_row.answer,
                        subset_row.evidence,
                        subset_row.entailed,
                        subset_row.structural_violation,
                        subset_row.structural_applicable,
                        subset_row.structural_unresolved,
                        subset_row.fallback_used,
                    )
                    all_signature = (
                        all_row.question,
                        all_row.answer,
                        all_row.evidence,
                        all_row.entailed,
                        all_row.structural_violation,
                        all_row.structural_applicable,
                        all_row.structural_unresolved,
                        all_row.fallback_used,
                    )
                    if subset_signature != all_signature or not math.isclose(
                        subset_row.entailment_score,
                        all_row.entailment_score,
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    ):
                        raise ValueError(
                            f"{subset_point} row differs from final-all for "
                            f"{subset_row.question_id}"
                        )
            prefilter_counts: dict[str, int] = defaultdict(int)
            prefilter_indices: dict[str, set[int]] = defaultdict(set)
            for row in groups.get(("gcro_pre_filter", method, replicate_id), []):
                prefilter_counts[row.question_id] += 1
                if row.candidate_index is None:
                    raise ValueError("Pre-filter reliability candidate_index is missing")
                prefilter_indices[row.question_id].add(row.candidate_index)
            if set(prefilter_counts) != set(all_ids) or any(
                count != expected_prefilter_candidates for count in prefilter_counts.values()
            ):
                raise ValueError(
                    "GCRO pre-filter reliability rows must contain "
                    f"{expected_prefilter_candidates} "
                    "instances for every final-all question in "
                    f"{context}/{method}/{replicate_id}"
                )
            expected_indices = set(range(expected_prefilter_candidates))
            invalid_indices = {
                question_id: sorted(indices)
                for question_id, indices in prefilter_indices.items()
                if indices != expected_indices
            }
            if invalid_indices:
                raise ValueError(
                    "GCRO pre-filter reliability rows require candidate indices 0.."
                    f"{expected_prefilter_candidates - 1}; "
                    f"invalid={dict(list(sorted(invalid_indices.items()))[:5])}"
                )
            baseline_rows_by_method: dict[str, list[ReliabilityObservation]] = defaultdict(list)
            for (
                candidate_point,
                baseline_method,
                baseline_replicate,
            ), baseline_rows in groups.items():
                if candidate_point != "baseline_final":
                    continue
                baseline_ids = {row.question_id for row in baseline_rows}
                if baseline_ids != set(all_ids):
                    raise ValueError(
                        f"Baseline {baseline_method} and GCRO do not use identical question IDs "
                        f"in reliability stratum {context}; "
                        f"baseline replicate={baseline_replicate}"
                    )
                if len(baseline_ids) != len(baseline_rows):
                    raise ValueError(
                        f"Baseline {baseline_method}/{baseline_replicate} contains duplicate IDs"
                    )
                baseline_rows_by_method[baseline_method].extend(baseline_rows)
            for _baseline_method, baseline_rows in sorted(baseline_rows_by_method.items()):
                paired_question_comparisons.append(
                    _paired_prefilter_comparison(
                        baseline_rows,
                        groups[("gcro_pre_filter", method, replicate_id)],
                        n_resamples=bootstrap_resamples,
                        confidence_level=bootstrap_confidence_level,
                        seed=bootstrap_seed,
                    )
                )
            if fallback_ids:
                fallback.append(_summarize_group(groups[("gcro_fallback", method, replicate_id)]))
            else:
                (
                    dataset,
                    model_id,
                    retriever,
                    evaluator,
                    evidence_scope,
                    entailment_threshold,
                ) = context
                fallback.append(
                    {
                        "report_point": "gcro_fallback",
                        "method": method,
                        "replicate_id": replicate_id,
                        "run_mode": all_rows[0].run_mode,
                        "selection": all_rows[0].selection,
                        "selection_ids_sha256": all_rows[0].selection_ids_sha256,
                        "selection_id_set_sha256": all_rows[0].selection_id_set_sha256,
                        "generation_source_sha256": all_rows[0].generation_source_sha256,
                        "structural_graph_sha256": all_rows[0].structural_graph_sha256,
                        "dataset": dataset,
                        "model_id": model_id,
                        "retriever": retriever,
                        "evidence_scope": evidence_scope,
                        "external_evaluator": evaluator,
                        "entailment_threshold": entailment_threshold,
                        "n_observations": 0,
                        "n_questions": 0,
                        "analysis_unit": "final_answer",
                        "mean_external_entailment_score": None,
                        "groundedness_rate": None,
                        "unsupported_answer_rate": None,
                        "structural_violation_rate": None,
                        "structural_violation_rate_all": None,
                        "structural_violation_all_denominator_observations": 0,
                        "n_structural_applicable": 0,
                        "structural_applicable_denominator_observations": 0,
                        "n_structural_applicable_questions": 0,
                        "structural_applicable_observation_rate": None,
                        "structural_violation_rate_hard_applicable": None,
                        "structural_violation_hard_applicable_denominator_observations": 0,
                        "n_structural_conclusive_applicable": 0,
                        "structural_violation_rate_conclusive_hard_applicable": None,
                        (
                            "structural_violation_conclusive_hard_applicable_"
                            "denominator_observations"
                        ): 0,
                        "n_structural_unresolved": 0,
                        "n_structural_unresolved_questions": 0,
                        "structural_unresolved_denominator_observations": 0,
                        "structural_unresolved_hard_applicable_denominator_observations": 0,
                        "structural_unresolved_rate": None,
                        "structural_unresolved_rate_all": None,
                        "structural_unresolved_rate_hard_applicable": None,
                        "structural_unverifiable_rate_all": None,
                        "structural_unverifiable_rate_hard_applicable": None,
                        "svr_status": "not_estimable_no_fallback_cases",
                    }
                )
    return {
        "selection": expected_selection_name,
        "selection_ids_sha256": expected_ids_sha256,
        "selection_id_set_sha256": expected_id_set_sha256,
        "n_selected_questions": len(expected_ids),
        "external_evaluators": evaluators,
        "four_point": four_point,
        "fallback": fallback,
        "paired_question_comparisons": paired_question_comparisons,
        "primary_nontrivial_comparison": "baseline_final versus gcro_pre_filter",
        "paired_inference": {
            "estimand_direction": "gcro_pre_filter_minus_baseline_final",
            "paired_unit": "question_id",
            "gcro_prefilter_candidates_per_question": expected_prefilter_candidates,
            "resamples": bootstrap_resamples,
            "confidence_level": bootstrap_confidence_level,
            "seed": bootstrap_seed,
        },
        "independence_rule": "external NLI scores must not reuse GCRO token/graph scoring terms",
        "structural_rate_definition": (
            "Violation means applicable AND conclusive AND infeasible; unresolved/unverifiable "
            "means applicable AND inconclusive. All-observation and hard-applicable denominators "
            "are reported separately."
        ),
    }


def evaluate_human_reliability_alignment(rows: Iterable[object]) -> dict[str, object]:
    """Compare blinded human support judgments with external-NLI decisions."""

    human: list[bool] = []
    external: list[bool] = []
    second_human_a: list[bool] = []
    second_human_b: list[bool] = []
    seen: set[str] = set()
    for row_index, raw in enumerate(rows):
        row = _mapping(raw)
        identity = str(row.get("blind_id", "")).strip()
        if not identity:
            raise ValueError(f"Reliability audit row {row_index} lacks its frozen blind_id")
        if identity in seen:
            raise ValueError(f"Duplicate reliability audit identity: {identity}")
        seen.add(identity)
        adjudicated = parse_binary_label(row.get("adjudicated_supported"))
        first = parse_binary_label(row.get("human_supported"))
        second = parse_binary_label(row.get("human_annotator_2_supported"))
        external_label = parse_binary_label(row.get("external_entailed", row.get("entailed")))
        if first is None or external_label is None:
            raise ValueError(
                f"Reliability audit row {identity} lacks a primary-human or external label"
            )
        resolved = first
        if second is not None:
            second_human_a.append(first)
            second_human_b.append(second)
            if first != second:
                if adjudicated is None:
                    raise ValueError(
                        f"Reliability audit disagreement {identity} requires adjudication"
                    )
                resolved = adjudicated
            elif adjudicated is not None and adjudicated != first:
                raise ValueError(
                    f"Adjudicated reliability label conflicts with human consensus for {identity}"
                )
        elif adjudicated is not None:
            resolved = adjudicated
        human.append(resolved)
        external.append(external_label)
    if not human:
        raise ValueError("No human reliability rows were supplied")
    paired_labels = tuple(zip(human, external, strict=True))
    true_positive = sum(h and e for h, e in paired_labels)
    false_positive = sum((not h) and e for h, e in paired_labels)
    false_negative = sum(h and (not e) for h, e in paired_labels)
    true_negative = sum((not h) and (not e) for h, e in paired_labels)
    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else None
    )
    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else None
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "n_aligned": len(human),
        "confusion": {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
        },
        "accuracy": (true_positive + true_negative) / len(human),
        "precision_external_against_human": precision,
        "recall_external_against_human": recall,
        "f1_external_against_human": f1,
        "cohen_kappa_external_vs_human": cohen_kappa(external, human),
        "n_double_human_annotated": len(second_human_a),
        "cohen_kappa_between_humans": cohen_kappa(second_human_a, second_human_b),
    }
