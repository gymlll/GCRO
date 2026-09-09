"""Predeclared decision rules for the three staged revision gates.

This module consumes already-computed estimates and confidence intervals. It
does not inspect model names, choose a favourable metric, or silently retune a
threshold after test results are available.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal

from ..evaluation.statistics import BootstrapResult

if TYPE_CHECKING:
    from ..config import ExperimentConfig

GateStatus = Literal["continue", "diagnose", "pivot", "inconclusive"]
GateAnalysisPhase = Literal["initial_300", "inconclusive_expansion_1000"]
Gate3AnalysisPhase = GateAnalysisPhase
GateMatrixKey = Literal[
    "gate1_constraint_validity",
    "gate2_graph_contribution",
    "gate3_large_backbone",
]


@dataclass(slots=True, frozen=True)
class FrozenGateProtocol:
    """The sole dataset/model/retriever/method context admitted by one Gate run."""

    matrix_key: GateMatrixKey
    dataset: str
    selection: str
    retriever: str
    model_id: str
    methods: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        # Keep the in-memory representation identical to its JSON artifact form.
        # Otherwise a tuple here becomes a list on disk and strict provenance
        # validation rejects the decision immediately after round-tripping it.
        payload["methods"] = list(self.methods)
        return payload


def frozen_gate_protocol(
    experiment: ExperimentConfig,
    matrix_key: GateMatrixKey,
    *,
    dataset: str | None = None,
) -> FrozenGateProtocol:
    """Resolve a Gate context from ``experiment_matrix.yaml`` and fail closed.

    Every frozen Gate currently has one configured dataset. ``dataset`` is
    still accepted as an assertion for Gate 3 so a published selection cannot
    silently relabel the preregistered context.
    """

    raw = experiment.require(f"experiment_matrix.{matrix_key}")
    if not isinstance(raw, dict):
        raise ValueError(f"Experiment matrix entry {matrix_key!r} must be an object")
    datasets = tuple(str(value) for value in raw.get("datasets", []))
    backbones = tuple(str(value) for value in raw.get("backbones", []))
    methods = tuple(str(value) for value in raw.get("methods", []))
    selection = str(raw.get("selection", "")).strip()
    retriever = str(raw.get("retriever", "")).strip()
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError(f"{matrix_key} must declare distinct non-empty datasets")
    if len(backbones) != 1 or not backbones[0]:
        raise ValueError(f"{matrix_key} must declare exactly one reasoning backbone")
    if not methods or len(set(methods)) != len(methods) or not all(methods):
        raise ValueError(f"{matrix_key} must declare distinct non-empty methods")
    if not selection or not retriever:
        raise ValueError(f"{matrix_key} must declare selection and retriever")
    if dataset is None:
        if len(datasets) != 1:
            raise ValueError(f"{matrix_key} covers {len(datasets)} datasets; select one explicitly")
        resolved_dataset = datasets[0]
    else:
        resolved_dataset = str(dataset)
        if resolved_dataset not in datasets:
            raise ValueError(
                f"Dataset {resolved_dataset!r} is not configured for {matrix_key}; "
                f"allowed={list(datasets)}"
            )
    return FrozenGateProtocol(
        matrix_key=matrix_key,
        dataset=resolved_dataset,
        selection=selection,
        retriever=retriever,
        model_id=backbones[0],
        methods=methods,
    )


def assert_gate_context(
    protocol: FrozenGateProtocol,
    *,
    dataset: str | None = None,
    model_id: str | None = None,
    retriever: str | None = None,
) -> None:
    """Treat optional CLI context as assertions, never as artifact labels."""

    supplied = {
        "dataset": dataset,
        "model_id": model_id,
        "retriever": retriever,
    }
    expected = {
        "dataset": protocol.dataset,
        "model_id": protocol.model_id,
        "retriever": protocol.retriever,
    }
    mismatches = {
        key: {"supplied": value, "matrix": expected[key]}
        for key, value in supplied.items()
        if value is not None and value != expected[key]
    }
    if mismatches:
        raise ValueError(f"CLI context cannot override experiment_matrix.yaml: {mismatches}")


@dataclass(slots=True, frozen=True)
class GateDecision:
    gate: str
    status: GateStatus
    estimate: float
    ci_lower: float
    ci_upper: float
    effect_epsilon: float
    rationale: str
    required_action: str
    metadata: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _validate_interval(result: BootstrapResult) -> None:
    if result.ci_lower > result.estimate or result.estimate > result.ci_upper:
        raise ValueError(
            "Bootstrap interval must contain its estimate: "
            f"{result.ci_lower} <= {result.estimate} <= {result.ci_upper}"
        )


def decide_gate1(
    enrichment: BootstrapResult,
    oracle_retention: BootstrapResult,
    *,
    enrichment_epsilon: float,
    minimum_oracle_retention: float,
    analysis_phase: GateAnalysisPhase = "initial_300",
    inconclusive_expansion_selection: str = "gate_expanded",
    inconclusive_expansion_total_questions: int = 1000,
) -> GateDecision:
    """Decide if hard constraints show useful, non-destructive contraction.

    Enrichment is ``Q_H+ / Q_H`` and has null value 1. The retention floor
    protects against a filter that enriches only by deleting many answerable
    candidate sets.
    """

    _validate_interval(enrichment)
    _validate_interval(oracle_retention)
    if enrichment_epsilon < 0:
        raise ValueError("enrichment_epsilon must be non-negative")
    if not 0 <= minimum_oracle_retention <= 1:
        raise ValueError("minimum_oracle_retention must be in [0, 1]")
    _validate_expansion_arguments(
        analysis_phase,
        inconclusive_expansion_selection,
        inconclusive_expansion_total_questions,
    )

    lower_margin = enrichment.ci_lower - 1.0
    upper_margin = enrichment.ci_upper - 1.0
    retention_ok = oracle_retention.ci_lower >= minimum_oracle_retention
    metadata: dict[str, object] = {
        "enrichment_null": 1.0,
        "oracle_retention_estimate": oracle_retention.estimate,
        "oracle_retention_ci_lower": oracle_retention.ci_lower,
        "oracle_retention_ci_upper": oracle_retention.ci_upper,
        "minimum_oracle_retention": minimum_oracle_retention,
        "analysis_phase": analysis_phase,
        "inconclusive_expansion": _expansion_metadata(
            inconclusive_expansion_selection,
            inconclusive_expansion_total_questions,
        ),
    }

    if lower_margin > enrichment_epsilon and retention_ok:
        return GateDecision(
            "gate1_constraint_validity",
            "continue",
            enrichment.estimate,
            enrichment.ci_lower,
            enrichment.ci_upper,
            enrichment_epsilon,
            "The enrichment interval clears the positive margin and the "
            "oracle-retention interval clears its floor.",
            "Proceed to the end-to-end Gate 2 experiment.",
            metadata,
        )
    if upper_margin < -enrichment_epsilon or oracle_retention.ci_upper < minimum_oracle_retention:
        return GateDecision(
            "gate1_constraint_validity",
            "pivot",
            enrichment.estimate,
            enrichment.ci_lower,
            enrichment.ci_upper,
            enrichment_epsilon,
            "The constraint effect is stably harmful, or even the upper "
            "oracle-retention bound misses its floor.",
            "Do not make the hard-filter claim; inspect router/extraction errors "
            "and use the soft formulation unless a new design is separately justified.",
            metadata,
        )
    if (
        abs(enrichment.estimate - 1.0) <= enrichment_epsilon
        and lower_margin >= -enrichment_epsilon
        and upper_margin <= enrichment_epsilon
    ):
        return GateDecision(
            "gate1_constraint_validity",
            "pivot",
            enrichment.estimate,
            enrichment.ci_lower,
            enrichment.ci_upper,
            enrichment_epsilon,
            "The full interval lies inside the preregistered practically-null region.",
            "Report the null contraction result and remove the strong hard-filter claim.",
            metadata,
        )
    return GateDecision(
        "gate1_constraint_validity",
        "inconclusive",
        enrichment.estimate,
        enrichment.ci_lower,
        enrichment.ci_upper,
        enrichment_epsilon,
        "The interval overlaps both useful and null/harmful effects.",
        _inconclusive_action(
            analysis_phase,
            inconclusive_expansion_selection,
            inconclusive_expansion_total_questions,
        ),
        metadata,
    )


def _validate_expansion_arguments(
    analysis_phase: GateAnalysisPhase,
    selection: str,
    total_questions: int,
) -> None:
    if analysis_phase not in {"initial_300", "inconclusive_expansion_1000"}:
        raise ValueError(f"Unknown Gate analysis phase: {analysis_phase!r}")
    if not selection:
        raise ValueError("Gate inconclusive expansion selection cannot be empty")
    if total_questions <= 0:
        raise ValueError("Gate inconclusive expansion size must be positive")


def _expansion_metadata(selection: str, total_questions: int) -> dict[str, object]:
    return {
        "selection": selection,
        "root_split": "gate_dev",
        "total_questions": total_questions,
        "maximum_expansions": 1,
        "allow_interim_method_changes": False,
        "allow_held_out_test_decision": False,
    }


def _inconclusive_action(
    analysis_phase: GateAnalysisPhase,
    selection: str,
    total_questions: int,
) -> str:
    if analysis_phase == "initial_300":
        return (
            "Run the single preregistered expansion on the complete "
            f"{selection}-{total_questions} selection with identical methods, model, "
            "retriever, scorer weights, and thresholds; do not inspect held-out test "
            "outcomes for this decision."
        )
    return (
        "Stop the Gate analysis and report the full dev-1000 interval as inconclusive; "
        "do not expand again or use held-out test outcomes to choose the claim."
    )


def decide_paired_accuracy_gate(
    result: BootstrapResult,
    *,
    gate: Literal["gate2_end_to_end", "gate3_large_backbone"],
    effect_epsilon: float,
) -> GateDecision:
    """Classify a paired accuracy difference whose null value is zero."""

    _validate_interval(result)
    if effect_epsilon < 0:
        raise ValueError("effect_epsilon must be non-negative")
    if result.ci_lower > effect_epsilon:
        status: GateStatus = "continue"
        rationale = "The full paired interval clears the preregistered positive margin."
        action = "Retain the corresponding end-to-end improvement claim."
    elif result.ci_upper < -effect_epsilon:
        status = "pivot"
        rationale = "The full paired interval is below the preregistered negative margin."
        action = (
            "Do not claim an improvement; pivot the mechanism/claim and report the negative result."
        )
    elif (
        abs(result.estimate) <= effect_epsilon
        and result.ci_lower >= -effect_epsilon
        and result.ci_upper <= effect_epsilon
    ):
        status = "pivot"
        rationale = "The full paired interval lies in the preregistered practically-null region."
        action = "Report a practically null result and remove the improvement claim."
    else:
        status = "inconclusive"
        rationale = "The paired interval overlaps meaningful improvement and the null region."
        action = "Report uncertainty without a directional claim."
    return GateDecision(
        gate,
        status,
        result.estimate,
        result.ci_lower,
        result.ci_upper,
        effect_epsilon,
        rationale,
        action,
        {
            "n_questions": result.n_questions,
            "confidence_level": result.confidence_level,
            "p_value_two_sided": result.p_value_two_sided,
        },
    )


def decide_gate2_with_inconclusive_expansion(
    result: BootstrapResult,
    *,
    effect_epsilon: float,
    analysis_phase: GateAnalysisPhase = "initial_300",
    inconclusive_expansion_selection: str = "gate_expanded",
    inconclusive_expansion_total_questions: int = 1000,
) -> GateDecision:
    """Apply the Gate-2 primary comparison with its one safe tune expansion."""

    _validate_expansion_arguments(
        analysis_phase,
        inconclusive_expansion_selection,
        inconclusive_expansion_total_questions,
    )
    decision = decide_paired_accuracy_gate(
        result,
        gate="gate2_end_to_end",
        effect_epsilon=effect_epsilon,
    )
    metadata = dict(decision.metadata)
    metadata.update(
        {
            "analysis_phase": analysis_phase,
            "primary_comparison": ["gcro", "multi_prompt_no_graph"],
            "inconclusive_expansion": _expansion_metadata(
                inconclusive_expansion_selection,
                inconclusive_expansion_total_questions,
            ),
        }
    )
    required_action = decision.required_action
    if decision.status == "inconclusive":
        required_action = _inconclusive_action(
            analysis_phase,
            inconclusive_expansion_selection,
            inconclusive_expansion_total_questions,
        )
    return GateDecision(
        decision.gate,
        decision.status,
        decision.estimate,
        decision.ci_lower,
        decision.ci_upper,
        decision.effect_epsilon,
        decision.rationale,
        required_action,
        metadata,
    )


def decide_gate3_with_scaling_diagnostic(
    large_backbone_gain: BootstrapResult,
    *,
    small_backbone_gain: float,
    effect_epsilon: float,
    trigger_gain_drop: float,
    analysis_phase: Gate3AnalysisPhase = "initial_300",
    inconclusive_expansion_selection: str = "gate_expanded",
    inconclusive_expansion_total_questions: int = 1000,
) -> GateDecision:
    """Apply Gate 3 and explicitly trigger the self-extraction diagnostic.

    Both gains must represent the same primary comparison (GCRO minus
    controlled LightRAG); the caller provenance-checks that pair.  An
    inconclusive initial result has exactly one permitted follow-up: reanalyse
    the full, already-published dev-1000 selection without changing methods or
    thresholds.  Held-out test IDs never enter a Gate decision.
    """

    _validate_expansion_arguments(
        analysis_phase,
        inconclusive_expansion_selection,
        inconclusive_expansion_total_questions,
    )

    decision = decide_paired_accuracy_gate(
        large_backbone_gain,
        gate="gate3_large_backbone",
        effect_epsilon=effect_epsilon,
    )
    gain_drop = float(small_backbone_gain) - large_backbone_gain.estimate
    metadata = dict(decision.metadata)
    metadata.update(
        {
            "small_backbone_gain": float(small_backbone_gain),
            "large_backbone_gain": large_backbone_gain.estimate,
            "gain_drop": gain_drop,
            "trigger_gain_drop": float(trigger_gain_drop),
            "primary_comparison": ["gcro", "lightrag_controlled"],
            "analysis_phase": analysis_phase,
            "inconclusive_expansion": _expansion_metadata(
                inconclusive_expansion_selection,
                inconclusive_expansion_total_questions,
            ),
        }
    )
    if gain_drop >= trigger_gain_drop:
        return GateDecision(
            decision.gate,
            "diagnose",
            decision.estimate,
            decision.ci_lower,
            decision.ci_upper,
            decision.effect_epsilon,
            f"The large-backbone gain fell by {gain_drop:.6f}, meeting the "
            f"self-extraction diagnostic trigger. {decision.rationale}",
            "Run the fixed 300-question same-model self-extraction diagnostic "
            "before interpreting the scaling result.",
            metadata,
        )
    required_action = decision.required_action
    if decision.status == "inconclusive":
        required_action = _inconclusive_action(
            analysis_phase,
            inconclusive_expansion_selection,
            inconclusive_expansion_total_questions,
        )
    return GateDecision(
        decision.gate,
        decision.status,
        decision.estimate,
        decision.ci_lower,
        decision.ci_upper,
        decision.effect_epsilon,
        decision.rationale,
        required_action,
        metadata,
    )
