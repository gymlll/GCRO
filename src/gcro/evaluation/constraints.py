"""Constraint-behaviour metrics over indexed candidate multisets.

The contraction statistics in the revision plan are defined on the five
round-zero candidate *instances*.  Equal answer strings are therefore never
deduplicated here.  Restricted-regeneration candidates are accounted for as a
cost/fallback behaviour, but are not retroactively inserted into either
``A_u`` or ``A_c``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Iterable, Mapping, Sequence

from .qa import is_correct_answer, normalize_answer

HARD_POLICIES = frozenset({"entity_path", "comparison"})


def _mapping(record: object) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    if is_dataclass(record):
        return asdict(record)
    raise TypeError(f"Expected a mapping or dataclass, got {type(record).__name__}")


def _metadata_flag(record: Mapping[str, Any], key: str, default: bool = False) -> bool:
    if key in record:
        return bool(record[key])
    metadata = record.get("metadata", {})
    if isinstance(metadata, Mapping) and key in metadata:
        return bool(metadata[key])
    return default


@dataclass(slots=True, frozen=True)
class ConstraintQuestion:
    """One question's analysis-only view of the hard-filter stage."""

    question_id: str
    policy: str
    references: tuple[str, ...]
    unconstrained_answers: tuple[str, ...]
    constrained_answers: tuple[str, ...]
    unconstrained_correct: tuple[bool, ...]
    constrained_correct: tuple[bool, ...]
    unconstrained_unique: int
    constrained_unique: int
    initial_empty: bool
    regeneration_used: bool
    fallback_used: bool
    conclusive_decisions: int
    total_decisions: int

    @property
    def is_hard(self) -> bool:
        return self.policy in HARD_POLICIES

    @property
    def oracle_available(self) -> bool:
        return any(self.unconstrained_correct)


def build_constraint_questions(
    examples: Iterable[object],
    candidates: Iterable[object],
    decisions: Iterable[object],
    predictions: Iterable[object],
    *,
    method: str = "gcro",
    expected_candidates: int | None = 5,
) -> list[ConstraintQuestion]:
    """Join canonical artifacts and validate the preregistered filter semantics."""

    example_by_question: dict[str, Mapping[str, Any]] = {}
    for raw in examples:
        row = _mapping(raw)
        question_id = str(row["question_id"])
        if question_id in example_by_question:
            raise ValueError(f"Duplicate example question_id: {question_id}")
        example_by_question[question_id] = row

    candidate_by_question: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    identities: set[tuple[str, int]] = set()
    for raw in candidates:
        row = _mapping(raw)
        if str(row.get("method", method)) != method:
            continue
        if int(row.get("generation_round", 0)) != 0:
            continue
        question_id = str(row["question_id"])
        candidate_index = int(row["candidate_index"])
        identity = (question_id, candidate_index)
        if identity in identities:
            raise ValueError(f"Duplicate round-zero candidate instance: {identity}")
        identities.add(identity)
        candidate_by_question[question_id].append(row)
    for rows in candidate_by_question.values():
        rows.sort(key=lambda row: int(row["candidate_index"]))

    decision_by_candidate: dict[tuple[str, int], Mapping[str, Any]] = {}
    for raw in decisions:
        row = _mapping(raw)
        if str(row.get("method", method)) != method:
            continue
        key = (str(row["question_id"]), int(row["candidate_index"]))
        if key in decision_by_candidate:
            raise ValueError(f"Duplicate constraint decision: {key}")
        decision_by_candidate[key] = row

    prediction_by_question: dict[str, Mapping[str, Any]] = {}
    for raw in predictions:
        row = _mapping(raw)
        if str(row.get("method", "")) != method:
            continue
        question_id = str(row["question_id"])
        if question_id in prediction_by_question:
            raise ValueError(f"Duplicate prediction for {method}/{question_id}")
        prediction_by_question[question_id] = row

    expected_question_ids = set(example_by_question)
    candidate_question_ids = set(candidate_by_question)
    prediction_question_ids = set(prediction_by_question)
    if candidate_question_ids != expected_question_ids:
        raise ValueError(
            "Constraint candidate/example question IDs must match exactly; "
            f"missing={sorted(expected_question_ids - candidate_question_ids)[:5]}, "
            f"extra={sorted(candidate_question_ids - expected_question_ids)[:5]}"
        )
    if prediction_question_ids != expected_question_ids:
        raise ValueError(
            "Constraint prediction/example question IDs must match exactly; "
            f"missing={sorted(expected_question_ids - prediction_question_ids)[:5]}, "
            f"extra={sorted(prediction_question_ids - expected_question_ids)[:5]}"
        )
    unexpected_decisions = sorted(set(decision_by_candidate) - identities)
    if unexpected_decisions:
        raise ValueError(
            "Constraint decisions contain candidate identities outside the round-zero multiset; "
            f"unexpected={unexpected_decisions[:5]}"
        )

    output: list[ConstraintQuestion] = []
    for question_id, example in sorted(example_by_question.items()):
        policy = str(example["pred_constraint_policy"])
        if policy not in HARD_POLICIES | {"soft_only"}:
            raise ValueError(f"Unknown pred_constraint_policy for {question_id}: {policy}")
        raw_references = example.get("answers", [])
        references = (
            (str(raw_references),)
            if isinstance(raw_references, str)
            else tuple(str(value) for value in raw_references)
        )
        if not references:
            raise ValueError(f"No reference answers for {question_id}")

        question_candidates = candidate_by_question.get(question_id, [])
        if expected_candidates is not None and len(question_candidates) != expected_candidates:
            raise ValueError(
                f"Expected {expected_candidates} round-zero candidate instances for {question_id}; "
                f"found {len(question_candidates)}"
            )
        if not question_candidates:
            raise ValueError(f"No round-zero candidates for {question_id}")
        if expected_candidates is not None:
            observed_indices = [int(row["candidate_index"]) for row in question_candidates]
            expected_indices = list(range(expected_candidates))
            if observed_indices != expected_indices:
                raise ValueError(
                    f"Round-zero candidate indices for {question_id} must be "
                    f"{expected_indices}; found {observed_indices}"
                )

        constrained: list[Mapping[str, Any]] = []
        conclusive = 0
        if policy in HARD_POLICIES:
            for candidate in question_candidates:
                key = (question_id, int(candidate["candidate_index"]))
                if key not in decision_by_candidate:
                    raise ValueError(f"Missing hard-constraint decision: {key}")
                decision = decision_by_candidate[key]
                if str(decision.get("policy", policy)) != policy:
                    raise ValueError(f"Decision policy mismatch for {key}")
                conclusive += int(bool(decision.get("conclusive", False)))
                if bool(decision.get("feasible", False)):
                    constrained.append(candidate)
        else:
            # Soft-only branches cannot silently participate in hard contraction.
            for candidate in question_candidates:
                key = (question_id, int(candidate["candidate_index"]))
                decision = decision_by_candidate.get(key)
                if decision is not None and not bool(decision.get("feasible", True)):
                    raise ValueError(f"Soft-only candidate was marked infeasible: {key}")
            constrained = list(question_candidates)

        if question_id not in prediction_by_question:
            raise ValueError(f"Missing final prediction/outcome record for {method}/{question_id}")
        prediction = prediction_by_question[question_id]
        regeneration_used = _metadata_flag(prediction, "regeneration_used")
        fallback_used = _metadata_flag(prediction, "fallback_used")
        initial_empty = policy in HARD_POLICIES and not constrained
        if "initial_empty" in prediction or (
            isinstance(prediction.get("metadata"), Mapping)
            and "initial_empty" in prediction.get("metadata", {})
        ):
            recorded_empty = _metadata_flag(prediction, "initial_empty")
            if recorded_empty != initial_empty:
                raise ValueError(f"Recorded/recomputed initial_empty mismatch for {question_id}")
        if regeneration_used and not initial_empty:
            raise ValueError(f"Regeneration without an initially empty hard set for {question_id}")
        if initial_empty and not regeneration_used:
            raise ValueError(
                "Initially empty hard set did not trigger restricted regeneration for "
                f"{question_id}"
            )
        if fallback_used and not regeneration_used:
            raise ValueError(f"Fallback without restricted regeneration for {question_id}")

        unconstrained_answers = tuple(str(row.get("answer", "")) for row in question_candidates)
        constrained_answers = tuple(str(row.get("answer", "")) for row in constrained)
        output.append(
            ConstraintQuestion(
                question_id=question_id,
                policy=policy,
                references=references,
                unconstrained_answers=unconstrained_answers,
                constrained_answers=constrained_answers,
                unconstrained_correct=tuple(
                    is_correct_answer(answer, references) for answer in unconstrained_answers
                ),
                constrained_correct=tuple(
                    is_correct_answer(answer, references) for answer in constrained_answers
                ),
                unconstrained_unique=len(
                    {normalize_answer(answer) for answer in unconstrained_answers}
                ),
                constrained_unique=len(
                    {normalize_answer(answer) for answer in constrained_answers}
                ),
                initial_empty=initial_empty,
                regeneration_used=regeneration_used,
                fallback_used=fallback_used,
                conclusive_decisions=conclusive,
                total_decisions=len(question_candidates) if policy in HARD_POLICIES else 0,
            )
        )
    return output


def flatten_question_results(
    results: Iterable[object],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Extract initial candidates/decisions/predictions from GCRO run artifacts."""

    candidates: list[Mapping[str, Any]] = []
    decisions: list[Mapping[str, Any]] = []
    predictions: list[Mapping[str, Any]] = []
    for raw in results:
        outer = _mapping(raw)
        nested = outer.get("result")
        row = _mapping(nested) if nested is not None else outer
        outer_question_id = outer.get("question_id")
        inner_question_id = row.get("question_id")
        if (
            outer_question_id is not None
            and inner_question_id is not None
            and str(outer_question_id) != str(inner_question_id)
        ):
            raise ValueError(
                "Outer/noise result question_id does not match its nested GCRO result"
            )
        run = row.get("constraint_run")
        prediction = row.get("prediction")
        if not isinstance(run, Mapping) or not isinstance(prediction, Mapping):
            raise ValueError("Question results require constraint_run and prediction mappings")
        candidates.extend(_mapping(value) for value in run.get("initial_candidates", []))
        decisions.extend(_mapping(value) for value in run.get("initial_decisions", []))
        prediction_row = dict(prediction)
        prediction_row["initial_empty"] = bool(run.get("empty_after_initial_filter", False))
        prediction_row["regeneration_used"] = bool(run.get("regeneration_used", False))
        prediction_row["fallback_used"] = bool(run.get("fallback_used", False))
        predictions.append(prediction_row)
    return candidates, decisions, predictions


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    return float(numerator) / float(denominator) if denominator else None


def _summarize_subset(questions: Sequence[ConstraintQuestion]) -> dict[str, object]:
    hard = [question for question in questions if question.is_hard]
    oracle_positive = [question for question in questions if question.oracle_available]
    hard_oracle_positive = [question for question in hard if question.oracle_available]

    pre_all = sum(len(question.unconstrained_answers) for question in questions)
    post_all = sum(len(question.constrained_answers) for question in questions)
    pre_h_plus = sum(len(question.unconstrained_answers) for question in hard_oracle_positive)
    post_h_plus = sum(len(question.constrained_answers) for question in hard_oracle_positive)
    correct_pre_h_plus = sum(
        sum(question.unconstrained_correct) for question in hard_oracle_positive
    )
    correct_post_h_plus = sum(
        sum(question.constrained_correct) for question in hard_oracle_positive
    )
    unique_pre_h_plus = sum(question.unconstrained_unique for question in hard_oracle_positive)
    unique_post_h_plus = sum(question.constrained_unique for question in hard_oracle_positive)
    unique_pre_h = sum(question.unconstrained_unique for question in hard)
    unique_post_h = sum(question.constrained_unique for question in hard)
    correct_unique_pre_h_plus = sum(
        len(
            {
                normalize_answer(answer)
                for answer, correct in zip(
                    question.unconstrained_answers,
                    question.unconstrained_correct,
                    strict=True,
                )
                if correct
            }
        )
        for question in hard_oracle_positive
    )
    correct_unique_post_h_plus = sum(
        len(
            {
                normalize_answer(answer)
                for answer, correct in zip(
                    question.constrained_answers,
                    question.constrained_correct,
                    strict=True,
                )
                if correct
            }
        )
        for question in hard_oracle_positive
    )
    incorrect_pre_h = sum(
        len(question.unconstrained_correct) - sum(question.unconstrained_correct)
        for question in hard
    )
    incorrect_post_h = sum(
        len(question.constrained_correct) - sum(question.constrained_correct) for question in hard
    )

    gamma_h_plus = _ratio(post_h_plus, pre_h_plus)
    rho_h_plus = _ratio(correct_post_h_plus, correct_pre_h_plus)
    enrichment = (
        rho_h_plus / gamma_h_plus
        if rho_h_plus is not None and gamma_h_plus not in {None, 0.0}
        else None
    )
    gamma_unique_h_plus = _ratio(unique_post_h_plus, unique_pre_h_plus)
    rho_unique_h_plus = _ratio(correct_unique_post_h_plus, correct_unique_pre_h_plus)
    enrichment_unique_h_plus = (
        rho_unique_h_plus / gamma_unique_h_plus
        if rho_unique_h_plus is not None and gamma_unique_h_plus not in {None, 0.0}
        else None
    )

    gamma_all = _ratio(post_all, pre_all)
    return {
        "n_questions": len(questions),
        "n_q_h": len(hard),
        "n_q_plus": len(oracle_positive),
        "n_q_h_plus": len(hard_oracle_positive),
        "hard_constraint_rate": _ratio(len(hard), len(questions)),
        "gamma_all": gamma_all,
        "candidate_reduction_all": 1.0 - gamma_all if gamma_all is not None else None,
        "gamma_h_plus": gamma_h_plus,
        "candidate_reduction_h_plus": (
            1.0 - gamma_h_plus if gamma_h_plus is not None else None
        ),
        "rho_h_plus": rho_h_plus,
        "enrichment_h_plus": enrichment,
        "gamma_unique_h_plus_sensitivity": gamma_unique_h_plus,
        "rho_unique_h_plus_sensitivity": rho_unique_h_plus,
        "enrichment_unique_h_plus_sensitivity": enrichment_unique_h_plus,
        "oracle_coverage": _ratio(len(oracle_positive), len(questions)),
        "oracle_retention": _ratio(
            sum(any(question.constrained_correct) for question in hard_oracle_positive),
            len(hard_oracle_positive),
        ),
        "empty_rate": _ratio(sum(question.initial_empty for question in hard), len(hard)),
        "regeneration_rate": _ratio(
            sum(question.regeneration_used for question in hard), len(hard)
        ),
        "fallback_rate": _ratio(sum(question.fallback_used for question in hard), len(hard)),
        "incorrect_candidate_pass_rate": _ratio(incorrect_post_h, incorrect_pre_h),
        "hard_decision_conclusive_rate": _ratio(
            sum(question.conclusive_decisions for question in hard),
            sum(question.total_decisions for question in hard),
        ),
        "candidate_instances_unconstrained": pre_all,
        "candidate_instances_constrained": post_all,
        "candidate_instances_unconstrained_h_plus": pre_h_plus,
        "candidate_instances_constrained_h_plus": post_h_plus,
        "correct_instances_unconstrained_h_plus": correct_pre_h_plus,
        "correct_instances_constrained_h_plus": correct_post_h_plus,
        "unique_answers_unconstrained_h_plus": unique_pre_h_plus,
        "unique_answers_constrained_h_plus": unique_post_h_plus,
        "unique_answers_unconstrained_q_h": unique_pre_h,
        "unique_answers_constrained_q_h": unique_post_h,
        "correct_unique_answers_unconstrained_h_plus": correct_unique_pre_h_plus,
        "correct_unique_answers_constrained_h_plus": correct_unique_post_h_plus,
        "mean_unique_unconstrained_q_h": (
            sum(question.unconstrained_unique for question in hard) / len(hard) if hard else None
        ),
        "mean_unique_constrained_q_h": (
            sum(question.constrained_unique for question in hard) / len(hard) if hard else None
        ),
    }


def summarize_constraint_behavior(questions: Sequence[ConstraintQuestion]) -> dict[str, object]:
    """Compute the complete constraint-behaviour table and policy strata."""

    if not questions:
        raise ValueError("Constraint behaviour requires at least one question")
    question_ids = [question.question_id for question in questions]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("ConstraintQuestion records must have unique question IDs")

    by_policy: dict[str, dict[str, object]] = {}
    for policy in sorted({question.policy for question in questions}):
        by_policy[policy] = _summarize_subset(
            [question for question in questions if question.policy == policy]
        )
    return {
        "overall": _summarize_subset(questions),
        "by_pred_constraint_policy": by_policy,
        "definitions": {
            "candidate_unit": "indexed round-zero candidate instance",
            "gamma_all_domain": "all questions; soft-only candidates pass unchanged",
            "hard_metrics_domain": "Q_H or Q_H+ as named",
            "oracle_conditioning": "analysis only; gold answers never enter routing/filtering",
            "regeneration_in_contraction": "excluded; reported separately",
            "enrichment_interpretation": (
                "relative density of correct surviving candidate instances; "
                "not an accuracy guarantee"
            ),
        },
    }
