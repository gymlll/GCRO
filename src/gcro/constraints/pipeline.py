"""Filter -> empty -> restricted regeneration -> still empty -> soft fallback."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..types import (
    Candidate,
    ConstraintDecision,
    KnowledgeGraphRecord,
    QueryAnalysisRecord,
    QueryGraphRecord,
)
from .engine import ConstraintEngine


@dataclass(slots=True)
class ConstraintRun:
    question_id: str
    policy: str
    initial_candidates: list[Candidate]
    initial_decisions: list[ConstraintDecision]
    initial_survivor_indices: list[int]
    regeneration_candidates: list[Candidate] = field(default_factory=list)
    regeneration_decisions: list[ConstraintDecision] = field(default_factory=list)
    selection_candidates: list[Candidate] = field(default_factory=list)
    empty_after_initial_filter: bool = False
    regeneration_used: bool = False
    fallback_used: bool = False

    @property
    def all_decisions(self) -> list[ConstraintDecision]:
        return [*self.initial_decisions, *self.regeneration_decisions]


class ConstraintPipeline:
    def __init__(
        self,
        engine: ConstraintEngine,
        *,
        maximum_regeneration_rounds: int = 1,
        candidates_per_round: int = 1,
    ) -> None:
        if maximum_regeneration_rounds <= 0:
            raise ValueError(
                "maximum_regeneration_rounds must be positive so fallback follows regeneration"
            )
        if candidates_per_round <= 0:
            raise ValueError("candidates_per_round must be positive")
        self.engine = engine
        self.maximum_regeneration_rounds = maximum_regeneration_rounds
        self.candidates_per_round = candidates_per_round

    def apply(
        self,
        candidates: list[Candidate],
        *,
        policy: str,
        graph: KnowledgeGraphRecord,
        query_graph: QueryGraphRecord,
        analysis: QueryAnalysisRecord,
        regenerate: Callable[[int, int], Candidate] | None = None,
    ) -> ConstraintRun:
        if not candidates:
            raise ValueError("Constraint pipeline requires at least one initial candidate")
        question_ids = {candidate.question_id for candidate in candidates}
        if len(question_ids) != 1:
            raise ValueError("Constraint pipeline candidates must belong to one question")
        candidate_indices = [candidate.candidate_index for candidate in candidates]
        if len(candidate_indices) != len(set(candidate_indices)):
            raise ValueError("Constraint pipeline candidate indices must be unique")
        decisions = [
            self.engine.evaluate(candidate, policy, graph, query_graph, analysis)
            for candidate in candidates
        ]
        if any(
            decision.question_id != candidate.question_id
            or decision.candidate_index != candidate.candidate_index
            or decision.policy != policy
            for candidate, decision in zip(candidates, decisions, strict=True)
        ):
            raise ValueError("Constraint engine returned a decision for the wrong candidate")
        survivors = [
            candidate
            for candidate, decision in zip(candidates, decisions, strict=True)
            if decision.feasible
        ]
        run = ConstraintRun(
            question_id=candidates[0].question_id,
            policy=policy,
            initial_candidates=list(candidates),
            initial_decisions=decisions,
            initial_survivor_indices=[candidate.candidate_index for candidate in survivors],
            selection_candidates=list(survivors),
            empty_after_initial_filter=not survivors,
        )
        if policy == "soft_only" or survivors:
            return run
        if regenerate is None and self.maximum_regeneration_rounds:
            raise ValueError("Hard-filter empty set requires a regeneration callback")

        next_index = max(candidate.candidate_index for candidate in candidates) + 1
        for round_number in range(1, self.maximum_regeneration_rounds + 1):
            run.regeneration_used = True
            round_candidates = [
                regenerate(next_index + offset, round_number)  # type: ignore[misc]
                for offset in range(self.candidates_per_round)
            ]
            expected_indices = list(range(next_index, next_index + self.candidates_per_round))
            observed_indices = [candidate.candidate_index for candidate in round_candidates]
            if observed_indices != expected_indices:
                raise ValueError(
                    "Regeneration callback returned unexpected candidate indices: "
                    f"expected={expected_indices}, observed={observed_indices}"
                )
            question_id = candidates[0].question_id
            if any(candidate.question_id != question_id for candidate in round_candidates):
                raise ValueError(
                    "Regeneration callback returned a candidate for a different question"
                )
            next_index += len(round_candidates)
            round_decisions = [
                self.engine.evaluate(candidate, policy, graph, query_graph, analysis)
                for candidate in round_candidates
            ]
            if any(
                decision.question_id != candidate.question_id
                or decision.candidate_index != candidate.candidate_index
                or decision.policy != policy
                for candidate, decision in zip(round_candidates, round_decisions, strict=True)
            ):
                raise ValueError(
                    "Constraint engine returned a regeneration decision for the wrong candidate"
                )
            run.regeneration_candidates.extend(round_candidates)
            run.regeneration_decisions.extend(round_decisions)
            round_survivors = [
                candidate
                for candidate, decision in zip(round_candidates, round_decisions, strict=True)
                if decision.feasible
            ]
            if round_survivors:
                run.selection_candidates = round_survivors
                return run

        run.fallback_used = True
        run.selection_candidates = [*candidates, *run.regeneration_candidates]
        return run
