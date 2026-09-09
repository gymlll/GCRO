"""Dispatch a candidate to the policy-specific constraint predicate."""

from __future__ import annotations

from ..types import (
    Candidate,
    ConstraintDecision,
    KnowledgeGraphRecord,
    QueryAnalysisRecord,
    QueryGraphRecord,
)
from .comparison import comparison_decision
from .entity_path import entity_path_decision


class ConstraintEngine:
    def __init__(
        self,
        *,
        maximum_path_length: int = 3,
        entity_match_threshold: float = 95.0,
        fail_closed_comparison: bool = True,
    ) -> None:
        self.maximum_path_length = maximum_path_length
        self.entity_match_threshold = entity_match_threshold
        self.fail_closed_comparison = fail_closed_comparison

    def evaluate(
        self,
        candidate: Candidate,
        policy: str,
        graph: KnowledgeGraphRecord,
        query_graph: QueryGraphRecord,
        analysis: QueryAnalysisRecord,
    ) -> ConstraintDecision:
        if policy == "entity_path":
            return entity_path_decision(
                candidate,
                graph,
                query_graph,
                maximum_path_length=self.maximum_path_length,
                match_threshold=self.entity_match_threshold,
            )
        if policy == "comparison":
            return comparison_decision(
                candidate,
                analysis.comparison,
                graph,
                query_graph,
                match_threshold=self.entity_match_threshold,
                fail_closed_when_inconclusive=self.fail_closed_comparison,
            )
        if policy != "soft_only":
            raise ValueError(f"Unknown constraint policy: {policy}")
        return ConstraintDecision(
            question_id=candidate.question_id,
            candidate_index=candidate.candidate_index,
            policy="soft_only",
            feasible=True,
            conclusive=False,
            reasons=["soft_only_policy_no_hard_filter"],
        )

