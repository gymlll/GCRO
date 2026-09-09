"""Apply the frozen graph predicate to saved answers for SVR evaluation."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping

from ..constraints import ConstraintEngine
from ..experiments.core import GraphStageRecord
from ..types import Candidate, ConstraintDecision, QAExample
from .qa import normalize_answer


def candidate_from_saved(
    row: Mapping[str, Any],
    *,
    question_id: str,
    candidate_index: int,
    model_id: str,
) -> Candidate:
    metadata = row.get("metadata", {})
    metadata = metadata if isinstance(metadata, Mapping) else {}

    def strings(name: str) -> list[str]:
        value = row.get(name, metadata.get(name, []))
        if value is None:
            return []
        if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"Saved candidate {question_id}/{candidate_index} has invalid {name}")
        return [str(item) for item in value]

    answer = str(row.get("answer", "")).strip()
    if not answer:
        raise ValueError(f"Saved candidate {question_id}/{candidate_index} has an empty answer")
    return Candidate(
        question_id=question_id,
        candidate_index=candidate_index,
        strategy=str(row.get("strategy", "saved_answer")),
        answer=answer,
        normalized_answer=normalize_answer(answer),
        reasoning=str(row.get("reasoning", metadata.get("reasoning", ""))),
        cited_document_ids=strings("cited_document_ids"),
        supporting_entities=strings("supporting_entities"),
        raw_text=str(row.get("raw_text", "")),
        generation_round=int(row.get("generation_round", 0)),
        model_id=model_id,
        metadata=dict(metadata),
    )


def evaluate_saved_answer(
    candidate: Candidate,
    example: QAExample,
    graph_record: GraphStageRecord,
    engine: ConstraintEngine,
) -> tuple[bool, bool, bool, ConstraintDecision]:
    """Return violation/applicability/unresolved labels without gold access.

    The online hard filter is deliberately fail-closed, so an inconclusive
    comparison decision can have ``feasible=False``.  That operational choice
    must not turn lack of evidence into a *measured* structural violation.
    Offline SVR therefore counts only conclusive, infeasible decisions and
    exposes inconclusive hard-policy decisions separately as unresolved.
    """

    decision = engine.evaluate(
        candidate,
        example.pred_constraint_policy,
        graph_record.graph,
        graph_record.query_graph,
        graph_record.analysis,
    )
    applicable = example.pred_constraint_policy in {"entity_path", "comparison"}
    unresolved = applicable and not decision.conclusive
    violation = applicable and decision.conclusive and not decision.feasible
    return violation, applicable, unresolved, decision


def decision_payload(decision: ConstraintDecision) -> dict[str, object]:
    return asdict(decision)
