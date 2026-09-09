"""Explicit deserializers for staged JSONL records."""

from __future__ import annotations

from typing import Any

from .constraints.pipeline import ConstraintRun
from .pipeline import GCROQuestionResult
from .types import (
    Candidate,
    CandidateScore,
    ComparisonSpec,
    ConstraintDecision,
    GraphEntity,
    GraphTriple,
    KnowledgeGraphRecord,
    Prediction,
    QueryAnalysisRecord,
    QueryGraphRecord,
    ReasoningPath,
    RetrievalHit,
    UsageRecord,
)


def retrieval_hit_from_dict(raw: dict[str, Any]) -> RetrievalHit:
    return RetrievalHit(**raw)


def graph_from_dict(raw: dict[str, Any]) -> KnowledgeGraphRecord:
    return KnowledgeGraphRecord(
        question_id=str(raw["question_id"]),
        extractor_id=str(raw["extractor_id"]),
        entities=[GraphEntity(**entity) for entity in raw.get("entities", [])],
        triples=[GraphTriple(**triple) for triple in raw.get("triples", [])],
        malformed_outputs=int(raw.get("malformed_outputs", 0)),
        extraction_calls=int(raw.get("extraction_calls", 0)),
        metadata=dict(raw.get("metadata", {})),
    )


def analysis_from_dict(raw: dict[str, Any]) -> QueryAnalysisRecord:
    comparison_raw = raw.get("comparison")
    if comparison_raw is not None and not isinstance(comparison_raw, dict):
        raise ValueError("Serialized query analysis comparison must be an object or null")
    return QueryAnalysisRecord(
        question_id=str(raw["question_id"]),
        seed_mentions=[str(value) for value in raw.get("seed_mentions", [])],
        comparison=(
            ComparisonSpec(**comparison_raw) if comparison_raw is not None else None
        ),
        model_id=str(raw.get("model_id", "")),
        metadata=dict(raw.get("metadata", {})),
    )


def query_graph_from_dict(raw: dict[str, Any]) -> QueryGraphRecord:
    return QueryGraphRecord(
        question_id=str(raw["question_id"]),
        seed_entity_ids=[str(value) for value in raw.get("seed_entity_ids", [])],
        entity_ids=[str(value) for value in raw.get("entity_ids", [])],
        triple_ids=[str(value) for value in raw.get("triple_ids", [])],
        paths=[ReasoningPath(**path) for path in raw.get("paths", [])],
        unmatched_seed_mentions=[str(value) for value in raw.get("unmatched_seed_mentions", [])],
        metadata=dict(raw.get("metadata", {})),
    )


def candidate_from_dict(raw: dict[str, Any]) -> Candidate:
    return Candidate(**raw)


def constraint_decision_from_dict(raw: dict[str, Any]) -> ConstraintDecision:
    return ConstraintDecision(**raw)


def candidate_score_from_dict(raw: dict[str, Any]) -> CandidateScore:
    return CandidateScore(**raw)


def prediction_from_dict(raw: dict[str, Any]) -> Prediction:
    return Prediction(**raw)


def usage_from_dict(raw: dict[str, Any]) -> UsageRecord:
    return UsageRecord(**raw)


def constraint_run_from_dict(raw: dict[str, Any]) -> ConstraintRun:
    run = ConstraintRun(
        question_id=str(raw["question_id"]),
        policy=str(raw["policy"]),
        initial_candidates=[candidate_from_dict(value) for value in raw.get("initial_candidates", [])],
        initial_decisions=[
            constraint_decision_from_dict(value) for value in raw.get("initial_decisions", [])
        ],
        initial_survivor_indices=[int(value) for value in raw.get("initial_survivor_indices", [])],
        regeneration_candidates=[
            candidate_from_dict(value) for value in raw.get("regeneration_candidates", [])
        ],
        regeneration_decisions=[
            constraint_decision_from_dict(value)
            for value in raw.get("regeneration_decisions", [])
        ],
        selection_candidates=[
            candidate_from_dict(value) for value in raw.get("selection_candidates", [])
        ],
        empty_after_initial_filter=bool(raw.get("empty_after_initial_filter", False)),
        regeneration_used=bool(raw.get("regeneration_used", False)),
        fallback_used=bool(raw.get("fallback_used", False)),
    )
    nested = [
        *run.initial_candidates,
        *run.initial_decisions,
        *run.regeneration_candidates,
        *run.regeneration_decisions,
        *run.selection_candidates,
    ]
    if any(record.question_id != run.question_id for record in nested):
        raise ValueError("Serialized constraint run contains mixed question IDs")
    return run


def question_result_from_dict(raw: dict[str, Any]) -> GCROQuestionResult:
    result = GCROQuestionResult(
        question_id=str(raw["question_id"]),
        initial_candidates=[candidate_from_dict(value) for value in raw.get("initial_candidates", [])],
        constraint_run=constraint_run_from_dict(raw["constraint_run"]),
        scores=[candidate_score_from_dict(value) for value in raw.get("scores", [])],
        prediction=prediction_from_dict(raw["prediction"]),
        initial_scores=[
            candidate_score_from_dict(value)
            for value in raw.get("initial_scores", [])
        ],
    )
    nested = [
        *result.initial_candidates,
        result.constraint_run,
        *result.initial_scores,
        *result.scores,
        result.prediction,
    ]
    if any(record.question_id != result.question_id for record in nested):
        raise ValueError("Serialized GCRO result contains mixed question IDs")
    return result
