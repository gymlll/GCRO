"""Single-question GCRO orchestration with reusable stage outputs."""

from __future__ import annotations

from dataclasses import dataclass, field

from .candidates import CandidateGenerator
from .constraints import ConstraintPipeline, ConstraintRun
from .prompting import PromptContext
from .scoring import AnswerAggregator, FeatureExtractor, MultiObjectiveScorer
from .types import (
    Candidate,
    CandidateScore,
    ConstraintDecision,
    KnowledgeGraphRecord,
    Prediction,
    QAExample,
    QueryAnalysisRecord,
    QueryGraphRecord,
    RetrievalHit,
)


@dataclass(slots=True)
class GCROQuestionResult:
    question_id: str
    initial_candidates: list[Candidate]
    constraint_run: ConstraintRun
    scores: list[CandidateScore]
    prediction: Prediction
    # Round-zero scores are kept separately for held-out scorer-validity analyses.
    # ``scores`` remains the post-constraint selection used by aggregation.
    initial_scores: list[CandidateScore] = field(default_factory=list)


def _validate_question_inputs(
    example: QAExample,
    hits: list[RetrievalHit],
    graph: KnowledgeGraphRecord,
    analysis: QueryAnalysisRecord,
    query_graph: QueryGraphRecord,
) -> None:
    expected = example.question_id
    components = {
        "graph": graph.question_id,
        "analysis": analysis.question_id,
        "query_graph": query_graph.question_id,
    }
    mismatched = {
        name: question_id for name, question_id in components.items() if question_id != expected
    }
    wrong_hits = sorted({hit.question_id for hit in hits if hit.question_id != expected})
    if wrong_hits:
        mismatched["retrieval_hits"] = ",".join(wrong_hits)
    if mismatched:
        raise ValueError(f"Question input mismatch for {expected}: {mismatched}")


class GCROPipeline:
    def __init__(
        self,
        candidate_generator: CandidateGenerator,
        constraint_pipeline: ConstraintPipeline,
        feature_extractor: FeatureExtractor,
        scorer: MultiObjectiveScorer,
        aggregator: AnswerAggregator,
    ) -> None:
        self.candidate_generator = candidate_generator
        self.constraint_pipeline = constraint_pipeline
        self.feature_extractor = feature_extractor
        self.scorer = scorer
        self.aggregator = aggregator

    def run_question(
        self,
        example: QAExample,
        hits: list[RetrievalHit],
        graph: KnowledgeGraphRecord,
        analysis: QueryAnalysisRecord,
        query_graph: QueryGraphRecord,
        *,
        candidates: list[Candidate] | None = None,
        regeneration_candidates: list[Candidate] | None = None,
    ) -> GCROQuestionResult:
        _validate_question_inputs(example, hits, graph, analysis, query_graph)
        context = PromptContext(
            question_id=example.question_id,
            question=example.question,
            retrieval_hits=hits,
            graph=graph,
            query_graph=query_graph,
        )
        initial = (
            list(candidates)
            if candidates is not None
            else self.candidate_generator.generate_five(context, include_graph=True, method="gcro")
        )
        if any(candidate.question_id != example.question_id for candidate in initial):
            raise ValueError(f"Candidate question ID does not match {example.question_id}")
        cached_regeneration = (
            None if regeneration_candidates is None else list(regeneration_candidates)
        )
        cached_cursor = 0

        def regenerate(index: int, round_number: int) -> Candidate:
            nonlocal cached_cursor
            if cached_regeneration is None:
                return self.candidate_generator.regenerate_restricted(
                    context,
                    candidate_index=index,
                    generation_round=round_number,
                    method="gcro",
                )
            if cached_cursor >= len(cached_regeneration):
                raise ValueError(
                    "Cached regeneration candidates are incomplete for "
                    f"{example.question_id}: requested index={index}, round={round_number}"
                )
            candidate = cached_regeneration[cached_cursor]
            cached_cursor += 1
            if candidate.question_id != example.question_id:
                raise ValueError(
                    "Cached regeneration candidate belongs to a different question: "
                    f"expected={example.question_id}, observed={candidate.question_id}"
                )
            if candidate.candidate_index != index or candidate.generation_round != round_number:
                raise ValueError(
                    "Cached regeneration candidate has the wrong identity for "
                    f"{example.question_id}: expected=({index}, {round_number}), "
                    f"observed=({candidate.candidate_index}, {candidate.generation_round})"
                )
            return candidate

        constraint_run = self.constraint_pipeline.apply(
            initial,
            policy=example.pred_constraint_policy,
            graph=graph,
            query_graph=query_graph,
            analysis=analysis,
            regenerate=regenerate,
        )
        if cached_regeneration is not None and cached_cursor != len(cached_regeneration):
            raise ValueError(
                "Cached regeneration candidates do not match the constraint path for "
                f"{example.question_id}: consumed={cached_cursor}, "
                f"provided={len(cached_regeneration)}"
            )
        decision_by_index: dict[int, ConstraintDecision] = {
            decision.candidate_index: decision for decision in constraint_run.all_decisions
        }

        def score_candidate(candidate: Candidate, decision: ConstraintDecision) -> CandidateScore:
            features = self.feature_extractor.extract(candidate, decision, hits, graph, query_graph)
            return self.scorer.score(candidate, decision, features)

        initial_scores = [
            score_candidate(candidate, decision)
            for candidate, decision in zip(
                constraint_run.initial_candidates,
                constraint_run.initial_decisions,
                strict=True,
            )
        ]
        initial_score_by_index = {score.candidate_index: score for score in initial_scores}
        scores: list[CandidateScore] = []
        for candidate in constraint_run.selection_candidates:
            if candidate.candidate_index in initial_score_by_index:
                scores.append(initial_score_by_index[candidate.candidate_index])
                continue
            decision = decision_by_index[candidate.candidate_index]
            scores.append(score_candidate(candidate, decision))
        prediction = self.aggregator.aggregate(
            constraint_run.selection_candidates,
            scores,
            method="gcro",
            model_id=self.candidate_generator.model_id,
            fallback_used=constraint_run.fallback_used,
            regeneration_used=constraint_run.regeneration_used,
        )
        return GCROQuestionResult(
            question_id=example.question_id,
            initial_candidates=initial,
            constraint_run=constraint_run,
            scores=scores,
            prediction=prediction,
            initial_scores=initial_scores,
        )

    def score_without_hard_filter(
        self,
        example: QAExample,
        hits: list[RetrievalHit],
        graph: KnowledgeGraphRecord,
        analysis: QueryAnalysisRecord,
        query_graph: QueryGraphRecord,
        candidates: list[Candidate],
        *,
        method: str = "graph_score_no_filter",
    ) -> Prediction:
        _validate_question_inputs(example, hits, graph, analysis, query_graph)
        if any(candidate.question_id != example.question_id for candidate in candidates):
            raise ValueError(f"Candidate question ID does not match {example.question_id}")
        decisions = [
            self.constraint_pipeline.engine.evaluate(
                candidate,
                example.pred_constraint_policy,
                graph,
                query_graph,
                analysis,
            )
            for candidate in candidates
        ]
        scores = [
            self.scorer.score(
                candidate,
                decision,
                self.feature_extractor.extract(candidate, decision, hits, graph, query_graph),
            )
            for candidate, decision in zip(candidates, decisions, strict=True)
        ]
        return self.aggregator.aggregate(
            candidates,
            scores,
            method=method,
            model_id=self.candidate_generator.model_id,
        )
