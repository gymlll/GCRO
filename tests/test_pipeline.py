from __future__ import annotations

from dataclasses import asdict
from typing import get_args

import pytest

from gcro.constraints.pipeline import ConstraintPipeline
from gcro.experiments.core import load_candidates
from gcro.io import write_jsonl
from gcro.pipeline import GCROPipeline
from gcro.prompting import STRATEGIES
from gcro.scoring.aggregate import AnswerAggregator
from gcro.serde import question_result_from_dict
from gcro.types import (
    JSONValue,
    Candidate,
    CandidateScore,
    ConstraintDecision,
    KnowledgeGraphRecord,
    QAExample,
    QueryAnalysisRecord,
    QueryGraphRecord,
)


def _candidate(index: int, answer: str, *, strategy: str = "unit") -> Candidate:
    return Candidate(
        question_id="q1",
        candidate_index=index,
        strategy=strategy,
        answer=answer,
        normalized_answer=answer.casefold(),
    )


def _example(policy: str = "entity_path") -> QAExample:
    return QAExample(
        question_id="q1",
        dataset="fixture",
        split="test",
        question="Who is the answer?",
        answers=["good"],
        documents=[],
        gold_surface_type="entity",
        gold_reasoning_type="bridge",
        pred_constraint_policy=policy,
    )


def _records():
    return (
        KnowledgeGraphRecord("q1", "x", [], []),
        QueryAnalysisRecord("q1", []),
        QueryGraphRecord("q1", [], [], [], []),
    )


class _Engine:
    def evaluate(self, candidate, policy, graph, query_graph, analysis):
        feasible = policy == "soft_only" or candidate.answer == "good"
        return ConstraintDecision(
            candidate.question_id,
            candidate.candidate_index,
            policy,
            feasible,
            policy != "soft_only",
        )


class _Generator:
    model_id = "model"

    def __init__(self, regeneration_answer: str = "still bad") -> None:
        self.regeneration_answer = regeneration_answer
        self.generate_calls = 0
        self.regeneration_calls: list[tuple[int, int]] = []

    def generate_five(self, context, *, include_graph, method):
        self.generate_calls += 1
        raise AssertionError("an explicit candidate list must not trigger generation")

    def regenerate_restricted(
        self, context, *, candidate_index, generation_round, method
    ):
        self.regeneration_calls.append((candidate_index, generation_round))
        return Candidate(
            question_id=context.question_id,
            candidate_index=candidate_index,
            strategy="restricted_regeneration",
            answer=self.regeneration_answer,
            normalized_answer=self.regeneration_answer.casefold(),
            generation_round=generation_round,
            model_id=self.model_id,
        )


class _Features:
    def extract(self, candidate, decision, hits, graph, query_graph):
        return None


class _Scorer:
    def score(self, candidate, decision, features):
        return CandidateScore(
            candidate.question_id,
            candidate.candidate_index,
            float(candidate.candidate_index),
            {},
            {},
            decision.feasible,
        )


def _pipeline(generator: _Generator) -> GCROPipeline:
    return GCROPipeline(
        generator,
        ConstraintPipeline(_Engine(), maximum_regeneration_rounds=1),
        _Features(),
        _Scorer(),
        AnswerAggregator(),
    )


def test_explicit_empty_candidates_fail_without_silently_calling_model() -> None:
    generator = _Generator()
    graph, analysis, query_graph = _records()

    with pytest.raises(ValueError, match="at least one initial candidate"):
        _pipeline(generator).run_question(
            _example(), graph=graph, analysis=analysis, query_graph=query_graph, hits=[], candidates=[]
        )

    assert generator.generate_calls == 0


def test_pipeline_rejects_cross_question_stage_records_before_scoring() -> None:
    generator = _Generator()
    graph, analysis, query_graph = _records()
    analysis.question_id = "other"

    with pytest.raises(ValueError, match="Question input mismatch"):
        _pipeline(generator).run_question(
            _example(),
            [],
            graph,
            analysis,
            query_graph,
            candidates=[_candidate(0, "good")],
        )

    assert generator.generate_calls == 0


def test_pipeline_scores_all_indexed_instances_after_soft_fallback() -> None:
    generator = _Generator("still bad")
    graph, analysis, query_graph = _records()

    result = _pipeline(generator).run_question(
        _example(),
        [],
        graph,
        analysis,
        query_graph,
        candidates=[_candidate(0, "bad"), _candidate(1, "also bad")],
    )

    assert result.constraint_run.empty_after_initial_filter is True
    assert result.constraint_run.regeneration_used is True
    assert result.constraint_run.fallback_used is True
    assert generator.regeneration_calls == [(2, 1)]
    assert [candidate.candidate_index for candidate in result.constraint_run.selection_candidates] == [
        0,
        1,
        2,
    ]
    assert [score.candidate_index for score in result.scores] == [0, 1, 2]
    assert [score.candidate_index for score in result.initial_scores] == [0, 1]
    assert result.prediction.selected_candidate_indices == [2]
    assert result.prediction.fallback_used is True
    assert result.prediction.regeneration_used is True


def test_pipeline_uses_only_feasible_restricted_regeneration_on_success() -> None:
    generator = _Generator("good")
    graph, analysis, query_graph = _records()

    result = _pipeline(generator).run_question(
        _example(),
        [],
        graph,
        analysis,
        query_graph,
        candidates=[_candidate(0, "bad")],
    )

    assert [candidate.candidate_index for candidate in result.constraint_run.selection_candidates] == [
        1
    ]
    assert result.prediction.answer == "good"
    assert [score.candidate_index for score in result.initial_scores] == [0]
    assert [score.candidate_index for score in result.scores] == [1]
    assert result.prediction.fallback_used is False
    assert result.prediction.regeneration_used is True


def test_question_result_round_trips_nested_dataclasses() -> None:
    generator = _Generator("good")
    graph, analysis, query_graph = _records()
    result = _pipeline(generator).run_question(
        _example(),
        [],
        graph,
        analysis,
        query_graph,
        candidates=[_candidate(0, "bad")],
    )

    restored = question_result_from_dict(asdict(result))

    assert restored == result


def test_question_result_serde_rejects_mixed_nested_question_ids() -> None:
    generator = _Generator("good")
    graph, analysis, query_graph = _records()
    result = _pipeline(generator).run_question(
        _example(),
        [],
        graph,
        analysis,
        query_graph,
        candidates=[_candidate(0, "bad")],
    )
    raw = asdict(result)
    raw["prediction"]["question_id"] = "other"

    with pytest.raises(ValueError, match="mixed question IDs"):
        question_result_from_dict(raw)


def test_json_value_alias_is_importable_and_contains_none_type() -> None:
    assert type(None) in get_args(JSONValue)


def test_candidate_artifact_requires_all_five_frozen_indices_and_strategies(tmp_path) -> None:
    path = tmp_path / "candidates.jsonl"
    candidates = [
        _candidate(index, f"answer-{index}", strategy=strategy)
        for index, strategy in enumerate(STRATEGIES)
    ]
    write_jsonl(path, candidates)

    loaded = load_candidates(path)

    assert [candidate.candidate_index for candidate in loaded["q1"]] == list(range(5))
    assert [candidate.strategy for candidate in loaded["q1"]] == list(STRATEGIES)


def test_candidate_artifact_rejects_missing_indexed_instance(tmp_path) -> None:
    path = tmp_path / "candidates.jsonl"
    candidates = [
        _candidate(index, f"answer-{index}", strategy=strategy)
        for index, strategy in enumerate(STRATEGIES[:-1])
    ]
    write_jsonl(path, candidates)

    with pytest.raises(ValueError, match="Expected five indexed candidates"):
        load_candidates(path)
