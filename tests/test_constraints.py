from __future__ import annotations

import pytest

from gcro.constraints.comparison import comparison_decision
from gcro.constraints.entity_path import entity_path_decision
from gcro.constraints.pipeline import ConstraintPipeline
from gcro.types import (
    Candidate,
    ComparisonSpec,
    ConstraintDecision,
    GraphEntity,
    GraphTriple,
    KnowledgeGraphRecord,
    QueryAnalysisRecord,
    QueryGraphRecord,
)


def _candidate(index: int, answer: str, *, question_id: str = "q1") -> Candidate:
    return Candidate(
        question_id=question_id,
        candidate_index=index,
        strategy="unit",
        answer=answer,
        normalized_answer=answer.casefold(),
    )


def _query_graph(
    entity_ids: list[str],
    triple_ids: list[str],
    *,
    seeds: list[str] | None = None,
) -> QueryGraphRecord:
    return QueryGraphRecord(
        question_id="q1",
        seed_entity_ids=seeds or [],
        entity_ids=entity_ids,
        triple_ids=triple_ids,
        paths=[],
    )


def _entity_path_graph() -> tuple[KnowledgeGraphRecord, QueryGraphRecord]:
    graph = KnowledgeGraphRecord(
        question_id="q1",
        extractor_id="x",
        entities=[
            GraphEntity("a", "Alpha", []),
            GraphEntity("b", "Bridge", []),
            GraphEntity("c", "Charlie", ["C"]),
            GraphEntity("d", "Detached", []),
        ],
        triples=[
            GraphTriple("ab", "a", "Alpha", "link", "b", "Bridge"),
            GraphTriple("bc", "b", "Bridge", "link", "c", "Charlie"),
        ],
    )
    query_graph = _query_graph(["a", "b", "c", "d"], ["ab", "bc"], seeds=["a"])
    return graph, query_graph


def _release_graph() -> tuple[KnowledgeGraphRecord, QueryGraphRecord]:
    graph = KnowledgeGraphRecord(
        question_id="q1",
        extractor_id="x",
        entities=[
            GraphEntity("a", "Film A", ["A"]),
            GraphEntity("b", "Film B", ["B"]),
        ],
        triples=[
            GraphTriple(
                "a_date",
                "a",
                "Film A",
                "release_date",
                None,
                "1990",
                tail_type="date",
                normalized_value="1990",
                evidence_verified=True,
            ),
            GraphTriple(
                "b_date",
                "b",
                "Film B",
                "released",
                None,
                "2000",
                tail_type="date",
                normalized_value="2000",
                evidence_verified=True,
            ),
        ],
    )
    return graph, _query_graph(["a", "b"], ["a_date", "b_date"], seeds=["a", "b"])


def test_entity_path_requires_answer_match_and_bounded_seed_reachability() -> None:
    graph, query_graph = _entity_path_graph()

    reachable = entity_path_decision(
        _candidate(0, "C"),
        graph,
        query_graph,
        maximum_path_length=2,
        match_threshold=95.0,
    )
    detached = entity_path_decision(
        _candidate(1, "Detached"),
        graph,
        query_graph,
        maximum_path_length=2,
        match_threshold=95.0,
    )
    absent = entity_path_decision(
        _candidate(2, "Unknown"),
        graph,
        query_graph,
        maximum_path_length=2,
        match_threshold=95.0,
    )

    assert reachable.feasible is True
    assert reachable.shortest_path_length == 2
    assert reachable.matched_entity_ids == ["c"]
    assert detached.feasible is False
    assert detached.reasons == ["no_seed_to_answer_path_within_limit"]
    assert absent.feasible is False
    assert absent.reasons == ["answer_does_not_match_query_graph_entity"]


def test_entity_path_does_not_traverse_edges_absent_from_query_graph() -> None:
    graph, query_graph = _entity_path_graph()
    query_graph.triple_ids.remove("bc")

    decision = entity_path_decision(
        _candidate(0, "Charlie"),
        graph,
        query_graph,
        maximum_path_length=3,
        match_threshold=95.0,
    )

    assert decision.feasible is False
    assert decision.reasons == ["no_seed_to_answer_path_within_limit"]


def test_comparison_accepts_only_the_graph_supported_ordering_conclusion() -> None:
    graph, query_graph = _release_graph()
    spec = ComparisonSpec("choice", "Film A", "Film B", "release_date", "earlier", "entity")

    accepted = comparison_decision(
        _candidate(0, "A"),
        spec,
        graph,
        query_graph,
        match_threshold=95.0,
        fail_closed_when_inconclusive=True,
    )
    rejected = comparison_decision(
        _candidate(1, "Film B"),
        spec,
        graph,
        query_graph,
        match_threshold=95.0,
        fail_closed_when_inconclusive=True,
    )

    assert accepted.feasible is True
    assert accepted.conclusive is True
    assert {"Film A", "A"} <= set(accepted.expected_answers)
    assert rejected.feasible is False
    assert rejected.reasons[-1] == "candidate_violates_supported_conclusion"


def test_comparison_respects_age_values_instead_of_birth_date_direction() -> None:
    graph = KnowledgeGraphRecord(
        "q1",
        "x",
        [GraphEntity("a", "Alice", []), GraphEntity("b", "Bob", [])],
        [
            GraphTriple(
                "age_a",
                "a",
                "Alice",
                "age",
                None,
                "40",
                tail_type="number",
                normalized_value=40.0,
                evidence_verified=True,
            ),
            GraphTriple(
                "age_b",
                "b",
                "Bob",
                "age",
                None,
                "30",
                tail_type="number",
                normalized_value=30.0,
                evidence_verified=True,
            ),
        ],
    )
    query_graph = _query_graph(["a", "b"], ["age_a", "age_b"], seeds=["a", "b"])
    spec = ComparisonSpec("ordering", "Alice", "Bob", "age", "older", "entity")

    decision = comparison_decision(
        _candidate(0, "Alice"),
        spec,
        graph,
        query_graph,
        match_threshold=95.0,
        fail_closed_when_inconclusive=True,
    )

    assert decision.feasible is True
    assert decision.expected_answers[0] == "Alice"


def test_comparison_does_not_treat_incoming_relation_as_an_entity_attribute() -> None:
    graph = KnowledgeGraphRecord(
        "q1",
        "x",
        [
            GraphEntity("a", "Person A", []),
            GraphEntity("b", "Person B", []),
            GraphEntity("x", "Country X", []),
            GraphEntity("y", "Country Y", []),
        ],
        [
            GraphTriple(
                "wrong_a",
                "x",
                "Country X",
                "nationality",
                "a",
                "Person A",
                evidence_verified=True,
            ),
            GraphTriple(
                "wrong_b",
                "y",
                "Country Y",
                "nationality",
                "b",
                "Person B",
                evidence_verified=True,
            ),
        ],
    )
    query_graph = _query_graph(
        ["a", "b", "x", "y"], ["wrong_a", "wrong_b"], seeds=["a", "b"]
    )
    spec = ComparisonSpec("equality", "Person A", "Person B", "nationality", "same", "yes_no")

    decision = comparison_decision(
        _candidate(0, "no"),
        spec,
        graph,
        query_graph,
        match_threshold=95.0,
        fail_closed_when_inconclusive=True,
    )

    assert decision.conclusive is False
    assert decision.feasible is False
    assert decision.reasons == ["comparison_attribute_not_uniquely_supported"]


@pytest.mark.parametrize("remove_from_query_graph", [False, True])
def test_comparison_requires_verified_query_graph_attribute_evidence(
    remove_from_query_graph: bool,
) -> None:
    graph, query_graph = _release_graph()
    if remove_from_query_graph:
        query_graph.triple_ids.remove("a_date")
    else:
        graph.triples[0].evidence_verified = False
    spec = ComparisonSpec(
        "choice", "Film A", "Film B", "release_date", "earlier", "entity"
    )

    decision = comparison_decision(
        _candidate(0, "Film A"),
        spec,
        graph,
        query_graph,
        match_threshold=95.0,
        fail_closed_when_inconclusive=True,
    )

    assert decision.conclusive is False
    assert decision.feasible is False
    assert decision.reasons == ["comparison_attribute_not_uniquely_supported"]


def test_partial_relation_token_overlap_is_not_enough_for_hard_comparison() -> None:
    graph, query_graph = _release_graph()
    graph.triples[0].relation = "date"
    graph.triples[1].relation = "date"
    spec = ComparisonSpec(
        "choice", "Film A", "Film B", "release_date", "earlier", "entity"
    )

    decision = comparison_decision(
        _candidate(0, "Film A"),
        spec,
        graph,
        query_graph,
        match_threshold=95.0,
        fail_closed_when_inconclusive=True,
    )

    assert decision.conclusive is False
    assert decision.feasible is False
    assert decision.reasons == ["comparison_attribute_not_uniquely_supported"]


def test_ambiguous_compared_entity_mapping_is_inconclusive() -> None:
    graph, query_graph = _release_graph()
    graph.entities.append(GraphEntity("a2", "Another Film A", ["A"]))
    query_graph.entity_ids.append("a2")
    spec = ComparisonSpec(
        "choice", "A", "Film B", "release_date", "earlier", "entity"
    )

    decision = comparison_decision(
        _candidate(0, "Film A"),
        spec,
        graph,
        query_graph,
        match_threshold=95.0,
        fail_closed_when_inconclusive=True,
    )

    assert decision.conclusive is False
    assert decision.feasible is False
    assert decision.reasons == ["one_or_both_compared_entities_ambiguous"]


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        (
            ComparisonSpec(
                "equality",
                "Film A",
                "Film B",
                "release_date",
                "earlier",
                "yes_no",
            ),
            "inconsistent_comparison_spec",
        ),
        (
            ComparisonSpec(
                "choice",
                "Film A",
                "Film B",
                "release_date",
                "earlier",
                "entity",
                conclusive_from_question=False,
            ),
            "comparison_not_explicit_in_question",
        ),
    ],
)
def test_inconclusive_comparison_specs_fail_closed(
    spec: ComparisonSpec, reason: str
) -> None:
    graph, query_graph = _release_graph()

    decision = comparison_decision(
        _candidate(0, "Film A"),
        spec,
        graph,
        query_graph,
        match_threshold=95.0,
        fail_closed_when_inconclusive=True,
    )

    assert decision.conclusive is False
    assert decision.feasible is False
    assert decision.reasons == [reason]


class _AnswerEngine:
    def evaluate(self, candidate, policy, graph, query_graph, analysis):
        feasible = policy == "soft_only" or candidate.answer == "good"
        return ConstraintDecision(
            question_id=candidate.question_id,
            candidate_index=candidate.candidate_index,
            policy=policy,
            feasible=feasible,
            conclusive=policy != "soft_only",
        )


def _empty_records():
    graph = KnowledgeGraphRecord("q1", "x", [], [])
    query_graph = _query_graph([], [])
    analysis = QueryAnalysisRecord("q1", [])
    return graph, query_graph, analysis


def test_fallback_chain_stops_after_a_feasible_restricted_candidate() -> None:
    graph, query_graph, analysis = _empty_records()
    pipeline = ConstraintPipeline(_AnswerEngine(), maximum_regeneration_rounds=1)

    run = pipeline.apply(
        [_candidate(0, "bad"), _candidate(1, "bad")],
        policy="entity_path",
        graph=graph,
        query_graph=query_graph,
        analysis=analysis,
        regenerate=lambda index, round_number: _candidate(index, "good"),
    )

    assert run.empty_after_initial_filter is True
    assert run.initial_survivor_indices == []
    assert run.regeneration_used is True
    assert run.fallback_used is False
    assert [candidate.candidate_index for candidate in run.selection_candidates] == [2]


def test_fallback_chain_restores_all_indexed_instances_when_regeneration_fails() -> None:
    graph, query_graph, analysis = _empty_records()
    pipeline = ConstraintPipeline(_AnswerEngine(), maximum_regeneration_rounds=1)

    run = pipeline.apply(
        [_candidate(0, "bad"), _candidate(1, "bad")],
        policy="comparison",
        graph=graph,
        query_graph=query_graph,
        analysis=analysis,
        regenerate=lambda index, round_number: _candidate(index, "still bad"),
    )

    assert run.regeneration_used is True
    assert run.fallback_used is True
    assert [candidate.candidate_index for candidate in run.selection_candidates] == [0, 1, 2]


def test_soft_only_never_calls_regeneration() -> None:
    graph, query_graph, analysis = _empty_records()
    pipeline = ConstraintPipeline(_AnswerEngine())

    def regenerate(index: int, round_number: int) -> Candidate:
        raise AssertionError("soft-only policy must not regenerate")

    run = pipeline.apply(
        [_candidate(0, "anything")],
        policy="soft_only",
        graph=graph,
        query_graph=query_graph,
        analysis=analysis,
        regenerate=regenerate,
    )

    assert run.selection_candidates == run.initial_candidates
    assert run.regeneration_used is False
    assert run.fallback_used is False


def test_constraint_pipeline_rejects_duplicate_candidate_indices() -> None:
    graph, query_graph, analysis = _empty_records()
    pipeline = ConstraintPipeline(_AnswerEngine())

    with pytest.raises(ValueError, match="indices must be unique"):
        pipeline.apply(
            [_candidate(0, "a"), _candidate(0, "b")],
            policy="soft_only",
            graph=graph,
            query_graph=query_graph,
            analysis=analysis,
        )


def test_constraint_pipeline_configuration_preserves_regeneration_before_fallback() -> None:
    with pytest.raises(ValueError, match="fallback follows regeneration"):
        ConstraintPipeline(_AnswerEngine(), maximum_regeneration_rounds=0)
