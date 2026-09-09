"""Entity-path hard feasibility predicate."""

from __future__ import annotations

from ..kg.query_graph import shortest_seed_distance
from ..text import fuzzy_match, normalize_entity
from ..types import (
    Candidate,
    ConstraintDecision,
    KnowledgeGraphRecord,
    QueryGraphRecord,
)


def match_answer_entities(
    answer: str,
    graph: KnowledgeGraphRecord,
    query_graph: QueryGraphRecord,
    threshold: float,
) -> list[str]:
    normalized_answer = normalize_entity(answer)
    if not normalized_answer or normalized_answer == "insufficient information":
        return []
    allowed = set(query_graph.entity_ids)
    matches: list[tuple[float, str]] = []
    for entity in graph.entities:
        if entity.entity_id not in allowed:
            continue
        names = [entity.canonical_name, *entity.aliases]
        normalized_names = {normalize_entity(name) for name in names}
        if normalized_answer in normalized_names:
            matches.append((100.0, entity.entity_id))
            continue
        score = max((fuzzy_match(answer, name) for name in names), default=0.0)
        if score >= threshold:
            matches.append((score, entity.entity_id))
    matches.sort(key=lambda pair: (-pair[0], pair[1]))
    return [entity_id for _, entity_id in matches]


def entity_path_decision(
    candidate: Candidate,
    graph: KnowledgeGraphRecord,
    query_graph: QueryGraphRecord,
    *,
    maximum_path_length: int,
    match_threshold: float,
) -> ConstraintDecision:
    matched = match_answer_entities(candidate.answer, graph, query_graph, match_threshold)
    distances = [
        distance
        for entity_id in matched
        if (
            distance := shortest_seed_distance(
                graph, query_graph, entity_id, maximum_path_length
            )
        )
        is not None
    ]
    feasible = bool(distances)
    reasons: list[str] = []
    if not matched:
        reasons.append("answer_does_not_match_query_graph_entity")
    elif not distances:
        reasons.append("no_seed_to_answer_path_within_limit")
    else:
        reasons.append("matched_entity_reachable_from_seed")
    return ConstraintDecision(
        question_id=candidate.question_id,
        candidate_index=candidate.candidate_index,
        policy="entity_path",
        feasible=feasible,
        conclusive=True,
        matched_entity_ids=matched,
        shortest_path_length=min(distances) if distances else None,
        reasons=reasons,
    )

