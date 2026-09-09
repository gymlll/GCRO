"""Explicit comparison predicate over evidence-verified graph attributes."""

from __future__ import annotations

from dataclasses import dataclass

from ..text import (
    fuzzy_match,
    normalize_entity,
    normalize_relation,
    parse_date_ordinal,
    parse_number,
)
from ..types import (
    Candidate,
    ComparisonSpec,
    ConstraintDecision,
    GraphTriple,
    KnowledgeGraphRecord,
    QueryGraphRecord,
)
from .entity_path import match_answer_entities

_RELATION_FAMILIES: dict[str, set[str]] = {
    "birth_date": {"birth_date", "date_of_birth", "born", "born_on", "birthday", "age"},
    "death_date": {"death_date", "date_of_death", "died", "died_on"},
    "release_date": {"release_date", "released", "publication_date", "published", "premiere_date"},
    "founding_date": {"founding_date", "founded", "established", "formation_date"},
    "nationality": {"nationality", "citizenship", "country_of_citizenship", "national"},
    "location": {"location", "located_in", "country", "place", "headquarters", "administrative_entity"},
    "length": {"length", "duration", "running_time", "runtime"},
    "height": {"height", "elevation", "altitude"},
    "population": {"population", "inhabitants"},
    "quantity": {"quantity", "count", "number", "amount", "size"},
}

_MIN_OPERATORS = {"min", "earlier", "first", "older", "less", "lower", "shorter", "smaller", "fewer"}
_MAX_OPERATORS = {"max", "later", "younger", "more", "higher", "longer", "larger", "greater", "newer"}


@dataclass(slots=True)
class ComparisonResolution:
    conclusive: bool
    expected_answers: list[str]
    left_entity_ids: list[str]
    right_entity_ids: list[str]
    reasons: list[str]


def _entity_matches(
    mention: str,
    graph: KnowledgeGraphRecord,
    query_graph: QueryGraphRecord,
    threshold: float,
) -> list[str]:
    return match_answer_entities(
        mention,
        graph,
        query_graph,
        threshold,
    )


def _relation_score(attribute: str, relation: str) -> float:
    attr = normalize_relation(attribute)
    rel = normalize_relation(relation)
    if attr == rel:
        return 1.0
    for family, names in _RELATION_FAMILIES.items():
        normalized_names = {normalize_relation(name) for name in names} | {family}
        if attr in normalized_names and rel in normalized_names:
            return 0.95
    # Partial token overlap (for example ``date`` versus ``release_date``) is
    # not enough evidence for a hard comparison predicate.
    return 0.0


def _attribute_triples(
    entity_ids: list[str],
    attribute: str,
    graph: KnowledgeGraphRecord,
    query_graph: QueryGraphRecord,
) -> list[GraphTriple]:
    allowed_triples = set(query_graph.triple_ids)
    scored = [
        (_relation_score(attribute, triple.relation), triple)
        for triple in graph.triples
        if triple.evidence_verified
        and triple.triple_id in allowed_triples
        # An attribute relation is directional: ``person --birth_date--> date``
        # supports the person's birth date, while an incoming edge does not.
        and triple.head_id in entity_ids
    ]
    accepted = [triple for score, triple in scored if score >= 0.5]
    return sorted(accepted, key=lambda triple: triple.triple_id)


def _value_for(entity_ids: list[str], triple: GraphTriple) -> str | float | None:
    if triple.head_id in entity_ids:
        raw: str | float | None = triple.normalized_value if triple.normalized_value is not None else triple.tail
    else:
        raw = triple.head
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    relation = normalize_relation(triple.relation)
    if (
        triple.tail_type == "date"
        or "date" in relation
        or relation
        in {
            "born",
            "born_on",
            "died",
            "died_on",
            "released",
            "published",
            "founded",
            "established",
        }
    ):
        return parse_date_ordinal(str(raw))
    if triple.tail_type == "number":
        return parse_number(str(raw))
    return normalize_entity(str(raw))


def _unique_values(entity_ids: list[str], triples: list[GraphTriple]) -> list[str | float]:
    values = [_value_for(entity_ids, triple) for triple in triples]
    return sorted({value for value in values if value is not None}, key=str)


def _measurement_kinds(triples: list[GraphTriple]) -> set[str]:
    kinds: set[str] = set()
    for triple in triples:
        relation = normalize_relation(triple.relation)
        if relation == "age":
            kinds.add("age")
        elif (
            triple.tail_type == "date"
            or "date" in relation
            or relation
            in {
                "born",
                "born_on",
                "died",
                "died_on",
                "released",
                "published",
                "founded",
                "established",
            }
        ):
            kinds.add("date")
        elif triple.tail_type == "number":
            kinds.add("number")
        else:
            kinds.add("categorical")
    return kinds


def resolve_comparison(
    spec: ComparisonSpec | None,
    graph: KnowledgeGraphRecord,
    query_graph: QueryGraphRecord,
    *,
    match_threshold: float,
) -> ComparisonResolution:
    if spec is None:
        return ComparisonResolution(False, [], [], [], ["comparison_spec_missing"])
    if not spec.conclusive_from_question:
        return ComparisonResolution(
            False, [], [], [], ["comparison_not_explicit_in_question"]
        )
    if spec.answer_form not in {"entity", "yes_no"}:
        return ComparisonResolution(
            False, [], [], [], ["unsupported_comparison_answer_form"]
        )
    equality_operators = {"same", "different"}
    ordered_operators = _MIN_OPERATORS | _MAX_OPERATORS
    if spec.mode == "equality":
        if spec.operator not in equality_operators or spec.answer_form != "yes_no":
            return ComparisonResolution(
                False, [], [], [], ["inconsistent_comparison_spec"]
            )
    elif spec.mode in {"choice", "ordering"}:
        if spec.operator not in ordered_operators:
            return ComparisonResolution(
                False, [], [], [], ["inconsistent_comparison_spec"]
            )
    else:
        return ComparisonResolution(False, [], [], [], ["unsupported_comparison_mode"])
    left_ids = _entity_matches(spec.left_entity, graph, query_graph, match_threshold)
    right_ids = _entity_matches(spec.right_entity, graph, query_graph, match_threshold)
    if not left_ids or not right_ids:
        return ComparisonResolution(
            False,
            [],
            left_ids,
            right_ids,
            ["one_or_both_compared_entities_missing"],
        )
    if len(left_ids) != 1 or len(right_ids) != 1:
        return ComparisonResolution(
            False,
            [],
            left_ids,
            right_ids,
            ["one_or_both_compared_entities_ambiguous"],
        )
    if set(left_ids) & set(right_ids):
        return ComparisonResolution(
            False,
            [],
            left_ids,
            right_ids,
            ["compared_entities_not_distinct"],
        )
    left_triples = _attribute_triples(left_ids, spec.attribute, graph, query_graph)
    right_triples = _attribute_triples(right_ids, spec.attribute, graph, query_graph)
    left_values = _unique_values(left_ids, left_triples)
    right_values = _unique_values(right_ids, right_triples)
    if len(left_values) != 1 or len(right_values) != 1:
        return ComparisonResolution(
            False,
            [],
            left_ids,
            right_ids,
            ["comparison_attribute_not_uniquely_supported"],
        )
    left, right = left_values[0], right_values[0]
    measurement_kinds = _measurement_kinds([*left_triples, *right_triples])
    if len(measurement_kinds) != 1:
        return ComparisonResolution(
            False,
            [],
            left_ids,
            right_ids,
            ["comparison_values_use_incompatible_measurements"],
        )
    if spec.mode == "equality":
        equal = left == right
        if spec.operator == "different":
            equal = not equal
        expected = ["yes" if equal else "no"]
        return ComparisonResolution(True, expected, left_ids, right_ids, ["equality_resolved"])

    if not isinstance(left, float) or not isinstance(right, float) or left == right:
        return ComparisonResolution(
            False, [], left_ids, right_ids, ["ordered_values_missing_or_tied"]
        )
    if "categorical" in measurement_kinds:
        return ComparisonResolution(
            False,
            [],
            left_ids,
            right_ids,
            ["ordered_values_use_incompatible_measurements"],
        )
    measurement_kind = next(iter(measurement_kinds))
    if spec.operator in {"older", "younger"} and measurement_kind not in {"age", "date"}:
        return ComparisonResolution(
            False,
            [],
            left_ids,
            right_ids,
            ["age_operator_requires_age_or_date_evidence"],
        )
    if spec.operator == "older":
        choose_left = left > right if measurement_kind == "age" else left < right
    elif spec.operator == "younger":
        choose_left = left < right if measurement_kind == "age" else left > right
    else:
        choose_left = left < right if spec.operator in _MIN_OPERATORS else left > right
    if spec.answer_form == "yes_no":
        expected = ["yes" if choose_left else "no"]
    else:
        expected = [spec.left_entity if choose_left else spec.right_entity]
        selected_ids = left_ids if choose_left else right_ids
        entity_by_id = {entity.entity_id: entity for entity in graph.entities}
        for entity_id in selected_ids:
            entity = entity_by_id[entity_id]
            expected.extend([entity.canonical_name, *entity.aliases])
    return ComparisonResolution(
        True,
        list(dict.fromkeys(expected)),
        left_ids,
        right_ids,
        ["ordered_comparison_resolved"],
    )


def comparison_decision(
    candidate: Candidate,
    spec: ComparisonSpec | None,
    graph: KnowledgeGraphRecord,
    query_graph: QueryGraphRecord,
    *,
    match_threshold: float,
    fail_closed_when_inconclusive: bool,
) -> ConstraintDecision:
    resolution = resolve_comparison(
        spec, graph, query_graph, match_threshold=match_threshold
    )
    if not resolution.conclusive:
        return ConstraintDecision(
            question_id=candidate.question_id,
            candidate_index=candidate.candidate_index,
            policy="comparison",
            feasible=not fail_closed_when_inconclusive,
            conclusive=False,
            matched_entity_ids=resolution.left_entity_ids + resolution.right_entity_ids,
            reasons=resolution.reasons,
        )
    normalized_candidate = normalize_entity(candidate.answer)
    matches_expected = any(
        normalized_candidate == normalize_entity(expected)
        or fuzzy_match(candidate.answer, expected) >= match_threshold
        for expected in resolution.expected_answers
    )
    return ConstraintDecision(
        question_id=candidate.question_id,
        candidate_index=candidate.candidate_index,
        policy="comparison",
        feasible=matches_expected,
        conclusive=True,
        matched_entity_ids=resolution.left_entity_ids + resolution.right_entity_ids,
        expected_answers=resolution.expected_answers,
        reasons=resolution.reasons
        + (["candidate_matches_supported_conclusion"] if matches_expected else ["candidate_violates_supported_conclusion"]),
    )
