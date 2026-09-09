"""Precisely defined GCRO reward and penalty components in [0, 1]."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ..constraints.entity_path import match_answer_entities
from ..kg.query_graph import shortest_seed_distance
from ..text import fuzzy_match, normalize_entity, token_recall, word_tokens
from ..types import (
    Candidate,
    ConstraintDecision,
    KnowledgeGraphRecord,
    QueryGraphRecord,
    RetrievalHit,
)


@dataclass(slots=True)
class ScoringFeatures:
    document_support: float
    graph_coverage: float
    path_alignment: float
    evidence_citation: float
    unsupported_entity: float
    structural_inconsistency: float
    verbosity: float

    def rewards(self) -> dict[str, float]:
        values = asdict(self)
        return {key: values[key] for key in _REWARD_NAMES}

    def penalties(self) -> dict[str, float]:
        values = asdict(self)
        return {key: values[key] for key in _PENALTY_NAMES}


_REWARD_NAMES = ("document_support", "graph_coverage", "path_alignment", "evidence_citation")
_PENALTY_NAMES = ("unsupported_entity", "structural_inconsistency", "verbosity")


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


class FeatureExtractor:
    """Compute scorer inputs without gold answers or external reliability labels."""

    def __init__(
        self,
        *,
        entity_match_threshold: float = 95.0,
        maximum_path_length: int = 3,
        verbosity_free_tokens: int = 80,
    ) -> None:
        self.entity_match_threshold = entity_match_threshold
        self.maximum_path_length = maximum_path_length
        self.verbosity_free_tokens = verbosity_free_tokens

    def extract(
        self,
        candidate: Candidate,
        decision: ConstraintDecision,
        hits: list[RetrievalHit],
        graph: KnowledgeGraphRecord,
        query_graph: QueryGraphRecord,
    ) -> ScoringFeatures:
        evidence_by_id = {hit.document_id: hit.text for hit in hits}
        all_evidence = "\n".join(evidence_by_id.values())
        document_support = token_recall(candidate.answer, all_evidence)

        matched = match_answer_entities(
            candidate.answer,
            graph,
            query_graph,
            self.entity_match_threshold,
        )
        if matched:
            entity_by_id = {entity.entity_id: entity for entity in graph.entities}
            graph_coverage = max(
                max(
                    fuzzy_match(candidate.answer, name)
                    for name in [
                        entity_by_id[entity_id].canonical_name,
                        *entity_by_id[entity_id].aliases,
                    ]
                )
                / 100.0
                for entity_id in matched
            )
        else:
            graph_coverage = 0.0

        distances = [
            distance
            for entity_id in matched
            if (
                distance := shortest_seed_distance(
                    graph, query_graph, entity_id, self.maximum_path_length
                )
            )
            is not None
        ]
        reachability = (
            max(0.0, 1.0 - min(distances) / (self.maximum_path_length + 1))
            if distances
            else 0.0
        )
        reasoning_entities = [*candidate.supporting_entities]
        path_entity_ids = {
            entity_id for path in query_graph.paths for entity_id in path.entity_ids
        }
        entity_by_id = {entity.entity_id: entity for entity in graph.entities}
        aligned = 0
        for mention in reasoning_entities:
            if any(
                max(
                    fuzzy_match(mention, name)
                    for name in [
                        entity_by_id[entity_id].canonical_name,
                        *entity_by_id[entity_id].aliases,
                    ]
                )
                >= self.entity_match_threshold
                for entity_id in path_entity_ids
                if entity_id in entity_by_id
            ):
                aligned += 1
        reasoning_alignment = aligned / len(reasoning_entities) if reasoning_entities else 0.0
        path_alignment = 0.5 * reachability + 0.5 * reasoning_alignment

        cited = list(dict.fromkeys(candidate.cited_document_ids))
        if cited:
            valid = [document_id for document_id in cited if document_id in evidence_by_id]
            valid_fraction = len(valid) / len(cited)
            answer_supported_fraction = (
                sum(token_recall(candidate.answer, evidence_by_id[document_id]) for document_id in valid)
                / len(valid)
                if valid
                else 0.0
            )
            evidence_citation = 0.5 * valid_fraction + 0.5 * answer_supported_fraction
        else:
            evidence_citation = 0.0

        claimed_entities = list(dict.fromkeys([*candidate.supporting_entities]))
        if not claimed_entities and candidate.answer:
            claimed_entities = [candidate.answer]
        supported_entity_count = 0
        names = [
            name
            for entity in graph.entities
            for name in [entity.canonical_name, *entity.aliases]
        ]
        for entity in claimed_entities:
            in_evidence = token_recall(entity, all_evidence) == 1.0
            in_graph = any(
                fuzzy_match(entity, name) >= self.entity_match_threshold for name in names
            )
            supported_entity_count += int(in_evidence or in_graph)
        unsupported_entity = (
            1.0 - supported_entity_count / len(claimed_entities)
            if claimed_entities
            else 0.0
        )
        structural_inconsistency = float(
            decision.policy in {"entity_path", "comparison"} and not decision.feasible
        )
        excess = max(0, len(word_tokens(candidate.reasoning)) - self.verbosity_free_tokens)
        verbosity = min(1.0, excess / max(1, self.verbosity_free_tokens))

        return ScoringFeatures(
            document_support=_clamp(document_support),
            graph_coverage=_clamp(graph_coverage),
            path_alignment=_clamp(path_alignment),
            evidence_citation=_clamp(evidence_citation),
            unsupported_entity=_clamp(unsupported_entity),
            structural_inconsistency=_clamp(structural_inconsistency),
            verbosity=_clamp(verbosity),
        )
