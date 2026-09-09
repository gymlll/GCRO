"""Seed alignment, bounded subgraph expansion, path extraction, and reachability."""

from __future__ import annotations

from collections import defaultdict, deque
from itertools import combinations

import networkx as nx

from ..text import fuzzy_match, normalize_entity
from ..types import KnowledgeGraphRecord, QueryAnalysisRecord, QueryGraphRecord, ReasoningPath


def entity_lookup(graph: KnowledgeGraphRecord) -> dict[str, object]:
    return {entity.entity_id: entity for entity in graph.entities}


def match_mentions_to_entities(
    graph: KnowledgeGraphRecord,
    mentions: list[str],
    threshold: float,
) -> tuple[list[str], list[str]]:
    matched: list[str] = []
    unmatched: list[str] = []
    for mention in mentions:
        normalized = normalize_entity(mention)
        exact = [
            entity.entity_id
            for entity in graph.entities
            if normalized
            in {
                normalize_entity(entity.canonical_name),
                *(normalize_entity(a) for a in entity.aliases),
            }
        ]
        if exact:
            matched.extend(exact)
            continue
        scored = [
            (
                max(
                    fuzzy_match(mention, name) for name in [entity.canonical_name, *entity.aliases]
                ),
                entity.entity_id,
            )
            for entity in graph.entities
        ]
        best = max(scored, default=(0.0, ""))
        if best[0] >= threshold:
            matched.append(best[1])
        else:
            unmatched.append(mention)
    return list(dict.fromkeys(matched)), unmatched


def connectivity_graph(graph: KnowledgeGraphRecord) -> nx.Graph:
    value = nx.Graph()
    value.add_nodes_from(entity.entity_id for entity in graph.entities)
    for triple in graph.triples:
        if triple.tail_id is not None:
            value.add_edge(triple.head_id, triple.tail_id, triple_id=triple.triple_id)
    return value


def shortest_seed_distance(
    graph: KnowledgeGraphRecord,
    query_graph: QueryGraphRecord,
    target_entity_id: str,
    cutoff: int,
) -> int | None:
    allowed_entities = set(query_graph.entity_ids)
    allowed_triples = set(query_graph.triple_ids)
    topology = nx.Graph()
    topology.add_nodes_from(allowed_entities)
    for triple in graph.triples:
        if (
            triple.triple_id in allowed_triples
            and triple.head_id in allowed_entities
            and triple.tail_id in allowed_entities
        ):
            topology.add_edge(triple.head_id, triple.tail_id)
    distances: list[int] = []
    for seed in query_graph.seed_entity_ids:
        try:
            distance = nx.shortest_path_length(topology, seed, target_entity_id)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        if distance <= cutoff:
            distances.append(int(distance))
    return min(distances) if distances else None


class QueryGraphBuilder:
    def __init__(
        self,
        *,
        bfs_hops: int = 2,
        maximum_path_length: int = 3,
        maximum_paths: int = 20,
        seed_match_threshold: float = 95.0,
    ) -> None:
        self.bfs_hops = bfs_hops
        self.maximum_path_length = maximum_path_length
        self.maximum_paths = maximum_paths
        self.seed_match_threshold = seed_match_threshold

    def build(self, graph: KnowledgeGraphRecord, analysis: QueryAnalysisRecord) -> QueryGraphRecord:
        if graph.question_id != analysis.question_id:
            raise ValueError(
                "Cannot build a query graph from different question IDs: "
                f"graph={graph.question_id}, analysis={analysis.question_id}"
            )
        seeds, unmatched = match_mentions_to_entities(
            graph, analysis.seed_mentions, self.seed_match_threshold
        )
        topology = connectivity_graph(graph)
        distances: dict[str, int] = {}
        queue: deque[tuple[str, int]] = deque((seed, 0) for seed in seeds)
        while queue:
            node, distance = queue.popleft()
            if node in distances and distances[node] <= distance:
                continue
            distances[node] = distance
            if distance >= self.bfs_hops:
                continue
            for neighbor in sorted(topology.neighbors(node)):
                queue.append((neighbor, distance + 1))
        entity_ids = sorted(distances)
        triple_ids = sorted(
            triple.triple_id
            for triple in graph.triples
            if triple.head_id in distances
            and (triple.tail_id is None or triple.tail_id in distances)
        )
        paths = self._paths(graph, topology.subgraph(entity_ids).copy(), seeds)
        return QueryGraphRecord(
            question_id=graph.question_id,
            seed_entity_ids=seeds,
            entity_ids=entity_ids,
            triple_ids=triple_ids,
            paths=paths,
            unmatched_seed_mentions=unmatched,
            metadata={
                "bfs_hops": self.bfs_hops,
                "maximum_path_length": self.maximum_path_length,
                "maximum_paths": self.maximum_paths,
                "analysis_comparison": analysis.comparison is not None,
            },
        )

    def _paths(
        self,
        graph: KnowledgeGraphRecord,
        topology: nx.Graph,
        seeds: list[str],
    ) -> list[ReasoningPath]:
        edge_triples: dict[frozenset[str], list[str]] = defaultdict(list)
        triple_by_id = {triple.triple_id: triple for triple in graph.triples}
        for triple in graph.triples:
            if triple.tail_id is not None:
                edge_triples[frozenset((triple.head_id, triple.tail_id))].append(triple.triple_id)

        node_pairs: list[tuple[str, str]] = list(combinations(sorted(seeds), 2))
        if len(seeds) == 1:
            seed = seeds[0]
            targets = sorted(
                (node for node in topology.nodes if node != seed),
                key=lambda node: (-topology.degree(node), node),
            )
            node_pairs.extend((seed, target) for target in targets[: self.maximum_paths])

        candidates: list[ReasoningPath] = []
        seen_nodes: set[tuple[str, ...]] = set()
        for source, target in node_pairs:
            try:
                iterator = nx.all_simple_paths(
                    topology, source, target, cutoff=self.maximum_path_length
                )
                for entity_path in iterator:
                    signature = tuple(entity_path)
                    if signature in seen_nodes:
                        continue
                    seen_nodes.add(signature)
                    triple_path: list[str] = []
                    evidence_bonus = 0.0
                    for left, right in zip(entity_path, entity_path[1:], strict=False):
                        options = edge_triples[frozenset((left, right))]
                        selected = sorted(
                            options,
                            key=lambda triple_id: (
                                not triple_by_id[triple_id].evidence_verified,
                                triple_id,
                            ),
                        )[0]
                        triple_path.append(selected)
                        evidence_bonus += float(triple_by_id[selected].evidence_verified)
                    length = len(entity_path) - 1
                    score = (
                        len(set(entity_path) & set(seeds)) * 10.0 - length + evidence_bonus * 0.1
                    )
                    candidates.append(ReasoningPath(list(entity_path), triple_path, length, score))
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
        candidates.sort(
            key=lambda path: (-path.score, path.length, path.entity_ids, path.triple_ids)
        )
        return candidates[: self.maximum_paths]


def format_reasoning_paths(graph: KnowledgeGraphRecord, query_graph: QueryGraphRecord) -> list[str]:
    entities = {entity.entity_id: entity.canonical_name for entity in graph.entities}
    triples = {triple.triple_id: triple for triple in graph.triples}
    rendered: list[str] = []
    for path in query_graph.paths:
        parts: list[str] = []
        for position, triple_id in enumerate(path.triple_ids):
            triple = triples[triple_id]
            left_id, right_id = path.entity_ids[position], path.entity_ids[position + 1]
            if triple.head_id == left_id and triple.tail_id == right_id:
                parts.append(f"{entities[left_id]} --{triple.relation}--> {entities[right_id]}")
            else:
                parts.append(f"{entities[left_id]} <--{triple.relation}-- {entities[right_id]}")
        if parts:
            rendered.append(" ; ".join(parts))
    return rendered
