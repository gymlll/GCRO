"""Deterministic, question-keyed edge deletion and unsupported-edge injection."""

from __future__ import annotations

import copy
import hashlib
import random

from ..io import stable_hash
from ..types import GraphTriple, KnowledgeGraphRecord


def _question_seed(base_seed: int, question_id: str, kind: str) -> int:
    """Return a rate-independent seed so higher noise levels contain lower levels."""

    digest = hashlib.sha256(f"{base_seed}|{question_id}|{kind}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _operation_count(total: int, rate: float, target_count: int | None) -> int:
    count = round(total * rate) if target_count is None else target_count
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("noise target_count must be a non-negative integer")
    return count


def delete_edges(
    graph: KnowledgeGraphRecord,
    rate: float,
    base_seed: int,
    *,
    target_count: int | None = None,
) -> KnowledgeGraphRecord:
    if not 0.0 <= rate <= 1.0:
        raise ValueError("deletion rate must be in [0, 1]")
    value = copy.deepcopy(graph)
    count = _operation_count(len(value.triples), rate, target_count)
    if count > len(value.triples):
        raise ValueError("deletion target_count exceeds the graph's edge count")
    ordered_ids = sorted(
        (triple.triple_id for triple in value.triples),
        key=lambda triple_id: stable_hash(
            [base_seed, graph.question_id, "delete", triple_id]
        ),
    )
    removed_ids = set(ordered_ids[:count])
    value.triples = [triple for triple in value.triples if triple.triple_id not in removed_ids]
    value.metadata = {
        **value.metadata,
        "noise": "deletion",
        "noise_operation": "edge_deletion",
        "noise_rate": rate,
        "removed_triple_ids": sorted(removed_ids),
        "requested_deletions": count,
        "actual_deletions": len(removed_ids),
        "original_triples": len(graph.triples),
        "actual_deletion_rate": (
            len(removed_ids) / len(graph.triples) if graph.triples else 0.0
        ),
    }
    return value


def inject_spurious_edges(
    graph: KnowledgeGraphRecord,
    rate: float,
    base_seed: int,
    *,
    target_count: int | None = None,
) -> KnowledgeGraphRecord:
    """Inject unsupported extractor-like triples absent from the extracted graph.

    These are accurately described as *synthetically unsupported* rather than guaranteed false in
    the external world.  Each edge borrows a real extraction's provenance span so the inference
    pipeline cannot identify injected edges from blank source fields or an ``evidence_verified``
    flag.  The ``is_spurious`` field and injected-ID list are evaluation-only and are never rendered
    into prompts or consulted by constraints/scoring.
    """

    if not 0.0 <= rate <= 1.0:
        raise ValueError("injection rate must be in [0, 1]")
    value = copy.deepcopy(graph)
    entity_names = {entity.entity_id: entity.canonical_name for entity in value.entities}
    entity_ids = sorted(entity_names)
    donors_by_relation: dict[str, list[GraphTriple]] = {}
    for triple in value.triples:
        donors_by_relation.setdefault(triple.relation, []).append(triple)
    relations = sorted(donors_by_relation)
    requested_count = _operation_count(len(value.triples), rate, target_count)
    existing = {
        (triple.head_id, triple.relation, triple.tail_id)
        for triple in value.triples
        if triple.tail_id is not None
    }
    existing_candidate_signatures = {
        signature
        for signature in existing
        if signature[0] in entity_names
        and signature[2] in entity_names
        and signature[0] != signature[2]
        and signature[1] in donors_by_relation
    }
    capacity = len(entity_ids) * (len(entity_ids) - 1) * len(relations) - len(
        existing_candidate_signatures
    )
    if requested_count > capacity:
        raise ValueError(
            "injection target_count exceeds the available absent entity-edge signatures: "
            f"requested={requested_count}, capacity={capacity}, question={graph.question_id}"
        )
    if requested_count == 0:
        value.metadata = {
            **value.metadata,
            "noise": "injection",
            "noise_operation": "spurious_edge_injection",
            "noise_rate": rate,
            "injected_triple_ids": [],
            "requested_injections": requested_count,
            "actual_injections": 0,
            "original_triples": len(graph.triples),
            "actual_injection_rate": 0.0,
            "inference_blinding": "no edge injected for this graph",
        }
        return value
    if len(entity_ids) < 2 or not relations:
        raise ValueError(
            f"Cannot inject {requested_count} edges into graph {graph.question_id}"
        )
    rng = random.Random(_question_seed(base_seed, graph.question_id, "inject"))
    injected: list[GraphTriple] = []
    attempts = 0
    maximum_attempts = max(10_000, requested_count * 10_000)
    while len(injected) < requested_count and attempts < maximum_attempts:
        attempts += 1
        head_id, tail_id = rng.sample(entity_ids, 2)
        relation = rng.choice(relations)
        donor = rng.choice(donors_by_relation[relation])
        signature = (head_id, relation, tail_id)
        if signature in existing:
            continue
        existing.add(signature)
        injected.append(
            GraphTriple(
                triple_id=f"noise_{stable_hash([graph.question_id, 'injection', signature])[:16]}",
                head_id=head_id,
                head=entity_names[head_id],
                relation=relation,
                tail_id=tail_id,
                tail=entity_names[tail_id],
                tail_type="entity",
                source_document_id=donor.source_document_id,
                evidence_text=donor.evidence_text,
                # Simulate an extraction false positive that survived the same
                # surface evidence-span validation as an ordinary edge.
                evidence_verified=True,
                is_spurious=True,
            )
        )
    if len(injected) != requested_count:
        raise RuntimeError(
            "Deterministic injection sampler could not realize its globally allocated target; "
            f"requested={requested_count}, generated={len(injected)}, "
            f"question={graph.question_id}, capacity={capacity}"
        )
    value.triples.extend(injected)
    value.metadata = {
        **value.metadata,
        "noise": "injection",
        "noise_operation": "spurious_edge_injection",
        "noise_rate": rate,
        "injected_triple_ids": sorted(triple.triple_id for triple in injected),
        "requested_injections": requested_count,
        "actual_injections": len(injected),
        "original_triples": len(graph.triples),
        "actual_injection_rate": (
            len(injected) / len(graph.triples) if graph.triples else 0.0
        ),
        "inference_blinding": "injected edges have ordinary visible provenance fields",
    }
    return value
