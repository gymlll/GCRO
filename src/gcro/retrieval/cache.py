"""Versioned retrieval-cache writer shared by CPU and gateway-backed retrievers."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..io import ArtifactManifest, stable_hash, write_artifact
from ..types import QAExample, RetrievalHit
from .base import QuestionPoolRetriever


def validate_question_retrieval_hits(
    example: QAExample,
    hits: Iterable[RetrievalHit],
    *,
    retriever_name: str,
) -> list[RetrievalHit]:
    """Validate the exact per-question pool, identity, ranks, and copied text."""

    question_hits = list(hits)
    documents = {document.document_id: document for document in example.documents}
    if len(documents) != len(example.documents):
        raise ValueError(f"Duplicate document IDs in question {example.question_id}")
    if len(question_hits) > len(documents):
        raise ValueError(f"Too many retrieval hits for {example.question_id}")
    if [hit.rank for hit in question_hits] != list(range(1, len(question_hits) + 1)):
        raise ValueError(f"Retrieval ranks are not contiguous for {example.question_id}")
    hit_document_ids = [hit.document_id for hit in question_hits]
    if len(hit_document_ids) != len(set(hit_document_ids)):
        raise ValueError(f"Duplicate retrieval document IDs for {example.question_id}")

    for hit in question_hits:
        if hit.question_id != example.question_id:
            raise ValueError(
                f"Cross-question retrieval hit: {hit.question_id} != {example.question_id}"
            )
        if hit.retriever != retriever_name:
            raise ValueError(
                f"Retriever mismatch for {example.question_id}: "
                f"{hit.retriever} != {retriever_name}"
            )
        if not isinstance(hit.score, (int, float)) or isinstance(hit.score, bool):
            raise ValueError(f"Non-numeric retrieval score for {example.question_id}")
        if not math.isfinite(float(hit.score)):
            raise ValueError(f"Non-finite retrieval score for {example.question_id}")
        document = documents.get(hit.document_id)
        if document is None:
            raise ValueError(
                f"Retrieval hit {hit.document_id} is outside {example.question_id}'s pool"
            )
        if hit.title != document.title or hit.text != document.text:
            raise ValueError(
                f"Retrieval hit text does not match prepared input for {hit.document_id}"
            )
        metadata = hit.metadata
        if metadata.get("scope") != "per_question_distractor_pool":
            raise ValueError(f"Invalid retrieval scope for {example.question_id}")
        pool_size = metadata.get("pool_size")
        effective_k = metadata.get("effective_k")
        if not isinstance(pool_size, int) or isinstance(pool_size, bool):
            raise ValueError(f"Missing retrieval pool size for {example.question_id}")
        if not isinstance(effective_k, int) or isinstance(effective_k, bool):
            raise ValueError(f"Missing retrieval effective k for {example.question_id}")
        if pool_size != len(example.documents):
            raise ValueError(f"Retrieval pool-size mismatch for {example.question_id}")
        if effective_k != len(question_hits):
            raise ValueError(f"Retrieval effective-k mismatch for {example.question_id}")
        source_position = metadata.get("source_position")
        if not isinstance(source_position, int) or isinstance(source_position, bool):
            raise ValueError(f"Missing retrieval source position for {example.question_id}")
        if not 0 <= source_position < len(example.documents):
            raise ValueError(f"Invalid retrieval source position for {example.question_id}")
        if example.documents[source_position].document_id != hit.document_id:
            raise ValueError(f"Retrieval source position mismatch for {hit.document_id}")
    return question_hits


def write_retrieval_cache(
    examples: Iterable[QAExample],
    hits: Iterable[RetrievalHit],
    output_path: str | Path,
    *,
    retriever_name: str,
    config: dict[str, Any],
    input_hashes: dict[str, str],
    selection_name: str,
    extra_metadata: dict[str, Any] | None = None,
) -> ArtifactManifest:
    """Validate and publish already-computed hits in frozen question/rank order."""

    example_list = list(examples)
    question_ids = [example.question_id for example in example_list]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Retrieval-cache input contains duplicate question IDs")
    by_question: dict[str, list[RetrievalHit]] = {question_id: [] for question_id in question_ids}
    for hit in hits:
        if hit.question_id not in by_question:
            raise ValueError(f"Retrieval output contains unexpected question ID {hit.question_id}")
        by_question[hit.question_id].append(hit)

    ordered_hits: list[RetrievalHit] = []
    effective_k_counts: Counter[int] = Counter()
    for example in example_list:
        question_hits = validate_question_retrieval_hits(
            example,
            by_question[example.question_id],
            retriever_name=retriever_name,
        )
        effective_k_counts[len(question_hits)] += 1
        ordered_hits.extend(question_hits)

    return write_artifact(
        output_path,
        ordered_hits,
        stage=f"retrieval_{retriever_name}",
        config=config,
        input_hashes=input_hashes,
        metadata={
            **(extra_metadata or {}),
            "retriever": retriever_name,
            "selection": selection_name,
            "question_count": len(example_list),
            "question_ids_hash": stable_hash(question_ids),
            "hit_count": len(ordered_hits),
            "scope": "per_question_distractor_pool",
            "effective_k_question_counts": {
                str(key): value for key, value in sorted(effective_k_counts.items())
            },
        },
    )


def build_retrieval_cache(
    examples: Iterable[QAExample],
    retriever: QuestionPoolRetriever,
    output_path: str | Path,
    *,
    config: dict[str, Any],
    input_hashes: dict[str, str],
    selection_name: str,
) -> ArtifactManifest:
    """Rank every question independently and atomically publish all hits."""

    example_list = list(examples)
    hits: list[RetrievalHit] = []
    for example in example_list:
        question_hits = retriever.retrieve(example)
        hits.extend(question_hits)
    return write_retrieval_cache(
        example_list,
        hits,
        output_path,
        retriever_name=retriever.name,
        config=config,
        input_hashes=input_hashes,
        selection_name=selection_name,
    )
