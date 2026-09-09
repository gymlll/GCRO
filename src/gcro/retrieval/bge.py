"""BGE dense retrieval plus reranking through the deployment-neutral gateway."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ..models.base import ModelGateway
from ..types import Document, QAExample, RetrievalHit


QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding vectors have inconsistent dimensions")
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _validate_vectors(vectors: Sequence[Sequence[float]], expected_count: int) -> None:
    if len(vectors) != expected_count:
        raise ValueError(
            f"Embedding gateway returned {len(vectors)} vectors for {expected_count} inputs"
        )
    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) != 1 or dimensions == {0}:
        raise ValueError("Embedding gateway returned empty or inconsistent vector dimensions")
    if any(
        not isinstance(value, (int, float)) or isinstance(value, bool)
        for vector in vectors
        for value in vector
    ):
        raise ValueError("Embedding gateway returned a non-numeric vector value")
    if any(not math.isfinite(float(value)) for vector in vectors for value in vector):
        raise ValueError("Embedding gateway returned a non-finite vector value")


class BGERerankRetriever:
    """Two-stage per-question retrieval; no model is constructed or connected here."""

    name = "bge_rerank"

    def __init__(
        self,
        *,
        gateway: ModelGateway,
        embedding_model: str,
        reranker_model: str,
        embedding_top_k: int = 10,
        top_k: int = 5,
    ) -> None:
        if embedding_top_k <= 0 or top_k <= 0:
            raise ValueError("BGE retrieval limits must be positive")
        if not embedding_model.strip() or not reranker_model.strip():
            raise ValueError("BGE embedding and reranker model IDs must be non-empty")
        self.gateway = gateway
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.embedding_top_k = int(embedding_top_k)
        self.top_k = int(top_k)

    @staticmethod
    def _document_text(document: Document) -> str:
        return f"{document.title}\n{document.text}"

    def retrieve(self, example: QAExample) -> list[RetrievalHit]:
        documents = example.documents
        if len({document.document_id for document in documents}) != len(documents):
            raise ValueError(f"Duplicate document IDs in question {example.question_id}")
        pool_size = len(documents)
        effective_dense_k = min(self.embedding_top_k, pool_size)
        effective_k = min(self.top_k, effective_dense_k)
        if effective_k == 0:
            return []

        document_texts = [self._document_text(document) for document in documents]
        embedding_response = self.gateway.embed(
            [f"{QUERY_PREFIX}{example.question}", *document_texts], self.embedding_model
        )
        if embedding_response.model_id != self.embedding_model:
            raise ValueError(
                "Embedding gateway model mismatch: "
                f"{embedding_response.model_id!r} != {self.embedding_model!r}"
            )
        if embedding_response.input_tokens is not None and (
            not isinstance(embedding_response.input_tokens, int)
            or isinstance(embedding_response.input_tokens, bool)
            or embedding_response.input_tokens < 0
        ):
            raise ValueError("Embedding gateway returned an invalid input-token count")
        if (
            not isinstance(embedding_response.latency_seconds, (int, float))
            or isinstance(embedding_response.latency_seconds, bool)
            or not math.isfinite(float(embedding_response.latency_seconds))
            or embedding_response.latency_seconds < 0
        ):
            raise ValueError("Embedding gateway returned an invalid latency")
        vectors = embedding_response.vectors
        _validate_vectors(vectors, pool_size + 1)
        query_vector = vectors[0]
        dense_scores = [
            _cosine_similarity(query_vector, vector) for vector in vectors[1:]
        ]
        dense_indices = sorted(range(pool_size), key=lambda index: (-dense_scores[index], index))[
            :effective_dense_k
        ]
        rerank_response = self.gateway.rerank(
            example.question,
            [document_texts[index] for index in dense_indices],
            self.reranker_model,
        )
        if rerank_response.model_id != self.reranker_model:
            raise ValueError(
                "Reranking gateway model mismatch: "
                f"{rerank_response.model_id!r} != {self.reranker_model!r}"
            )
        if rerank_response.input_tokens is not None and (
            not isinstance(rerank_response.input_tokens, int)
            or isinstance(rerank_response.input_tokens, bool)
            or rerank_response.input_tokens < 0
        ):
            raise ValueError("Reranking gateway returned an invalid input-token count")
        if (
            not isinstance(rerank_response.latency_seconds, (int, float))
            or isinstance(rerank_response.latency_seconds, bool)
            or not math.isfinite(float(rerank_response.latency_seconds))
            or rerank_response.latency_seconds < 0
        ):
            raise ValueError("Reranking gateway returned an invalid latency")
        if len(rerank_response.scores) != effective_dense_k:
            raise ValueError(
                "Reranking gateway must return exactly one score for every dense-stage document"
            )
        if any(
            not isinstance(score, (int, float)) or isinstance(score, bool)
            for score in rerank_response.scores
        ):
            raise ValueError("Reranking gateway returned a non-numeric score")
        if any(not math.isfinite(float(score)) for score in rerank_response.scores):
            raise ValueError("Reranking gateway returned a non-finite score")
        candidate_rows = [
            (source_position, dense_rank, dense_scores[source_position], float(rerank_score))
            for dense_rank, (source_position, rerank_score) in enumerate(
                zip(dense_indices, rerank_response.scores, strict=True), start=1
            )
        ]
        candidate_rows.sort(key=lambda row: (-row[3], row[1], row[0]))

        hits: list[RetrievalHit] = []
        for rank, (source_position, dense_rank, dense_score, rerank_score) in enumerate(
            candidate_rows[:effective_k], start=1
        ):
            document = documents[source_position]
            hits.append(
                RetrievalHit(
                    question_id=example.question_id,
                    document_id=document.document_id,
                    rank=rank,
                    score=rerank_score,
                    retriever=self.name,
                    title=document.title,
                    text=document.text,
                    metadata={
                        "scope": "per_question_distractor_pool",
                        "pool_size": pool_size,
                        "requested_embedding_k": self.embedding_top_k,
                        "effective_embedding_k": effective_dense_k,
                        "requested_k": self.top_k,
                        "effective_k": effective_k,
                        "source_position": source_position,
                        "dense_rank": dense_rank,
                        "dense_score": dense_score,
                        "embedding_model": self.embedding_model,
                        "reranker_model": self.reranker_model,
                        "indexed_fields": ["title", "text"],
                        "gold_fields_serialized": False,
                    },
                )
            )
        return hits
