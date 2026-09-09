"""Deterministic BM25 over each question's own distractor pool."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable

from ..types import Document, QAExample, RetrievalHit
from .tokenization import unicode_word_lower


class BM25Retriever:
    """A small explicit BM25 implementation with source-order tie breaking."""

    name = "bm25"

    def __init__(
        self,
        *,
        top_k: int = 5,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], list[str]] = unicode_word_lower,
        tokenizer_name: str = "unicode_word_lower",
    ) -> None:
        if top_k <= 0:
            raise ValueError("BM25 top_k must be positive")
        if k1 <= 0:
            raise ValueError("BM25 k1 must be positive")
        if not 0.0 <= b <= 1.0:
            raise ValueError("BM25 b must be in [0, 1]")
        self.top_k = int(top_k)
        self.k1 = float(k1)
        self.b = float(b)
        self.tokenizer = tokenizer
        self.tokenizer_name = tokenizer_name

    @staticmethod
    def _document_text(document: Document) -> str:
        return f"{document.title}\n{document.text}"

    def retrieve(self, example: QAExample) -> list[RetrievalHit]:
        documents = example.documents
        if len({document.document_id for document in documents}) != len(documents):
            raise ValueError(f"Duplicate document IDs in question {example.question_id}")
        pool_size = len(documents)
        effective_k = min(self.top_k, pool_size)
        if effective_k == 0:
            return []

        query_tokens = self.tokenizer(example.question)
        document_tokens = [self.tokenizer(self._document_text(document)) for document in documents]
        lengths = [len(tokens) for tokens in document_tokens]
        average_length = sum(lengths) / pool_size
        term_frequencies = [Counter(tokens) for tokens in document_tokens]
        document_frequencies: Counter[str] = Counter()
        for tokens in document_tokens:
            document_frequencies.update(set(tokens))

        scores = [0.0] * pool_size
        query_frequencies = Counter(query_tokens)
        for term, query_frequency in query_frequencies.items():
            frequency = document_frequencies.get(term, 0)
            if frequency == 0:
                continue
            inverse_document_frequency = math.log(
                1.0 + (pool_size - frequency + 0.5) / (frequency + 0.5)
            )
            for index, frequencies in enumerate(term_frequencies):
                term_frequency = frequencies.get(term, 0)
                if term_frequency == 0:
                    continue
                normalization = (
                    1.0 - self.b
                    if average_length == 0.0
                    else 1.0 - self.b + self.b * lengths[index] / average_length
                )
                numerator = term_frequency * (self.k1 + 1.0)
                denominator = term_frequency + self.k1 * normalization
                scores[index] += (
                    float(query_frequency) * inverse_document_frequency * numerator / denominator
                )

        ranked_indices = sorted(range(pool_size), key=lambda index: (-scores[index], index))
        hits: list[RetrievalHit] = []
        for rank, source_position in enumerate(ranked_indices[:effective_k], start=1):
            document = documents[source_position]
            hits.append(
                RetrievalHit(
                    question_id=example.question_id,
                    document_id=document.document_id,
                    rank=rank,
                    score=float(scores[source_position]),
                    retriever=self.name,
                    title=document.title,
                    text=document.text,
                    metadata={
                        "scope": "per_question_distractor_pool",
                        "requested_k": self.top_k,
                        "effective_k": effective_k,
                        "pool_size": pool_size,
                        "source_position": source_position,
                        "k1": self.k1,
                        "b": self.b,
                        "tokenizer": self.tokenizer_name,
                        "indexed_fields": ["title", "text"],
                        "gold_fields_serialized": False,
                    },
                )
            )
        return hits
