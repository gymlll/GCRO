from __future__ import annotations

import pytest

from gcro.models.base import EmbeddingResponse, RerankResponse
from gcro.retrieval import (
    BGERerankRetriever,
    BM25Retriever,
    validate_question_retrieval_hits,
)
from gcro.types import Document, QAExample


def _example(documents: list[Document]) -> QAExample:
    return QAExample(
        question_id="q1",
        dataset="hotpotqa",
        split="test",
        question="alpha evidence",
        answers=["answer"],
        documents=documents,
        gold_surface_type="entity",
        gold_reasoning_type="bridge",
        pred_constraint_policy="entity_path",
    )


def test_bm25_is_per_question_and_records_effective_k():
    example = _example(
        [
            Document("q1::0", "Repeated", "irrelevant"),
            Document("q1::1", "Repeated", "alpha evidence is here"),
        ]
    )
    hits = BM25Retriever(top_k=5).retrieve(example)

    assert [hit.document_id for hit in hits] == ["q1::1", "q1::0"]
    assert len(hits) == 2
    assert all(hit.metadata["pool_size"] == 2 for hit in hits)
    assert all(hit.metadata["requested_k"] == 5 for hit in hits)
    assert all(hit.metadata["effective_k"] == 2 for hit in hits)
    assert all(hit.metadata["scope"] == "per_question_distractor_pool" for hit in hits)
    assert all(hit.metadata["gold_fields_serialized"] is False for hit in hits)
    assert all(
        "support" not in key.casefold()
        for hit in hits
        for key in hit.metadata
    )


def test_bm25_breaks_score_ties_by_source_position():
    example = _example(
        [
            Document("q1::0", "A", "same"),
            Document("q1::1", "B", "same"),
        ]
    )
    example.question = "not-present"
    hits = BM25Retriever(top_k=2).retrieve(example)
    assert [hit.document_id for hit in hits] == ["q1::0", "q1::1"]


class FakeGateway:
    def __init__(self) -> None:
        self.embed_inputs: list[str] = []
        self.rerank_inputs: list[str] = []

    def embed(self, texts, model_id):
        self.embed_inputs = list(texts)
        return EmbeddingResponse(
            model_id=model_id,
            vectors=[[1.0, 0.0], [0.9, 0.1], [0.1, 0.9], [0.8, 0.2]],
            input_tokens=13,
            latency_seconds=0.2,
        )

    def rerank(self, query, documents, model_id):
        self.rerank_inputs = list(documents)
        return RerankResponse(
            model_id=model_id,
            scores=[0.1, 0.9],
            input_tokens=7,
            latency_seconds=0.3,
        )

    def generate(self, request):  # pragma: no cover - retrieval must never call generation
        raise AssertionError("BGE retrieval must not call generation")


def test_bge_uses_gateway_and_reranks_only_dense_candidates():
    gateway = FakeGateway()
    example = _example(
        [
            Document("q1::0", "A", "doc zero"),
            Document("q1::1", "B", "doc one"),
            Document("q1::2", "C", "doc two"),
        ]
    )
    retriever = BGERerankRetriever(
        gateway=gateway,
        embedding_model="bge-base-en-v1.5",
        reranker_model="bge-reranker-base",
        embedding_top_k=2,
        top_k=1,
    )
    hits = retriever.retrieve(example)

    assert len(gateway.embed_inputs) == 4  # question plus this question's three documents
    assert len(gateway.rerank_inputs) == 2
    assert [hit.document_id for hit in hits] == ["q1::2"]
    assert hits[0].metadata["effective_embedding_k"] == 2
    assert hits[0].metadata["effective_k"] == 1
    assert hits[0].metadata["scope"] == "per_question_distractor_pool"
    assert hits[0].metadata["gold_fields_serialized"] is False


def test_retrieval_validation_rejects_a_cross_question_hit():
    example = _example([Document("q1::0", "A", "doc zero")])
    hit = BM25Retriever(top_k=1).retrieve(example)[0]
    hit.question_id = "q2"

    with pytest.raises(ValueError, match="Cross-question"):
        validate_question_retrieval_hits(example, [hit], retriever_name="bm25")


def test_bge_rejects_a_gateway_model_substitution():
    class WrongModelGateway(FakeGateway):
        def embed(self, texts, model_id):
            response = super().embed(texts, model_id)
            response.model_id = "unexpected-model"
            return response

    retriever = BGERerankRetriever(
        gateway=WrongModelGateway(),
        embedding_model="bge-base-en-v1.5",
        reranker_model="bge-reranker-base",
        embedding_top_k=2,
        top_k=1,
    )
    example = _example(
        [
            Document("q1::0", "A", "doc zero"),
            Document("q1::1", "B", "doc one"),
            Document("q1::2", "C", "doc two"),
        ]
    )

    with pytest.raises(ValueError, match="Embedding gateway model mismatch"):
        retriever.retrieve(example)
