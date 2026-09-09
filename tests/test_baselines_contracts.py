from __future__ import annotations

import json

import pytest

from gcro.baselines import (
    BaselineDocument,
    BaselineInput,
    group_retrieval_hits,
    project_baseline_input,
)
from gcro.baselines.errors import BaselineProtocolError
from gcro.baselines.contracts import corpus_hash


def _document(document_id: str, text: str, rank: int | None = None) -> BaselineDocument:
    return BaselineDocument(document_id=document_id, title=document_id, text=text, rank=rank)


def test_baseline_projection_discards_gold_only_fields() -> None:
    row = {
        "question_id": "q1",
        "dataset": "toy",
        "question": "Which city?",
        "answers": ["SECRET_GOLD_ANSWER"],
        "gold_reasoning_type": "bridge",
        "documents": [
            {
                "document_id": "d1",
                "title": "Public title",
                "text": "Public evidence.",
                "is_supporting": True,
                "metadata": {"gold": True},
            }
        ],
        "retrieval_hits": [
            {
                "document_id": "d1",
                "title": "Public title",
                "text": "Public evidence.",
                "rank": 1,
                "is_supporting": True,
            }
        ],
    }

    item = project_baseline_input(row)
    serialized = json.dumps(
        {
            "question_id": item.question_id,
            "question": item.question,
            "documents": [document.to_public_dict() for document in item.pool_documents],
        }
    )

    assert "SECRET_GOLD_ANSWER" not in serialized
    assert "is_supporting" not in serialized
    assert "gold_reasoning_type" not in serialized


def test_corpus_hash_is_order_independent_but_workspace_is_question_specific() -> None:
    first = _document("d1", "one")
    second = _document("d2", "two")
    assert corpus_hash((first, second)) == corpus_hash((second, first))

    left = BaselineInput("q-left", "Question?", (first, second), (first,))
    right = BaselineInput("q-right", "Question?", (first, second), (first,))
    assert left.isolated_workspace_key(left.pool_documents) != right.isolated_workspace_key(
        right.pool_documents
    )
    assert left.question_pool_hash != right.question_pool_hash
    assert left.isolated_workspace_key(
        left.pool_documents, namespace="graphrag_adapted"
    ) != left.isolated_workspace_key(left.pool_documents, namespace="lightrag_adapted")
    assert left.isolated_workspace_key(
        (first, second), namespace="graphrag_adapted"
    ) != left.isolated_workspace_key(
        (second, first), namespace="graphrag_adapted"
    )


def test_evidence_must_be_an_exact_subset_of_the_question_pool() -> None:
    pooled = _document("d1", "pool text")
    outside = _document("d2", "outside")
    with pytest.raises(ValueError, match="outside question"):
        BaselineInput("q1", "Question?", (pooled,), (outside,))

    altered = _document("d1", "changed text")
    with pytest.raises(ValueError, match="differs"):
        BaselineInput("q1", "Question?", (pooled,), (altered,))


def test_retrieval_hits_are_sorted_by_explicit_rank() -> None:
    item = project_baseline_input(
        {
            "question_id": "q1",
            "question": "Question?",
            "documents": [
                {"document_id": "d1", "title": "one", "text": "one"},
                {"document_id": "d2", "title": "two", "text": "two"},
            ],
            "retrieval_hits": [
                {"document_id": "d2", "title": "two", "text": "two", "rank": 2},
                {"document_id": "d1", "title": "one", "text": "one", "rank": 1},
            ],
        }
    )
    assert [document.document_id for document in item.evidence_documents] == ["d1", "d2"]


def test_flat_retrieval_artifact_is_grouped_and_scope_checked() -> None:
    rows = [
        {
            "question_id": "q1",
            "document_id": "d2",
            "title": "two",
            "text": "two",
            "rank": 2,
            "retriever": "bm25",
            "metadata": {"scope": "per_question_distractor_pool"},
        },
        {
            "question_id": "q1",
            "document_id": "d1",
            "title": "one",
            "text": "one",
            "rank": 1,
            "retriever": "bm25",
            "metadata": {"scope": "per_question_distractor_pool"},
        },
    ]
    grouped = group_retrieval_hits(rows)
    assert [document.document_id for document in grouped["q1"]] == ["d1", "d2"]
    assert grouped["q1"].retriever == "bm25"

    rows[0]["metadata"] = {"scope": "global_corpus"}
    with pytest.raises(BaselineProtocolError, match="not scoped"):
        group_retrieval_hits(rows)
