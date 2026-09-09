"""Projection of prepared dataset rows onto the gold-free baseline contract."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .contracts import BaselineDocument, BaselineInput
from .errors import BaselineProtocolError


@dataclass(slots=True, frozen=True)
class RetrievedEvidence(Sequence[BaselineDocument]):
    """One question's ranked retrieval result plus its declared retriever."""

    retriever: str
    documents: tuple[BaselineDocument, ...]

    def __iter__(self) -> Iterator[BaselineDocument]:
        return iter(self.documents)

    def __len__(self) -> int:
        return len(self.documents)

    def __getitem__(self, index: int) -> BaselineDocument:
        return self.documents[index]


def project_baseline_input(
    row: Mapping[str, Any],
    *,
    evidence_override: Sequence[BaselineDocument] | None = None,
    retriever_override: str | None = None,
) -> BaselineInput:
    """Copy only allowlisted inference fields from a prepared JSON row.

    Supported public layouts are ``pool_documents``/``evidence_documents`` and the canonical
    pipeline aliases ``documents``/``retrieval_hits``.  Gold answers and annotations can coexist in
    ``row`` but are neither inspected nor retained.
    """

    question_id = _required_string(row, "question_id")
    question = _required_string(row, "question")
    dataset = row.get("dataset", "")
    if not isinstance(dataset, str):
        raise BaselineProtocolError("Dataset name must be a string when supplied")

    pool_raw = row.get("pool_documents", row.get("documents"))
    if pool_raw is None:
        pool_raw = []
    pool = _parse_document_list(pool_raw, label="pool_documents", sort_by_rank=False)

    embedded_evidence: tuple[BaselineDocument, ...]
    if "evidence_documents" in row:
        embedded_evidence = _parse_document_list(
            row["evidence_documents"],
            label="evidence_documents",
            sort_by_rank=False,
        )
    elif "retrieval_hits" in row:
        embedded_evidence = _parse_document_list(
            row["retrieval_hits"],
            label="retrieval_hits",
            sort_by_rank=True,
        )
    elif "evidence_document_ids" in row:
        embedded_evidence = _select_evidence_by_id(row["evidence_document_ids"], pool)
    else:
        embedded_evidence = ()

    evidence = tuple(evidence_override) if evidence_override is not None else embedded_evidence
    if evidence_override is not None and embedded_evidence:
        embedded_signature = [document.to_public_dict() for document in embedded_evidence]
        override_signature = [document.to_public_dict() for document in evidence]
        if embedded_signature != override_signature:
            raise BaselineProtocolError(
                "Embedded evidence disagrees with the explicitly joined retrieval artifact"
            )

    retriever = retriever_override or _infer_retriever(row)
    if not isinstance(retriever, str) or not retriever.strip():
        raise BaselineProtocolError("Retriever name must be a non-empty string")

    return BaselineInput(
        question_id=question_id,
        question=question,
        pool_documents=pool,
        evidence_documents=evidence,
        dataset=dataset,
        retriever=retriever,
    )


def group_retrieval_hits(
    rows: Iterable[Mapping[str, Any]],
    *,
    maximum_hits_per_question: int = 5,
) -> dict[str, RetrievedEvidence]:
    """Group canonical one-hit-per-row retrieval artifacts by question ID.

    The retrieval cache itself can include gold-only diagnostic metadata; only the four public
    document fields are retained here.
    """

    if maximum_hits_per_question < 1:
        raise ValueError("maximum_hits_per_question must be positive")
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    retriever_by_question: dict[str, set[str]] = defaultdict(set)
    for row_index, row in enumerate(rows):
        question_id = row.get("question_id")
        if not isinstance(question_id, str) or not question_id.strip():
            raise BaselineProtocolError(
                f"Retrieval row {row_index} requires non-empty string question_id"
            )
        metadata = row.get("metadata")
        if not isinstance(metadata, Mapping):
            raise BaselineProtocolError(
                f"Retrieval row {row_index} requires metadata proving per-question scope"
            )
        if metadata.get("scope") != "per_question_distractor_pool":
            raise BaselineProtocolError(
                f"Retrieval row {row_index} is not scoped to the per-question distractor pool"
            )
        retriever = row.get("retriever")
        if not isinstance(retriever, str) or not retriever.strip():
            raise BaselineProtocolError(f"Retrieval row {row_index} requires retriever name")
        grouped[question_id].append(row)
        retriever_by_question[question_id].add(retriever)

    output: dict[str, RetrievedEvidence] = {}
    for question_id, question_rows in grouped.items():
        if len(retriever_by_question[question_id]) != 1:
            raise BaselineProtocolError(
                f"Question {question_id} mixes retrieval methods: "
                f"{sorted(retriever_by_question[question_id])}"
            )
        documents = _parse_document_list(
            question_rows,
            label=f"retrieval_hits[{question_id}]",
            sort_by_rank=True,
        )
        if len(documents) > maximum_hits_per_question:
            raise BaselineProtocolError(
                f"Question {question_id} has {len(documents)} hits, exceeding the controlled "
                f"top-{maximum_hits_per_question} budget"
            )
        ranks = [document.rank for document in documents]
        if ranks != list(range(1, len(documents) + 1)):
            raise BaselineProtocolError(
                f"Question {question_id} retrieval ranks must be contiguous from one: {ranks}"
            )
        output[question_id] = RetrievedEvidence(
            retriever=next(iter(retriever_by_question[question_id])),
            documents=documents,
        )
    return output


def _infer_retriever(row: Mapping[str, Any]) -> str:
    direct = row.get("retriever")
    if isinstance(direct, str) and direct.strip():
        return direct
    hits = row.get("retrieval_hits")
    if isinstance(hits, list):
        observed = {
            value
            for hit in hits
            if isinstance(hit, Mapping)
            for value in [hit.get("retriever")]
            if isinstance(value, str) and value.strip()
        }
        if len(observed) > 1:
            raise BaselineProtocolError(
                f"Embedded retrieval_hits mix retrievers: {sorted(observed)}"
            )
        if observed:
            return next(iter(observed))
        return "embedded_evidence_unspecified"
    if "evidence_documents" in row or "evidence_document_ids" in row:
        return "embedded_evidence_unspecified"
    return "none"


def _parse_document_list(
    value: Any,
    *,
    label: str,
    sort_by_rank: bool,
) -> tuple[BaselineDocument, ...]:
    if not isinstance(value, list):
        raise BaselineProtocolError(f"{label} must be a JSON list")
    indexed: list[tuple[int, BaselineDocument]] = []
    for source_index, raw in enumerate(value):
        if not isinstance(raw, Mapping):
            raise BaselineProtocolError(f"{label}[{source_index}] must be an object")
        document_id = raw.get("document_id", raw.get("id"))
        if not isinstance(document_id, str):
            raise BaselineProtocolError(
                f"{label}[{source_index}] requires string document_id (or id)"
            )
        title = raw.get("title", "")
        text = raw.get("text")
        if not isinstance(title, str) or not isinstance(text, str):
            raise BaselineProtocolError(
                f"{label}[{source_index}] title/text must both be strings"
            )
        rank_raw = raw.get("rank")
        if rank_raw is not None and (isinstance(rank_raw, bool) or not isinstance(rank_raw, int)):
            raise BaselineProtocolError(f"{label}[{source_index}].rank must be an integer or null")
        document = BaselineDocument(
            document_id=document_id,
            title=title,
            text=text,
            rank=rank_raw,
        )
        indexed.append((source_index, document))
    if sort_by_rank:
        if any(document.rank is None for _, document in indexed):
            raise BaselineProtocolError("Every retrieval hit must have an explicit rank")
        indexed.sort(key=lambda pair: (int(pair[1].rank or 0), pair[0]))
    return tuple(document for _, document in indexed)


def _select_evidence_by_id(
    value: Any,
    pool: Sequence[BaselineDocument],
) -> tuple[BaselineDocument, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise BaselineProtocolError("evidence_document_ids must be a list of strings")
    pool_by_id = {document.document_id: document for document in pool}
    selected: list[BaselineDocument] = []
    for rank, document_id in enumerate(value, start=1):
        if document_id not in pool_by_id:
            raise BaselineProtocolError(
                f"Evidence document ID {document_id!r} is absent from pool_documents"
            )
        document = pool_by_id[document_id]
        selected.append(
            BaselineDocument(
                document_id=document.document_id,
                title=document.title,
                text=document.text,
                rank=rank,
            )
        )
    return tuple(selected)


def _required_string(row: Mapping[str, Any], field_name: str) -> str:
    value = row.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise BaselineProtocolError(f"Prepared row requires non-empty string {field_name!r}")
    return value
