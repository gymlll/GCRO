"""Gold-free contracts shared by every baseline implementation.

The central input type deliberately has no answer, supporting-fact, reasoning-type, or
``is_supporting`` field.  Dataset rows may contain those fields, but a runner must project them onto
``BaselineInput`` before any inference method sees the example.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..evaluation.qa import normalize_answer as _canonical_normalize_answer
from ..io import stable_hash
from ..models.base import GenerationRequest, GenerationResponse
from .errors import BaselineProtocolError


@dataclass(slots=True, frozen=True)
class BaselineDocument:
    """A public document view with all gold-only annotations removed."""

    document_id: str
    title: str
    text: str
    rank: int | None = None

    def __post_init__(self) -> None:
        if not self.document_id.strip():
            raise ValueError("BaselineDocument.document_id must be non-empty")
        if not self.text.strip():
            raise ValueError(f"Document {self.document_id!r} has empty text")
        if self.rank is not None and self.rank < 1:
            raise ValueError("Document rank must be positive when supplied")

    def to_public_dict(self) -> dict[str, str | int | None]:
        return {
            "document_id": self.document_id,
            "title": self.title,
            "text": self.text,
            "rank": self.rank,
        }


def corpus_hash(documents: Sequence[BaselineDocument]) -> str:
    """Return an order-independent hash of the exact document corpus.

    Retrieval order is not part of corpus identity.  It is hashed separately by
    :func:`evidence_order_hash` when a controlled baseline consumes ranked evidence.
    """

    canonical = sorted(
        (
            {
                "document_id": document.document_id,
                "title": document.title,
                "text": document.text,
            }
            for document in documents
        ),
        key=lambda row: (row["document_id"], row["title"], row["text"]),
    )
    return stable_hash(canonical)


def evidence_order_hash(documents: Sequence[BaselineDocument]) -> str:
    """Hash ranked evidence in the exact order presented to a model."""

    return stable_hash([document.to_public_dict() for document in documents])


@dataclass(slots=True, frozen=True)
class BaselineInput:
    """One question projected onto an inference-safe, gold-free view."""

    question_id: str
    question: str
    pool_documents: tuple[BaselineDocument, ...]
    evidence_documents: tuple[BaselineDocument, ...]
    dataset: str = ""
    retriever: str = "unspecified"

    def __post_init__(self) -> None:
        if not self.question_id.strip():
            raise ValueError("BaselineInput.question_id must be non-empty")
        if not self.question.strip():
            raise ValueError(f"Question {self.question_id!r} is empty")
        if not self.retriever.strip():
            raise ValueError("BaselineInput.retriever must be non-empty")
        pool_by_id = _unique_documents(self.pool_documents, "pool_documents")
        evidence_by_id = _unique_documents(self.evidence_documents, "evidence_documents")
        for document_id, evidence in evidence_by_id.items():
            pooled = pool_by_id.get(document_id)
            if pooled is None:
                raise ValueError(
                    f"Evidence document {document_id!r} is outside question "
                    f"{self.question_id!r}'s distractor pool"
                )
            if pooled.title != evidence.title or pooled.text != evidence.text:
                raise ValueError(
                    f"Evidence document {document_id!r} differs from its distractor-pool copy"
                )

    @property
    def pool_hash(self) -> str:
        return corpus_hash(self.pool_documents)

    @property
    def question_pool_hash(self) -> str:
        """Hash the question identity together with its complete allowed corpus."""

        return stable_hash(
            {
                "question_id": self.question_id,
                "pool_hash": self.pool_hash,
            }
        )

    @property
    def evidence_hash(self) -> str:
        return corpus_hash(self.evidence_documents)

    @property
    def ranked_evidence_hash(self) -> str:
        return evidence_order_hash(self.evidence_documents)

    def isolated_workspace_key(
        self,
        documents: Sequence[BaselineDocument],
        *,
        namespace: str = "",
    ) -> str:
        """Bind persistent state to a method, question pool, and ordered indexed corpus."""

        return stable_hash(
            {
                "namespace": namespace,
                "question_pool_hash": self.question_pool_hash,
                "indexed_corpus_hash": corpus_hash(documents),
                "indexed_document_order_hash": evidence_order_hash(documents),
            }
        )


def _unique_documents(
    documents: Sequence[BaselineDocument], label: str
) -> dict[str, BaselineDocument]:
    by_id: dict[str, BaselineDocument] = {}
    for document in documents:
        if document.document_id in by_id:
            raise ValueError(f"Duplicate document ID in {label}: {document.document_id!r}")
        by_id[document.document_id] = document
    return by_id


@dataclass(slots=True, frozen=True)
class Completion:
    """One completion returned inside one physical model request."""

    text: str
    output_tokens: int | None
    finish_reason: str | None = None
    raw_response: dict[str, Any] | None = None


@dataclass(slots=True, frozen=True)
class BatchGenerationResponse:
    """All completions from exactly one HTTP/provider request."""

    request_id: str
    model_id: str
    completions: tuple[Completion, ...]
    input_tokens: int | None
    latency_seconds: float
    raw_response: dict[str, Any] | None = None


@runtime_checkable
class BatchedCompletionGateway(Protocol):
    """Required by ToT when ``n>1`` must remain one physical request."""

    def generate_batch(
        self, request: GenerationRequest, *, n: int
    ) -> BatchGenerationResponse:
        """Return exactly ``n`` completions produced by one provider request."""


class SingleCompletionBatchGateway:
    """Expose a normal gateway as batched only for ``n=1``.

    This adapter intentionally raises for ``n>1``.  Expanding a requested batch into several
    calls would make the strict five-request ToT claim false.
    """

    def __init__(self, gateway: Any) -> None:
        self.gateway = gateway

    def generate_batch(
        self, request: GenerationRequest, *, n: int
    ) -> BatchGenerationResponse:
        if n != 1:
            raise BaselineProtocolError(
                "This gateway only supports one completion per physical request; a native "
                "generate_batch(..., n=...) adapter is required for strict-budget ToT"
            )
        response: GenerationResponse = self.gateway.generate(request)
        return BatchGenerationResponse(
            request_id=response.request_id,
            model_id=response.model_id,
            completions=(
                Completion(
                    text=response.text,
                    output_tokens=response.output_tokens,
                    finish_reason=response.finish_reason,
                    raw_response=response.raw_response,
                ),
            ),
            input_tokens=response.input_tokens,
            latency_seconds=response.latency_seconds,
            raw_response=response.raw_response,
        )


@dataclass(slots=True, frozen=True)
class BaselineCandidate:
    candidate_id: str
    answer: str
    normalized_answer: str
    raw_text: str
    strategy: str
    parent_id: str | None = None
    candidate_index: int | None = None
    generation_round: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.candidate_index is not None and self.candidate_index < 0:
            raise ValueError("BaselineCandidate.candidate_index cannot be negative")
        if self.generation_round < 0:
            raise ValueError("BaselineCandidate.generation_round cannot be negative")


@dataclass(slots=True, frozen=True)
class CallTrace:
    request_id: str
    stage: str
    requests: int
    completions: int
    input_tokens: int | None
    output_tokens: int | None
    latency_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.request_id, str)
            or not self.request_id.strip()
            or not isinstance(self.stage, str)
            or not self.stage.strip()
        ):
            raise ValueError("CallTrace request_id and stage must be non-empty")
        for field_name in ("requests", "completions"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"CallTrace {field_name} must be a non-negative integer")
        for field_name in ("input_tokens", "output_tokens"):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(
                    f"CallTrace {field_name} must be null or a non-negative integer"
                )
        if (
            isinstance(self.latency_seconds, bool)
            or not isinstance(self.latency_seconds, (int, float))
            or not math.isfinite(float(self.latency_seconds))
            or self.latency_seconds < 0
        ):
            raise ValueError("CallTrace latency_seconds must be a finite non-negative number")


def _sum_known(values: Sequence[int | None]) -> int | None:
    if any(value is None for value in values):
        return None
    return sum(int(value) for value in values)


@dataclass(slots=True, frozen=True)
class BaselineUsage:
    requests: int
    completions: int
    input_tokens: int | None
    output_tokens: int | None
    latency_seconds: float
    traces: tuple[CallTrace, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("requests", "completions"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"BaselineUsage {field_name} must be a non-negative integer")
        for field_name in ("input_tokens", "output_tokens"):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(
                    f"BaselineUsage {field_name} must be null or a non-negative integer"
                )
        if (
            isinstance(self.latency_seconds, bool)
            or not isinstance(self.latency_seconds, (int, float))
            or not math.isfinite(float(self.latency_seconds))
            or self.latency_seconds < 0
        ):
            raise ValueError("BaselineUsage latency_seconds must be a finite non-negative number")
        if self.traces:
            reconstructed = {
                "requests": sum(trace.requests for trace in self.traces),
                "completions": sum(trace.completions for trace in self.traces),
                "input_tokens": _sum_known(
                    [trace.input_tokens for trace in self.traces]
                ),
                "output_tokens": _sum_known(
                    [trace.output_tokens for trace in self.traces]
                ),
            }
            declared = {
                "requests": self.requests,
                "completions": self.completions,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
            }
            if reconstructed != declared:
                raise ValueError(
                    "BaselineUsage traces do not reconstruct the declared request/token totals"
                )
            reconstructed_latency = sum(
                trace.latency_seconds for trace in self.traces
            )
            if abs(reconstructed_latency - self.latency_seconds) > 1e-6:
                raise ValueError(
                    "BaselineUsage traces do not reconstruct the declared latency total"
                )

    @classmethod
    def from_traces(cls, traces: Sequence[CallTrace]) -> "BaselineUsage":
        return cls(
            requests=sum(trace.requests for trace in traces),
            completions=sum(trace.completions for trace in traces),
            input_tokens=_sum_known([trace.input_tokens for trace in traces]),
            output_tokens=_sum_known([trace.output_tokens for trace in traces]),
            latency_seconds=sum(trace.latency_seconds for trace in traces),
            traces=tuple(traces),
        )


@dataclass(slots=True, frozen=True)
class BaselineResult:
    question_id: str
    method: str
    model_id: str
    answer: str
    normalized_answer: str
    pool_hash: str
    evidence_hash: str
    retriever: str
    candidates: tuple[BaselineCandidate, ...]
    selected_candidate_ids: tuple[str, ...]
    usage: BaselineUsage
    generation_seed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class Baseline(Protocol):
    name: str

    def run(self, item: BaselineInput) -> BaselineResult:
        """Run one gold-free question and return a fully metered result."""


def normalize_answer(answer: str) -> str:
    """Use the canonical EM/F1 normalizer for voting and diversity too."""

    return _canonical_normalize_answer(answer)
