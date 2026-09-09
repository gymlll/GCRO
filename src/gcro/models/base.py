"""Transport-neutral contracts for generation, embedding, and reranking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(slots=True, frozen=True)
class Message:
    role: str
    content: str


@dataclass(slots=True, frozen=True)
class GenerationRequest:
    request_id: str
    model_id: str
    messages: tuple[Message, ...]
    temperature: float
    max_output_tokens: int
    seed: int | None = None
    stop: tuple[str, ...] = ()
    response_format: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    response_schema: dict[str, Any] | None = None
    response_grammar: str | None = None


@dataclass(slots=True)
class GenerationResponse:
    request_id: str
    model_id: str
    text: str
    input_tokens: int | None
    output_tokens: int | None
    latency_seconds: float
    finish_reason: str | None = None
    raw_response: dict[str, Any] | None = None


@dataclass(slots=True)
class EmbeddingResponse:
    model_id: str
    vectors: list[list[float]]
    input_tokens: int | None
    latency_seconds: float
    raw_response: dict[str, Any] | None = None


@dataclass(slots=True)
class RerankResponse:
    model_id: str
    scores: list[float]
    input_tokens: int | None
    latency_seconds: float
    raw_response: dict[str, Any] | None = None


@runtime_checkable
class ModelGateway(Protocol):
    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Generate exactly one response and expose all measurable usage."""

    def embed(self, texts: Sequence[str], model_id: str) -> EmbeddingResponse:
        """Embed texts in input order."""

    def rerank(
        self, query: str, documents: Sequence[str], model_id: str
    ) -> RerankResponse:
        """Return one relevance score for every input document."""
