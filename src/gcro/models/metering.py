"""Visible usage accounting around any eventual model gateway."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

from ..types import UsageRecord
from .base import (
    EmbeddingResponse,
    GenerationRequest,
    GenerationResponse,
    ModelGateway,
    RerankResponse,
)


def _transport_metadata(raw_response: dict[str, Any] | None) -> dict[str, Any]:
    """Keep retry/endpoint provenance without copying generated content."""

    if not isinstance(raw_response, dict):
        return {}
    allowlisted = {
        key: raw_response[key]
        for key in (
            "attempts",
            "endpoint",
            "service_response_id",
            "service_created",
            "service_model",
            "native_n",
            "token_count_source",
            "input_truncation",
        )
        if key in raw_response
    }
    if "attempts" in allowlisted:
        attempts = allowlisted["attempts"]
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts <= 0:
            raise ValueError(f"Invalid model transport attempt count: {attempts!r}")
        allowlisted["retry_count"] = attempts - 1
    return allowlisted


def _physical_request_count(record: UsageRecord) -> int:
    """Return the measured transport attempts behind one successful operation.

    ``UsageRecord.calls`` counts successful logical operations.  The localhost
    adapter records every physical HTTP attempt in transport metadata, including
    failed attempts preceding the successful response.  Cost accounting must use
    the latter while completion accounting continues to use the former.
    """

    transport = record.metadata.get("transport")
    if not isinstance(transport, dict) or "attempts" not in transport:
        return record.calls
    attempts = transport["attempts"]
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < record.calls:
        raise ValueError(
            "Transport attempts must be an integer no smaller than successful "
            f"logical calls: attempts={attempts!r}, calls={record.calls!r}"
        )
    return attempts


class UsageCollector:
    """In-memory sink that can be flushed beside a stage artifact."""

    def __init__(self) -> None:
        self.records: list[UsageRecord] = []

    def __call__(self, record: UsageRecord) -> None:
        self.records.append(record)

    def drain(self) -> list[UsageRecord]:
        records, self.records = self.records, []
        return records


class MeteredGateway:
    def __init__(
        self,
        gateway: ModelGateway,
        usage_sink: Callable[[UsageRecord], None],
    ) -> None:
        self.gateway = gateway
        self.usage_sink = usage_sink

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        response = self.gateway.generate(request)
        self.usage_sink(
            UsageRecord(
                question_id=str(request.metadata.get("question_id", "")),
                method=str(request.metadata.get("method", "")),
                stage=str(request.metadata.get("stage", "generation")),
                model_id=response.model_id,
                calls=1,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                latency_seconds=response.latency_seconds,
                metadata={
                    "request_id": request.request_id,
                    "finish_reason": response.finish_reason,
                    "request_metadata": dict(request.metadata),
                    "transport": _transport_metadata(response.raw_response),
                },
            )
        )
        return response

    def embed(self, texts: Sequence[str], model_id: str) -> EmbeddingResponse:
        response = self.gateway.embed(texts, model_id)
        self.usage_sink(
            UsageRecord(
                question_id="",
                method="bge_rerank",
                stage="embedding",
                model_id=model_id,
                calls=1,
                input_tokens=response.input_tokens,
                output_tokens=None,
                latency_seconds=response.latency_seconds,
                metadata={
                    "batch_size": len(texts),
                    "transport": _transport_metadata(response.raw_response),
                },
            )
        )
        return response

    def rerank(self, query: str, documents: Sequence[str], model_id: str) -> RerankResponse:
        response = self.gateway.rerank(query, documents, model_id)
        self.usage_sink(
            UsageRecord(
                question_id="",
                method="bge_rerank",
                stage="reranking",
                model_id=model_id,
                calls=1,
                input_tokens=response.input_tokens,
                output_tokens=None,
                latency_seconds=response.latency_seconds,
                metadata={
                    "document_count": len(documents),
                    "transport": _transport_metadata(response.raw_response),
                },
            )
        )
        return response


def usage_to_dict(record: UsageRecord) -> dict[str, object]:
    return asdict(record)


def contextualize_usage(
    records: Sequence[UsageRecord],
    *,
    dataset: str,
    retriever: str,
    replicate_id: str = "deterministic",
    extra_metadata: dict[str, Any] | None = None,
) -> list[dict[str, object]]:
    """Attach result-table context without losing the originating model ID."""

    output: list[dict[str, object]] = []
    for record in records:
        physical_requests = _physical_request_count(record)
        metadata = {
            **record.metadata,
            "dataset": dataset,
            "retriever": retriever,
            "replicate_id": replicate_id,
            "request_count_semantics": "physical_transport_attempts",
            "completion_count_semantics": "successful_logical_operations",
            "failed_attempt_token_usage_available": False,
            **(extra_metadata or {}),
        }
        output.append(
            {
                **asdict(record),
                "calls": physical_requests,
                "dataset": dataset,
                "retriever": retriever,
                "replicate_id": replicate_id,
                "requests": physical_requests,
                "completions": record.calls,
                "metadata": metadata,
            }
        )
    return output


def wall_clock_usage_marker(
    *,
    question_id: str,
    method: str,
    stage: str,
    model_id: str,
    wall_clock_seconds: float,
    dataset: str,
    retriever: str,
    replicate_id: str = "deterministic",
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, object]:
    """Represent non-model component wall time without inflating LLM latency/calls."""

    if wall_clock_seconds < 0:
        raise ValueError("wall_clock_seconds cannot be negative")
    return {
        "question_id": question_id,
        "method": method,
        "stage": stage,
        "model_id": model_id,
        "calls": 0,
        "requests": 0,
        "completions": 0,
        "input_tokens": None,
        "output_tokens": None,
        "latency_seconds": 0.0,
        "cache_hit": False,
        "dataset": dataset,
        "retriever": retriever,
        "replicate_id": replicate_id,
        "metadata": {
            "dataset": dataset,
            "retriever": retriever,
            "replicate_id": replicate_id,
            "component_wall_clock_seconds": wall_clock_seconds,
            "wall_clock_component": stage,
            **(extra_metadata or {}),
        },
    }
