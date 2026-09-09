"""Baseline-only grammar transport around the unchanged native-batch adapter."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from ..models.base import GenerationRequest
from ..models.user_adapter import UserModelAdapter
from .contracts import BatchedCompletionGateway, BatchGenerationResponse


class _GrammarBatchTransport(UserModelAdapter):
    """One-call shim: only the batch payload format changes before durable HTTP I/O."""

    def __init__(self, source: UserModelAdapter, request: GenerationRequest):
        self.source = source
        self.grammar_request = request
        self.CHAT_ENDPOINTS = source.CHAT_ENDPOINTS

    def _post_json(
        self, url: str, payload: Mapping[str, Any], *,
        request_id: str | None = None, operation: str = "http",
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], float, int]:
        if operation != "generate_batch" or request_id != self.grammar_request.request_id:
            raise ValueError("Baseline grammar shim cannot intercept a different operation")
        updated = dict(payload)
        updated.pop("response_format", None)
        updated["structured_outputs"] = {"grammar": self.grammar_request.response_grammar}
        # The source keeps its original journal, retry policy and physical metering.
        return self.source._post_json(
            url, updated, request_id=request_id, operation=operation, metadata=metadata,
        )


class BaselineStructuredGateway:
    """Use native n and original choice/usage validation, without extra HTTP calls."""

    def __init__(self, source: UserModelAdapter):
        self.source = source

    def generate_batch(self, request: GenerationRequest, *, n: int) -> BatchGenerationResponse:
        if request.response_format != "grammar":
            return self.source.generate_batch(request, n=n)
        if not request.response_grammar or request.response_schema is None:
            raise ValueError("Baseline grammar batch requires verified grammar and schema")
        transport = _GrammarBatchTransport(self.source, request)
        compatible = replace(request, response_format="json_object")
        return transport.generate_batch(compatible, n=n)


def baseline_batch_gateway(gateway: BatchedCompletionGateway) -> BatchedCompletionGateway:
    if isinstance(gateway, UserModelAdapter):
        return BaselineStructuredGateway(gateway)
    return gateway
