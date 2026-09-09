"""HTTP transport for the locally deployed paper models.

The service map is intentionally small and fail-closed: a typo in a model ID
cannot silently route a formal run to another endpoint.  Every response keeps
measured service usage/latency and retry provenance; unknown token counts stay
``None`` instead of being estimated.
"""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import requests

from .base import (
    EmbeddingResponse,
    GenerationRequest,
    GenerationResponse,
    RerankResponse,
)
from .request_journal import ModelRequestJournal

if TYPE_CHECKING:
    from ..baselines.contracts import BatchGenerationResponse


class UserModelAdapter:
    """Call the five localhost services documented in ``模型调用文档.md``."""

    POOLING_MAX_INPUT_TOKENS = 512
    POOLING_TRUNCATION_SIDE = "right"

    CHAT_ENDPOINTS = {
        "llama3-8b-instruct": "http://localhost:28100/v1",
        "qwen2.5-7b-instruct": "http://localhost:28101/v1",
        "qwen2.5-32b-instruct": "http://localhost:28102/v1",
    }
    EMBEDDING_ENDPOINTS = {
        "bge-base-en-v1.5": "http://localhost:28103/v1",
    }
    RERANK_ENDPOINTS = {
        "bge-reranker-base": "http://localhost:28104",
    }
    ENVIRONMENT_URLS = {
        "llama3-8b-instruct": "GCRO_LLAMA3_8B_BASE_URL",
        "qwen2.5-7b-instruct": "GCRO_QWEN25_7B_BASE_URL",
        "qwen2.5-32b-instruct": "GCRO_QWEN25_32B_BASE_URL",
        "bge-base-en-v1.5": "GCRO_BGE_BASE_URL",
        "bge-reranker-base": "GCRO_BGE_RERANKER_BASE_URL",
    }

    def __init__(
        self,
        *,
        timeout_seconds: float | None = None,
        maximum_attempts: int | None = None,
    ) -> None:
        self.timeout_seconds = float(
            timeout_seconds
            if timeout_seconds is not None
            else os.environ.get("GCRO_MODEL_TIMEOUT_SECONDS", "600")
        )
        self.maximum_attempts = int(
            maximum_attempts
            if maximum_attempts is not None
            else os.environ.get("GCRO_MODEL_MAX_ATTEMPTS", "4")
        )
        if self.timeout_seconds <= 0:
            raise ValueError("GCRO model timeout must be positive")
        if self.maximum_attempts <= 0:
            raise ValueError("GCRO model maximum attempts must be positive")
        self.request_journal = ModelRequestJournal.from_environment()

    @staticmethod
    def _known_nonnegative_int(value: object, *, label: str) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Model service returned invalid {label}: {value!r}")
        return value

    @staticmethod
    def _usage(raw: object, *keys: str) -> int | None:
        if not isinstance(raw, Mapping):
            return None
        for key in keys:
            if key in raw:
                return UserModelAdapter._known_nonnegative_int(raw[key], label=key)
        return None

    @classmethod
    def _base_url(cls, model_id: str, endpoints: Mapping[str, str]) -> str:
        if model_id not in endpoints:
            raise ValueError(
                f"No frozen localhost endpoint is configured for model {model_id!r}; "
                f"allowed={sorted(endpoints)}"
            )
        environment_name = cls.ENVIRONMENT_URLS[model_id]
        return os.environ.get(environment_name, endpoints[model_id]).rstrip("/")

    def _post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        *,
        request_id: str | None = None,
        operation: str = "http",
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], float, int]:
        started = time.perf_counter()
        last_error: Exception | None = None
        call_id = uuid.uuid4().hex if self.request_journal is not None else ""
        for attempt in range(1, self.maximum_attempts + 1):
            reference = (
                self.request_journal.start(
                    call_id=call_id, attempt=attempt, request_id=request_id,
                    operation=operation, url=url, payload=payload,
                    metadata=metadata or {}, timeout_seconds=self.timeout_seconds,
                    maximum_attempts=self.maximum_attempts,
                )
                if self.request_journal is not None else None
            )
            attempt_started = time.perf_counter()
            try:
                response = requests.post(
                    url,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": "Bearer EMPTY",
                    },
                    json=dict(payload),
                    timeout=self.timeout_seconds,
                )
            except BaseException as exc:
                if self.request_journal is not None and reference is not None:
                    self.request_journal.finish(
                        reference, latency_seconds=time.perf_counter() - attempt_started,
                        error=exc,
                    )
                if not isinstance(exc, (requests.RequestException, ValueError)):
                    raise
                last_error = exc
            else:
                if self.request_journal is not None and reference is not None:
                    self.request_journal.finish(
                        reference, latency_seconds=time.perf_counter() - attempt_started,
                        response_body=response.text, status_code=response.status_code,
                    )
                if response.status_code >= 400:
                    detail = response.text[:1000]
                    error = RuntimeError(
                        f"Model endpoint {url} returned HTTP {response.status_code}: {detail}"
                    )
                    if (
                        response.status_code not in {408, 409, 425, 429}
                        and response.status_code < 500
                    ):
                        raise error
                    last_error = error
                else:
                    try:
                        raw = response.json()
                        if not isinstance(raw, dict):
                            raise ValueError(f"Model endpoint {url} did not return a JSON object")
                        return raw, time.perf_counter() - started, attempt
                    except (requests.RequestException, ValueError) as exc:
                        last_error = exc
            if attempt < self.maximum_attempts:
                time.sleep(min(2 ** (attempt - 1), 8))
        assert last_error is not None
        raise RuntimeError(
            f"Model endpoint {url} failed after {self.maximum_attempts} attempts"
        ) from last_error

    @staticmethod
    def _observed_model(raw: Mapping[str, Any], requested_model: str) -> str:
        observed = str(raw.get("model", requested_model)).strip()
        if observed != requested_model:
            raise ValueError(
                f"Model endpoint returned {observed!r} for requested model {requested_model!r}"
            )
        return observed

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        base_url = self._base_url(request.model_id, self.CHAT_ENDPOINTS)
        payload: dict[str, Any] = {
            "model": request.model_id,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in request.messages
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
            "n": 1,
        }
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.stop:
            payload["stop"] = list(request.stop)
        if request.response_format is not None:
            if request.response_format == "grammar" and request.response_grammar:
                payload["structured_outputs"] = {"grammar": request.response_grammar}
            elif request.response_format == "json_schema" and request.response_schema is not None:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "gcro_structured_record",
                        "strict": True,
                        "schema": request.response_schema,
                    },
                }
            elif request.response_format == "json_object":
                payload["response_format"] = {"type": "json_object"}
            else:
                raise ValueError(
                    f"Unsupported response format: {request.response_format!r}"
                )
        url = f"{base_url}/chat/completions"
        raw, latency, attempts = self._post_json(
            url, payload, request_id=request.request_id, operation="generate",
            metadata=request.metadata,
        )
        observed_model = self._observed_model(raw, request.model_id)
        choices = raw.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("Chat endpoint must return exactly one choice")
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise ValueError("Chat endpoint returned a malformed choice")
        message = choice.get("message")
        if not isinstance(message, Mapping) or not isinstance(message.get("content"), str):
            raise ValueError("Chat endpoint returned no textual message content")
        usage = raw.get("usage")
        return GenerationResponse(
            request_id=request.request_id,
            model_id=observed_model,
            text=str(message["content"]),
            input_tokens=self._usage(usage, "prompt_tokens", "input_tokens"),
            output_tokens=self._usage(usage, "completion_tokens", "output_tokens"),
            latency_seconds=latency,
            finish_reason=(
                None if choice.get("finish_reason") is None else str(choice["finish_reason"])
            ),
            raw_response={
                "service_response_id": raw.get("id"),
                "service_created": raw.get("created"),
                "service_model": observed_model,
                "usage": dict(usage) if isinstance(usage, Mapping) else None,
                "attempts": attempts,
                "endpoint": url,
            },
        )

    def generate_batch(
        self, request: GenerationRequest, *, n: int
    ) -> BatchGenerationResponse:
        """Return ``n`` choices from one physical vLLM request.

        The deployed vLLM service exposes per-choice ``token_ids``.  They are
        required here so strict ToT cost accounting never estimates or evenly
        apportions the top-level completion-token total.
        """

        from ..baselines.contracts import BatchGenerationResponse, Completion

        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError("Native batch size n must be a positive integer")
        base_url = self._base_url(request.model_id, self.CHAT_ENDPOINTS)
        payload: dict[str, Any] = {
            "model": request.model_id,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in request.messages
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
            "n": n,
            "return_token_ids": True,
        }
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.stop:
            payload["stop"] = list(request.stop)
        if request.response_format is not None:
            if request.response_format != "json_object":
                raise ValueError(
                    f"Unsupported response format: {request.response_format!r}"
                )
            payload["response_format"] = {"type": "json_object"}

        url = f"{base_url}/chat/completions"
        raw, latency, attempts = self._post_json(
            url, payload, request_id=request.request_id, operation="generate_batch",
            metadata={**request.metadata, "native_n": n},
        )
        observed_model = self._observed_model(raw, request.model_id)
        raw_choices = raw.get("choices")
        if not isinstance(raw_choices, list) or len(raw_choices) != n:
            raise ValueError(
                f"Chat endpoint must return exactly {n} choices for one native request"
            )
        indexed: dict[int, Completion] = {}
        per_choice_token_total = 0
        for fallback_index, choice in enumerate(raw_choices):
            if not isinstance(choice, Mapping):
                raise ValueError("Chat endpoint returned a malformed batched choice")
            index = choice.get("index", fallback_index)
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("Chat endpoint returned a non-integer choice index")
            if index in indexed or not 0 <= index < n:
                raise ValueError("Chat endpoint returned duplicate/out-of-range choice indices")
            message = choice.get("message")
            if not isinstance(message, Mapping) or not isinstance(message.get("content"), str):
                raise ValueError("Chat endpoint returned no textual batched choice content")
            token_ids = choice.get("token_ids")
            if not isinstance(token_ids, list) or any(
                isinstance(token_id, bool) or not isinstance(token_id, int)
                for token_id in token_ids
            ):
                raise ValueError(
                    "Native batched generation requires integer token_ids for every choice"
                )
            output_tokens = len(token_ids)
            per_choice_token_total += output_tokens
            indexed[index] = Completion(
                text=str(message["content"]),
                output_tokens=output_tokens,
                finish_reason=(
                    None
                    if choice.get("finish_reason") is None
                    else str(choice["finish_reason"])
                ),
                raw_response={
                    "choice_index": index,
                    "token_count_source": "service_choice_token_ids",
                    "stop_reason": choice.get("stop_reason"),
                },
            )
        if set(indexed) != set(range(n)):
            raise ValueError("Chat endpoint omitted one or more requested batched choices")
        usage = raw.get("usage")
        reported_output_tokens = self._usage(
            usage, "completion_tokens", "output_tokens"
        )
        if (
            reported_output_tokens is not None
            and reported_output_tokens != per_choice_token_total
        ):
            raise ValueError(
                "Per-choice token_ids do not reconstruct service completion_tokens: "
                f"{per_choice_token_total} != {reported_output_tokens}"
            )
        return BatchGenerationResponse(
            request_id=request.request_id,
            model_id=observed_model,
            completions=tuple(indexed[index] for index in range(n)),
            input_tokens=self._usage(usage, "prompt_tokens", "input_tokens"),
            latency_seconds=latency,
            raw_response={
                "service_response_id": raw.get("id"),
                "service_created": raw.get("created"),
                "service_model": observed_model,
                "usage": dict(usage) if isinstance(usage, Mapping) else None,
                "attempts": attempts,
                "endpoint": url,
                "native_n": n,
                "token_count_source": "service_choice_token_ids",
            },
        )

    def embed(self, texts: Sequence[str], model_id: str) -> EmbeddingResponse:
        if not texts or any(not isinstance(text, str) or not text for text in texts):
            raise ValueError("Embedding input must contain non-empty strings")
        base_url = self._base_url(model_id, self.EMBEDDING_ENDPOINTS)
        url = f"{base_url}/embeddings"
        raw, latency, attempts = self._post_json(
            url,
            {
                "model": model_id,
                "input": list(texts),
                "encoding_format": "float",
                "truncate_prompt_tokens": self.POOLING_MAX_INPUT_TOKENS,
                "truncation_side": self.POOLING_TRUNCATION_SIDE,
            },
            operation="embed",
            metadata={"stage": "embedding", "batch_size": len(texts)},
        )
        observed_model = self._observed_model(raw, model_id)
        data = raw.get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise ValueError("Embedding endpoint returned the wrong number of vectors")
        indexed: dict[int, list[float]] = {}
        for fallback_index, item in enumerate(data):
            if not isinstance(item, Mapping) or not isinstance(item.get("embedding"), list):
                raise ValueError("Embedding endpoint returned a malformed vector item")
            raw_index = item.get("index", fallback_index)
            if isinstance(raw_index, bool) or not isinstance(raw_index, int):
                raise ValueError("Embedding endpoint returned a non-integer vector index")
            if raw_index in indexed or not 0 <= raw_index < len(texts):
                raise ValueError("Embedding endpoint returned duplicate/out-of-range indices")
            indexed[raw_index] = [float(value) for value in item["embedding"]]
        if set(indexed) != set(range(len(texts))):
            raise ValueError("Embedding endpoint omitted one or more input vectors")
        usage = raw.get("usage")
        return EmbeddingResponse(
            model_id=observed_model,
            vectors=[indexed[index] for index in range(len(texts))],
            input_tokens=self._usage(usage, "prompt_tokens", "input_tokens", "total_tokens"),
            latency_seconds=latency,
            raw_response={
                "service_model": observed_model,
                "usage": dict(usage) if isinstance(usage, Mapping) else None,
                "attempts": attempts,
                "endpoint": url,
                "vector_count": len(indexed),
                "input_truncation": {
                    "maximum_tokens": self.POOLING_MAX_INPUT_TOKENS,
                    "side": self.POOLING_TRUNCATION_SIDE,
                },
            },
        )

    def rerank(
        self, query: str, documents: Sequence[str], model_id: str
    ) -> RerankResponse:
        if not query or not documents or any(
            not isinstance(document, str) or not document for document in documents
        ):
            raise ValueError("Reranking requires a non-empty query and document list")
        base_url = self._base_url(model_id, self.RERANK_ENDPOINTS)
        url = f"{base_url}/rerank"
        raw, latency, attempts = self._post_json(
            url,
            {
                "model": model_id,
                "query": query,
                "documents": list(documents),
                "top_n": len(documents),
                "truncate_prompt_tokens": self.POOLING_MAX_INPUT_TOKENS,
                "truncation_side": self.POOLING_TRUNCATION_SIDE,
            },
            operation="rerank",
            metadata={"stage": "reranking", "document_count": len(documents)},
        )
        # The reranker endpoint currently omits a top-level model field.  If it
        # starts returning one, enforce the same fail-closed identity contract.
        observed_model = self._observed_model(raw, model_id)
        results = raw.get("results")
        if not isinstance(results, list) or len(results) != len(documents):
            raise ValueError("Reranker endpoint returned the wrong number of scores")
        scores: dict[int, float] = {}
        for result in results:
            if not isinstance(result, Mapping):
                raise ValueError("Reranker endpoint returned a malformed result")
            index = result.get("index")
            score = result.get("relevance_score")
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("Reranker endpoint returned a non-integer document index")
            if index in scores or not 0 <= index < len(documents):
                raise ValueError("Reranker endpoint returned duplicate/out-of-range indices")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError("Reranker endpoint returned a non-numeric relevance score")
            scores[index] = float(score)
        if set(scores) != set(range(len(documents))):
            raise ValueError("Reranker endpoint omitted one or more documents")
        usage = raw.get("usage")
        return RerankResponse(
            model_id=observed_model,
            scores=[scores[index] for index in range(len(documents))],
            input_tokens=self._usage(usage, "prompt_tokens", "input_tokens", "total_tokens"),
            latency_seconds=latency,
            raw_response={
                "service_model": observed_model,
                "usage": dict(usage) if isinstance(usage, Mapping) else None,
                "attempts": attempts,
                "endpoint": url,
                "document_count": len(documents),
                "input_truncation": {
                    "maximum_tokens": self.POOLING_MAX_INPUT_TOKENS,
                    "side": self.POOLING_TRUNCATION_SIDE,
                },
            },
        )
