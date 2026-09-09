"""Deployment runtime for the pinned GraphRAG and LightRAG workers.

This module is deliberately importable with the Python standard library only.  Imports from
``graphrag`` and ``lightrag`` happen inside their respective factories, so the same file can be
placed on ``--factory-path`` in both isolated environments.

The factories do not implement a RAG pipeline.  They only connect the author-released extension
points to the frozen localhost OpenAI-compatible services, build local-only configuration, and
meter physical HTTP responses.  Graph construction, retrieval, context assembly, and answer
generation remain inside the pinned author packages and the existing GCRO workers.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

RUNTIME_CONTRACT_VERSION = "gcro-official-runtime-v2-phase-budgets"
GRAPHRAG_COMPLETION_TYPE = "gcro_measured_openai_completion_v1"
GRAPHRAG_EMBEDDING_TYPE = "gcro_measured_openai_embedding_v1"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BGE_MODEL_ID = "bge-base-en-v1.5"
BGE_DIMENSION = 768
# The deployed BGE endpoint is configured with a 512-token context window.  Keep
# document embedding requests within that contract; the upstream GraphRAG
# chunker may occasionally emit a boundary chunk one or more tokens longer.
BGE_MAX_INPUT_CHARS = 900
SHORT_ANSWER_PROTOCOL = "native_query_short_answer_json_v1"
NATIVE_NO_DATA_RESPONSES = {
    "I am sorry but I am unable to answer this question given the provided data.",
    "Sorry, I'm not able to provide an answer to that question.[no-context]",
}
SHORT_ANSWER_FORMAT = (
    'Benchmark short-answer JSON only: return exactly {"answer": "<short answer>"}. '
    "The answer value must contain only the requested entity name, date, number, short phrase, "
    "or yes/no. Use unknown when the supplied context is insufficient. Do not restate the "
    "question, write a sentence explaining the answer, or include reasoning, Markdown, citations, "
    "data references, sources, a references section, or any text outside the JSON object. "
    "This output-format requirement takes precedence over general instructions to add commentary, "
    "Markdown, or citations. Preserve the native evidence-based answer decision."
)


def parse_short_answer_json(raw: Any) -> str:
    """Read the native final answer field; never infer or choose an answer from prose."""
    if not isinstance(raw, str):
        raise RuntimeConfigurationError("Native short-answer response must be a string")
    text = raw.strip()
    if text in NATIVE_NO_DATA_RESPONSES:
        return "unknown"
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if lines[0].strip().lower() not in {"```", "```json"}:
            raise RuntimeConfigurationError("Unexpected native answer code-fence type")
        text = "\n".join(lines[1:-1]).strip()
    try:
        value = json.loads(text, parse_int=str, parse_float=str)
    except (TypeError, ValueError) as exc:
        raise RuntimeConfigurationError("Native query did not return short-answer JSON") from exc
    if not isinstance(value, dict) or set(value) != {"answer"}:
        raise RuntimeConfigurationError("Native query JSON must contain exactly the answer key")
    answer = value["answer"]
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeConfigurationError("Native query JSON has no non-empty short answer")
    if any(marker in answer for marker in ("\n", "\r", "```", "**", "[Data:", "###")):
        raise RuntimeConfigurationError("Native short answer contains formatting or citations")
    return answer.strip()



_CHAT_ENDPOINTS = {
    "llama3-8b-instruct": "http://localhost:28100/v1",
    "qwen2.5-7b-instruct": "http://localhost:28101/v1",
    "qwen2.5-32b-instruct": "http://localhost:28102/v1",
}
_CHAT_ENDPOINT_ENV = {
    "llama3-8b-instruct": "GCRO_LLAMA3_8B_BASE_URL",
    "qwen2.5-7b-instruct": "GCRO_QWEN25_7B_BASE_URL",
    "qwen2.5-32b-instruct": "GCRO_QWEN25_32B_BASE_URL",
}
_MODEL_CONTEXT_LENGTH = {
    "llama3-8b-instruct": 8192,
    "qwen2.5-7b-instruct": 32768,
    "qwen2.5-32b-instruct": 32768,
}
_BGE_ENDPOINT = "http://localhost:28103/v1"

_METERS: dict[str, MeasuredUsageMeter] = {}
_METERS_LOCK = threading.Lock()


class RuntimeConfigurationError(RuntimeError):
    """The deployment configuration cannot satisfy the worker contract."""


class MeasuredUsageMeter:
    """Thread-safe cumulative meter shared by all provider instances in one worker.

    ``requests`` counts physical HTTP dispatches. ``completions`` counts successfully parsed
    service responses (chat and embedding responses each count as one).  Token counts come only
    from the service's ``usage`` object.  The transport is intentionally single-attempt; a failed
    request aborts the one-shot worker instead of becoming an unobservable retry.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._requests = 0
            self._completions = 0
            self._input_tokens = 0
            self._output_tokens = 0
            self._provider_latency_seconds = 0.0
            self._phase = "indexing"
            self._chat_budget_trace: list[dict[str, Any]] = []

    def set_phase(self, phase: str) -> None:
        if phase not in {"indexing", "online_query"}:
            raise RuntimeConfigurationError(f"Invalid native worker phase: {phase}")
        with self._lock:
            self._phase = phase

    def phase(self) -> str:
        with self._lock:
            return self._phase

    def record_chat_budget(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._chat_budget_trace.append(dict(record))

    def chat_budget_trace(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(record) for record in self._chat_budget_trace]

    def begin_request(self) -> None:
        with self._lock:
            self._requests += 1

    def complete_response(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        provider_latency_seconds: float,
    ) -> None:
        for label, value in (
            ("input_tokens", input_tokens),
            ("output_tokens", output_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RuntimeConfigurationError(
                    f"Service returned invalid measured {label}: {value!r}"
                )
        if provider_latency_seconds < 0:
            raise RuntimeConfigurationError("Provider latency cannot be negative")
        with self._lock:
            if self._completions >= self._requests:
                raise RuntimeConfigurationError(
                    "A completed provider response has no corresponding physical request"
                )
            self._completions += 1
            self._input_tokens += input_tokens
            self._output_tokens += output_tokens
            self._provider_latency_seconds += provider_latency_seconds

    def summary(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "requests": self._requests,
                "completions": self._completions,
                "input_tokens": self._input_tokens,
                "output_tokens": self._output_tokens,
                "provider_latency_seconds": self._provider_latency_seconds,
            }

    def provider_latency_seconds(self) -> float:
        """Return summed provider wait time for deployment diagnostics.

        The formal worker reports this potentially overlapping sum as provider/model latency.
        End-to-end method wall-clock is measured independently by the baseline runner.
        """

        with self._lock:
            return self._provider_latency_seconds


def _environment_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeConfigurationError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise RuntimeConfigurationError(f"{name} must be >= {minimum}, got {value}")
    return value


def _environment_float(name: str, default: float) -> float:
    raw = os.environ.get(name, str(default))
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeConfigurationError(f"{name} must be numeric, got {raw!r}") from exc
    if value <= 0:
        raise RuntimeConfigurationError(f"{name} must be positive, got {value}")
    return value


def _phase_budgets(model_id: str, final_context_tokens: int) -> dict[str, int]:
    intermediate = _environment_int("GCRO_OFFICIAL_INTERMEDIATE_MAX_OUTPUT_TOKENS", 4096)
    intermediate_context = min(
        final_context_tokens,
        _MODEL_CONTEXT_LENGTH[model_id] - intermediate - 2048,
    )
    if intermediate_context < 512:
        raise RuntimeConfigurationError(
            "Intermediate output budget leaves insufficient input space"
        )
    return {
        "intermediate_output_tokens": intermediate,
        "intermediate_context_tokens": intermediate_context,
        "intermediate_prompt_reserve_tokens": 2048,
    }


def _write_runtime_manifest(workspace: Path, payload: Mapping[str, Any]) -> Path:
    path = workspace / "gcro_official_runtime_manifest.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    return path


def _base_url(value: str, *, label: str) -> str:
    normalized = value.strip().rstrip("/")
    if not normalized.startswith(("http://", "https://")):
        raise RuntimeConfigurationError(f"{label} must be an HTTP(S) base URL")
    return normalized


def _chat_base_url(model_id: str) -> str:
    if model_id not in _CHAT_ENDPOINTS:
        raise RuntimeConfigurationError(
            f"No frozen chat endpoint for {model_id!r}; allowed={sorted(_CHAT_ENDPOINTS)}"
        )
    environment_name = _CHAT_ENDPOINT_ENV[model_id]
    return _base_url(
        os.environ.get(environment_name, _CHAT_ENDPOINTS[model_id]),
        label=environment_name,
    )


def _bge_base_url() -> str:
    return _base_url(
        os.environ.get("GCRO_BGE_BASE_URL", _BGE_ENDPOINT),
        label="GCRO_BGE_BASE_URL",
    )


def _join_endpoint(base_url: str, endpoint: str) -> str:
    return f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"


def _nonnegative_integer(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RuntimeConfigurationError(
            f"Service usage field {label} must be a non-negative integer, got {value!r}"
        )
    return value


def _usage_tokens(
    raw: Mapping[str, Any],
    *,
    completion_required: bool,
) -> tuple[int, int]:
    usage = raw.get("usage")
    if not isinstance(usage, Mapping):
        raise RuntimeConfigurationError(
            "The service omitted its usage object; formal token counts are never estimated"
        )
    input_value = usage.get("prompt_tokens", usage.get("input_tokens"))
    if input_value is None and not completion_required:
        input_value = usage.get("total_tokens")
    input_tokens = _nonnegative_integer(input_value, label="prompt_tokens")
    if completion_required:
        output_value = usage.get("completion_tokens", usage.get("output_tokens"))
        output_tokens = _nonnegative_integer(output_value, label="completion_tokens")
    else:
        output_tokens = 0
    return input_tokens, output_tokens


def _post_json(
    *,
    url: str,
    payload: Mapping[str, Any],
    timeout_seconds: float,
    meter: MeasuredUsageMeter,
) -> tuple[dict[str, Any], float]:
    body = json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": "Bearer EMPTY",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    meter.begin_request()
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310
            status = int(response.getcode())
            response_body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read(1000).decode("utf-8", errors="replace")
        raise RuntimeConfigurationError(
            f"Provider {url} returned HTTP {exc.code}: {detail}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeConfigurationError(f"Provider request failed for {url}: {exc}") from exc
    latency = time.perf_counter() - started
    if status < 200 or status >= 300:
        raise RuntimeConfigurationError(f"Provider {url} returned HTTP {status}")
    try:
        parsed = json.loads(response_body)
    except json.JSONDecodeError as exc:
        raise RuntimeConfigurationError(f"Provider {url} returned invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise RuntimeConfigurationError(f"Provider {url} response is not a JSON object")
    return parsed, latency


def _message_dict(message: Any) -> dict[str, Any]:
    if isinstance(message, Mapping):
        converted = dict(message)
    elif hasattr(message, "model_dump"):
        converted = dict(message.model_dump(exclude_none=True))
    else:
        raise RuntimeConfigurationError(
            f"Unsupported completion message type: {type(message).__name__}"
        )
    role = converted.get("role")
    if not isinstance(role, str) or not role:
        raise RuntimeConfigurationError("Every completion message needs a role")
    if "content" not in converted:
        raise RuntimeConfigurationError("Every completion message needs content")
    return converted


def _wire_response_format(response_format: Any) -> dict[str, Any] | None:
    if response_format is None:
        return None
    if isinstance(response_format, Mapping):
        converted = dict(response_format)
        if converted.get("type") not in {"json_object", "json_schema"}:
            raise RuntimeConfigurationError(f"Unsupported response_format mapping: {converted!r}")
        return converted
    schema_builder = getattr(response_format, "model_json_schema", None)
    if not callable(schema_builder):
        raise RuntimeConfigurationError(
            "GraphRAG response_format must be a Pydantic model class or OpenAI mapping"
        )
    raw_name = getattr(response_format, "__name__", "graphrag_response")
    schema_name = re.sub(r"[^A-Za-z0-9_-]", "_", str(raw_name))[:64]
    schema = schema_builder()
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema_name or "graphrag_response",
            "schema": schema,
        },
    }


def _chat_payload(
    *,
    model_id: str,
    messages: Sequence[Any] | str,
    temperature: float,
    max_output_tokens: int,
    seed: int,
    response_format: Any = None,
    response_format_json_object: bool = False,
    call_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if isinstance(messages, str):
        normalized_messages = [{"role": "user", "content": messages}]
    else:
        normalized_messages = [_message_dict(message) for message in messages]
    if not normalized_messages:
        raise RuntimeConfigurationError("Completion request has no messages")
    kwargs = dict(call_kwargs or {})
    stream = kwargs.get("stream", False)
    if stream not in {None, False}:
        raise RuntimeConfigurationError("Official baseline runtime does not permit streaming")
    requested_n = kwargs.get("n", 1)
    if requested_n not in {None, 1}:
        raise RuntimeConfigurationError("Official graph baseline requires n=1 completions")
    if response_format_json_object and response_format is None:
        response_format = {"type": "json_object"}
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": normalized_messages,
        "temperature": float(temperature),
        "max_tokens": int(max_output_tokens),
        "seed": int(seed),
        "n": 1,
        "stream": False,
    }
    wire_format = _wire_response_format(response_format)
    if wire_format is not None:
        payload["response_format"] = wire_format
    for field in (
        "stop",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
        "logit_bias",
    ):
        if kwargs.get(field) is not None:
            payload[field] = kwargs[field]
    return payload


def _parse_chat_response(
    *,
    raw: Mapping[str, Any],
    model_id: str,
) -> tuple[str, int, int, str | None]:
    observed_model = raw.get("model")
    if observed_model is not None and str(observed_model) != model_id:
        raise RuntimeConfigurationError(
            f"Provider returned model {observed_model!r} for requested {model_id!r}"
        )
    choices = raw.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeConfigurationError("Chat provider must return exactly one choice")
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise RuntimeConfigurationError("Chat provider returned a malformed choice")
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise RuntimeConfigurationError("Chat provider returned no message object")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeConfigurationError("Chat provider returned empty textual content")
    input_tokens, output_tokens = _usage_tokens(raw, completion_required=True)
    finish_reason = choice.get("finish_reason")
    return (
        content,
        input_tokens,
        output_tokens,
        None if finish_reason is None else str(finish_reason),
    )


def _embedding_payload(
    texts: Sequence[str],
    *,
    context: str,
) -> tuple[dict[str, Any], list[str]]:
    if context not in {"document", "query"}:
        raise RuntimeConfigurationError(
            f"Embedding context must be 'document' or 'query', got {context!r}"
        )
    normalized = [str(text)[:BGE_MAX_INPUT_CHARS] for text in texts]
    if not normalized or any(not text for text in normalized):
        raise RuntimeConfigurationError("Embedding input must be non-empty strings")
    transmitted = (
        [f"{BGE_QUERY_PREFIX}{text}" for text in normalized] if context == "query" else normalized
    )
    return (
        {
            "model": BGE_MODEL_ID,
            "input": transmitted,
            "encoding_format": "float",
        },
        transmitted,
    )


def _parse_embedding_response(
    *,
    raw: Mapping[str, Any],
    expected_count: int,
) -> tuple[list[list[float]], int, dict[str, Any]]:
    observed_model = raw.get("model")
    if observed_model is not None and str(observed_model) != BGE_MODEL_ID:
        raise RuntimeConfigurationError(
            f"Embedding provider returned model {observed_model!r} for {BGE_MODEL_ID!r}"
        )
    raw_data = raw.get("data")
    if not isinstance(raw_data, list) or len(raw_data) != expected_count:
        raise RuntimeConfigurationError("Embedding provider returned the wrong vector count")
    ordered: dict[int, tuple[list[float], dict[str, Any]]] = {}
    for fallback_index, item in enumerate(raw_data):
        if not isinstance(item, Mapping):
            raise RuntimeConfigurationError("Embedding provider returned a malformed item")
        index = item.get("index", fallback_index)
        vector = item.get("embedding")
        if isinstance(index, bool) or not isinstance(index, int):
            raise RuntimeConfigurationError("Embedding item index must be an integer")
        if index in ordered or not 0 <= index < expected_count:
            raise RuntimeConfigurationError("Embedding item indices are invalid")
        if not isinstance(vector, list) or len(vector) != BGE_DIMENSION:
            raise RuntimeConfigurationError(f"BGE vector must have dimension {BGE_DIMENSION}")
        try:
            converted = [float(value) for value in vector]
        except (TypeError, ValueError) as exc:
            raise RuntimeConfigurationError("Embedding vector is non-numeric") from exc
        ordered[index] = (converted, dict(item))
    if set(ordered) != set(range(expected_count)):
        raise RuntimeConfigurationError("Embedding provider omitted one or more indices")
    input_tokens, _ = _usage_tokens(raw, completion_required=False)
    canonical_raw = dict(raw)
    canonical_raw["data"] = [ordered[index][1] for index in range(expected_count)]
    return [ordered[index][0] for index in range(expected_count)], input_tokens, canonical_raw


def _invoke_chat(
    *,
    model_id: str,
    base_url: str,
    messages: Sequence[Any] | str,
    temperature: float,
    max_output_tokens: int,
    seed: int,
    timeout_seconds: float,
    meter: MeasuredUsageMeter,
    response_format: Any = None,
    response_format_json_object: bool = False,
    call_kwargs: Mapping[str, Any] | None = None,
    call_stage: str = "diagnostic",
) -> tuple[dict[str, Any], str, str | None]:
    payload = _chat_payload(
        model_id=model_id,
        messages=messages,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        seed=seed,
        response_format=response_format,
        response_format_json_object=response_format_json_object,
        call_kwargs=call_kwargs,
    )
    raw, latency = _post_json(
        url=_join_endpoint(base_url, "chat/completions"),
        payload=payload,
        timeout_seconds=timeout_seconds,
        meter=meter,
    )
    content, input_tokens, output_tokens, finish_reason = _parse_chat_response(
        raw=raw, model_id=model_id
    )
    meter.complete_response(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        provider_latency_seconds=latency,
    )
    meter.record_chat_budget(
        {
            "stage": call_stage,
            "max_output_tokens": max_output_tokens,
            "response_format_type": (payload.get("response_format") or {}).get("type"),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "finish_reason": finish_reason,
            "service_response_id": raw.get("id"),
        }
    )
    return dict(raw), content, finish_reason


def _invoke_embedding(
    *,
    texts: Sequence[str],
    context: str,
    base_url: str,
    timeout_seconds: float,
    meter: MeasuredUsageMeter,
) -> tuple[dict[str, Any], list[list[float]]]:
    payload, transmitted = _embedding_payload(texts, context=context)
    raw, latency = _post_json(
        url=_join_endpoint(base_url, "embeddings"),
        payload=payload,
        timeout_seconds=timeout_seconds,
        meter=meter,
    )
    vectors, input_tokens, canonical_raw = _parse_embedding_response(
        raw=raw,
        expected_count=len(transmitted),
    )
    meter.complete_response(
        input_tokens=input_tokens,
        output_tokens=0,
        provider_latency_seconds=latency,
    )
    return canonical_raw, vectors


def _validate_factory_request(
    request: Mapping[str, Any], workspace_dir: Path, *, family: str
) -> tuple[str, float, int, int, float, int]:
    method = request.get("method")
    setting = request.get("setting")
    if setting not in {"adapted", "controlled"} or method != f"{family}_{setting}":
        raise RuntimeConfigurationError(
            f"Factory received inconsistent family/method/setting: {family}/{method}/{setting}"
        )
    generation = request.get("generation")
    if not isinstance(generation, Mapping):
        raise RuntimeConfigurationError("Factory request has no generation mapping")
    model_id = generation.get("model_id")
    if not isinstance(model_id, str):
        raise RuntimeConfigurationError("Factory request has no model_id")
    _chat_base_url(model_id)
    temperature = generation.get("temperature")
    max_output_tokens = generation.get("max_output_tokens")
    seed = generation.get("seed")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise RuntimeConfigurationError("generation.temperature must be numeric")
    if (
        isinstance(max_output_tokens, bool)
        or not isinstance(max_output_tokens, int)
        or max_output_tokens < 1
    ):
        raise RuntimeConfigurationError("generation.max_output_tokens must be positive")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise RuntimeConfigurationError("generation.seed must be an integer")
    context_length = _MODEL_CONTEXT_LENGTH[model_id]
    if max_output_tokens >= context_length:
        raise RuntimeConfigurationError("Output budget leaves no model input context")
    workspace = Path(workspace_dir).resolve()
    if not workspace.is_dir():
        raise RuntimeConfigurationError(f"Worker workspace does not exist: {workspace}")
    timeout_seconds = _environment_float("GCRO_OFFICIAL_TIMEOUT_SECONDS", 600.0)
    concurrency = _environment_int("GCRO_OFFICIAL_CONCURRENCY", 8)
    requested_context = _environment_int("GCRO_OFFICIAL_CONTEXT_TOKENS", 6000)
    safe_context = context_length - max_output_tokens - 1024
    context_tokens = min(requested_context, safe_context)
    if context_tokens < 512:
        raise RuntimeConfigurationError("Configured model context budget is too small")
    return (
        model_id,
        float(temperature),
        max_output_tokens,
        seed,
        timeout_seconds,
        min(concurrency, 64),
    )


def _register_meter(runtime_key: str, meter: MeasuredUsageMeter) -> None:
    with _METERS_LOCK:
        _METERS[runtime_key] = meter


def _meter_for(runtime_key: str) -> MeasuredUsageMeter:
    with _METERS_LOCK:
        meter = _METERS.get(runtime_key)
    if meter is None:
        raise RuntimeConfigurationError(f"Unknown GraphRAG runtime key: {runtime_key}")
    return meter


def _register_graphrag_providers() -> None:
    """Register deployment providers through GraphRAG's public factory extensions."""

    from graphrag_llm.completion import LLMCompletion, register_completion
    from graphrag_llm.embedding import LLMEmbedding, register_embedding
    from graphrag_llm.middleware import with_middleware_pipeline
    from graphrag_llm.tokenizer.tiktoken_tokenizer import TiktokenTokenizer
    from graphrag_llm.types import (
        LLMCompletionChunk,
        LLMCompletionResponse,
        LLMEmbeddingResponse,
    )

    class MeasuredCompletion(LLMCompletion):
        def __init__(
            self,
            *,
            model_config: Any,
            metrics_store: Any,
            metrics_processor: Any = None,
            rate_limiter: Any = None,
            retrier: Any = None,
            cache: Any = None,
            cache_key_creator: Any,
            gcro_runtime_key: str,
            **_: Any,
        ) -> None:
            self._model_config = model_config
            self._model_id = str(model_config.model)
            self._base_url = _chat_base_url(self._model_id)
            self._meter = _meter_for(gcro_runtime_key)
            self._temperature = float(model_config.gcro_temperature)
            self._max_output_tokens = int(model_config.gcro_max_output_tokens)
            self._intermediate_output_tokens = int(model_config.gcro_intermediate_output_tokens)
            self._seed = int(model_config.gcro_seed)
            self._timeout_seconds = float(model_config.gcro_timeout_seconds)
            self._metrics_store = metrics_store
            self._tokenizer = TiktokenTokenizer(encoding_name="cl100k_base")
            self._completion, self._completion_async = with_middleware_pipeline(
                model_config=model_config,
                model_fn=self._raw_completion,
                async_model_fn=self._raw_completion_async,
                metrics_processor=metrics_processor,
                cache=cache,
                cache_key_creator=cache_key_creator,
                request_type="chat",
                tokenizer=self._tokenizer,
                rate_limiter=rate_limiter,
                retrier=retrier,
            )

        def _request_nonstream(self, kwargs: Mapping[str, Any]) -> LLMCompletionResponse:
            kwargs = dict(kwargs)
            kwargs.pop("metrics", None)
            messages = kwargs.pop("messages")
            response_format = kwargs.pop("response_format", None)
            json_object = bool(kwargs.pop("response_format_json_object", False))
            # GraphRAG's public global_search API consumes an async stream.  The localhost
            # transport deliberately remains one non-streaming HTTP response so its service usage
            # is complete and exactly metered; the provider interface bridges the shape below.
            is_final_answer = bool(kwargs.pop("stream", False))
            if is_final_answer:
                response_format = {"type": "json_object"}
            kwargs.pop("stream_options", None)
            call_stage = (
                "final_answer"
                if is_final_answer
                else "indexing"
                if self._meter.phase() == "indexing"
                else "query_intermediate"
            )
            raw, _, _ = _invoke_chat(
                model_id=self._model_id,
                base_url=self._base_url,
                messages=messages,
                temperature=self._temperature,
                max_output_tokens=(
                    self._max_output_tokens if is_final_answer else self._intermediate_output_tokens
                ),
                seed=self._seed,
                timeout_seconds=self._timeout_seconds,
                meter=self._meter,
                response_format=response_format,
                response_format_json_object=json_object,
                call_kwargs=kwargs,
                call_stage=call_stage,
            )
            return LLMCompletionResponse(**raw)

        @staticmethod
        def _single_chunk(response: LLMCompletionResponse) -> LLMCompletionChunk:
            choice = response.choices[0]
            return LLMCompletionChunk(
                id=response.id,
                object="chat.completion.chunk",
                created=response.created,
                model=response.model,
                choices=[
                    {
                        "index": choice.index,
                        "delta": {
                            "role": "assistant",
                            "content": response.content,
                        },
                        "finish_reason": choice.finish_reason,
                        "logprobs": choice.logprobs,
                    }
                ],
                usage=response.usage,
                service_tier=response.service_tier,
                system_fingerprint=response.system_fingerprint,
            )

        def _raw_completion(self, **kwargs: Any) -> Any:
            requested_stream = bool(kwargs.get("stream", False))
            response = self._request_nonstream(kwargs)
            if requested_stream:
                return iter((self._single_chunk(response),))
            return response

        async def _raw_completion_async(self, **kwargs: Any) -> Any:
            requested_stream = bool(kwargs.get("stream", False))
            response = await asyncio.to_thread(self._request_nonstream, kwargs)
            if not requested_stream:
                return response
            chunk = self._single_chunk(response)

            async def one_chunk() -> Any:
                yield chunk

            return one_chunk()

        @staticmethod
        def _attach_formatted(response: Any, response_format: Any) -> Any:
            if response_format is None or isinstance(response_format, Mapping):
                return response
            validator = getattr(response_format, "model_validate_json", None)
            if not callable(validator):
                raise RuntimeConfigurationError("GraphRAG typed response lacks model_validate_json")
            response.formatted_response = validator(response.content)
            return response

        def completion(self, /, **kwargs: Any) -> Any:
            response_format = kwargs.get("response_format")
            response = self._completion(**kwargs)
            return self._attach_formatted(response, response_format)

        async def completion_async(self, /, **kwargs: Any) -> Any:
            response_format = kwargs.get("response_format")
            response = await self._completion_async(**kwargs)
            return self._attach_formatted(response, response_format)

        @property
        def metrics_store(self) -> Any:
            return self._metrics_store

        @property
        def tokenizer(self) -> Any:
            return self._tokenizer

    class MeasuredEmbedding(LLMEmbedding):
        def __init__(
            self,
            *,
            model_config: Any,
            metrics_store: Any,
            metrics_processor: Any = None,
            rate_limiter: Any = None,
            retrier: Any = None,
            cache: Any = None,
            cache_key_creator: Any,
            gcro_runtime_key: str,
            gcro_embedding_context: str,
            **_: Any,
        ) -> None:
            if str(model_config.model) != BGE_MODEL_ID:
                raise RuntimeConfigurationError("GraphRAG embedding model must be frozen BGE")
            if gcro_embedding_context not in {"document", "query"}:
                raise RuntimeConfigurationError("Invalid GraphRAG embedding context")
            self._context = gcro_embedding_context
            self._base_url = _bge_base_url()
            self._meter = _meter_for(gcro_runtime_key)
            self._timeout_seconds = float(model_config.gcro_timeout_seconds)
            self._metrics_store = metrics_store
            self._tokenizer = TiktokenTokenizer(encoding_name="cl100k_base")
            self._embedding, self._embedding_async = with_middleware_pipeline(
                model_config=model_config,
                model_fn=self._raw_embedding,
                async_model_fn=self._raw_embedding_async,
                metrics_processor=metrics_processor,
                cache=cache,
                cache_key_creator=cache_key_creator,
                request_type="embedding",
                tokenizer=self._tokenizer,
                rate_limiter=rate_limiter,
                retrier=retrier,
            )

        def _raw_embedding(self, **kwargs: Any) -> Any:
            kwargs.pop("metrics", None)
            texts = kwargs.pop("input")
            dimensions = kwargs.pop("dimensions", None)
            if dimensions not in {None, BGE_DIMENSION}:
                raise RuntimeConfigurationError(
                    f"BGE dimensions cannot be changed from {BGE_DIMENSION}"
                )
            raw, _ = _invoke_embedding(
                texts=texts,
                context=self._context,
                base_url=self._base_url,
                timeout_seconds=self._timeout_seconds,
                meter=self._meter,
            )
            return LLMEmbeddingResponse(**raw)

        async def _raw_embedding_async(self, **kwargs: Any) -> Any:
            return await asyncio.to_thread(self._raw_embedding, **kwargs)

        def embedding(self, /, **kwargs: Any) -> Any:
            return self._embedding(**kwargs)

        async def embedding_async(self, /, **kwargs: Any) -> Any:
            return await self._embedding_async(**kwargs)

        @property
        def metrics_store(self) -> Any:
            return self._metrics_store

        @property
        def tokenizer(self) -> Any:
            return self._tokenizer

    register_completion(GRAPHRAG_COMPLETION_TYPE, MeasuredCompletion, scope="transient")
    register_embedding(GRAPHRAG_EMBEDDING_TYPE, MeasuredEmbedding, scope="transient")


def _graphrag_model_config(
    *,
    model_id: str,
    runtime_key: str,
    temperature: float,
    max_output_tokens: int,
    seed: int,
    timeout_seconds: float,
) -> dict[str, Any]:
    return {
        "type": GRAPHRAG_COMPLETION_TYPE,
        "model_provider": "openai",
        "model": model_id,
        "api_base": _chat_base_url(model_id),
        "api_key": "EMPTY",
        "call_args": {},
        "retry": None,
        "rate_limit": None,
        "metrics": None,
        "gcro_runtime_key": runtime_key,
        "gcro_temperature": temperature,
        "gcro_max_output_tokens": max_output_tokens,
        "gcro_intermediate_output_tokens": _environment_int(
            "GCRO_OFFICIAL_INTERMEDIATE_MAX_OUTPUT_TOKENS",
            4096,
        ),
        "gcro_seed": seed,
        "gcro_timeout_seconds": timeout_seconds,
    }


def _graphrag_embedding_config(
    *, runtime_key: str, context: str, timeout_seconds: float
) -> dict[str, Any]:
    return {
        "type": GRAPHRAG_EMBEDDING_TYPE,
        "model_provider": "openai",
        "model": BGE_MODEL_ID,
        "api_base": _bge_base_url(),
        "api_key": "EMPTY",
        "call_args": {},
        "retry": None,
        "rate_limit": None,
        "metrics": None,
        "gcro_runtime_key": runtime_key,
        "gcro_embedding_context": context,
        "gcro_timeout_seconds": timeout_seconds,
    }


def create_graphrag_runtime(*, request: dict[str, Any], workspace_dir: Path) -> SimpleNamespace:
    """Build a local-only GraphRAG 3.1.2 runtime for either frozen setting."""

    from graphrag.config.models.graph_rag_config import GraphRagConfig

    (
        model_id,
        temperature,
        max_output_tokens,
        seed,
        timeout_seconds,
        concurrency,
    ) = _validate_factory_request(request, Path(workspace_dir), family="graphrag")
    context_tokens = min(
        _environment_int("GCRO_OFFICIAL_CONTEXT_TOKENS", 6000),
        _MODEL_CONTEXT_LENGTH[model_id] - max_output_tokens - 1024,
    )
    phase_budgets = _phase_budgets(model_id, context_tokens)
    intermediate_output = phase_budgets["intermediate_output_tokens"]
    intermediate_context = phase_budgets["intermediate_context_tokens"]
    runtime_key = str(request["workspace_key"])
    meter = MeasuredUsageMeter()
    _register_meter(runtime_key, meter)
    _register_graphrag_providers()

    workspace = Path(workspace_dir).resolve()
    completion_id = "gcro_common_completion"
    document_embedding_id = "gcro_bge_document"
    query_embedding_id = "gcro_bge_query"
    local_dir = workspace / "graphrag_state"
    config = GraphRagConfig(
        completion_models={
            completion_id: _graphrag_model_config(
                model_id=model_id,
                runtime_key=runtime_key,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                seed=seed,
                timeout_seconds=timeout_seconds,
            )
        },
        embedding_models={
            document_embedding_id: _graphrag_embedding_config(
                runtime_key=runtime_key,
                context="document",
                timeout_seconds=timeout_seconds,
            ),
            query_embedding_id: _graphrag_embedding_config(
                runtime_key=runtime_key,
                context="query",
                timeout_seconds=timeout_seconds,
            ),
        },
        concurrent_requests=concurrency,
        async_mode="threaded",
        input={"type": "text"},
        input_storage={"type": "file", "base_dir": str(local_dir / "input")},
        output_storage={"type": "file", "base_dir": str(local_dir / "output")},
        update_output_storage={
            "type": "file",
            "base_dir": str(local_dir / "update_output"),
        },
        reporting={"type": "file", "base_dir": str(local_dir / "logs")},
        cache={
            "type": "json",
            "storage": {"type": "file", "base_dir": str(local_dir / "cache")},
        },
        vector_store={
            "type": "lancedb",
            "db_uri": str(local_dir / "lancedb"),
            "vector_size": BGE_DIMENSION,
        },
        workflows=None,
        chunking={
            "type": "tokens",
            "size": _environment_int("GCRO_OFFICIAL_CHUNK_TOKENS", 384),
            "overlap": _environment_int("GCRO_OFFICIAL_CHUNK_OVERLAP_TOKENS", 64, minimum=0),
            "encoding_model": "cl100k_base",
        },
        embed_text={
            "embedding_model_id": document_embedding_id,
            "batch_size": _environment_int("GCRO_OFFICIAL_EMBEDDING_BATCH", 16),
            "batch_max_tokens": 4096,
        },
        extract_graph={"completion_model_id": completion_id},
        summarize_descriptions={
            "completion_model_id": completion_id,
            "max_input_tokens": intermediate_context,
        },
        extract_claims={"enabled": False, "completion_model_id": completion_id},
        community_reports={
            "completion_model_id": completion_id,
            "max_input_length": intermediate_context,
        },
        local_search={
            "completion_model_id": completion_id,
            "embedding_model_id": query_embedding_id,
            "max_context_tokens": context_tokens,
        },
        global_search={
            "completion_model_id": completion_id,
            "max_context_tokens": context_tokens,
            "data_max_tokens": intermediate_context,
            "reduce_max_length": max_output_tokens,
        },
        drift_search={
            "completion_model_id": completion_id,
            "embedding_model_id": query_embedding_id,
        },
        basic_search={
            "completion_model_id": completion_id,
            "embedding_model_id": query_embedding_id,
            "max_context_tokens": context_tokens,
        },
        snapshots={"graphml": False, "embeddings": False},
    )
    query_method = os.environ.get("GCRO_GRAPHRAG_QUERY_METHOD", "global").strip()
    if query_method != "global":
        raise RuntimeConfigurationError(
            "Frozen GraphRAG adapted/controlled runs require official global_search"
        )
    runtime_manifest_path = _write_runtime_manifest(
        workspace,
        {
            "family": "graphrag",
            "runtime_contract_version": RUNTIME_CONTRACT_VERSION,
            "model_id": model_id,
            "temperature": temperature,
            "provider_max_output_tokens": max_output_tokens,
            "provider_max_output_tokens_scope": "final_answer_only",
            **phase_budgets,
            "seed": seed,
            "context_tokens": context_tokens,
            "query_method": query_method,
            "community_report_max_length_words": config.community_reports.max_length,
            "global_map_max_length_words": config.global_search.map_max_length,
            "community_report_wire_schema_modified": False,
            "chunk_tokens": config.chunking.size,
            "chunk_overlap_tokens": config.chunking.overlap,
            "embedding_model_id": BGE_MODEL_ID,
            "embedding_dimension": BGE_DIMENSION,
            "query_embedding_prefix": BGE_QUERY_PREFIX,
            "provider_retry_attempts": 0,
            "http_streaming": False,
            "official_stream_bridge": "single_response_to_single_async_chunk",
            "answer_format_protocol": SHORT_ANSWER_PROTOCOL,
            "native_final_response_type": SHORT_ANSWER_FORMAT,
            "native_final_response_format": {"type": "json_object"},
            "answer_parser": "strict_native_json_answer_field",
            "method_preserved": ["native_indexing", "native_graph_search", "original_usage"],
            "method_modified": ["native_final_answer_format"],
        },
    )
    return SimpleNamespace(
        config=config,
        model_id=model_id,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        intermediate_output_tokens=intermediate_output,
        intermediate_context_tokens=intermediate_context,
        runtime_manifest_path=runtime_manifest_path,
        seed=seed,
        enforces_generation_budget=True,
        usage_meter=meter,
        query_method=query_method,
        community_level=_environment_int("GCRO_GRAPHRAG_COMMUNITY_LEVEL", 2, minimum=0),
        response_type=SHORT_ANSWER_FORMAT,
        dynamic_community_selection=False,
        index_callbacks=(),
        query_callbacks=(),
        answer_parser=parse_short_answer_json,
        answer_format_protocol=SHORT_ANSWER_PROTOCOL,
        native_no_data_responses=NATIVE_NO_DATA_RESPONSES,
        runtime_contract_version=RUNTIME_CONTRACT_VERSION,
    )


def create_lightrag_runtime(*, request: dict[str, Any], workspace_dir: Path) -> SimpleNamespace:
    """Build a LightRAG 1.5.7 runtime while retaining its native ``mix`` query path."""

    import numpy as np
    from lightrag.utils import EmbeddingFunc, TruncatedResponse

    (
        model_id,
        temperature,
        max_output_tokens,
        seed,
        timeout_seconds,
        concurrency,
    ) = _validate_factory_request(request, Path(workspace_dir), family="lightrag")
    context_tokens = min(
        _environment_int("GCRO_OFFICIAL_CONTEXT_TOKENS", 6000),
        _MODEL_CONTEXT_LENGTH[model_id] - max_output_tokens - 1024,
    )
    phase_budgets = _phase_budgets(model_id, context_tokens)
    intermediate_output = phase_budgets["intermediate_output_tokens"]
    intermediate_context = phase_budgets["intermediate_context_tokens"]
    meter = MeasuredUsageMeter()
    chat_base_url = _chat_base_url(model_id)
    embedding_base_url = _bge_base_url()

    async def llm_model_func(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> str:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history_messages or [])
        messages.append({"role": "user", "content": prompt})
        response_format = kwargs.pop("response_format", None)
        kwargs.pop("hashing_kv", None)
        # Pinned LightRAG 1.5.7 extract_keywords_only uses response_format=json_object;
        # the older keyword_extraction flag is only a deprecated provider shim.
        is_keyword_extraction = bool(kwargs.pop("keyword_extraction", False)) or (
            meter.phase() == "online_query"
            and isinstance(response_format, Mapping)
            and response_format.get("type") == "json_object"
        )
        kwargs.pop("entity_extraction", None)
        kwargs.pop("enable_cot", None)
        kwargs.pop("_priority", None)
        is_final_answer = meter.phase() == "online_query" and not is_keyword_extraction
        if is_final_answer:
            response_format = {"type": "json_object"}
        call_stage = (
            "final_answer"
            if is_final_answer
            else "indexing"
            if meter.phase() == "indexing"
            else "query_intermediate"
        )
        raw, content, finish_reason = await asyncio.to_thread(
            _invoke_chat,
            model_id=model_id,
            base_url=chat_base_url,
            messages=messages,
            temperature=temperature,
            max_output_tokens=max_output_tokens if is_final_answer else intermediate_output,
            seed=seed,
            timeout_seconds=timeout_seconds,
            meter=meter,
            response_format=response_format,
            call_kwargs=kwargs,
            call_stage=call_stage,
        )
        del raw
        if finish_reason == "length":
            return TruncatedResponse(content)
        return content

    async def embedding_model_func(
        texts: list[str],
        context: str = "document",
        **kwargs: Any,
    ) -> Any:
        requested_dimension = kwargs.pop("embedding_dim", None)
        if requested_dimension not in {None, BGE_DIMENSION}:
            raise RuntimeConfigurationError(
                f"BGE dimensions cannot be changed from {BGE_DIMENSION}"
            )
        _, vectors = await asyncio.to_thread(
            _invoke_embedding,
            texts=texts,
            context=context,
            base_url=embedding_base_url,
            timeout_seconds=timeout_seconds,
            meter=meter,
        )
        return np.asarray(vectors, dtype=np.float32)

    embedding_func = EmbeddingFunc(
        embedding_dim=BGE_DIMENSION,
        func=embedding_model_func,
        max_token_size=512,
        send_dimensions=False,
        model_name=BGE_MODEL_ID,
        supports_asymmetric=True,
    )
    query_mode = os.environ.get("GCRO_LIGHTRAG_QUERY_MODE", "mix").strip()
    if query_mode != "mix":
        raise RuntimeConfigurationError(
            "Frozen LightRAG adapted/controlled runs require native mix mode"
        )
    top_k = _environment_int("GCRO_LIGHTRAG_TOP_K", 5)
    chunk_tokens = _environment_int("GCRO_OFFICIAL_CHUNK_TOKENS", 384)
    chunk_overlap = _environment_int("GCRO_OFFICIAL_CHUNK_OVERLAP_TOKENS", 64, minimum=0)
    runtime_manifest_path = _write_runtime_manifest(
        Path(workspace_dir).resolve(),
        {
            "family": "lightrag",
            "runtime_contract_version": RUNTIME_CONTRACT_VERSION,
            "model_id": model_id,
            "temperature": temperature,
            "provider_max_output_tokens": max_output_tokens,
            "provider_max_output_tokens_scope": "final_answer_only",
            **phase_budgets,
            "seed": seed,
            "context_tokens": context_tokens,
            "query_mode": query_mode,
            "top_k": top_k,
            "chunk_tokens": chunk_tokens,
            "chunk_overlap_tokens": chunk_overlap,
            "embedding_model_id": BGE_MODEL_ID,
            "embedding_dimension": BGE_DIMENSION,
            "query_embedding_prefix": BGE_QUERY_PREFIX,
            "reranker_enabled": False,
            "provider_retry_attempts": 0,
            "answer_format_protocol": SHORT_ANSWER_PROTOCOL,
            "native_final_response_type": SHORT_ANSWER_FORMAT,
            "native_final_response_format": {"type": "json_object"},
            "native_final_user_prompt": SHORT_ANSWER_FORMAT,
            "answer_parser": "strict_native_json_answer_field",
            "method_preserved": ["native_indexing", "native_graph_search", "original_usage"],
            "method_modified": ["native_final_answer_format"],
        },
    )
    return SimpleNamespace(
        llm_model_func=llm_model_func,
        embedding_func=embedding_func,
        rerank_model_func=None,
        model_id=model_id,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        intermediate_output_tokens=intermediate_output,
        intermediate_context_tokens=intermediate_context,
        seed=seed,
        enforces_generation_budget=True,
        usage_meter=meter,
        runtime_manifest_path=runtime_manifest_path,
        query_mode=query_mode,
        rag_kwargs={
            "llm_model_max_async": concurrency,
            "embedding_func_max_async": concurrency,
            "max_parallel_insert": concurrency,
            "chunk_token_size": chunk_tokens,
            "chunk_overlap_token_size": chunk_overlap,
            "embedding_chunk_overlap_token_size": chunk_overlap,
            "max_total_tokens": context_tokens,
            "summary_context_size": intermediate_context,
            "summary_max_tokens": intermediate_output,
            "tiktoken_model_name": "gpt-4o-mini",
            "enable_llm_cache": True,
            "enable_llm_cache_for_entity_extract": True,
        },
        query_param_kwargs={
            "response_type": SHORT_ANSWER_FORMAT,
            "user_prompt": SHORT_ANSWER_FORMAT,
            "top_k": top_k,
            "chunk_top_k": top_k,
            "max_total_tokens": context_tokens,
            # Optional LightRAG reranking is off: the deployed /rerank endpoint does not
            # report token usage. The native graph + vector retrieval path remains active.
            "enable_rerank": False,
        },
        llm_model_kwargs={},
        answer_parser=parse_short_answer_json,
        answer_format_protocol=SHORT_ANSWER_PROTOCOL,
        native_no_data_responses=NATIVE_NO_DATA_RESPONSES,
        runtime_contract_version=RUNTIME_CONTRACT_VERSION,
    )


__all__ = [
    "BGE_DIMENSION",
    "BGE_MODEL_ID",
    "BGE_QUERY_PREFIX",
    "MeasuredUsageMeter",
    "RUNTIME_CONTRACT_VERSION",
    "RuntimeConfigurationError",
    "create_graphrag_runtime",
    "create_lightrag_runtime",
]
