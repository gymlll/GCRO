from __future__ import annotations

from dataclasses import replace

import pytest

from gcro.baselines.registry import BaselineDependencies
from gcro.baselines.structured_gateway import BaselineStructuredGateway
from gcro.baselines.structured_output import baseline_request_format
from gcro.models.base import GenerationRequest, Message
from gcro.models.user_adapter import UserModelAdapter


def _request() -> GenerationRequest:
    output_format, metadata = baseline_request_format("answer_thought")
    return GenerationRequest(
        request_id="q:tot:generate", model_id="qwen2.5-7b-instruct",
        messages=(Message("user", "unchanged thought-first prompt"),),
        temperature=0.7, seed=10042, max_output_tokens=256, stop=("END",),
        metadata=metadata, **output_format,
    )


def _response(total: int = 5) -> dict:
    return {
        "model": "qwen2.5-7b-instruct", "id": "batch1",
        "choices": [
            {"index": 1, "message": {"content": '{"thought":"T1","answer":""}'},
             "finish_reason": "stop", "token_ids": [3, 4, 5]},
            {"index": 0, "message": {"content": '{"answer":"","thought":"T0"}'},
             "finish_reason": "length", "token_ids": [1, 2]},
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": total},
    }


def test_native_payload_changes_only_format_and_retains_source_transport(monkeypatch) -> None:
    source = UserModelAdapter(timeout_seconds=71, maximum_attempts=2)
    calls = []

    def post(url, payload, **kwargs):
        calls.append((url, payload, kwargs))
        assert source.timeout_seconds == 71 and source.maximum_attempts == 2
        return _response(), 0.5, 1

    monkeypatch.setattr(source, "_post_json", post)
    request = _request()
    original = source.generate_batch(replace(request, response_format="json_object"), n=2)
    result = BaselineStructuredGateway(source).generate_batch(request, n=2)
    assert result == original  # original choice ordering, tokens and usage checks
    assert len(calls) == 2
    original_payload = dict(calls[0][1])
    original_payload.pop("response_format")
    original_payload["structured_outputs"] = {"grammar": request.response_grammar}
    assert calls[1] == (calls[0][0], original_payload, calls[0][2])
    assert calls[1][1]["n"] == 2 and calls[1][1]["return_token_ids"] is True
    assert calls[1][2]["metadata"]["native_n"] == 2
    assert request.response_format == "grammar"
    assert result.completions[0].output_tokens == 2
    assert result.completions[1].output_tokens == 3


@pytest.mark.parametrize(
    "invalid", ["usage", "duplicate_index", "missing_tokens", "missing_choice"],
)
def test_wrapper_keeps_original_native_response_integrity_checks(monkeypatch, invalid: str) -> None:
    source = UserModelAdapter()
    raw = _response()
    if invalid == "usage":
        raw["usage"]["completion_tokens"] = 6
    elif invalid == "duplicate_index":
        raw["choices"][0]["index"] = 0
    elif invalid == "missing_tokens":
        del raw["choices"][0]["token_ids"]
    else:
        raw["choices"].pop()
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        return raw, 0.5, 1

    monkeypatch.setattr(source, "_post_json", post)
    with pytest.raises(ValueError):
        BaselineStructuredGateway(source).generate_batch(_request(), n=2)
    assert calls == [1]  # no repair/retry added by baseline grammar wrapper


def test_registry_injects_only_baseline_batch_wrapper() -> None:
    source = UserModelAdapter()
    dependencies = BaselineDependencies(source, "qwen2.5-7b-instruct")
    gateway = dependencies.batch_gateway()
    assert isinstance(gateway, BaselineStructuredGateway)
    assert gateway.source is source and dependencies.gateway is source
    explicit = BaselineDependencies(source, "qwen2.5-7b-instruct", batched_gateway=source)
    assert isinstance(explicit.batch_gateway(), BaselineStructuredGateway)


def test_non_grammar_native_request_is_forwarded_unchanged(monkeypatch) -> None:
    source = UserModelAdapter()
    request = replace(_request(), response_format="json_object")
    sentinel = object()
    calls = []

    def generate_batch(actual, *, n):
        calls.append((actual, n))
        return sentinel

    monkeypatch.setattr(source, "generate_batch", generate_batch)
    assert BaselineStructuredGateway(source).generate_batch(request, n=3) is sentinel
    assert calls == [(request, 3)]
