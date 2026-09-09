from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from gcro.models.base import GenerationRequest, Message
from gcro.models.user_adapter import UserModelAdapter


@pytest.fixture(autouse=True)
def _disable_persistent_journal(monkeypatch):
    monkeypatch.delenv("GCRO_MODEL_JOURNAL_ROOT", raising=False)


class _Response:
    status_code = 200
    text = ""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def json(self) -> dict[str, Any]:
        return self.payload


def _request() -> GenerationRequest:
    return GenerationRequest(
        request_id="q:tot:batch",
        model_id="llama3-8b-instruct",
        messages=(Message(role="user", content="Return JSON."),),
        temperature=0.7,
        max_output_tokens=32,
        seed=42,
        response_format="json_object",
    )


def test_schema_request_reaches_provider_without_changing_usage(monkeypatch):
    from gcro.kg.extraction import document_extraction_schema

    schema = document_extraction_schema(40)
    observed = []

    def fake_post(*args, **kwargs):
        observed.append(kwargs["json"])
        return _Response(
            {
                "model": "llama3-8b-instruct",
                "choices": [
                    {
                        "message": {"content": '{"entities": [], "triples": []}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 12},
            }
        )

    monkeypatch.setattr("gcro.models.user_adapter.requests.post", fake_post)
    request = replace(_request(), response_format="json_schema", response_schema=schema)
    response = UserModelAdapter(maximum_attempts=1).generate(request)
    assert observed[0]["response_format"]["json_schema"]["schema"] == schema
    assert observed[0]["response_format"]["json_schema"]["strict"] is True
    assert response.input_tokens == 100 and response.output_tokens == 12


def test_explicit_grammar_uses_only_structured_outputs_wire_format(monkeypatch):
    observed = []

    def fake_post(*args, **kwargs):
        observed.append(kwargs["json"])
        return _Response({
            "model": "llama3-8b-instruct",
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 12},
        })

    monkeypatch.setattr("gcro.models.user_adapter.requests.post", fake_post)
    request = replace(
        _request(), response_format="grammar", response_grammar='root ::= "{}"',
        response_schema={"type": "object"},
    )
    response = UserModelAdapter(maximum_attempts=1).generate(request)
    assert observed[0]["structured_outputs"] == {"grammar": 'root ::= "{}"'}
    assert "response_format" not in observed[0]
    assert response.input_tokens == 100 and response.output_tokens == 12


def test_native_batch_uses_one_request_and_exact_choice_token_ids(monkeypatch: Any) -> None:
    observed_payloads: list[dict[str, Any]] = []

    def fake_post(*args: Any, **kwargs: Any) -> _Response:
        observed_payloads.append(kwargs["json"])
        return _Response(
            {
                "id": "service-request",
                "model": "llama3-8b-instruct",
                "choices": [
                    {
                        "index": 2,
                        "message": {"content": '{"thought":"c","answer":""}'},
                        "finish_reason": "stop",
                        "token_ids": [8, 9, 10],
                    },
                    {
                        "index": 0,
                        "message": {"content": '{"thought":"a","answer":""}'},
                        "finish_reason": "stop",
                        "token_ids": [1, 2],
                    },
                    {
                        "index": 1,
                        "message": {"content": '{"thought":"b","answer":""}'},
                        "finish_reason": "stop",
                        "token_ids": [3, 4, 5, 6],
                    },
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 9},
            }
        )

    monkeypatch.setattr("gcro.models.user_adapter.requests.post", fake_post)
    response = UserModelAdapter(maximum_attempts=1).generate_batch(_request(), n=3)

    assert len(observed_payloads) == 1
    assert observed_payloads[0]["n"] == 3
    assert [completion.output_tokens for completion in response.completions] == [2, 4, 3]
    assert response.input_tokens == 11
    assert response.raw_response is not None
    assert response.raw_response["token_count_source"] == "service_choice_token_ids"


def test_native_batch_rejects_unreconstructable_top_level_usage(monkeypatch: Any) -> None:
    def fake_post(*args: Any, **kwargs: Any) -> _Response:
        return _Response(
            {
                "model": "llama3-8b-instruct",
                "choices": [
                    {
                        "index": 0,
                        "message": {"content": "{}"},
                        "finish_reason": "stop",
                        "token_ids": [1, 2],
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 99},
            }
        )

    monkeypatch.setattr("gcro.models.user_adapter.requests.post", fake_post)
    with pytest.raises(ValueError, match="do not reconstruct"):
        UserModelAdapter(maximum_attempts=1).generate_batch(_request(), n=1)
