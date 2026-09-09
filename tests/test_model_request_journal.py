from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
import requests

from gcro.models.base import GenerationRequest, Message
from gcro.models.user_adapter import UserModelAdapter


def _request() -> GenerationRequest:
    return GenerationRequest(
        request_id="q1:kg:doc3", model_id="qwen2.5-7b-instruct",
        messages=(Message("user", "Extract the document."),),
        temperature=0, max_output_tokens=8192,
        metadata={"question_id": "q1", "document_id": "doc3", "stage": "kg_extraction"},
    )


def _response(body=None, *, status=200, text=None):
    response = requests.Response()
    response.status_code = status
    response.encoding = "utf-8"
    response._content = (text if text is not None else json.dumps(body)).encode("utf-8")
    return response


def _chat_body():
    return {
        "id": "service-1", "model": "qwen2.5-7b-instruct",
        "choices": [{"message": {"content": '{"triples": []}'}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 500, "completion_tokens": 12},
    }


@pytest.fixture
def journal(tmp_path, monkeypatch):
    root = tmp_path / "journal"
    monkeypatch.setenv("GCRO_MODEL_JOURNAL_ROOT", str(root))
    monkeypatch.setattr("gcro.models.user_adapter.time.sleep", lambda _: None)
    return root


def _records(root: Path, kind: str):
    return [json.loads(path.read_text()) for path in root.glob(f"*/*.{kind}.json")]


def test_http_response_and_usage_persist_before_adapter_parses(journal, monkeypatch):
    raw = _chat_body()
    response = _response(raw)
    original_json = response.json

    def parse_after_persist():
        completed = _records(journal, "completion")
        assert len(completed) == 1
        assert completed[0]["response_body"] == response.text
        return original_json()

    response.json = parse_after_persist

    def post(*args, **kwargs):
        started = _records(journal, "request")
        assert len(started) == 1 and not _records(journal, "completion")
        assert started[0]["request_body"] == kwargs["json"]
        assert started[0]["request_id"] == "q1:kg:doc3"
        assert started[0]["question_id"] == "q1"
        assert started[0]["metadata"]["stage"] == "kg_extraction"
        return response

    monkeypatch.setattr("gcro.models.user_adapter.requests.post", post)
    observed = UserModelAdapter(maximum_attempts=1).generate(_request())
    complete = _records(journal, "completion")[0]
    assert complete["usage"] == raw["usage"]
    assert complete["finish_reasons"] == ["stop"]
    assert complete["service_response_id"] == "service-1"
    assert complete["http_status"] == 200
    assert complete["error_type"] is None
    assert observed.input_tokens == 500 and observed.output_tokens == 12
    assert observed.raw_response["attempts"] == 1


def test_http_error_retry_and_network_exception_keep_every_attempt(journal, monkeypatch):
    attempts = iter([
        _response({"error": "overloaded"}, status=503),
        requests.Timeout("request included a-secret-value"),
        _response(_chat_body()),
    ])

    def post(*args, **kwargs):
        item = next(attempts)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr("gcro.models.user_adapter.requests.post", post)
    result = UserModelAdapter(maximum_attempts=3).generate(_request())
    starts = sorted(_records(journal, "request"), key=lambda row: row["attempt"])
    completions = sorted(_records(journal, "completion"), key=lambda row: row["attempt"])
    assert [row["attempt"] for row in starts] == [1, 2, 3]
    assert len({row["call_id"] for row in starts}) == 1
    assert len({row["attempt_id"] for row in starts}) == 3
    assert [row["http_status"] for row in completions] == [503, None, 200]
    assert [row["usage"] for row in completions[:2]] == [None, None]
    assert completions[1]["error_type"] == "Timeout"
    assert completions[1]["response_body"] is None
    assert result.raw_response["attempts"] == 3
    assert "a-secret-value" not in json.dumps(completions)


def test_nonretryable_http_error_is_recorded_and_not_retried(journal, monkeypatch):
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        return _response({"error": "invalid request"}, status=400)

    monkeypatch.setattr("gcro.models.user_adapter.requests.post", post)
    with pytest.raises(RuntimeError, match="HTTP 400"):
        UserModelAdapter(maximum_attempts=4).generate(_request())
    assert len(calls) == len(_records(journal, "completion")) == 1


@pytest.mark.parametrize("failure", ["transport_json", "choice_schema", "model_content"])
def test_parse_failures_do_not_lose_original_response(journal, monkeypatch, failure):
    raw = _chat_body()
    if failure == "transport_json":
        response = _response(text="{truncated raw JSON...")
    elif failure == "choice_schema":
        raw["choices"] = []
        response = _response(raw)
    else:
        raw["choices"][0]["message"]["content"] = '{"triples": [truncated'
        raw["choices"][0]["finish_reason"] = "length"
        response = _response(raw)
    monkeypatch.setattr("gcro.models.user_adapter.requests.post", lambda *a, **kw: response)
    with pytest.raises((ValueError, RuntimeError)):
        result = UserModelAdapter(maximum_attempts=1).generate(_request())
        json.loads(result.text)  # The caller's structured-output parser also can fail.
    completed = _records(journal, "completion")
    assert len(completed) == 1
    assert completed[0]["response_body"] == response.text
    assert completed[0]["usage"] == (None if failure == "transport_json" else raw["usage"])


def test_journal_never_serializes_credentials_headers_or_environment(journal, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret-from-env")
    monkeypatch.setenv(
        "GCRO_QWEN25_7B_BASE_URL",
        "http://user:secret-userinfo@localhost:28101/v1?key=secret-url-query",
    )
    response = _response(_chat_body())
    response.headers["Authorization"] = "Bearer secret-response-header"
    response.request = requests.Request(headers={"Authorization": "secret-request-header"})
    monkeypatch.setattr("gcro.models.user_adapter.requests.post", lambda *a, **kw: response)
    request = replace(_request(), metadata={
        **_request().metadata, "api_key": "secret-metadata",
        "headers": {"Authorization": "secret-nested-header"},
        ".env": "secret-env-file", "extra": {"token": "secret-extra"},
    })
    UserModelAdapter(maximum_attempts=1).generate(request)
    evidence = "".join(path.read_text() for path in journal.glob("*/*.json"))
    assert "secret-" not in evidence
    assert "Authorization" not in evidence
    assert ".env" not in evidence
    assert _records(journal, "request")[0]["endpoint"] == "http://localhost:28101/v1"


def test_embedding_and_reranking_keep_available_operation_context(journal, monkeypatch):
    responses = iter([
        _response({"data": [{"embedding": [0.1, 0.2]}], "usage": {"prompt_tokens": 7}}),
        _response({"results": [{"index": 0, "relevance_score": 0.8}]}),
    ])
    monkeypatch.setattr("gcro.models.user_adapter.requests.post", lambda *a, **kw: next(responses))
    adapter = UserModelAdapter(maximum_attempts=1)
    adapter.embed(["document"], "bge-base-en-v1.5")
    adapter.rerank("query", ["document"], "bge-reranker-base")
    starts = {row["operation"]: row for row in _records(journal, "request")}
    assert starts["embed"]["metadata"] == {"stage": "embedding", "batch_size": 1}
    assert starts["rerank"]["metadata"] == {"stage": "reranking", "document_count": 1}
    assert all(row["question_id"] is None and row["request_id"] is None for row in starts.values())


def test_native_batch_preserves_one_physical_request_and_all_choices(journal, monkeypatch):
    raw = _chat_body()
    raw["choices"] = [
        {"index": 0, "message": {"content": "a"}, "token_ids": [1], "finish_reason": "stop"},
        {"index": 1, "message": {"content": "b"}, "token_ids": [2], "finish_reason": "length"},
    ]
    raw["usage"]["completion_tokens"] = 2
    monkeypatch.setattr("gcro.models.user_adapter.requests.post", lambda *a, **kw: _response(raw))
    result = UserModelAdapter(maximum_attempts=1).generate_batch(_request(), n=2)
    starts, completions = _records(journal, "request"), _records(journal, "completion")
    assert len(starts) == len(completions) == 1
    assert starts[0]["operation"] == "generate_batch"
    assert starts[0]["metadata"]["native_n"] == 2
    assert starts[0]["request_id"] == _request().request_id
    assert completions[0]["finish_reasons"] == ["stop", "length"]
    assert len(result.completions) == 2


def test_same_logical_request_in_concurrent_calls_never_overwrites(journal, monkeypatch):
    monkeypatch.setattr(
        "gcro.models.user_adapter.requests.post", lambda *a, **kw: _response(_chat_body()),
    )
    adapter = UserModelAdapter(maximum_attempts=1)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: adapter.generate(_request()), range(32)))
    starts = _records(journal, "request")
    completions = _records(journal, "completion")
    assert len(starts) == len(completions) == 32
    assert len({row["call_id"] for row in starts}) == 32
    assert {row["attempt_id"] for row in starts} == {row["attempt_id"] for row in completions}


def test_disabled_by_default_and_journal_write_failure_does_not_send(journal, monkeypatch):
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        return _response(_chat_body())

    monkeypatch.setattr("gcro.models.user_adapter.requests.post", post)
    monkeypatch.delenv("GCRO_MODEL_JOURNAL_ROOT")
    UserModelAdapter(maximum_attempts=1).generate(_request())
    assert calls == [1] and not journal.exists()
    journal.write_text("a file cannot serve as the journal directory")
    monkeypatch.setenv("GCRO_MODEL_JOURNAL_ROOT", str(journal))
    with pytest.raises(RuntimeError, match="Cannot persist"):
        UserModelAdapter(maximum_attempts=4).generate(_request())
    assert calls == [1]


def test_completion_write_failure_stops_without_resending(journal, monkeypatch):
    from gcro.models import request_journal

    write_json = request_journal.write_json
    calls = []

    def fail_completion(path, value):
        if path.name.endswith(".completion.json"):
            raise OSError("disk write failed")
        write_json(path, value)

    def post(*args, **kwargs):
        calls.append(1)
        return _response(_chat_body())

    monkeypatch.setattr(request_journal, "write_json", fail_completion)
    monkeypatch.setattr("gcro.models.user_adapter.requests.post", post)
    with pytest.raises(RuntimeError, match="Cannot persist"):
        UserModelAdapter(maximum_attempts=4).generate(_request())
    assert calls == [1]
    assert len(_records(journal, "request")) == 1
    assert not _records(journal, "completion")
