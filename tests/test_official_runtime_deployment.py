from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from deployments.official_baselines import gcro_official_runtime as runtime
from scripts.build_official_adapter_config import build_config


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self.payload = payload
        self.status = status

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def getcode(self) -> int:
        return self.status

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def test_native_short_answer_parser_only_reads_the_declared_json_field() -> None:
    assert runtime.parse_short_answer_json('{"answer": "Paris"}') == "Paris"
    assert runtime.parse_short_answer_json('```json\n{"answer": "1994"}\n```') == "1994"
    assert runtime.parse_short_answer_json('{"answer": "no"}') == "no"
    for native_abstention in runtime.NATIVE_NO_DATA_RESPONSES:
        assert runtime.parse_short_answer_json(native_abstention) == "unknown"
    for value in (
        "The capital is Paris.",
        '{"answer": "Paris [Data: Reports (0)]"}',
        '{"answer": "Paris", "explanation": "Capital of France"}',
        '{"answer": "**Paris**"}',
    ):
        with pytest.raises(runtime.RuntimeConfigurationError):
            runtime.parse_short_answer_json(value)


def test_usage_meter_is_thread_safe_and_keeps_request_response_semantics() -> None:
    meter = runtime.MeasuredUsageMeter()

    def one() -> None:
        meter.begin_request()
        meter.complete_response(
            input_tokens=3,
            output_tokens=2,
            provider_latency_seconds=0.01,
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda _: one(), range(100)))
    assert meter.summary() == {
        "requests": 100,
        "completions": 100,
        "input_tokens": 300,
        "output_tokens": 200,
        "provider_latency_seconds": pytest.approx(1.0),
    }
    assert meter.provider_latency_seconds() == pytest.approx(1.0)
    meter.reset()
    assert meter.summary() == {
        "requests": 0,
        "completions": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "provider_latency_seconds": 0.0,
    }


def test_chat_payload_forces_common_budget_over_caller_values() -> None:
    payload = runtime._chat_payload(
        model_id="llama3-8b-instruct",
        messages=[{"role": "user", "content": "question"}],
        temperature=0.0,
        max_output_tokens=256,
        seed=42,
        call_kwargs={
            "temperature": 0.9,
            "max_tokens": 9999,
            "max_completion_tokens": 8888,
            "seed": 99,
            "n": 1,
            "top_p": 0.75,
        },
    )
    assert payload["model"] == "llama3-8b-instruct"
    assert payload["temperature"] == 0.0
    assert payload["max_tokens"] == 256
    assert payload["seed"] == 42
    assert payload["n"] == 1
    assert payload["top_p"] == 0.75
    assert "max_completion_tokens" not in payload


def test_community_report_wire_schema_is_preserved_without_length_compression() -> None:
    class FindingModel(BaseModel):
        summary: str
        explanation: str

    class CommunityReportResponse(BaseModel):
        title: str
        summary: str
        findings: list[FindingModel]
        rating: float
        rating_explanation: str

    wire = runtime._wire_response_format(CommunityReportResponse)
    assert wire is not None
    schema = wire["json_schema"]["schema"]
    assert schema == CommunityReportResponse.model_json_schema()
    encoded = json.dumps(
        {
            "title": "Paris and France",
            "summary": "Paris is the capital city of France.",
            "findings": [
                {
                    "summary": "Capital relationship",
                    "explanation": "Paris is France's capital [Data: Entities (0, 2)].",
                }
            ],
            "rating": 5.0,
            "rating_explanation": "The relationship directly answers the question.",
        }
    )
    assert CommunityReportResponse.model_validate_json(encoded).title == "Paris and France"


def test_non_community_pydantic_schema_is_unchanged_on_the_wire() -> None:
    class GraphExtractionResult(BaseModel):
        entities: list[str]
        relationships: list[str]

    original = GraphExtractionResult.model_json_schema()
    wire = runtime._wire_response_format(GraphExtractionResult)
    assert wire is not None
    assert wire["json_schema"]["schema"] == original


def test_bge_query_prefix_is_asymmetric() -> None:
    query_payload, query_texts = runtime._embedding_payload(
        ["Where is the panda?"], context="query"
    )
    document_payload, document_texts = runtime._embedding_payload(
        ["Pandas are native to China."], context="document"
    )
    assert query_texts == [f"{runtime.BGE_QUERY_PREFIX}Where is the panda?"]
    assert query_payload["input"] == query_texts
    assert document_texts == ["Pandas are native to China."]
    assert document_payload["input"] == document_texts


def test_transport_uses_service_usage_without_estimation(monkeypatch: pytest.MonkeyPatch) -> None:
    observed_payloads: list[dict[str, Any]] = []

    def fake_urlopen(request: Any, timeout: float) -> _FakeHTTPResponse:
        assert timeout == 17.0
        observed_payloads.append(json.loads(request.data))
        return _FakeHTTPResponse(
            {
                "id": "response-1",
                "object": "chat.completion",
                "created": 0,
                "model": "llama3-8b-instruct",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 4,
                    "total_tokens": 15,
                },
            }
        )

    monkeypatch.setattr(runtime.urllib.request, "urlopen", fake_urlopen)
    meter = runtime.MeasuredUsageMeter()
    _, content, finish_reason = runtime._invoke_chat(
        model_id="llama3-8b-instruct",
        base_url="http://localhost:28100/v1",
        messages="question",
        temperature=0.0,
        max_output_tokens=256,
        seed=42,
        timeout_seconds=17.0,
        meter=meter,
    )
    assert content == "answer"
    assert finish_reason == "stop"
    summary = meter.summary()
    assert summary.pop("provider_latency_seconds") >= 0.0
    assert summary == {
        "requests": 1,
        "completions": 1,
        "input_tokens": 11,
        "output_tokens": 4,
    }
    assert len(observed_payloads) == 1
    assert observed_payloads[0]["stream"] is False
    assert observed_payloads[0]["max_tokens"] == 256


def test_missing_service_usage_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(_: Any, timeout: float) -> _FakeHTTPResponse:
        del timeout
        return _FakeHTTPResponse(
            {
                "model": "llama3-8b-instruct",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "answer"},
                        "finish_reason": "stop",
                    }
                ],
            }
        )

    monkeypatch.setattr(runtime.urllib.request, "urlopen", fake_urlopen)
    meter = runtime.MeasuredUsageMeter()
    with pytest.raises(runtime.RuntimeConfigurationError, match="usage object"):
        runtime._invoke_chat(
            model_id="llama3-8b-instruct",
            base_url="http://localhost:28100/v1",
            messages="question",
            temperature=0.0,
            max_output_tokens=256,
            seed=42,
            timeout_seconds=17.0,
            meter=meter,
        )
    assert meter.summary()["requests"] == 1
    assert meter.summary()["completions"] == 0


def test_embedding_transport_orders_vectors_and_uses_service_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = [0.0] * runtime.BGE_DIMENSION
    second = [1.0] * runtime.BGE_DIMENSION

    def fake_urlopen(request: Any, timeout: float) -> _FakeHTTPResponse:
        assert timeout == 17.0
        payload = json.loads(request.data)
        assert payload["input"] == ["first", "second"]
        return _FakeHTTPResponse(
            {
                "object": "list",
                "model": runtime.BGE_MODEL_ID,
                "data": [
                    {"object": "embedding", "index": 1, "embedding": second},
                    {"object": "embedding", "index": 0, "embedding": first},
                ],
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
            }
        )

    monkeypatch.setattr(runtime.urllib.request, "urlopen", fake_urlopen)
    meter = runtime.MeasuredUsageMeter()
    _, vectors = runtime._invoke_embedding(
        texts=["first", "second"],
        context="document",
        base_url="http://localhost:28103/v1",
        timeout_seconds=17.0,
        meter=meter,
    )
    assert vectors == [first, second]
    summary = meter.summary()
    assert summary.pop("provider_latency_seconds") >= 0.0
    assert summary == {
        "requests": 1,
        "completions": 1,
        "input_tokens": 7,
        "output_tokens": 0,
    }


def test_config_builder_emits_all_four_isolated_worker_commands(tmp_path: Path) -> None:
    project = Path("/home/gaiyiming/Paper/code")
    experiment = Path("/data/gaiyiming/gcro_tcss_revision_20260905")
    config = build_config(
        project_root=project,
        experiment_root=experiment,
        workspace_root=tmp_path / "workspaces",
        timeout_seconds=14400,
        model_timeout_seconds=600,
        concurrency=8,
        context_tokens=6000,
        validate_paths=False,
    )
    assert set(config) == {
        "graphrag_adapted",
        "graphrag_controlled",
        "lightrag_adapted",
        "lightrag_controlled",
    }
    for method, value in config.items():
        family = method.split("_", maxsplit=1)[0]
        command = value["command"]
        assert command[0].startswith(str(experiment / "environment" / "official-baselines"))
        assert command[command.index("--source-dir") + 1] == str(
            experiment / "vendor" / "official" / family
        )
        workspace = Path(command[command.index("--workspace-root") + 1])
        assert workspace == (tmp_path / "workspaces" / family).resolve()
        assert value["environment"]["GCRO_OFFICIAL_CONTEXT_TOKENS"] == "6000"
        assert value["environment"]["GCRO_GRAPHRAG_QUERY_METHOD"] == "global"
        assert value["environment"]["GCRO_OFFICIAL_INTERMEDIATE_MAX_OUTPUT_TOKENS"] == "4096"
        assert not any("COMMUNITY_" in key for key in value["environment"])
        assert value["environment"]["TMPDIR"].startswith(str(experiment))
        assert value["environment"]["TIKTOKEN_CACHE_DIR"].startswith(str(experiment))
