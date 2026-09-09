from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import pytest

from gcro.baselines import BaselineDocument, BaselineInput
from gcro.baselines.errors import BaselineProtocolError, MethodIntegrityError
from gcro.baselines.official import (
    AuthorReleasedGraphBaseline,
    ContractOfficialBaselineAdapter,
    JSONTransport,
)
from gcro.baselines.workers.common import (
    WorkerContractError,
    usage_snapshot,
    usage_with_breakdown,
    validate_request,
)
from gcro.baselines.workers.graphrag_worker import _native_empty_graph_failures


class EchoTransport(JSONTransport):
    def __init__(self, *, corrupt_pool: bool = False) -> None:
        self.payloads: list[Mapping[str, Any]] = []
        self.corrupt_pool = corrupt_pool

    def request(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        self.payloads.append(payload)
        document_ids = [row["document_id"] for row in payload["documents"]]
        if self.corrupt_pool:
            document_ids.append("outside")
        setting = str(payload["setting"])
        return {
            "protocol_version": payload["protocol_version"],
            "request_id": payload["request_id"],
            "method": payload["method"],
            "setting": setting,
            "question_id": payload["question_id"],
            "corpus_hash": payload["corpus_hash"],
            "question_pool_hash": payload["question_pool_hash"],
            "workspace_key": payload["workspace_key"],
            "source_commit": payload["source"]["commit"],
            "generation_budget": payload["generation"],
            "generation_budget_verified": True,
            "indexed_document_ids": document_ids,
            "used_document_ids": document_ids,
            "per_question_workspace": True,
            "gold_fields_received": False,
            "native_graph_construction_used": True,
            "native_author_query_used": setting == "adapted",
            "common_budget_applied": setting == "controlled",
            "answer": "answer",
            "model_id": "model",
            "selected_candidate_ids": ["c0"],
            "candidates": [{"candidate_id": "c0", "answer": "answer"}],
            "usage": {
                "requests": 7,
                "completions": 7,
                "input_tokens": 70,
                "output_tokens": 35,
                "latency_seconds": 1.5,
                "official_phase_wall_clock_seconds": 2.4,
                "latency_semantics": "summed_provider_response_elapsed_seconds",
                "breakdown": {
                    "indexing": {
                        "requests": 5,
                        "completions": 5,
                        "input_tokens": 50,
                        "output_tokens": 25,
                        "latency_seconds": 0.9,
                        "official_phase_wall_clock_seconds": 1.4,
                        "latency_semantics": "summed_provider_response_elapsed_seconds",
                    },
                    "online_query": {
                        "requests": 2,
                        "completions": 2,
                        "input_tokens": 20,
                        "output_tokens": 10,
                        "latency_seconds": 0.6,
                        "official_phase_wall_clock_seconds": 1.0,
                        "latency_semantics": "summed_provider_response_elapsed_seconds",
                    },
                },
            },
            "metadata": {"worker": "fake"},
        }


class _SummaryMeter:
    def __init__(self, summary: Mapping[str, int | float | None]) -> None:
        self._summary = summary

    def summary(self) -> Mapping[str, int | float | None]:
        return self._summary


def _item(question_id: str = "q1") -> BaselineInput:
    first = BaselineDocument("d1", "one", "one", rank=1)
    second = BaselineDocument("d2", "two", "two", rank=2)
    return BaselineInput(question_id, "Question?", (first, second), (first,))


def test_official_usage_breakdown_separates_provider_latency_from_phase_wall_clock() -> None:
    indexing = usage_snapshot(
        _SummaryMeter(
            {
                "requests": 2,
                "completions": 2,
                "input_tokens": 20,
                "output_tokens": 4,
                "provider_latency_seconds": 1.25,
            }
        )
    )
    total = usage_snapshot(
        _SummaryMeter(
            {
                "requests": 3,
                "completions": 3,
                "input_tokens": 30,
                "output_tokens": 6,
                "provider_latency_seconds": 1.75,
            }
        )
    )
    usage = usage_with_breakdown(
        indexing_snapshot=indexing,
        total_snapshot=total,
        indexing_latency_seconds=4.0,
        online_query_latency_seconds=2.0,
    )
    assert usage["latency_seconds"] == pytest.approx(1.75)
    assert usage["official_phase_wall_clock_seconds"] == pytest.approx(6.0)
    assert usage["breakdown"]["indexing"]["latency_seconds"] == pytest.approx(1.25)
    assert usage["breakdown"]["online_query"]["latency_seconds"] == pytest.approx(0.5)
    assert usage["breakdown"]["indexing"]["official_phase_wall_clock_seconds"] == pytest.approx(4.0)
    assert usage["breakdown"]["online_query"]["official_phase_wall_clock_seconds"] == pytest.approx(
        2.0
    )


def test_adapted_indexes_the_whole_pool_but_controlled_uses_shared_evidence() -> None:
    adapted_transport = EchoTransport()
    controlled_transport = EchoTransport()
    adapted = AuthorReleasedGraphBaseline(
        "graphrag",
        "adapted",
        ContractOfficialBaselineAdapter(adapted_transport),
        "model",
    )
    controlled = AuthorReleasedGraphBaseline(
        "graphrag",
        "controlled",
        ContractOfficialBaselineAdapter(controlled_transport),
        "model",
    )
    adapted_result = adapted.run(_item())
    controlled_result = controlled.run(_item())
    assert [row["document_id"] for row in adapted_transport.payloads[0]["documents"]] == [
        "d1",
        "d2",
    ]
    assert [row["document_id"] for row in controlled_transport.payloads[0]["documents"]] == ["d1"]
    assert adapted_transport.payloads[0]["generation"]["maximum_evidence_documents"] == 2
    assert controlled_transport.payloads[0]["generation"]["maximum_evidence_documents"] == 1
    assert adapted_result.usage.requests == 7
    assert [trace.stage for trace in adapted_result.usage.traces] == [
        "official_indexing",
        "official_online_query",
    ]
    assert adapted_result.usage.latency_seconds == pytest.approx(1.5)
    assert [
        trace.metadata["official_phase_wall_clock_seconds"] for trace in adapted_result.usage.traces
    ] == [1.4, 1.0]
    assert adapted_result.metadata["used_document_ids"] == ["d1", "d2"]
    assert controlled_result.metadata["setting"] == "controlled"


def test_external_adapter_fails_if_worker_indexes_any_other_document() -> None:
    baseline = AuthorReleasedGraphBaseline(
        "lightrag",
        "adapted",
        ContractOfficialBaselineAdapter(EchoTransport(corrupt_pool=True)),
        "model",
    )
    with pytest.raises(BaselineProtocolError, match="exactly"):
        baseline.run(_item())


def test_workspace_is_isolated_even_when_two_questions_share_a_pool() -> None:
    transport = EchoTransport()
    baseline = AuthorReleasedGraphBaseline(
        "lightrag",
        "adapted",
        ContractOfficialBaselineAdapter(transport),
        "model",
    )
    baseline.run(_item("q1"))
    baseline.run(_item("q2"))
    assert transport.payloads[0]["corpus_hash"] == transport.payloads[1]["corpus_hash"]
    assert (
        transport.payloads[0]["question_pool_hash"] != transport.payloads[1]["question_pool_hash"]
    )
    assert transport.payloads[0]["workspace_key"] != transport.payloads[1]["workspace_key"]


def test_dependency_light_worker_revalidates_the_request_envelope() -> None:
    transport = EchoTransport()
    baseline = AuthorReleasedGraphBaseline(
        "graphrag",
        "adapted",
        ContractOfficialBaselineAdapter(transport),
        "model",
    )
    baseline.run(_item())
    documents = validate_request(transport.payloads[0], family="graphrag")
    assert [document["document_id"] for document in documents] == ["d1", "d2"]

    corrupted = dict(transport.payloads[0])
    corrupted["workspace_key"] = "0" * 64
    with pytest.raises(WorkerContractError, match="workspace_key"):
        validate_request(corrupted, family="graphrag")


class NativeEmptyGraphTransport(EchoTransport):
    error = "extract_graph: Graph Extraction failed. No relationships detected during extraction."

    def request(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        raw = dict(super().request(payload))
        index = raw["usage"]["breakdown"]["indexing"]
        online = dict(index)
        for field in (
            "requests",
            "completions",
            "input_tokens",
            "output_tokens",
            "latency_seconds",
            "official_phase_wall_clock_seconds",
        ):
            online[field] = 0
        raw.update(
            answer="unknown",
            candidates=[{"candidate_id": "c0", "answer": "unknown"}],
            used_document_ids=[],
            native_author_query_used=False,
            method_failure=True,
            metadata={
                "method_failure": True,
                "failure_kind": "native_empty_graph",
                "native_failure_errors": [self.error],
                "native_failure_error_types": ["ValueError"],
                "native_query_skipped": True,
                "native_graph_construction_succeeded": False,
                "abstained": True,
            },
            usage={**index, "breakdown": {"indexing": index, "online_query": online}},
        )
        return raw


def test_native_empty_graph_abstention_retains_index_cost_and_zero_query() -> None:
    baseline = AuthorReleasedGraphBaseline(
        "graphrag",
        "adapted",
        ContractOfficialBaselineAdapter(NativeEmptyGraphTransport()),
        "model",
    )
    result = baseline.run(_item())
    assert result.answer == "unknown"
    assert result.metadata["method_failure"] is True
    assert result.metadata["native_author_query_used"] is False
    assert result.metadata["used_document_ids"] == []
    assert result.usage.requests == 5
    assert result.usage.output_tokens == 25
    assert result.usage.traces[1].requests == 0


def test_provider_error_cannot_be_disguised_as_native_abstention() -> None:
    transport = NativeEmptyGraphTransport()
    transport.error = "extract_graph: HTTP 500"
    baseline = AuthorReleasedGraphBaseline(
        "graphrag",
        "adapted",
        ContractOfficialBaselineAdapter(transport),
        "model",
    )
    with pytest.raises(MethodIntegrityError, match="empty-graph abstention"):
        baseline.run(_item())


def test_worker_only_accepts_pinned_native_empty_graph_errors() -> None:
    known = SimpleNamespace(
        workflow="extract_graph",
        error=ValueError("Graph Extraction failed. No relationships detected during extraction."),
    )
    assert _native_empty_graph_failures([known])
    assert not _native_empty_graph_failures([])
    assert not _native_empty_graph_failures(
        [
            known,
            SimpleNamespace(workflow="extract_graph", error=RuntimeError("HTTP 500")),
        ]
    )
    assert not _native_empty_graph_failures(
        [
            SimpleNamespace(workflow="extract_graph", error=ValueError("out of memory")),
        ]
    )


def test_worker_requires_explicit_skip_and_zero_usage_for_empty_query() -> None:
    snapshot = {
        "requests": 2,
        "completions": 2,
        "input_tokens": 20,
        "output_tokens": 4,
        "provider_latency_seconds": 1.25,
    }
    kwargs = dict(
        indexing_snapshot=snapshot,
        total_snapshot=snapshot,
        indexing_latency_seconds=2.0,
        online_query_latency_seconds=0.0,
    )
    with pytest.raises(WorkerContractError, match="online_query"):
        usage_with_breakdown(**kwargs)
    usage = usage_with_breakdown(**kwargs, native_query_skipped=True)
    assert usage["requests"] == 2
    assert usage["breakdown"]["online_query"]["requests"] == 0
    with pytest.raises(WorkerContractError, match="exactly zero"):
        usage_with_breakdown(
            **{**kwargs, "total_snapshot": {**snapshot, "requests": 3}},
            native_query_skipped=True,
        )
