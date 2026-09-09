from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

from gcro.baselines import (
    BaselineDependencies,
    BaselineDocument,
    BaselineInput,
    BaselineResult,
    BaselineUsage,
    CallTrace,
    ContractOfficialBaselineAdapter,
    SubprocessJSONTransport,
)
from gcro.io import (
    SCHEMA_VERSION,
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_artifact,
    write_json,
)
from gcro.models.base import GenerationResponse
from scripts import run_baselines
from scripts.run_baselines import _usage_rows


def test_usage_ledger_expands_real_traces_and_conserves_totals() -> None:
    document = BaselineDocument("d1", "Evidence", "Fact.", rank=1)
    item = BaselineInput(
        "q1",
        "Question?",
        (document,),
        (document,),
        dataset="toy",
        retriever="bm25",
    )
    traces = (
        CallTrace(
            request_id="index-request",
            stage="official_indexing",
            requests=2,
            completions=4,
            input_tokens=20,
            output_tokens=8,
            latency_seconds=0.7,
        ),
        CallTrace(
            request_id="query-request",
            stage="official_online_query",
            requests=1,
            completions=1,
            input_tokens=5,
            output_tokens=2,
            latency_seconds=0.3,
        ),
    )
    result = BaselineResult(
        question_id="q1",
        method="graphrag_adapted",
        model_id="model",
        answer="answer",
        normalized_answer="answer",
        pool_hash=item.pool_hash,
        evidence_hash=item.evidence_hash,
        retriever=item.retriever,
        candidates=(),
        selected_candidate_ids=(),
        usage=BaselineUsage.from_traces(traces),
        generation_seed=42,
    )

    rows = _usage_rows(
        result=result,
        item=item,
        registry_method="graphrag_adapted",
        replicate_id="deterministic",
        selection_name="test",
        root_split="test",
    )

    assert [row["stage"] for row in rows] == [
        "official_indexing",
        "official_online_query",
    ]
    assert all(row["stage"] != "baseline_total" for row in rows)
    assert sum(int(row["calls"]) for row in rows) == result.usage.requests
    assert sum(int(row["completions"]) for row in rows) == result.usage.completions
    assert sum(int(row["input_tokens"]) for row in rows) == result.usage.input_tokens
    assert sum(int(row["output_tokens"]) for row in rows) == result.usage.output_tokens
    assert sum(float(row["latency_seconds"]) for row in rows) == result.usage.latency_seconds
    assert all(row["retriever"] == "bm25" for row in rows)


def test_usage_ledger_retains_fresh_zero_call_artifact_replay_wall_clock() -> None:
    document = BaselineDocument("d1", "Evidence", "Fact.", rank=1)
    item = BaselineInput(
        "q1",
        "Question?",
        (document,),
        (document,),
        dataset="toy",
        retriever="bm25",
    )
    result = BaselineResult(
        question_id="q1",
        method="graph_score_no_filter",
        model_id="model",
        answer="answer",
        normalized_answer="answer",
        pool_hash=item.pool_hash,
        evidence_hash=item.evidence_hash,
        retriever=item.retriever,
        candidates=(),
        selected_candidate_ids=(),
        usage=BaselineUsage(
            requests=0,
            completions=0,
            input_tokens=0,
            output_tokens=0,
            latency_seconds=0.0,
        ),
        metadata={
            "artifact_backed": True,
            "selection_wall_clock_component": (
                "graph_scoring_aggregation_no_filter_component"
            ),
            "selection_wall_clock_seconds": 0.125,
            "selection_wall_clock_measurement": "fresh_artifact_replay",
        },
    )

    rows = _usage_rows(
        result=result,
        item=item,
        registry_method="graph_score_no_filter",
        replicate_id="deterministic",
        selection_name="test",
        root_split="test",
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["stage"] == "graph_scoring_aggregation_no_filter_component"
    assert row["component_wall_clock_seconds"] == 0.125
    assert [row[field] for field in ("calls", "requests", "completions")] == [0, 0, 0]
    assert [row[field] for field in ("input_tokens", "output_tokens")] == [0, 0]
    assert row["latency_seconds"] == 0.0
    assert row["metadata"]["selection_wall_clock_measurement"] == "fresh_artifact_replay"


class _ConcurrentGateway:
    release_first = threading.Event()
    lock = threading.Lock()
    instances = 0
    generation_calls = 0

    def __init__(self) -> None:
        with self.lock:
            type(self).instances += 1

    @classmethod
    def reset(cls) -> None:
        cls.release_first = threading.Event()
        cls.instances = 0
        cls.generation_calls = 0

    def generate(self, request) -> GenerationResponse:
        question_id = str(request.metadata["question_id"])
        with self.lock:
            type(self).generation_calls += 1
        if question_id == "q1":
            if not self.release_first.wait(timeout=2.0):
                raise AssertionError("second baseline unit was not started concurrently")
        else:
            self.release_first.set()
        return GenerationResponse(
            request_id=request.request_id,
            model_id=request.model_id,
            text=f'{{"answer":"{question_id}","reasoning":"fixed"}}',
            input_tokens=7,
            output_tokens=3,
            latency_seconds=0.01,
            finish_reason="stop",
        )

    def embed(self, texts, model_id):  # pragma: no cover - generation-only baseline
        raise AssertionError("base_llm must not embed")

    def rerank(self, query, documents, model_id):  # pragma: no cover
        raise AssertionError("base_llm must not rerank")


def _baseline_fixture(tmp_path: Path) -> tuple[Path, Path]:
    selection_path = tmp_path / "ids.json"
    question_ids = ["q1", "q2"]
    write_json(
        selection_path,
        {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": "gcro_question_id_selection",
            "dataset": "toy",
            "name": "test",
            "parent": "source",
            "root_split": "test",
            "question_ids": question_ids,
            "count": len(question_ids),
            "ids_sha256": stable_hash(question_ids),
        },
    )
    input_path = tmp_path / "questions.jsonl"
    write_artifact(
        input_path,
        [
            {
                "question_id": question_id,
                "question": f"Question {question_id}?",
                "dataset": "toy",
                "split": "test",
                "documents": [],
                "retriever": "bm25",
            }
            for question_id in question_ids
        ],
        stage="materialize_selection",
        config={"fixture": True},
        input_hashes={"ids": file_sha256(selection_path)},
    )
    return input_path, selection_path


def test_baseline_runner_parallel_units_are_isolated_ordered_and_resumable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    input_path, selection_path = _baseline_fixture(tmp_path)
    output_path = tmp_path / "results.jsonl"
    checkpoint_dir = tmp_path / "checkpoints"
    arguments = [
        "run_baselines.py",
        "--input",
        str(input_path),
        "--selection-ids",
        str(selection_path),
        "--output",
        str(output_path),
        "--method",
        "base_llm",
        "--model-id",
        "test-model",
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--workers",
        "2",
    ]
    _ConcurrentGateway.reset()
    monkeypatch.setattr(run_baselines, "UserModelAdapter", _ConcurrentGateway)
    monkeypatch.setattr(sys, "argv", arguments)
    run_baselines.main()

    assert _ConcurrentGateway.instances == 2
    assert _ConcurrentGateway.generation_calls == 2
    assert [row["question_id"] for row in iter_jsonl(output_path)] == ["q1", "q2"]
    usage_path = output_path.with_name("results.usage.jsonl")
    usage_rows = list(iter_jsonl(usage_path))
    assert [row["question_id"] for row in usage_rows] == ["q1", "q1", "q2", "q2"]
    wall_clock_rows = [
        row for row in usage_rows if row["stage"] == "baseline_method_end_to_end"
    ]
    assert [row["question_id"] for row in wall_clock_rows] == ["q1", "q2"]
    assert all(row["calls"] == 0 for row in wall_clock_rows)
    assert all(row["component_wall_clock_seconds"] >= 0 for row in wall_clock_rows)
    first_output_hash = file_sha256(output_path)
    first_usage_hash = file_sha256(usage_path)
    manifest = validate_artifact(output_path)
    assert manifest.metadata is not None
    assert manifest.metadata["execution"] == {
        "workers": 2,
        "parallel_unit": "question_method_replicate",
        "checkpoint_commit_order": "frozen_question_method_replicate",
        "scientific_config_parameter": False,
    }
    assert len(list(checkpoint_dir.glob("*.jsonl"))) == 2

    serial_output = tmp_path / "serial-results.jsonl"
    serial_checkpoint_dir = tmp_path / "serial-checkpoints"
    serial_arguments = [
        (
            str(serial_output)
            if value == str(output_path)
            else (
                str(serial_checkpoint_dir)
                if value == str(checkpoint_dir)
                else value
            )
        )
        for value in arguments
    ]
    serial_arguments[-1] = "1"
    _ConcurrentGateway.reset()
    _ConcurrentGateway.release_first.set()
    monkeypatch.setattr(sys, "argv", serial_arguments)
    run_baselines.main()
    assert file_sha256(serial_output) == first_output_hash
    serial_usage = list(iter_jsonl(serial_output.with_name("serial-results.usage.jsonl")))
    assert [
        (row["question_id"], row["method"], row["stage"])
        for row in serial_usage
    ] == [
        (row["question_id"], row["method"], row["stage"])
        for row in usage_rows
    ]
    serial_manifest = validate_artifact(serial_output)
    assert serial_manifest.config_hash == manifest.config_hash
    assert serial_manifest.metadata is not None
    assert serial_manifest.metadata["execution"]["workers"] == 1

    _ConcurrentGateway.reset()
    monkeypatch.setattr(sys, "argv", [*arguments, "--resume-checkpoints"])
    run_baselines.main()
    assert _ConcurrentGateway.generation_calls == 0
    assert file_sha256(output_path) == first_output_hash
    assert file_sha256(usage_path) == first_usage_hash
    resumed_manifest = validate_artifact(output_path)
    assert resumed_manifest.config_hash == manifest.config_hash
    assert resumed_manifest.metadata is not None
    assert resumed_manifest.metadata["processed_this_invocation"] == 0
    assert resumed_manifest.metadata["reused_checkpoints"] == 2


def test_parallel_official_baseline_requires_explicit_workspace_root() -> None:
    good = BaselineDependencies(
        gateway=_ConcurrentGateway(),
        model_id="test-model",
        official_adapters={
            "graphrag_adapted": ContractOfficialBaselineAdapter(
                SubprocessJSONTransport(
                    ("python", "worker.py", "--workspace-root", "/tmp/isolated")
                )
            )
        },
    )
    run_baselines._validate_parallel_official_workspace_flags(
        ["graphrag_adapted"], good, workers=2
    )

    bad = BaselineDependencies(
        gateway=_ConcurrentGateway(),
        model_id="test-model",
        official_adapters={
            "graphrag_adapted": ContractOfficialBaselineAdapter(
                SubprocessJSONTransport(("python", "worker.py"))
            )
        },
    )
    with pytest.raises(ValueError, match="--workspace-root"):
        run_baselines._validate_parallel_official_workspace_flags(
            ["graphrag_adapted"], bad, workers=2
        )


def test_full_gcro_registry_name_uses_published_gcro_result_label() -> None:
    assert run_baselines._published_method("full_gcro") == "gcro"
