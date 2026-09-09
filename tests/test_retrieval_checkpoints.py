from __future__ import annotations

from pathlib import Path

import pytest

from gcro.io import file_sha256, iter_jsonl, stable_hash, validate_artifact
from gcro.models.base import EmbeddingResponse, RerankResponse
from gcro.models.metering import MeteredGateway, UsageCollector
from gcro.retrieval import BGERerankRetriever
from gcro.types import Document, QAExample
from scripts.build_retrieval_cache import _build_bge_cache


class CountingGateway:
    def __init__(self) -> None:
        self.embedding_calls = 0
        self.reranking_calls = 0

    def embed(self, texts, model_id):
        self.embedding_calls += 1
        vectors = [[1.0, float(index)] for index, _ in enumerate(texts)]
        return EmbeddingResponse(model_id, vectors, 11, 0.2)

    def rerank(self, query, documents, model_id):
        self.reranking_calls += 1
        return RerankResponse(model_id, [float(index) for index, _ in enumerate(documents)], 7, 0.3)

    def generate(self, request):  # pragma: no cover - retrieval must never generate
        raise AssertionError("BGE retrieval must not call generation")


def _example(question_id: str) -> QAExample:
    return QAExample(
        question_id=question_id,
        dataset="hotpotqa",
        split="test",
        question=f"question {question_id}",
        answers=["gold-not-visible"],
        documents=[
            Document(f"{question_id}::0", "A", "first"),
            Document(f"{question_id}::1", "B", "second"),
        ],
        gold_surface_type="entity",
        gold_reasoning_type="bridge",
        pred_constraint_policy="entity_path",
    )


def _retriever(gateway: CountingGateway) -> tuple[BGERerankRetriever, UsageCollector]:
    collector = UsageCollector()
    retriever = BGERerankRetriever(
        gateway=MeteredGateway(gateway, collector),
        embedding_model="bge-base-en-v1.5",
        reranker_model="bge-reranker-base",
        embedding_top_k=2,
        top_k=1,
    )
    return retriever, collector


def _source_files(tmp_path: Path) -> tuple[dict[str, Path], dict[str, str]]:
    prepared = tmp_path / "prepared.jsonl"
    selection = tmp_path / "selection.json"
    prepared.write_text("prepared\n", encoding="utf-8")
    selection.write_text("selection\n", encoding="utf-8")
    paths = {"prepared_examples": prepared, "id_selection": selection}
    return paths, {name: file_sha256(path) for name, path in paths.items()}


def test_bge_limit_then_resume_publishes_flat_exact_usage(tmp_path: Path):
    examples = [_example("q1"), _example("q2")]
    source_paths, input_hashes = _source_files(tmp_path)
    output = tmp_path / "retrieval" / "test.jsonl"
    checkpoints = tmp_path / "checkpoints"
    stage_config = {
        "config_hash": "frozen",
        "dataset": "hotpotqa",
        "selection": "test",
        "retriever": {
            "embedding_model": "bge-base-en-v1.5",
            "reranker_model": "bge-reranker-base",
            "embedding_top_k": 2,
            "top_k": 1,
            "scope": "per_question_distractor_pool",
        },
    }

    first_gateway = CountingGateway()
    first_retriever, first_collector = _retriever(first_gateway)
    partial = _build_bge_cache(
        examples=examples,
        retriever=first_retriever,
        collector=first_collector,
        output_path=output,
        checkpoint_dir=checkpoints,
        stage_config=stage_config,
        input_hashes=input_hashes,
        dataset="hotpotqa",
        selection_name="test",
        resume_checkpoints=False,
        limit=1,
        source_paths=source_paths,
    )
    assert partial["complete"] is False
    assert partial["processed_this_invocation"] == 1
    assert not output.exists()
    assert first_gateway.embedding_calls == first_gateway.reranking_calls == 1

    second_gateway = CountingGateway()
    second_retriever, second_collector = _retriever(second_gateway)
    complete = _build_bge_cache(
        examples=examples,
        retriever=second_retriever,
        collector=second_collector,
        output_path=output,
        checkpoint_dir=checkpoints,
        stage_config=stage_config,
        input_hashes=input_hashes,
        dataset="hotpotqa",
        selection_name="test",
        resume_checkpoints=True,
        limit=1,
        source_paths=source_paths,
    )
    assert complete["complete"] is True
    assert complete["reused_checkpoints"] == 1
    assert second_gateway.embedding_calls == second_gateway.reranking_calls == 1

    usage = list(iter_jsonl(tmp_path / "retrieval" / "test.usage.jsonl"))
    assert [(row["question_id"], row["stage"]) for row in usage] == [
        ("q1", "embedding"),
        ("q1", "reranking"),
        ("q2", "embedding"),
        ("q2", "reranking"),
    ]
    assert all(row["dataset"] == "hotpotqa" for row in usage)
    assert all(row["retriever"] == "bge_rerank" for row in usage)
    assert all(row["selection"] == "test" for row in usage)
    assert all(row["requests"] == 1 and row["completions"] == 0 for row in usage)
    assert [row["input_tokens"] for row in usage] == [11, 7, 11, 7]
    retrieval_manifest = validate_artifact(output, expected_config=stage_config)
    usage_manifest = validate_artifact(
        tmp_path / "retrieval" / "test.usage.jsonl",
        expected_config=stage_config,
    )
    assert retrieval_manifest.input_hashes == input_hashes
    assert retrieval_manifest.metadata is not None
    assert usage_manifest.metadata is not None
    assert retrieval_manifest.metadata["question_ids_hash"] == stable_hash(["q1", "q2"])
    assert usage_manifest.input_hashes == {
        **input_hashes,
        "retrieval": file_sha256(output),
    }
    assert usage_manifest.metadata["flat_question_level_ledger"] is True


def test_bge_resume_rejects_changed_input_hashes(tmp_path: Path):
    examples = [_example("q1"), _example("q2")]
    source_paths, input_hashes = _source_files(tmp_path)
    output = tmp_path / "retrieval" / "test.jsonl"
    checkpoints = tmp_path / "checkpoints"
    stage_config = {"config_hash": "frozen", "retriever": "bge_rerank"}
    first_gateway = CountingGateway()
    first_retriever, first_collector = _retriever(first_gateway)
    _build_bge_cache(
        examples=examples,
        retriever=first_retriever,
        collector=first_collector,
        output_path=output,
        checkpoint_dir=checkpoints,
        stage_config=stage_config,
        input_hashes=input_hashes,
        dataset="hotpotqa",
        selection_name="test",
        resume_checkpoints=False,
        limit=1,
        source_paths=source_paths,
    )

    source_paths["prepared_examples"].write_text("changed\n", encoding="utf-8")
    changed_hashes = {name: file_sha256(path) for name, path in source_paths.items()}
    second_gateway = CountingGateway()
    second_retriever, second_collector = _retriever(second_gateway)
    with pytest.raises(ValueError, match="Incompatible"):
        _build_bge_cache(
            examples=examples,
            retriever=second_retriever,
            collector=second_collector,
            output_path=output,
            checkpoint_dir=checkpoints,
            stage_config=stage_config,
            input_hashes=changed_hashes,
            dataset="hotpotqa",
            selection_name="test",
            resume_checkpoints=True,
            limit=1,
            source_paths=source_paths,
        )


def test_bge_workers_keep_question_usage_isolated_and_publish_in_id_order(
    tmp_path: Path,
) -> None:
    examples = [_example("q1"), _example("q2"), _example("q3")]
    source_paths, input_hashes = _source_files(tmp_path)
    output = tmp_path / "retrieval" / "test.jsonl"
    checkpoints = tmp_path / "checkpoints"
    stage_config = {
        "config_hash": "frozen",
        "dataset": "hotpotqa",
        "selection": "test",
        "retriever": "bge_rerank",
    }
    outer_gateway = CountingGateway()
    outer_retriever, outer_collector = _retriever(outer_gateway)
    local_gateways: list[CountingGateway] = []

    def question_retriever_factory() -> tuple[BGERerankRetriever, UsageCollector]:
        gateway = CountingGateway()
        local_gateways.append(gateway)
        return _retriever(gateway)

    summary = _build_bge_cache(
        examples=examples,
        retriever=outer_retriever,
        collector=outer_collector,
        output_path=output,
        checkpoint_dir=checkpoints,
        stage_config=stage_config,
        input_hashes=input_hashes,
        dataset="hotpotqa",
        selection_name="test",
        resume_checkpoints=False,
        limit=None,
        source_paths=source_paths,
        workers=3,
        question_retriever_factory=question_retriever_factory,
    )

    assert summary["complete"] is True
    assert summary["processed_this_invocation"] == 3
    assert len(local_gateways) == 3
    assert all(gateway.embedding_calls == 1 for gateway in local_gateways)
    assert all(gateway.reranking_calls == 1 for gateway in local_gateways)
    usage = list(iter_jsonl(tmp_path / "retrieval" / "test.usage.jsonl"))
    assert [(row["question_id"], row["stage"]) for row in usage] == [
        ("q1", "embedding"),
        ("q1", "reranking"),
        ("q2", "embedding"),
        ("q2", "reranking"),
        ("q3", "embedding"),
        ("q3", "reranking"),
    ]
    retrieval_manifest = validate_artifact(output, expected_config=stage_config)
    assert retrieval_manifest.metadata is not None
    assert retrieval_manifest.metadata["execution"] == {
        "workers": 3,
        "parallel_unit": "question",
        "checkpoint_commit_order": "frozen_question_ids",
        "scientific_config_parameter": False,
    }


def test_bge_worker_count_does_not_change_formal_output_bytes(tmp_path: Path) -> None:
    examples = [_example("q1"), _example("q2"), _example("q3")]
    source_paths, input_hashes = _source_files(tmp_path)
    stage_config = {
        "config_hash": "frozen",
        "dataset": "hotpotqa",
        "selection": "test",
        "retriever": "bge_rerank",
    }

    serial_gateway = CountingGateway()
    serial_retriever, serial_collector = _retriever(serial_gateway)
    serial_output = tmp_path / "serial" / "test.jsonl"
    _build_bge_cache(
        examples=examples,
        retriever=serial_retriever,
        collector=serial_collector,
        output_path=serial_output,
        checkpoint_dir=tmp_path / "serial-checkpoints",
        stage_config=stage_config,
        input_hashes=input_hashes,
        dataset="hotpotqa",
        selection_name="test",
        resume_checkpoints=False,
        limit=None,
        source_paths=source_paths,
        workers=1,
    )

    parallel_outer_gateway = CountingGateway()
    parallel_retriever, parallel_collector = _retriever(parallel_outer_gateway)
    parallel_output = tmp_path / "parallel" / "test.jsonl"

    def factory() -> tuple[BGERerankRetriever, UsageCollector]:
        return _retriever(CountingGateway())

    _build_bge_cache(
        examples=examples,
        retriever=parallel_retriever,
        collector=parallel_collector,
        output_path=parallel_output,
        checkpoint_dir=tmp_path / "parallel-checkpoints",
        stage_config=stage_config,
        input_hashes=input_hashes,
        dataset="hotpotqa",
        selection_name="test",
        resume_checkpoints=False,
        limit=None,
        source_paths=source_paths,
        workers=3,
        question_retriever_factory=factory,
    )

    assert file_sha256(serial_output) == file_sha256(parallel_output)
    assert file_sha256(serial_output.with_name("test.usage.jsonl")) == file_sha256(
        parallel_output.with_name("test.usage.jsonl")
    )
    serial_manifest = validate_artifact(serial_output, expected_config=stage_config)
    parallel_manifest = validate_artifact(parallel_output, expected_config=stage_config)
    assert serial_manifest.config_hash == parallel_manifest.config_hash
    assert serial_manifest.metadata is not None
    assert parallel_manifest.metadata is not None
    assert serial_manifest.metadata["execution"]["workers"] == 1
    assert parallel_manifest.metadata["execution"]["workers"] == 3
