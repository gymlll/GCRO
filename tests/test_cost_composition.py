from __future__ import annotations

import sys
from pathlib import Path

import pytest

from gcro.io import (
    SCHEMA_VERSION,
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_artifact,
    write_json,
)
from scripts.build_accuracy_cost_tidy import _validate_generation_lineage
from scripts.compose_baseline_retrieval_usage import main as compose_baseline_retrieval
from scripts.compose_usage_ledger import _validate_graph_score_result_rows

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _fresh_graph_score_row() -> dict[str, object]:
    hashes = {"graphs": "a" * 64, "candidates": "b" * 64, "retrieval": "c" * 64}
    return {
        "question_id": "q1",
        "method": "graph_score_no_filter",
        "registry_method": "graph_score_no_filter",
        "dataset": "hotpotqa",
        "split": "test",
        "selection": "test",
        "model_id": "reasoner",
        "retriever": "bm25",
        "replicate_id": "deterministic",
        "generation_seed": None,
        "metadata": {
            "intervention": {
                "use_graph_conditioned_prompts": True,
                "use_graph_scoring": True,
                "apply_hard_filtering": False,
            },
            "artifact_backed": True,
            "upstream_usage_must_be_composed": True,
            "selection_wall_clock_component": ("graph_scoring_aggregation_no_filter_component"),
            "selection_wall_clock_measurement": "fresh_artifact_replay",
            "selection_wall_clock_seconds": 0.01,
            "artifact_input_hashes": hashes,
        },
    }


def test_graph_score_cost_accepts_only_fresh_single_method_replay_rows() -> None:
    row = _fresh_graph_score_row()
    _validate_graph_score_result_rows(
        [row],
        question_ids=["q1"],
        dataset="hotpotqa",
        split="test",
        selection="test",
        model_id="reasoner",
        retriever="bm25",
        executor_hashes={
            "graphs": "a" * 64,
            "candidates": "b" * 64,
            "retrieval": "c" * 64,
        },
    )

    mixed = {**row, "method": "full_gcro"}
    with pytest.raises(ValueError, match="context mismatch"):
        _validate_graph_score_result_rows(
            [mixed],
            question_ids=["q1"],
            dataset="hotpotqa",
            split="test",
            selection="test",
            model_id="reasoner",
            retriever="bm25",
            executor_hashes={
                "graphs": "a" * 64,
                "candidates": "b" * 64,
                "retrieval": "c" * 64,
            },
        )


def test_accuracy_cost_requires_the_same_generation_source_per_context() -> None:
    common = {
        "question_id": "q1",
        "method": "graph_score_no_filter",
        "dataset": "hotpotqa",
        "model_id": "reasoner",
        "retriever": "bm25",
        "replicate_id": "deterministic",
    }
    qa = [{**common, "generation_source_sha256": "a" * 64}]
    usage = [{**common, "generation_source_sha256": "a" * 64}]
    assert _validate_generation_lineage(qa, usage) == {
        (
            "graph_score_no_filter",
            "hotpotqa",
            "reasoner",
            "bm25",
            "deterministic",
        ): "a" * 64
    }

    usage[0]["generation_source_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="same result artifact"):
        _validate_generation_lineage(qa, usage)


def test_ordinary_bge_composition_charges_retrieval_to_every_method(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    question_ids = ["q1", "q2"]
    selection = tmp_path / "test.json"
    write_json(
        selection,
        {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": "gcro_question_id_selection",
            "dataset": "hotpotqa",
            "name": "test",
            "parent": "source",
            "root_split": "test",
            "question_ids": question_ids,
            "count": len(question_ids),
            "ids_sha256": stable_hash(question_ids),
        },
    )
    selection_sha = file_sha256(selection)
    retrieval = tmp_path / "retrieval.jsonl"
    retrieval_manifest = write_artifact(
        retrieval,
        [{"question_id": question_id, "document_id": "d1"} for question_id in question_ids],
        stage="retrieval_bge_rerank",
        config={"fixture": True},
        input_hashes={"id_selection": selection_sha},
    )
    methods = ["base_llm", "naive_rag"]
    common = {
        "dataset": "hotpotqa",
        "selection": "test",
        "retriever": "bge_rerank",
        "model_id": "llama3-8b-instruct",
    }
    results = tmp_path / "baseline.results.jsonl"
    result_manifest = write_artifact(
        results,
        [
            {
                "question_id": question_id,
                "method": method,
                "replicate_id": "deterministic",
                "generation_seed": None,
                **common,
            }
            for question_id in question_ids
            for method in methods
        ],
        stage="run_baselines",
        config={"fixture": True},
        input_hashes={
            "selection_ids": selection_sha,
            "retrieval": retrieval_manifest.output_sha256,
        },
        metadata=common,
    )
    usage = tmp_path / "baseline.usage.jsonl"
    write_artifact(
        usage,
        [
            {
                "question_id": question_id,
                "method": method,
                "replicate_id": "deterministic",
                "generation_seed": None,
                "calls": 1,
                "requests": 1,
                "completions": 1,
                "input_tokens": 10,
                "output_tokens": 2,
                "latency_seconds": 0.01,
                "generation_source_sha256": result_manifest.output_sha256,
                "metadata": {
                    **common,
                    "method": method,
                    "replicate_id": "deterministic",
                    "generation_source_sha256": result_manifest.output_sha256,
                },
                **common,
            }
            for question_id in question_ids
            for method in methods
        ],
        stage="run_baselines_usage_ledger",
        config={"fixture": True},
        input_hashes={
            "selection_ids": selection_sha,
            "baseline_results": result_manifest.output_sha256,
            "generation_source": result_manifest.output_sha256,
        },
        metadata={
            **common,
            "complete_system_cost_ledger": False,
            "artifact_backed_methods_requiring_composition": [],
            "external_cost_components_requiring_composition": [
                "shared_bge_embedding_and_reranking"
            ],
        },
    )
    retrieval_usage = tmp_path / "retrieval.usage.jsonl"
    write_artifact(
        retrieval_usage,
        [
            {
                "question_id": question_id,
                "method": "bge_rerank",
                "stage": stage,
                "model_id": f"fixture-{stage}",
                "dataset": "hotpotqa",
                "selection": "test",
                "retriever": "bge_rerank",
                "calls": 1,
                "requests": 1,
                "completions": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "latency_seconds": 0.02,
                "metadata": {},
            }
            for question_id in question_ids
            for stage in ("embedding", "reranking")
        ],
        stage="retrieval_bge_rerank_usage",
        config={"fixture": True},
        input_hashes={
            "id_selection": selection_sha,
            "retrieval": retrieval_manifest.output_sha256,
        },
    )
    output = tmp_path / "composed.jsonl"
    argv = [
        "compose_baseline_retrieval_usage.py",
        "--baseline-results",
        str(results),
        "--baseline-usage",
        str(usage),
        "--retrieval-usage",
        str(retrieval_usage),
        "--selection-ids",
        str(selection),
        "--dataset",
        "hotpotqa",
        "--reasoning-model-id",
        "llama3-8b-instruct",
        "--retriever",
        "bge_rerank",
        "--config",
        str(PROJECT_ROOT / "configs" / "base.yaml"),
        "--output",
        str(output),
    ]
    for method in methods:
        argv.extend(["--method", method])
    monkeypatch.setattr(sys, "argv", argv)

    compose_baseline_retrieval()

    rows = list(iter_jsonl(output))
    manifest = validate_artifact(output)
    assert manifest.stage == "compose_usage_ledger"
    assert manifest.metadata["composition_kind"] == "baseline_plus_shared_retrieval_v1"
    retrieval_rows = [row for row in rows if row["component"] == "retrieval"]
    assert len(rows) == 12
    assert {(row["question_id"], row["method"], row["stage"]) for row in retrieval_rows} == {
        (question_id, method, stage)
        for question_id in question_ids
        for method in methods
        for stage in ("embedding", "reranking")
    }
    assert all(
        row["cost_allocation"] == "shared_retrieval_charged_per_method_replicate"
        for row in retrieval_rows
    )
