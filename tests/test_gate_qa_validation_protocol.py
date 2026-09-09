"""Exercise the actual QA producer against Gate post-validation, without model calls."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gcro.exceptions import ArtifactError
from gcro.io import (
    SCHEMA_VERSION,
    file_sha256,
    iter_jsonl,
    read_json,
    stable_hash,
    validate_artifact,
    write_artifact,
    write_json,
)
from scripts import evaluate_predictions
from scripts.run_campaign import CampaignTask, OutputSpec, _validate_gate_analysis_task


@pytest.fixture
def produced_qa(tmp_path, monkeypatch):
    ids = ["fixture-failure", "fixture-no-answer", "fixture-answer"]
    selection = tmp_path / "ids.json"
    write_json(
        selection,
        {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": "gcro_question_id_selection",
            "dataset": "hotpotqa",
            "name": "gate_hotpotqa",
            "parent": "tune",
            "root_split": "tune",
            "count": len(ids),
            "ids_sha256": stable_hash(ids),
            "question_ids": ids,
        },
    )
    examples, predictions = tmp_path / "examples.jsonl", tmp_path / "predictions.jsonl"
    write_artifact(
        examples,
        [
            {"question_id": qid, "dataset": "hotpotqa", "split": "tune", "answers": ["unknown"]}
            for qid in ids
        ],
        stage="materialize_selection",
        config={},
    )
    outcomes = [
        {"method_failure": True, "failure_kind": "native_empty_graph"},
        {"native_no_answer": True, "abstained": True},
        {},
    ]
    write_artifact(
        predictions,
        [
            {
                "question_id": qid,
                "dataset": "hotpotqa",
                "split": "tune",
                "selection": "gate_hotpotqa",
                "method": "graphrag_controlled",
                "model_id": "llama3-8b-instruct",
                "retriever": "bm25",
                "replicate_id": "deterministic",
                "answer": "unknown",
                "metadata": outcome,
            }
            for qid, outcome in zip(ids, outcomes, strict=True)
        ],
        stage="run_baselines",
        config={},
        metadata={
            "dataset": "hotpotqa",
            "selection": "gate_hotpotqa",
            "question_ids_hash": stable_hash(ids),
            "model_id": "llama3-8b-instruct",
            "retriever": "bm25",
        },
    )
    output, scores = tmp_path / "qa.json", tmp_path / "question_scores.jsonl"
    argv = [
        sys.executable,
        str(Path(evaluate_predictions.__file__)),
        "--examples",
        str(examples),
        "--predictions",
        str(predictions),
        "--selection-ids",
        str(selection),
        "--output",
        str(output),
        "--scores-output",
        str(scores),
    ]
    monkeypatch.setattr(sys, "argv", argv[1:])
    evaluate_predictions.main()
    task = CampaignTask(
        task_id="fixture_qa",
        phase="C",
        category="gate2_qa_evaluation",
        argv=argv,
        outputs=[
            OutputSpec(str(output), "evaluate_predictions"),
            OutputSpec(str(scores), "evaluate_predictions_question_scores"),
        ],
        context={"model": "llama3-8b-instruct", "retriever": "bm25"},
    )
    return task, ids


@pytest.mark.parametrize(
    "category",
    [
        "gate2_qa_evaluation",
        "gate2_expansion_qa_evaluation",
        "gate3_large_qa_evaluation",
        "gate3_small_reference_qa_evaluation",
        "gate3_expansion_large_qa_evaluation",
        "gate3_expansion_small_reference_qa_evaluation",
    ],
)
def test_actual_producer_is_accepted_and_explicit_abstention_remains_zero(produced_qa, category):
    task, _ = produced_qa
    task.category = category
    _validate_gate_analysis_task(SimpleNamespace(), task)
    scores = list(iter_jsonl(task.outputs[1].resolved))
    assert [row["exact_match"] for row in scores] == [0.0, 0.0, 1.0]
    assert read_json(task.outputs[0].resolved)["groups"][0]["exact_match"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("output_index", [0, 1])
def test_old_metric_protocol_manifest_is_rejected_for_each_output(produced_qa, output_index):
    task, ids = produced_qa
    old_config = {
        "metric_protocol": "squad_hotpot",
        "selection": "gate_hotpotqa",
        "selection_ids_sha256": stable_hash(ids),
    }
    if output_index == 1:
        old_config.update(
            output=str(task.outputs[0].resolved), selection_id_set_sha256=stable_hash(sorted(ids))
        )
    path = task.outputs[output_index].resolved
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    manifest = read_json(manifest_path)
    manifest["config_hash"] = stable_hash(old_config)
    write_json(manifest_path, manifest)
    with pytest.raises(ArtifactError, match="Configuration mismatch"):
        _validate_gate_analysis_task(SimpleNamespace(), task)


def test_real_published_v7_gate2_qa_and_scores_are_accepted_without_rewriting():
    root = Path("/data/gaiyiming/gcro_tcss_revision_20260905")
    plan = root / "evidence/supervisor/attempts/20260905T101227-81a7172f/plans/standard_C.json"
    if not plan.is_file():
        pytest.skip("Original v7 formal plan is not installed in this checkout")
    raw = next(
        row
        for row in read_json(plan)["commands"]
        if row["task_id"] == "c20_gate2_qa_llama3-8b-instruct_hotpotqa"
    )
    task = CampaignTask(
        task_id=raw["task_id"],
        phase=raw["phase"],
        category=raw["category"],
        argv=raw["argv"],
        outputs=[OutputSpec(**row) for row in raw["outputs"]],
        context=raw["context"],
    )
    if not all(spec.resolved.is_file() for spec in task.outputs):
        pytest.skip("Original v7 QA products are not present")
    paths = [
        path
        for spec in task.outputs
        for path in (
            spec.resolved,
            spec.resolved.with_suffix(spec.resolved.suffix + ".manifest.json"),
        )
    ]
    before = {str(path): file_sha256(path) for path in paths}
    _validate_gate_analysis_task(SimpleNamespace(), task)
    assert validate_artifact(task.outputs[1].resolved).record_count == 1500
    assert {str(path): file_sha256(path) for path in paths} == before
