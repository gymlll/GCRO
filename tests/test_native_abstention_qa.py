from __future__ import annotations

import sys
from pathlib import Path

import pytest

from gcro.evaluation.qa import evaluate_answer_rows
from gcro.io import SCHEMA_VERSION, iter_jsonl, read_json, stable_hash, write_artifact, write_json
from scripts import evaluate_predictions


@pytest.mark.parametrize("flag", ["method_failure", "native_no_answer"])
def test_explicit_native_abstention_is_wrong_even_if_gold_is_unknown(flag: str) -> None:
    report = evaluate_answer_rows(
        [
            {
                "question_id": "q1",
                "answer": "unknown",
                "answers": ["unknown"],
                "metadata": {flag: True},
            },
            {"question_id": "q2", "answer": "unknown", "answers": ["unknown"]},
        ]
    )

    assert report["n_questions"] == 2
    assert report["exact_match"] == report["token_f1"] == 0.5
    assert report["scores"][0]["exact_match"] == report["scores"][0]["token_f1"] == 0.0
    assert report["scores"][0]["explicit_abstention_reason"] == flag
    assert report["scores"][0]["prediction_outcome_metadata"] == {flag: True}
    assert report["scores"][1]["exact_match"] == 1.0


def test_surface_unknown_and_non_boolean_flags_do_not_imply_abstention() -> None:
    report = evaluate_answer_rows(
        [
            {
                "question_id": "q1",
                "answer": "unknown",
                "answers": ["unknown"],
                "metadata": {"method_failure": "true", "native_no_answer": False},
            },
        ]
    )
    assert report["exact_match"] == report["token_f1"] == 1.0


def test_formal_qa_cli_preserves_native_flags_and_all_question_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = ["q1", "q2", "q3"]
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
            "count": len(ids),
            "ids_sha256": stable_hash(ids),
            "question_ids": ids,
        },
    )
    examples = tmp_path / "examples.jsonl"
    write_artifact(
        examples,
        [
            {"question_id": qid, "dataset": "hotpotqa", "split": "test", "answers": ["unknown"]}
            for qid in ids
        ],
        stage="prepare_dataset",
        config={},
    )
    predictions = tmp_path / "predictions.jsonl"
    outcomes = [
        {
            "method_failure": True,
            "failure_kind": "native_empty_graph",
            "native_query_skipped": True,
        },
        {"native_no_answer": True, "abstained": True},
        {},
    ]
    write_artifact(
        predictions,
        [
            {
                "question_id": qid,
                "dataset": "hotpotqa",
                "split": "test",
                "selection": "test",
                "method": "graphrag_adapted",
                "model_id": "llama3-8b-instruct",
                "retriever": "bm25",
                "replicate_id": "deterministic",
                "answer": "unknown",
                "metadata": metadata,
            }
            for qid, metadata in zip(ids, outcomes, strict=True)
        ],
        stage="run_baselines",
        config={},
        metadata={
            "dataset": "hotpotqa",
            "selection": "test",
            "question_ids_hash": stable_hash(ids),
            "model_id": "llama3-8b-instruct",
            "retriever": "bm25",
        },
    )
    output = tmp_path / "qa.json"
    scores_output = tmp_path / "scores.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_predictions.py",
            "--examples",
            str(examples),
            "--predictions",
            str(predictions),
            "--selection-ids",
            str(selection),
            "--output",
            str(output),
            "--scores-output",
            str(scores_output),
        ],
    )
    evaluate_predictions.main()

    summary = read_json(output)["groups"][0]
    scores = list(iter_jsonl(scores_output))
    assert summary["n_questions"] == len(scores) == 3
    assert summary["exact_match"] == summary["token_f1"] == pytest.approx(1 / 3)
    assert [(row["exact_match"], row["token_f1"]) for row in scores] == [
        (0.0, 0.0),
        (0.0, 0.0),
        (1.0, 1.0),
    ]
    assert scores[0]["prediction_outcome_metadata"]["failure_kind"] == "native_empty_graph"
    assert scores[1]["explicit_abstention_reason"] == "native_no_answer"
