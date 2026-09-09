from __future__ import annotations

import sys
from pathlib import Path

import pytest

import scripts.evaluate_router as evaluate_router_script
import scripts.export_router_audit as export_router_script
from gcro.evaluation.routing import evaluate_router_annotations
from gcro.io import iter_jsonl, read_json, validate_artifact, write_artifact, write_jsonl


def test_router_report_uses_tune_annotations() -> None:
    examples = [
        {
            "question_id": "q1",
            "dataset": "toy",
            "split": "tune",
            "question": "Which was released first, A or B?",
            "pred_constraint_policy": "comparison",
        },
        {
            "question_id": "q2",
            "dataset": "toy",
            "split": "tune",
            "question": "How many albums did A release?",
            "pred_constraint_policy": "soft_only",
        },
    ]
    annotations = [
        {"question_id": "q1", "annotator_1_route_label": "comparison"},
        {"question_id": "q2", "annotator_1_route_label": "number"},
    ]
    report = evaluate_router_annotations(examples, annotations)
    assert report["route_label_accuracy"] == 1.0
    assert report["constraint_policy_accuracy"] == 1.0


def _formal_router_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path]:
    examples = tmp_path / "examples.jsonl"
    write_artifact(
        examples,
        [
            {
                "question_id": "q1",
                "dataset": "toy",
                "split": "tune",
                "question": "How many albums did A release?",
                "pred_constraint_policy": "soft_only",
                "gold_surface_type": "number",
                "gold_reasoning_type": None,
            }
        ],
        stage="prepare_dataset",
        config={"fixture": True},
    )
    packet = tmp_path / "packet.jsonl"
    key = tmp_path / "key.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_router_audit.py",
            "--examples",
            str(examples),
            "--packet",
            str(packet),
            "--key",
            str(key),
        ],
    )
    export_router_script.main()
    return examples, packet, key


def test_formal_router_cli_binds_packet_key_and_double_annotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    examples, packet, key = _formal_router_fixture(tmp_path, monkeypatch)
    annotations = tmp_path / "annotations.jsonl"
    rows = list(iter_jsonl(packet))
    assert "dataset" not in rows[0]
    assert list(iter_jsonl(key))[0]["dataset"] == "toy"
    rows[0]["annotator_1_route_label"] = "number"
    rows[0]["annotator_2_route_label"] = "number"
    write_jsonl(annotations, rows)
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_router.py",
            "--examples",
            str(examples),
            "--packet",
            str(packet),
            "--key",
            str(key),
            "--annotations",
            str(annotations),
            "--output",
            str(output),
        ],
    )
    evaluate_router_script.main()

    assert read_json(output)["route_label_accuracy"] == 1.0
    manifest = validate_artifact(output)
    assert manifest.stage == "evaluate_router"
    assert manifest.metadata == {
        "human_annotations_included": True,
        "double_annotation_complete": True,
        "unresolved_disagreements": 0,
    }


def test_formal_router_cli_rejects_missing_second_annotator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    examples, packet, key = _formal_router_fixture(tmp_path, monkeypatch)
    annotations = tmp_path / "annotations.jsonl"
    rows = list(iter_jsonl(packet))
    rows[0]["annotator_1_route_label"] = "number"
    write_jsonl(annotations, rows)
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_router.py",
            "--examples",
            str(examples),
            "--packet",
            str(packet),
            "--key",
            str(key),
            "--annotations",
            str(annotations),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(ValueError, match="two independent labels"):
        evaluate_router_script.main()
