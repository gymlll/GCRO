"""The validator-name repair cannot bypass a failed head or hide imported QA."""

from __future__ import annotations

import pytest
from test_complete_campaign import _args, _fake_process

import gcro.artifact_imports as dispatcher
import scripts.run_complete_campaign as supervisor_module
from gcro.generation_provenance import _row
from gcro.io import read_json, write_json, write_json_artifact
from gcro.validation_provenance import VALIDATION_PROTOCOL
from scripts.build_experiment_report import render_markdown


@pytest.mark.parametrize(
    "mode",
    [
        "matching_failed_head", "wrong_failed_head", "wrong_source_snapshot",
        "restored_no_head", "restored_different_policy", "no_resume",
    ],
)
def test_validation_import_requires_exact_failed_head_and_source_policy(
    tmp_path, monkeypatch, mode
):
    args = _args(tmp_path)
    first = supervisor_module.Supervisor(args, root=tmp_path)
    _fake_process(monkeypatch, first, fail_at="standard_C")
    with pytest.raises(RuntimeError):
        first.execute()
    previous = read_json(first.state_root / "state.json")
    proof = {
        "protocol": VALIDATION_PROTOCOL,
        "campaign_root": str(tmp_path),
        "source_snapshot_path": str(args.snapshot),
        "source_snapshot_sha256": previous["identity"]["snapshot_sha256"],
        "source_snapshot_manifest_sha256": previous["identity"]["snapshot_manifest_sha256"],
        "source_failed_state": _row(first.attempt_root / "state.json"),
        "artifact_files": [],
    }
    snapshot = read_json(args.snapshot)
    snapshot["new_freeze"] = "v8"
    snapshot["compatible_artifact_import"] = {"path": str(tmp_path / "proof.json")}
    write_json_artifact(args.snapshot, snapshot, stage="snapshot_campaign_inputs", config={})
    exact_checks = []

    def validate(path, snapshot=None, require_exact_inventory=False):
        exact_checks.append(require_exact_inventory)
        return proof

    monkeypatch.setattr(dispatcher, "validate_artifact_import", validate)
    args.resume = mode != "no_resume"
    if mode == "wrong_failed_head":
        previous["unrelated_head"] = True
        write_json(first.state_root / "state.json", previous)
    elif mode == "wrong_source_snapshot":
        proof["source_snapshot_sha256"] = "0" * 64
    elif mode.startswith("restored"):
        (first.state_root / "state.json").unlink()
        write_json(tmp_path / "artifacts/restored.json", {})
        if mode == "restored_different_policy":
            args.model_annotations = True
    second = supervisor_module.Supervisor(args, root=tmp_path)
    if mode in {"matching_failed_head", "restored_no_head"}:
        second._initialize()
        assert second.state["compatible_artifact_import"]["initial_exact_inventory_checked"]
        assert second.state["compatible_artifact_import"]["records_regenerated"] is False
    else:
        with pytest.raises(ValueError, match="failed attempt|source run policy"):
            second._initialize()
    assert exact_checks == [True]


def test_validation_import_report_preserves_completed_weights_and_qa(tmp_path):
    from scripts.build_experiment_report import build_report

    report = build_report(tmp_path, [], [])
    report["compatible_artifact_import"] = {
        "protocol": VALIDATION_PROTOCOL,
        "validation_only_import": True,
        "candidate_artifacts_imported": True,
        "imported_file_count": 12,
        "source_snapshot_path": "/evidence/v7.json",
        "source_snapshot_sha256": "source-hash",
        "path": "/evidence/proof.json",
        "sha256": "proof-hash",
        "source_failed_state": {"path": "/evidence/failed.json", "sha256": "failed-hash"},
        "preserved_artifact_backup": {"path": "/archive/v7.tar.gz", "sha256": "backup-hash"},
        "ancestor_import_chain": [{"path": "/evidence/v6-v7.json", "sha256": "ancestor-hash"}],
    }
    markdown = render_markdown(report)
    assert "全局调参、Gate1、Gate2 基线及问答评分" in markdown
    assert "没有为修复验收名称而重跑生成、调参或改写评分" in markdown
    assert "未导入旧调参权重、Gate 或下游结果" not in markdown
    assert "launch_v6" in markdown and "launch_v7" in markdown and "launch_v8" in markdown
    assert "ancestor-hash" in markdown and "backup-hash" in markdown
