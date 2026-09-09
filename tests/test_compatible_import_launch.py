from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import gcro.provenance as provenance
import scripts.build_experiment_report as report_module
import scripts.run_complete_campaign as supervisor_module
from gcro.io import file_sha256, read_json, write_json, write_json_artifact


def _args(root: Path):
    official = root / "environment" / "official.json"
    write_json(official, {})
    snapshot = root / "evidence" / "snapshot.json"
    write_json_artifact(
        snapshot,
        {"official_baseline_runtime": {"adapter_config_sha256": file_sha256(official)}},
        stage="snapshot_campaign_inputs",
        config={},
    )
    return SimpleNamespace(
        snapshot=snapshot, official_config=official, resume=False, model_annotations=False,
        env_file=root / "secret.env",
    )


def _initialize(root, args):
    supervisor = supervisor_module.Supervisor(args, root=root)
    supervisor.state_root.mkdir(parents=True, exist_ok=True)
    supervisor._initialize()
    return supervisor


def _mount(root, args, monkeypatch, *, old_state=None):
    proof_path = root / "evidence" / "import.json"
    old_identity = old_state["identity"] if old_state else {}
    proof = {
        "campaign_root": str(root.resolve()),
        "source_snapshot_path": str(root / "evidence" / "old.json"),
        "source_snapshot_sha256": old_identity.get("snapshot_sha256", "old-snapshot"),
        "source_snapshot_manifest_sha256": old_identity.get("snapshot_manifest_sha256", "old-m"),
        "source_archive_path": str(root / "evidence" / "old.tar.gz"),
        "source_archive_sha256": "archive-hash",
        "parser_equivalence_path": str(root / "evidence" / "parser-audit.json"),
        "parser_equivalence_sha256": "audit-hash",
        "parser_equivalence_manifest_sha256": "audit-manifest-hash",
        "artifact_files": provenance.artifact_file_inventory(root),
    }
    write_json_artifact(proof_path, proof, stage="audit_compatible_artifact_import", config={})
    snapshot = read_json(args.snapshot)
    snapshot["compatible_artifact_import"] = {
        "path": str(proof_path),
        "sha256": file_sha256(proof_path),
        "manifest_sha256": file_sha256(proof_path.with_suffix(".json.manifest.json")),
    }
    args.snapshot = root / "evidence" / "new-snapshot.json"
    write_json_artifact(args.snapshot, snapshot, stage="snapshot_campaign_inputs", config={})
    calls = []

    def validate(path, snapshot=None, require_exact_inventory=False):
        calls.append(require_exact_inventory)
        assert Path(path) == proof_path
        assert snapshot["compatible_artifact_import"]["sha256"] == file_sha256(proof_path)
        if require_exact_inventory:
            if provenance.artifact_file_inventory(root) != proof["artifact_files"]:
                raise ValueError("exact inventory mismatch")
        return proof

    monkeypatch.setattr(provenance, "validate_compatible_import", validate)
    return proof, calls


def test_failed_freeze_import_requires_exact_inventory_then_same_freeze_resume_does_not(
    tmp_path, monkeypatch,
):
    args = _args(tmp_path)
    old = _initialize(tmp_path, args)
    old._publish("fixture_failed", status="failed")
    write_json(tmp_path / "artifacts" / "old.json", {"old": True})
    proof, calls = _mount(tmp_path, args, monkeypatch, old_state=old.state)
    args.resume = True
    imported = _initialize(tmp_path, args)
    assert calls == [True]
    assert imported.state["previous_attempt_id"] == old.attempt_id
    assert imported.state["compatible_artifact_import"]["source_snapshot_sha256"] == (
        proof["source_snapshot_sha256"]
    )
    assert imported.state["compatible_artifact_import"]["records_regenerated"] is False
    write_json(tmp_path / "artifacts" / "new.json", {"new_freeze": True})
    resumed = _initialize(tmp_path, args)
    assert calls == [True, False]
    assert resumed.state["identity"] == imported.state["identity"]


@pytest.mark.parametrize("change", ["no_resume", "running", "complete", "policy", "source"])
def test_import_does_not_relax_other_supervisor_identity_rules(tmp_path, monkeypatch, change):
    args = _args(tmp_path)
    old = _initialize(tmp_path, args)
    old._publish("fixture_failed", status="failed")
    proof, _ = _mount(tmp_path, args, monkeypatch, old_state=old.state)
    args.resume = change != "no_resume"
    if change in {"running", "complete"}:
        old._publish("fixture_status", status=change)
    elif change == "policy":
        args.model_annotations = True
    elif change == "source":
        proof["source_snapshot_sha256"] = "unrelated-freeze"
    with pytest.raises(ValueError, match="different freeze or policy"):
        _initialize(tmp_path, args)
    assert read_json(old.state_root / "state.json")["attempt_id"] == old.attempt_id


@pytest.mark.parametrize("resume", [False, True])
def test_missing_head_with_existing_artifact_requires_explicit_import(tmp_path, resume):
    args = _args(tmp_path)
    args.resume = resume
    write_json(tmp_path / "runs" / "checkpoint.json", {"complete": True})
    with pytest.raises(ValueError, match="without a supervisor head"):
        _initialize(tmp_path, args)


def test_import_without_head_checks_exact_inventory_and_rejects_unlisted_files(
    tmp_path, monkeypatch,
):
    args = _args(tmp_path)
    args.resume = True
    write_json(tmp_path / "artifacts" / "old.json", {})
    _, calls = _mount(tmp_path, args, monkeypatch)
    write_json(tmp_path / "audits" / "foreign.json", {})
    with pytest.raises(ValueError, match="exact inventory mismatch"):
        _initialize(tmp_path, args)
    assert calls == [True]
    assert not (tmp_path / "evidence" / "supervisor" / "state.json").exists()


def test_import_without_head_can_start_only_with_exact_proof(tmp_path, monkeypatch):
    args = _args(tmp_path)
    args.resume = True
    write_json(tmp_path / "artifacts" / "old.json", {})
    _, calls = _mount(tmp_path, args, monkeypatch)
    supervisor = _initialize(tmp_path, args)
    assert calls == [True]
    assert supervisor.state["compatible_artifact_import"]["initial_exact_inventory_checked"]


def test_supervisor_rejects_import_proof_for_another_campaign_root(tmp_path, monkeypatch):
    args = _args(tmp_path)
    proof, _ = _mount(tmp_path, args, monkeypatch)
    proof["campaign_root"] = str(tmp_path / "another-campaign")
    with pytest.raises(ValueError, match="different campaign root"):
        _initialize(tmp_path, args)


def test_report_discloses_import_source_and_never_claims_regeneration(tmp_path, monkeypatch):
    args = _args(tmp_path)
    old = _initialize(tmp_path, args)
    old._publish("fixture_failed", status="failed")
    proof, calls = _mount(tmp_path, args, monkeypatch, old_state=old.state)
    args.resume = True
    _initialize(tmp_path, args)
    report = report_module.build_report(tmp_path, [], [])
    imported = report["compatible_artifact_import"]
    assert calls == [True, False]
    assert imported["source_snapshot_sha256"] == proof["source_snapshot_sha256"]
    assert imported["parser_equivalence_sha256"] == proof["parser_equivalence_sha256"]
    assert imported["records_regenerated"] is False
    markdown = report_module.render_markdown(report)
    assert "没有在新版本中重新生成" in markdown
    assert imported["path"] in markdown
    assert imported["source_snapshot_sha256"] in markdown
    assert imported["sha256"] in markdown
