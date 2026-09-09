from __future__ import annotations

import io
import tarfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_compatible_import_proof import (
    _publish_proof as _publish_legacy,
)
from test_compatible_import_proof import _publish_replay
from test_compatible_import_proof import (
    import_case as legacy_import_case,  # noqa: F401
)

from gcro import provenance as legacy
from gcro.io import file_sha256, stable_hash, write_json, write_json_artifact
from gcro.upstream_provenance import (
    REQUIRED_UPSTREAM_FILES,
    UPSTREAM_PROTOCOL,
    UPSTREAM_STAGE,
    audit_upstream_source,
    build_upstream_import,
    validate_artifact_import,
    validate_historical_legacy_import,
    validate_upstream_import,
)
from scripts.build_experiment_report import build_report, render_markdown


def _row(project, name):
    path = project / name
    return {"path": name, "size_bytes": path.stat().st_size, "sha256": file_sha256(path)}


def _publish(case):
    write_json_artifact(
        case.proof_path, case.proof, stage=UPSTREAM_STAGE,
        config={"protocol": UPSTREAM_PROTOCOL},
    )
    case.target["compatible_artifact_import"] = {
        "path": str(case.proof_path), "sha256": file_sha256(case.proof_path),
        "manifest_sha256": file_sha256(case.proof_path.with_suffix(".json.manifest.json")),
    }


@pytest.fixture
def upstream_case(legacy_import_case):  # noqa: F811
    old = legacy_import_case
    root = old.root
    project = root.parent / "project"
    names = set(REQUIRED_UPSTREAM_FILES) | {"src/gcro/candidates/generation.py"}
    for name in names:
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(f"# old frozen source: {name}\n")
    source_inventory = [_row(project, name) for name in sorted(names)]
    old.target["code_inventory"] = source_inventory
    old.target["code_inventory_sha256"] = stable_hash(source_inventory)
    old.proof["target_code_inventory_sha256"] = stable_hash(source_inventory)
    old.source["project_root"] = str(project)
    old.target["project_root"] = str(project)
    write_json_artifact(old.source_path, old.source, stage="snapshot_campaign_inputs", config={})
    old.proof["source_snapshot_sha256"] = file_sha256(old.source_path)
    old.proof["source_snapshot_manifest_sha256"] = file_sha256(
        old.source_path.with_suffix(".json.manifest.json")
    )
    old.proof["scientific_input_identity_sha256"] = stable_hash(
        legacy.scientific_input_identity(old.source)
    )
    old.replay["source_snapshot_sha256"] = file_sha256(old.source_path)
    candidate_source = project / "src/gcro/candidates/generation.py"
    old.replay["input_files"].append({
        "path": str(candidate_source), "size_bytes": candidate_source.stat().st_size,
        "sha256": file_sha256(candidate_source),
    })
    _publish_replay(old)
    _publish_legacy(old)
    source_path = root.parent / "v5.json"
    write_json_artifact(source_path, old.target, stage="snapshot_campaign_inputs", config={})
    source_archive = root.parent / "v5.tar.gz"
    with tarfile.open(source_archive, "w:gz") as handle:
        for name in sorted(names):
            content = (project / name).read_bytes()
            member = tarfile.TarInfo(f"code/{name}")
            member.size = len(content)
            handle.addfile(member, io.BytesIO(content))
    (project / "src/gcro/candidates/generation.py").write_text("# candidate format changed\n")
    target_inventory = [_row(project, name) for name in sorted(names)]
    target = deepcopy(old.target)
    target["code_inventory"] = target_inventory
    target["code_inventory_sha256"] = stable_hash(target_inventory)
    target_journal = target["model_transport_environment"]["GCRO_MODEL_JOURNAL_ROOT"]
    target_journal["effective_value"] = str(root.parent / "v6-journal")
    proof = build_upstream_import(
        source_path, source_archive, root, target_inventory, target_journal,
    )
    case = SimpleNamespace(
        root=root, project=project, source_path=source_path, source_archive=source_archive,
        proof=proof, proof_path=root.parent / "v6-import.json", target=target, legacy=old,
    )
    _publish(case)
    return case


def test_upstream_import_keeps_legacy_chain_and_allows_new_candidate_only_after_initial_check(
    upstream_case,
):
    case = upstream_case
    proof = validate_artifact_import(case.proof_path, case.target, True)
    assert proof["ancestor_import"]["sha256"] == file_sha256(case.legacy.proof_path)
    assert proof["candidate_artifacts_imported"] is False
    write_json(case.root / "artifacts/candidates/new.json", {"under_new_freeze": True})
    validate_artifact_import(case.proof_path, case.target, False)
    with pytest.raises(ValueError, match="Non-upstream"):
        validate_artifact_import(case.proof_path, case.target, True)


@pytest.mark.parametrize("prefix", ["artifacts/candidates", "artifacts/scoring", "runs", "results"])
def test_preexisting_candidate_and_downstream_products_cannot_enter_import(upstream_case, prefix):
    case = upstream_case
    write_json(case.root / prefix / "old.json", {"old": True})
    with pytest.raises(ValueError, match="Non-upstream"):
        build_upstream_import(
            case.source_path, case.source_archive, case.root,
            case.target["code_inventory"], case.proof["target_journal_environment"],
        )


@pytest.mark.parametrize("name", [
    "src/gcro/kg/extraction.py", "src/gcro/models/user_adapter.py", "configs/base.yaml",
])
def test_any_upstream_source_byte_change_rejects_import(upstream_case, name):
    case = upstream_case
    inventory = deepcopy(case.target["code_inventory"])
    next(row for row in inventory if row["path"] == name)["sha256"] = "changed"
    with pytest.raises(ValueError, match="outside upstream import allowlist"):
        audit_upstream_source(case.legacy.target, inventory, case.source_archive)


def test_nested_proof_bytes_remain_mandatory(upstream_case):
    case = upstream_case
    case.legacy.proof_path.write_text("{}")
    with pytest.raises((ValueError, RuntimeError)):
        validate_upstream_import(case.proof_path, case.target)


def test_inherited_file_cannot_be_dropped_even_with_recomputed_inventory_hash(upstream_case):
    case = upstream_case
    case.proof["artifact_files"] = case.proof["artifact_files"][:-1]
    case.proof["artifact_inventory_sha256"] = stable_hash(case.proof["artifact_files"])
    _publish(case)
    with pytest.raises(ValueError, match="Ancestor imported artifact"):
        validate_upstream_import(case.proof_path, case.target)


def test_changed_imported_file_stops_later_phase_verification(upstream_case):
    case = upstream_case
    Path(case.proof["artifact_files"][0]["path"]).write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        validate_upstream_import(case.proof_path, case.target, False)


def test_target_scientific_config_change_is_rejected(upstream_case):
    case = upstream_case
    case.target["configuration"]["max_output_tokens"] = 16384
    with pytest.raises(ValueError, match="scientific inputs"):
        validate_upstream_import(case.proof_path, case.target)


def test_target_mount_digest_cannot_be_substituted(upstream_case):
    case = upstream_case
    case.target["compatible_artifact_import"]["sha256"] = "unrelated-proof"
    with pytest.raises(ValueError, match="attachment"):
        validate_upstream_import(case.proof_path, case.target)


def test_upstream_report_discloses_two_links_and_candidate_restart(upstream_case):
    case = upstream_case
    target_path = case.root / "evidence" / "v6.json"
    write_json_artifact(target_path, case.target, stage="snapshot_campaign_inputs", config={})
    write_json(case.root / "evidence/supervisor/state.json", {
        "snapshot": str(target_path),
        "identity": {
            "snapshot_sha256": file_sha256(target_path),
            "snapshot_manifest_sha256": file_sha256(target_path.with_suffix(".json.manifest.json")),
        },
    })
    report = build_report(case.root, [], [])
    mounted = report["compatible_artifact_import"]
    assert mounted["ancestor_import"]["sha256"] == file_sha256(case.legacy.proof_path)
    markdown = render_markdown(report)
    assert "旧候选全部归档重跑" in markdown
    assert "不依据图事实限制 token 或答案" in markdown
    assert "嵌套来源证明" in markdown


def test_historical_validation_does_not_relax_normal_legacy_checks_or_patch_globals(upstream_case):
    case = upstream_case
    original_validator = legacy.validate_compatible_import
    original_sha = legacy.file_sha256
    original_verify = legacy._verify_file
    with pytest.raises(ValueError, match="changed"):
        original_validator(case.legacy.proof_path, snapshot=case.legacy.target)
    _, view = validate_historical_legacy_import(case.legacy.target, case.source_archive)
    assert view["historical_source_file_count"] == 1
    assert view["current_source_bytes_claimed_unchanged"] is False
    assert legacy.validate_compatible_import is original_validator
    assert legacy.file_sha256 is original_sha
    assert legacy._verify_file is original_verify


def test_historical_source_archive_bytes_cannot_be_replaced(upstream_case):
    case = upstream_case
    with tarfile.open(case.source_archive, "w:gz") as handle:
        name = "src/gcro/candidates/generation.py"
        content = b"forged historical source"
        member = tarfile.TarInfo(f"code/{name}")
        member.size = len(content)
        handle.addfile(member, io.BytesIO(content))
    with pytest.raises(ValueError, match="archive bytes"):
        validate_historical_legacy_import(case.legacy.target, case.source_archive)


def test_wrong_replay_source_sha_cannot_be_hidden_by_historical_view(upstream_case):
    case = upstream_case
    case.legacy.replay["input_files"][-1]["sha256"] = "forged-row-hash"
    _publish_replay(case.legacy)
    _publish_legacy(case.legacy)
    with pytest.raises(ValueError, match="frozen inventory"):
        validate_historical_legacy_import(case.legacy.target, case.source_archive)


def test_non_source_evidence_is_never_satisfied_by_archive_bytes(upstream_case):
    case = upstream_case
    artifact_row = case.legacy.replay["input_files"][0]
    Path(artifact_row["path"]).write_text("changed physical evidence")
    with pytest.raises(ValueError, match="changed"):
        validate_historical_legacy_import(case.legacy.target, case.source_archive)


def test_unlisted_source_path_cannot_enter_historical_view(upstream_case):
    case = upstream_case
    case.legacy.replay["input_files"].append({
        "path": str(case.project / "src/not-in-freeze.py"),
        "sha256": "pretend-source", "size_bytes": 3,
    })
    _publish_replay(case.legacy)
    _publish_legacy(case.legacy)
    with pytest.raises(ValueError, match="frozen inventory"):
        validate_historical_legacy_import(case.legacy.target, case.source_archive)
