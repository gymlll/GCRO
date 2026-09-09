"""Independent byte/archive/context gates for the validation-name-only import."""

from __future__ import annotations

import io
import tarfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from gcro import provenance as legacy
from gcro import validation_provenance as module
from gcro.io import file_sha256, stable_hash, write_json, write_json_artifact


def _row(path):
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def _archive(path, members):
    with tarfile.open(path, "w:gz") as handle:
        for name, content in members:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            handle.addfile(member, io.BytesIO(content))


@pytest.fixture
def source_case(tmp_path):
    project = tmp_path / "code"
    names = set(module.REQUIRED_VALIDATION_FILES) | {
        module.VALIDATION_PATH,
        "src/gcro/models/user_adapter.py",
        "configs/base.yaml",
    }
    for name in sorted(names):
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# frozen source {name}\n")
    validator = project / module.VALIDATION_PATH
    original = (
        b"configs = [{" + module.VALIDATION_BEFORE + b"}, {" + module.VALIDATION_BEFORE + b"}]\n"
    )
    validator.write_bytes(original)
    source_rows = [{**_row(project / name), "path": name} for name in sorted(names)]
    archive = tmp_path / "v7.tar.gz"
    members = [(f"code/{name}", (project / name).read_bytes()) for name in sorted(names)]
    _archive(archive, members)
    target_bytes = original.replace(module.VALIDATION_BEFORE, module.VALIDATION_AFTER)
    validator.write_bytes(target_bytes)
    target_rows = [{**_row(project / name), "path": name} for name in sorted(names)]
    source = {
        "project_root": str(project),
        "code_inventory": source_rows,
        "code_inventory_sha256": stable_hash(source_rows),
    }
    return SimpleNamespace(
        project=project,
        source=source,
        target=target_rows,
        archive=archive,
        members=members,
        validator=validator,
        original=original,
        target_bytes=target_bytes,
    )


def test_exact_two_replacements_accept_real_source_and_archive_bytes(source_case):
    c = source_case
    before_archive_sha = file_sha256(c.archive)
    audit = module.audit_validation_source(c.source, c.target, c.archive)
    assert audit["changed_files"] == [module.VALIDATION_PATH]
    assert file_sha256(c.archive) == before_archive_sha
    assert (
        c.validator.read_bytes().replace(module.VALIDATION_AFTER, module.VALIDATION_BEFORE)
        == c.original
    )


@pytest.mark.parametrize("mutation", ["same_size_other_byte", "only_one_replacement"])
def test_target_requires_the_whole_file_to_equal_exactly_two_replacements(source_case, mutation):
    c = source_case
    if mutation == "same_size_other_byte":
        altered = c.target_bytes.replace(b"configs", b"forged_", 1)
        assert len(altered) == len(c.target_bytes)
    else:
        altered = c.original.replace(module.VALIDATION_BEFORE, module.VALIDATION_AFTER, 1)
    c.validator.write_bytes(altered)
    target = deepcopy(c.target)
    target[target.index(next(row for row in target if row["path"] == module.VALIDATION_PATH))] = {
        **_row(c.validator),
        "path": module.VALIDATION_PATH,
    }
    with pytest.raises(ValueError):
        module.audit_validation_source(c.source, target, c.archive)


@pytest.mark.parametrize("name", ["src/gcro/models/user_adapter.py", "configs/base.yaml"])
def test_any_additional_scientific_source_change_is_rejected(source_case, name):
    c = source_case
    target = deepcopy(c.target)
    next(row for row in target if row["path"] == name)["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        module.audit_validation_source(c.source, target, c.archive)


@pytest.mark.parametrize("mutation", ["delete", "escape", "duplicate", "wrong_source_digest"])
def test_source_inventory_cannot_omit_or_redirect_files(source_case, mutation):
    c = source_case
    source, target = deepcopy(c.source), deepcopy(c.target)
    if mutation == "delete":
        target = [row for row in target if row["path"] != "src/gcro/models/user_adapter.py"]
    elif mutation == "escape":
        target.append({"path": "../outside.py", "sha256": "0" * 64, "size_bytes": 1})
    elif mutation == "duplicate":
        target.append(deepcopy(target[0]))
    else:
        source["code_inventory_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        module.audit_validation_source(source, target, c.archive)


@pytest.mark.parametrize("mutation", ["same_size_forgery", "missing_member", "duplicate_member"])
def test_bound_source_archive_members_must_match_the_frozen_inventory(source_case, mutation):
    c = source_case
    members = list(c.members)
    if mutation == "same_size_forgery":
        name, content = members[0]
        members[0] = (name, bytes([content[0] ^ 1]) + content[1:])
    elif mutation == "missing_member":
        members = members[1:]
    else:
        members.append(members[0])
    _archive(c.archive, members)
    with pytest.raises((ValueError, KeyError)):
        module.audit_validation_source(c.source, c.target, c.archive)


@pytest.fixture
def files_case(tmp_path):
    root = tmp_path / "campaign"
    inherited = root / "artifacts/candidates/complete.json"
    downstream = root / "results/gates/qa.json"
    write_json_artifact(
        inherited, {"original_candidate": "unchanged"}, stage="generate_candidates", config={}
    )
    write_json_artifact(
        downstream, {"original_qa": "unchanged"}, stage="evaluate_predictions", config={}
    )
    rows = legacy.artifact_file_inventory(root)
    ancestor = {
        "campaign_root": str(root),
        "artifact_files": [
            row for row in rows if Path(row["path"]).is_relative_to(root / "artifacts")
        ],
    }
    backup = tmp_path / "preserved_v7.tar.gz"
    _archive(
        backup,
        [
            (Path(row["path"]).relative_to(root).as_posix(), Path(row["path"]).read_bytes())
            for row in rows
        ],
    )
    proof = {
        "campaign_root": str(root),
        "artifact_files": rows,
        "artifact_inventory_sha256": stable_hash(rows),
        "preserved_artifact_backup": _row(backup),
    }
    return SimpleNamespace(
        root=root,
        inherited=inherited,
        downstream=downstream,
        backup=backup,
        proof=proof,
        ancestor=ancestor,
    )


def test_exact_completed_file_inventory_and_backup_preserve_ancestor_bytes(files_case):
    c = files_case
    original = deepcopy(c.proof["artifact_files"])
    module._validate_files(c.proof, c.ancestor, require_exact_inventory=True)
    assert legacy.artifact_file_inventory(c.root) == original


def test_extra_existing_files_are_rejected_only_at_initial_exact_boundary(files_case):
    c = files_case
    write_json(c.root / "results/new_after_freeze.json", {})
    module._validate_files(c.proof, c.ancestor, require_exact_inventory=False)
    with pytest.raises(ValueError):
        module._validate_files(c.proof, c.ancestor, require_exact_inventory=True)


@pytest.mark.parametrize("mutation", ["missing", "changed", "duplicate_inventory", "out_of_root"])
def test_completed_artifact_closure_cannot_be_missing_changed_duplicated_or_redirected(
    files_case, mutation
):
    c = files_case
    if mutation == "missing":
        c.downstream.unlink()
    elif mutation == "changed":
        c.downstream.write_text("changed")
    elif mutation == "duplicate_inventory":
        c.proof["artifact_files"].append(deepcopy(c.proof["artifact_files"][0]))
    else:
        outside = c.root.parent / "foreign.json"
        write_json(outside, {})
        c.proof["artifact_files"].append(_row(outside))
    c.proof["artifact_inventory_sha256"] = stable_hash(c.proof["artifact_files"])
    with pytest.raises((ValueError, FileNotFoundError)):
        module._validate_files(c.proof, c.ancestor, require_exact_inventory=False)


def test_ancestor_files_cannot_be_dropped_even_with_recomputed_inventory_hash(files_case):
    c = files_case
    c.proof["artifact_files"] = [
        row for row in c.proof["artifact_files"] if row not in c.ancestor["artifact_files"]
    ]
    c.proof["artifact_inventory_sha256"] = stable_hash(c.proof["artifact_files"])
    with pytest.raises(ValueError):
        module._validate_files(c.proof, c.ancestor, require_exact_inventory=False)


def test_backup_content_is_checked_even_when_its_outer_sha_is_rebound(files_case):
    c = files_case
    members = [
        (Path(row["path"]).relative_to(c.root).as_posix(), Path(row["path"]).read_bytes())
        for row in c.proof["artifact_files"]
    ]
    name, content = members[0]
    members[0] = (name, content + b"forged")
    _archive(c.backup, members)
    c.proof["preserved_artifact_backup"] = _row(c.backup)
    with pytest.raises(ValueError):
        module._validate_files(c.proof, c.ancestor, require_exact_inventory=False)


@pytest.fixture
def scientific_case():
    source = {
        "configuration": {"seed": 42, "temperature": 0},
        "model_transport_environment": {
            "GCRO_MODEL_TIMEOUT_SECONDS": {"effective_value": "600", "is_set": False},
            "GCRO_MODEL_JOURNAL_ROOT": {"effective_value": "/old/journal", "is_set": True},
        },
        "code_inventory": [{"path": "source.py", "sha256": "old"}],
    }
    target = [{"path": "source.py", "sha256": "new"}]
    source["code_inventory_sha256"] = stable_hash(source["code_inventory"])
    proof = {
        "scientific_input_identity_sha256": stable_hash(legacy.scientific_input_identity(source)),
        "source_journal_environment": deepcopy(
            source["model_transport_environment"]["GCRO_MODEL_JOURNAL_ROOT"]
        ),
        "target_journal_environment": {"effective_value": "/new/journal", "is_set": True},
        "target_code_inventory": target,
        "target_code_inventory_sha256": stable_hash(target),
    }
    snapshot = deepcopy(source)
    snapshot.update(code_inventory=target, code_inventory_sha256=stable_hash(target))
    snapshot["model_transport_environment"]["GCRO_MODEL_JOURNAL_ROOT"] = deepcopy(
        proof["target_journal_environment"]
    )
    return source, proof, snapshot


def test_only_journal_location_can_change_without_changing_scientific_identity(scientific_case):
    source, proof, snapshot = scientific_case
    module._validate_scientific_context(proof, source, snapshot)


@pytest.mark.parametrize(
    "mutation",
    [
        "config",
        "timeout",
        "journal_override_flag",
        "snapshot_code",
        "source_config",
        "proof_journal_flag",
    ],
)
def test_model_configuration_timeout_and_snapshot_identity_cannot_drift(scientific_case, mutation):
    source, proof, snapshot = scientific_case
    if mutation == "config":
        snapshot["configuration"]["seed"] = 43
    elif mutation == "timeout":
        snapshot["model_transport_environment"]["GCRO_MODEL_TIMEOUT_SECONDS"]["effective_value"] = (
            "1200"
        )
    elif mutation == "journal_override_flag":
        snapshot["model_transport_environment"]["GCRO_MODEL_JOURNAL_ROOT"]["is_set"] = False
    elif mutation == "snapshot_code":
        snapshot["code_inventory"] = [{"path": "other.py", "sha256": "different"}]
    elif mutation == "source_config":
        source["configuration"]["seed"] = 43
    else:
        proof["target_journal_environment"]["is_set"] = False
    with pytest.raises(ValueError):
        module._validate_scientific_context(proof, source, snapshot)
