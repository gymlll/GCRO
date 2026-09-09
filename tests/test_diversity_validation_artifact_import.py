"""Keep the diversity-sidecar import source repair at one exact insertion."""

from __future__ import annotations

import io
import tarfile
from copy import deepcopy
from types import SimpleNamespace

import pytest

from gcro import diversity_validation_provenance as module
from gcro.io import file_sha256, stable_hash


def _inventory_row(project, name):
    path = project / name
    return {"path": name, "size_bytes": path.stat().st_size, "sha256": file_sha256(path)}


def _archive(path, members):
    with tarfile.open(path, "w:gz") as handle:
        for name, content in members:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            handle.addfile(member, io.BytesIO(content))


@pytest.fixture
def source_case(tmp_path):
    project = tmp_path / "code"
    names = set(module.REQUIRED_FILES) | {
        module.VALIDATOR_PATH,
        "src/gcro/models/user_adapter.py",
        "src/gcro/generation_provenance.py",
        "src/gcro/validation_provenance.py",
        "configs/base.yaml",
    }
    for name in sorted(names):
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# unchanged source {name}\n")
    original = (
        b"def inputs(task):\n"
        + module.SIDECAR_ANCHOR
        + b'            "selection_ids": file_sha256('
        b'_single_argv_value(task, "--selection-ids")),\n'
        + b"        }\n"
        + b'config = {"metric_protocol": "squad_hotpot_explicit_native_abstention_zero_v1"}\n'
    )
    validator = project / module.VALIDATOR_PATH
    validator.write_bytes(original)
    before = [_inventory_row(project, name) for name in sorted(names)]
    members = [(f"code/{name}", (project / name).read_bytes()) for name in sorted(names)]
    archive = tmp_path / "v8_source.tar.gz"
    _archive(archive, members)
    expected = original.replace(
        module.SIDECAR_ANCHOR, module.SIDECAR_ANCHOR + module.SIDECAR_INSERTION, 1
    )
    validator.write_bytes(expected)
    target = [_inventory_row(project, name) for name in sorted(names)]
    source = {
        "project_root": str(project),
        "code_inventory": before,
        "code_inventory_sha256": stable_hash(before),
    }
    return SimpleNamespace(
        project=project,
        validator=validator,
        original=original,
        expected=expected,
        source=source,
        target=target,
        archive=archive,
        members=members,
    )


def _target_bytes(case, content):
    case.validator.write_bytes(content)
    return [
        _inventory_row(case.project, row["path"])
        if row["path"] == module.VALIDATOR_PATH
        else deepcopy(row)
        for row in case.target
    ]


def test_exact_anchored_insertion_is_accepted_without_changing_frozen_archive(source_case):
    c = source_case
    archive_sha = file_sha256(c.archive)
    audit = module.audit_diversity_validation_source(c.source, c.target, c.archive)
    assert audit["changed_files"] == [module.VALIDATOR_PATH]
    assert c.expected.count(module.SIDECAR_INSERTION) == 1
    assert c.expected.replace(module.SIDECAR_INSERTION, b"", 1) == c.original
    assert file_sha256(c.archive) == archive_sha


@pytest.mark.parametrize("mutation", ["same_size_other_byte", "wrong_position", "extra_qa_change"])
def test_validator_file_requires_exact_content_and_insertion_location(source_case, mutation):
    c = source_case
    if mutation == "same_size_other_byte":
        altered = c.expected.replace(b"def inputs", b"def alters", 1)
        assert len(altered) == len(c.expected)
    elif mutation == "wrong_position":
        altered = module.SIDECAR_INSERTION + c.original
        assert len(altered) == len(c.expected)
    else:
        altered = c.expected.replace(
            b"squad_hotpot_explicit_native_abstention_zero_v1", b"squad_hotpot"
        )
    with pytest.raises(ValueError):
        module.audit_diversity_validation_source(c.source, _target_bytes(c, altered), c.archive)


@pytest.mark.parametrize("mutation", ["missing_anchor", "duplicate_anchor", "already_inserted"])
def test_source_must_contain_one_unrepaired_gate2_anchor(source_case, mutation):
    c = source_case
    if mutation == "missing_anchor":
        original = c.original.replace(module.SIDECAR_ANCHOR, b"", 1)
    elif mutation == "duplicate_anchor":
        original = c.original + module.SIDECAR_ANCHOR
    else:
        original = c.expected
    c.validator.write_bytes(original)
    source = deepcopy(c.source)
    source["code_inventory"] = [
        _inventory_row(c.project, row["path"]) if row["path"] == module.VALIDATOR_PATH else row
        for row in source["code_inventory"]
    ]
    source["code_inventory_sha256"] = stable_hash(source["code_inventory"])
    members = [
        (name, original if name == f"code/{module.VALIDATOR_PATH}" else content)
        for name, content in c.members
    ]
    _archive(c.archive, members)
    target = _target_bytes(c, original + module.SIDECAR_INSERTION)
    with pytest.raises(ValueError):
        module.audit_diversity_validation_source(source, target, c.archive)


@pytest.mark.parametrize(
    "name",
    [
        "src/gcro/models/user_adapter.py",
        "src/gcro/generation_provenance.py",
        "src/gcro/validation_provenance.py",
        "configs/base.yaml",
    ],
)
def test_scientific_and_ancestor_validator_files_cannot_change(source_case, name):
    c = source_case
    target = deepcopy(c.target)
    next(row for row in target if row["path"] == name)["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        module.audit_diversity_validation_source(c.source, target, c.archive)


def test_required_ancestor_file_cannot_disappear_from_both_inventories(source_case):
    c = source_case
    source = deepcopy(c.source)
    name = "src/gcro/validation_provenance.py"
    source["code_inventory"] = [row for row in source["code_inventory"] if row["path"] != name]
    source["code_inventory_sha256"] = stable_hash(source["code_inventory"])
    target = [row for row in c.target if row["path"] != name]
    with pytest.raises(ValueError):
        module.audit_diversity_validation_source(source, target, c.archive)


@pytest.mark.parametrize("mutation", ["duplicate", "escape", "wrong_source_digest"])
def test_inventory_cannot_be_duplicated_redirected_or_rehashed_incorrectly(source_case, mutation):
    c = source_case
    source, target = deepcopy(c.source), deepcopy(c.target)
    if mutation == "duplicate":
        target.append(deepcopy(target[0]))
    elif mutation == "escape":
        target.append({"path": "../foreign.py", "size_bytes": 1, "sha256": "0" * 64})
    else:
        source["code_inventory_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        module.audit_diversity_validation_source(source, target, c.archive)


@pytest.mark.parametrize("mutation", ["same_size_forgery", "missing", "duplicate"])
def test_archive_must_preserve_every_frozen_source_member(source_case, mutation):
    c = source_case
    members = list(c.members)
    if mutation == "same_size_forgery":
        name, content = members[0]
        members[0] = (name, bytes([content[0] ^ 1]) + content[1:])
    elif mutation == "missing":
        members = members[1:]
    else:
        members.append(members[0])
    _archive(c.archive, members)
    with pytest.raises((ValueError, KeyError)):
        module.audit_diversity_validation_source(c.source, c.target, c.archive)


def test_unapproved_new_production_file_cannot_hide_among_plumbing(source_case):
    c = source_case
    target = deepcopy(c.target)
    target.append(
        {"path": "src/gcro/candidates/unapproved.py", "size_bytes": 1, "sha256": "0" * 64}
    )
    with pytest.raises(ValueError):
        module.audit_diversity_validation_source(c.source, target, c.archive)
