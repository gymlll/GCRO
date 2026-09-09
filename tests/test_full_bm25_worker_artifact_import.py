"""Narrow native-number source, boundary and identity gates use real files/SHA."""

from __future__ import annotations

import io
import tarfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from gcro import full_bm25_worker_provenance as module
from gcro.io import file_sha256, stable_hash, write_json, write_jsonl


def inventory(project, names):
    return [
        {
            "path": name,
            "size_bytes": (project / name).stat().st_size,
            "sha256": file_sha256(project / name),
        }
        for name in sorted(names)
    ]


def archive(path, members):
    with tarfile.open(path, "w:gz") as handle:
        for name, value in members:
            info = tarfile.TarInfo(name)
            info.size = len(value)
            handle.addfile(info, io.BytesIO(value))


@pytest.fixture
def source_case(tmp_path):
    project = tmp_path / "code"
    names = set(module.REQUIRED_FILES) | {module.DISPATCH_PATH}
    for name in names:
        p = project / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# preserved scientific source {name}\n")
    old = (
        b"def parse_short_answer_json(raw):\n    try:\n"
        + module.WORKER_BEFORE
        + b"    except ValueError:\n        raise\n"
    )
    runtime = project / module.DISPATCH_PATH
    runtime.write_bytes(old)
    before = inventory(project, names)
    members = [(f"code/{name}", (project / name).read_bytes()) for name in sorted(names)]
    tar = tmp_path / "source.tar.gz"
    archive(tar, members)
    new = old.replace(module.WORKER_BEFORE, module.WORKER_AFTER, 1)
    runtime.write_bytes(new)
    return SimpleNamespace(
        project=project,
        names=names,
        old=old,
        new=new,
        runtime=runtime,
        source={
            "project_root": str(project),
            "code_inventory": before,
            "code_inventory_sha256": stable_hash(before),
        },
        target=inventory(project, names),
        archive=tar,
        members=members,
    )


def test_exact_numeric_lexeme_change_preserves_archived_bytes(source_case):
    c = source_case
    sha = file_sha256(c.archive)
    out = module.audit_full_bm25_worker_source(c.source, c.target, c.archive)
    assert out["changed_files"] == [module.DISPATCH_PATH]
    assert out["previous_published_outputs_equivalent"] is True
    assert out["generation_scoring_QA_and_retrieval_algorithms_changed"] is False
    assert c.new.replace(module.WORKER_AFTER, module.WORKER_BEFORE, 1) == c.old
    assert file_sha256(c.archive) == sha


@pytest.mark.parametrize(
    "change", ["another_byte", "cast_float", "second_change", "wrong_location"]
)
def test_entire_runtime_must_equal_the_single_exact_replacement(source_case, change):
    c = source_case
    value = {
        "another_byte": c.new.replace(b"ValueError", b"ValueErr0r"),
        "cast_float": c.new.replace(b"else 1", b"else 2"),
        "second_change": c.new + b"changed_budget=512\n",
        "wrong_location": module.WORKER_AFTER + c.old,
    }[change]
    c.runtime.write_bytes(value)
    with pytest.raises(ValueError):
        module.audit_full_bm25_worker_source(c.source, inventory(c.project, c.names), c.archive)


@pytest.mark.parametrize(
    "name",
    [
        "src/gcro/models/user_adapter.py",
        "src/gcro/validation_provenance.py",
        "src/gcro/diversity_validation_provenance.py",
        "scripts/run_baselines.py",
        "scripts/run_campaign.py",
        "configs/base.yaml",
        "scripts/evaluate_predictions.py",
    ],
)
def test_scientific_and_ancestor_dependencies_remain_byte_fixed(source_case, name):
    c = source_case
    target = deepcopy(c.target)
    row = next(r for r in target if r["path"] == name)
    row["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        module.audit_full_bm25_worker_source(c.source, target, c.archive)


@pytest.mark.parametrize("kind", ["absent", "duplicate", "already_changed"])
def test_source_requires_exactly_one_original_line(source_case, kind):
    c = source_case
    old = {
        "absent": c.old.replace(module.WORKER_BEFORE, b""),
        "duplicate": c.old + module.WORKER_BEFORE,
        "already_changed": c.new,
    }[kind]
    c.runtime.write_bytes(old)
    source = deepcopy(c.source)
    source["code_inventory"] = inventory(c.project, c.names)
    source["code_inventory_sha256"] = stable_hash(source["code_inventory"])
    archive(
        c.archive,
        [
            (name, old if name == f"code/{module.DISPATCH_PATH}" else value)
            for name, value in c.members
        ],
    )
    with pytest.raises(ValueError):
        module.audit_full_bm25_worker_source(source, c.target, c.archive)


@pytest.mark.parametrize("kind", ["same_size_byte", "missing", "duplicate"])
def test_frozen_archive_is_a_real_complete_source_closure(source_case, kind):
    c = source_case
    members = list(c.members)
    if kind == "same_size_byte":
        name, data = members[0]
        members[0] = (name, bytes([data[0] ^ 1]) + data[1:])
    elif kind == "missing":
        members.pop(0)
    else:
        members.append(members[0])
    archive(c.archive, members)
    with pytest.raises((ValueError, KeyError)):
        module.audit_full_bm25_worker_source(c.source, c.target, c.archive)


@pytest.mark.parametrize(
    "kind", ["missing_ancestor", "unapproved_file", "duplicate", "escape", "wrong_digest"]
)
def test_inventory_boundaries_cannot_hide_more_source_changes(source_case, kind):
    c = source_case
    source = deepcopy(c.source)
    target = deepcopy(c.target)
    if kind == "missing_ancestor":
        name = "src/gcro/diversity_validation_provenance.py"
        source["code_inventory"] = [r for r in source["code_inventory"] if r["path"] != name]
        source["code_inventory_sha256"] = stable_hash(source["code_inventory"])
        target = [r for r in target if r["path"] != name]
    elif kind == "unapproved_file":
        target.append({"path": "src/gcro/new_model.py", "size_bytes": 1, "sha256": "0" * 64})
    elif kind == "duplicate":
        target.append(deepcopy(target[0]))
    elif kind == "escape":
        target.append({"path": "../elsewhere", "size_bytes": 1, "sha256": "0" * 64})
    else:
        source["code_inventory_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        module.audit_full_bm25_worker_source(source, target, c.archive)


@pytest.fixture
def failed_state_case(tmp_path):
    root = tmp_path / "campaign"
    state_path = root / "evidence/supervisor/attempts/source-attempt/state.json"
    state = {
        "attempt_id": "source-attempt",
        "status": "failed",
        "active_phase": "full_D",
        "error": "Stopped at full_D: child exited 1",
        "error_type": "RuntimeError",
        "return_code": 0,
        "snapshot": str(root / "freeze.json"),
        "identity": {"snapshot_sha256": "a" * 64, "snapshot_manifest_sha256": "b" * 64},
    }
    write_json(state_path, state)
    proof = {
        "campaign_root": str(root),
        "source_failed_state": module.generation._row(state_path),
        "source_snapshot_path": state["snapshot"],
        "source_snapshot_sha256": "a" * 64,
        "source_snapshot_manifest_sha256": "b" * 64,
    }
    return proof, state_path, state


def test_real_failed_state_preserves_stale_previous_child_zero(failed_state_case):
    proof, path, state = failed_state_case
    before = path.read_bytes()
    assert module._validate_failed_state(proof) == (path, state)
    assert path.read_bytes() == before
    assert state["return_code"] == 0  # Not used to prove success or failure.


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "completed"),
        ("active_phase", "standard_C"),
        ("error", "Stopped at full_D: child exited 2"),
        ("snapshot", "/other/freeze.json"),
    ],
)
def test_failed_boundary_identity_is_not_inferred_from_return_code(failed_state_case, field, value):
    proof, path, state = failed_state_case
    state[field] = value
    write_json(path, state)
    proof["source_failed_state"] = module.generation._row(path)
    with pytest.raises(ValueError, match="failed full_D"):
        module._validate_failed_state(proof)


def test_state_same_size_byte_change_is_rejected(failed_state_case):
    proof, path, _ = failed_state_case
    original = path.read_bytes()
    path.write_bytes(original.replace(b"full_D", b"full_E"))
    assert path.stat().st_size == proof["source_failed_state"]["size_bytes"]
    with pytest.raises(ValueError):
        module._validate_failed_state(proof)


@pytest.mark.parametrize("change", ["orphan", "missing", "D_output", "D_checkpoint"])
def test_closed_source_inventory_and_no_full_D_output(tmp_path, change):
    old, new = str(tmp_path / "old"), str(tmp_path / "new")
    indexed = {old: {}, new: {}}
    ancestor = {"artifact_files": [{"path": old}]}
    owned = {new}
    full = {"commands": [{"outputs": [], "checkpoint_roots": []}]}
    module._assert_closure(indexed, ancestor, owned, full)
    if change == "orphan":
        indexed[str(tmp_path / "orphan")] = {}
    elif change == "missing":
        del indexed[old]
    elif change == "D_output":
        full["commands"][0]["outputs"] = [{"path": new}]
    else:
        full["commands"][0]["checkpoint_roots"] = [str(tmp_path)]
    with pytest.raises(ValueError):
        module._assert_closure(indexed, ancestor, owned, full)


@pytest.fixture
def expanded_ledgers(tmp_path):
    base = {
        "question_id": "q",
        "registry_method": "self_consistency",
        "replicate_id": "generation_seed_42",
        "method": "self_consistency",
        "model_id": "llama3-8b-instruct",
        "dataset": "hotpotqa",
        "selection": "gate_expanded",
        "split": "gate_dev",
        "retriever": "bm25",
        "generation_seed": 42,
        "pool_hash": "pool",
        "evidence_hash": "evidence",
        "ranked_evidence_hash": "ranked",
    }
    paths = [tmp_path / name for name in ("results.jsonl", "usage.jsonl", "candidates.jsonl")]
    candidates = [{**base, "candidate_index": i, "generation_round": 0} for i in range(5)]
    for path, rows in zip(paths, ([base], [base], candidates), strict=True):
        write_jsonl(path, rows)
    return SimpleNamespace(outputs=[SimpleNamespace(resolved=p) for p in paths]), paths, candidates


def test_expanded_five_slots_materialization_does_not_rewrite_real_files(expanded_ledgers):
    task, paths, _ = expanded_ledgers
    hashes = [file_sha256(p) for p in paths]
    module._expanded_ledger_context(task)
    assert [file_sha256(p) for p in paths] == hashes


@pytest.mark.parametrize(
    "field,value",
    [
        ("question_id", "another"),
        ("generation_seed", 43),
        ("generation_round", 1),
        ("candidate_index", 1),
        ("replicate_id", "generation_seed_43"),
    ],
)
def test_expanded_inner_candidate_context_and_slots_remain_checked(expanded_ledgers, field, value):
    task, paths, candidates = expanded_ledgers
    candidates[0][field] = value
    write_jsonl(paths[2], candidates)
    with pytest.raises(ValueError):
        module._expanded_ledger_context(task)


@pytest.mark.parametrize(
    "roots",
    [
        [],
        ["."],
        ["/"],
        ["//"],
        ["foo"],
        ["foo/.."],
        [".."],
        ["/foo", "/a/deep"],
        [".", "/", "//"],
        ["foo", "foo/bar", "../other"],
    ],
)
def test_checkpoint_prefix_sets_equal_original_path_predicate(roots):
    paths = [
        ".",
        "foo",
        "foobar",
        "foo/bar",
        "foo/../bar",
        "foo/..",
        "..",
        "../foo",
        "/",
        "//",
        "/foo",
        "//foo",
        "/foobar",
        "/foo/bar",
        "/foo/../bar",
        "/a/deep",
        "/a/deep/child",
        "/a/deeper",
        "///foo",
        "a/./b",
        "C:/foo",
    ]
    for name in paths:
        indexed = {name: {}}
        ancestor = {"artifact_files": []}
        full = {"commands": [{"outputs": [], "checkpoint_roots": roots}]}
        original_overlap = any(Path(name).is_relative_to(Path(root)) for root in roots)
        if original_overlap:
            with pytest.raises(ValueError, match="source checkpoints"):
                module._assert_closure(indexed, ancestor, {name}, full)
        else:
            module._assert_closure(indexed, ancestor, {name}, full)
