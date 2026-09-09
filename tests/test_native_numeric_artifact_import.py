"""Narrow native-number source, boundary and identity gates use real files/SHA."""

from __future__ import annotations

import io
import tarfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from gcro import native_numeric_provenance as module
from gcro.io import file_sha256, stable_hash, write_json, write_json_artifact, write_jsonl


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
    names = set(module.REQUIRED_FILES) | {module.RUNTIME_PATH}
    for name in names:
        p = project / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# preserved scientific source {name}\n")
    old = (
        b"def parse_short_answer_json(raw):\n    try:\n"
        + module.NUMERIC_BEFORE
        + b"    except ValueError:\n        raise\n"
    )
    runtime = project / module.RUNTIME_PATH
    runtime.write_bytes(old)
    before = inventory(project, names)
    members = [(f"code/{name}", (project / name).read_bytes()) for name in sorted(names)]
    tar = tmp_path / "source.tar.gz"
    archive(tar, members)
    new = old.replace(module.NUMERIC_BEFORE, module.NUMERIC_AFTER, 1)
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
    out = module.audit_native_numeric_source(c.source, c.target, c.archive)
    assert out["changed_files"] == [module.RUNTIME_PATH]
    assert out["parser_acceptance_changed"] is True
    assert out["generation_prompts_budgets_scoring_and_QA_changed"] is False
    assert c.new.replace(module.NUMERIC_AFTER, module.NUMERIC_BEFORE, 1) == c.old
    assert file_sha256(c.archive) == sha


@pytest.mark.parametrize(
    "change", ["another_byte", "cast_float", "second_change", "wrong_location"]
)
def test_entire_runtime_must_equal_the_single_exact_replacement(source_case, change):
    c = source_case
    value = {
        "another_byte": c.new.replace(b"ValueError", b"ValueErr0r"),
        "cast_float": c.new.replace(b"parse_float=str", b"parse_float=float"),
        "second_change": c.new + b"changed_budget=512\n",
        "wrong_location": module.NUMERIC_AFTER + c.old,
    }[change]
    c.runtime.write_bytes(value)
    with pytest.raises(ValueError):
        module.audit_native_numeric_source(c.source, inventory(c.project, c.names), c.archive)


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
        module.audit_native_numeric_source(c.source, target, c.archive)


@pytest.mark.parametrize("kind", ["absent", "duplicate", "already_changed"])
def test_source_requires_exactly_one_original_line(source_case, kind):
    c = source_case
    old = {
        "absent": c.old.replace(module.NUMERIC_BEFORE, b""),
        "duplicate": c.old + module.NUMERIC_BEFORE,
        "already_changed": c.new,
    }[kind]
    c.runtime.write_bytes(old)
    source = deepcopy(c.source)
    source["code_inventory"] = inventory(c.project, c.names)
    source["code_inventory_sha256"] = stable_hash(source["code_inventory"])
    archive(
        c.archive,
        [
            (name, old if name == f"code/{module.RUNTIME_PATH}" else value)
            for name, value in c.members
        ],
    )
    with pytest.raises(ValueError):
        module.audit_native_numeric_source(source, c.target, c.archive)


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
        module.audit_native_numeric_source(c.source, c.target, c.archive)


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
        module.audit_native_numeric_source(source, target, c.archive)


@pytest.fixture
def boundary_case(tmp_path):
    root = tmp_path / "campaign"
    project = tmp_path / "code"
    attempt = "source-attempt"
    attempt_root = root / "evidence/supervisor/attempts" / attempt
    snap = root / "freeze.json"
    write_json(snap, {"source": True})
    project.mkdir()
    names = [
        *module.validation.C_PREFIX,
        *module.diversity.NEW_TASKS,
        *module.NEW_TASKS,
        module.PARTIAL_TASK,
        "small_qa_pending",
        "small_statistics_pending",
        "gate3_decision_pending",
    ]
    commands = [
        {"task_id": name, "argv": ["python", str(project / "producer.py"), name]} for name in names
    ]
    specs = [
        ("base_path", "base_sha256", "configs/base.yaml"),
        ("matrix_path", "matrix_sha256", "configs/experiment_matrix.yaml"),
        ("dag_path", "dag_sha256", "configs/artifact_dag.yaml"),
        ("orchestrator_path", "orchestrator_sha256", "scripts/run_campaign.py"),
        ("evidence_wrapper_path", "evidence_wrapper_sha256", "scripts/run_with_evidence.py"),
    ]
    config = {}
    rows = []
    for pk, hk, name in specs:
        p = project / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(name)
        config[pk] = str(p)
        config[hk] = file_sha256(p)
        rows.append({"path": name, "sha256": file_sha256(p), "size_bytes": p.stat().st_size})
    plan = {
        "campaign_kind": "pre_gate",
        "plan_fingerprint": "frozen",
        "phase": "C",
        "mode": "execute",
        "commands": commands,
        "configuration": config,
    }
    planpath = attempt_root / "plans/standard_C.json"
    write_json_artifact(
        planpath,
        plan,
        stage="campaign_plan",
        config={k: plan[k] for k in ("campaign_kind", "plan_fingerprint", "phase", "mode")},
    )
    state = {
        "attempt_id": attempt,
        "status": "failed",
        "active_phase": "standard_C",
        "error": "Stopped at standard_C: child exited 1",
        "error_type": "RuntimeError",
        "snapshot": str(snap),
        "identity": {"snapshot_sha256": "1" * 64, "snapshot_manifest_sha256": "2" * 64},
        "active_argv": ["python", "run_campaign.py", "--phase", "C"],
        "started_at_utc": "2026-09-05T12:00:00+00:00",
        "finished_at_utc": "2026-09-05T13:00:00+00:00",
    }
    statepath = attempt_root / "state.json"
    write_json(statepath, state)
    receipts = []
    for i, (name, argv, rc) in enumerate(
        [(t["task_id"], t["argv"], 0) for t in commands[6:10]]
        + [
            (module.PARTIAL_TASK, commands[10]["argv"], 1),
            (f"{attempt}.standard_C", state["active_argv"], 1),
        ]
    ):
        log = root / f"logs/receipt{i}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(
            "Native query JSON has no non-empty short answer"
            if name == module.PARTIAL_TASK
            else "source receipt"
        )
        receipts.append(
            {
                "name": name,
                "command": argv,
                "return_code": rc,
                "log_path": str(log),
                "log_sha256": file_sha256(log),
                "started_at_utc": "2026-09-05T12:10:00+00:00",
                "finished_at_utc": "2026-09-05T12:59:00+00:00",
            }
        )
    ledger = root / "evidence/execution_receipts.jsonl"
    write_jsonl(ledger, receipts)
    proof = {
        "campaign_root": str(root),
        "source_failed_state": module.generation._row(statepath),
        "source_snapshot_path": str(snap),
        "source_snapshot_sha256": "1" * 64,
        "source_snapshot_manifest_sha256": "2" * 64,
        "source_completed_plan": {
            "file": module.generation._row(planpath),
            "manifest": module.generation._row(module.upstream._sidecar(planpath)),
        },
        "source_receipt_ledger_path": str(ledger),
        "boundary_receipts": receipts,
        "boundary_receipts_sha256": stable_hash(receipts),
    }
    return SimpleNamespace(
        proof=proof,
        source={"project_root": str(project), "code_inventory": rows},
        state=state,
        statepath=statepath,
        plan=plan,
        planpath=planpath,
        ledger=ledger,
    )


def test_failure_boundary_requires_actual_failed_head_six_receipts_and_preserves_bytes(
    boundary_case,
):
    c = boundary_case
    sha = file_sha256(c.statepath)
    plan, state = module._validate_boundary(c.proof, c.source)
    assert plan == c.plan and state == c.state
    assert file_sha256(c.statepath) == sha


@pytest.mark.parametrize(
    "kind",
    [
        "success_head",
        "wrong_snapshot",
        "wrong_phase",
        "missing_receipt",
        "wrong_rc",
        "changed_log",
        "changed_ledger",
        "wrong_task",
    ],
)
def test_failure_boundary_rejects_rehashed_or_unbound_evidence(boundary_case, kind):
    c = boundary_case
    proof = deepcopy(c.proof)
    if kind in {"success_head", "wrong_snapshot", "wrong_phase"}:
        state = deepcopy(c.state)
        key, value = {
            "success_head": ("status", "complete"),
            "wrong_snapshot": ("snapshot", "other.json"),
            "wrong_phase": ("active_phase", "standard_B"),
        }[kind]
        state[key] = value
        write_json(c.statepath, state)
        proof["source_failed_state"] = module.generation._row(c.statepath)
    elif kind == "missing_receipt":
        proof["boundary_receipts"].pop()
    elif kind == "wrong_rc":
        proof["boundary_receipts"][-2]["return_code"] = 0
    elif kind == "changed_log":
        Path(proof["boundary_receipts"][0]["log_path"]).write_text("different log")
    elif kind == "changed_ledger":
        write_jsonl(c.ledger, proof["boundary_receipts"][:-1])
    else:
        plan = deepcopy(c.plan)
        plan["commands"][10]["task_id"] = "other_task"
        write_json_artifact(
            c.planpath,
            plan,
            stage="campaign_plan",
            config={k: plan[k] for k in ("campaign_kind", "plan_fingerprint", "phase", "mode")},
        )
        proof["source_completed_plan"] = {
            "file": module.generation._row(c.planpath),
            "manifest": module.generation._row(module.upstream._sidecar(c.planpath)),
        }
    proof["boundary_receipts_sha256"] = stable_hash(proof["boundary_receipts"])
    with pytest.raises(ValueError):
        module._validate_boundary(proof, c.source)


def test_native_storage_audit_accounts_for_author_html_materialization():
    source = "Title: Tina &amp; Lolo\n\nTina & Lolo is an upcoming film."
    assert (
        module._native_document_text(source)
        == "Title: Tina & Lolo\n\nTina & Lolo is an upcoming film."
    )
    assert (
        module._native_document_text("Title: original\n\nUnchanged  text.")
        == "Title: original\n\nUnchanged  text."
    )


@pytest.mark.parametrize(
    "mutation", ["question_id", "registry_method", "retriever", "generation_seed", "duplicate_slot"]
)
def test_partial_checkpoint_inner_identity_cannot_escape_its_committed_unit(mutation):
    item = SimpleNamespace(
        question_id="qid", pool_hash="pool", evidence_hash="evidence", ranked_evidence_hash="ranked"
    )
    row = {
        "question_id": "qid",
        "method": "multi_prompt_no_graph",
        "registry_method": "multi_prompt_no_graph",
        "dataset": "hotpotqa",
        "selection": "gate_hotpotqa",
        "split": "tune",
        "model_id": "qwen2.5-7b-instruct",
        "retriever": "bm25",
        "replicate_id": "deterministic",
        "pool_hash": "pool",
        "evidence_hash": "evidence",
        "ranked_evidence_hash": "ranked",
        "generation_seed": 42,
    }
    result = deepcopy(row)
    trace = [deepcopy(row)]
    slots = [{**row, "candidate_index": 0, "generation_round": 0}]
    module._check_payload_context(
        result, trace, slots, item=item, model="qwen2.5-7b-instruct", method="multi_prompt_no_graph"
    )
    if mutation == "duplicate_slot":
        slots.append(deepcopy(slots[0]))
    elif mutation == "generation_seed":
        slots[0][mutation] = 43
    else:
        trace[0][mutation] = "different"
    with pytest.raises(ValueError):
        module._check_payload_context(
            result,
            trace,
            slots,
            item=item,
            model="qwen2.5-7b-instruct",
            method="multi_prompt_no_graph",
        )
