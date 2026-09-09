"""Fail-closed generation imports with real nested proofs, archives and checkpoints."""

from __future__ import annotations

import io
import tarfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_compatible_import_proof import _publish_proof as publish_legacy
from test_compatible_import_proof import import_case as legacy_import_case  # noqa: F401
from test_upstream_artifact_import import _publish as publish_upstream
from test_upstream_artifact_import import upstream_case  # noqa: F401

from gcro import provenance as legacy
from gcro import upstream_provenance as upstream
from gcro.artifact_imports import validate_artifact_import
from gcro.config import ExperimentConfig
from gcro.generation_provenance import (
    GENERATION_PROTOCOL,
    GENERATION_STAGE,
    LOOP_AFTER,
    LOOP_BEFORE,
    REQUIRED_GENERATION_FILES,
    TUNING_AFTER,
    TUNING_BEFORE,
    TUNING_PATH,
    _archive_contents,
    _checkpoint_rows,
    _row,
    audit_completed_generation,
    audit_generation_source,
    build_generation_import,
    generation_artifact_inventory,
    validate_generation_import,
)
from gcro.io import file_sha256, stable_hash, write_artifact, write_json, write_json_artifact
from gcro.store import QuestionArtifactStore
from scripts.build_experiment_report import build_report, render_markdown


def _source_row(project, name):
    return {**_row(project / name), "path": name}


def _archive(archive, members):
    with tarfile.open(archive, "w:gz") as handle:
        for name, content in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            handle.addfile(member, io.BytesIO(content))


def _publish(case):
    write_json_artifact(
        case.proof_path,
        case.proof,
        stage=GENERATION_STAGE,
        config={"protocol": GENERATION_PROTOCOL},
    )
    case.target["compatible_artifact_import"] = {
        "path": str(case.proof_path),
        "sha256": file_sha256(case.proof_path),
        "manifest_sha256": file_sha256(upstream._sidecar(case.proof_path)),
    }


def _write_generation(root, project, config, model, restricted):
    ids = ["question-a"]
    data = root / "artifacts/data/fixture"
    inputs = {
        "prepared": file_sha256(data / "prepared/tune.jsonl"),
        "id_selection": file_sha256(data / "ids/tune.json"),
        "retrieval": file_sha256(root / "artifacts/retrieval/bm25/fixture/tune.jsonl"),
        "graphs": file_sha256(
            root
            / "artifacts/graphs"
            / config.require("kg.cache_namespace")
            / "bm25/fixture/tune/records.jsonl"
        ),
    }
    context = {"dataset": "fixture", "selection": "tune", "retriever": "bm25", "model": model}
    stage_config = {"config_hash": config.hash, **context}
    base = root / "artifacts/candidates"
    if restricted:
        directory = base / "restricted/standard/graph" / model / "bm25/fixture/tune"
        stage = "generate_restricted_regeneration_candidates"
        category = "restricted_regeneration_standard"
        context.update(candidate_mode="graph", policy_mode="standard")
        stage_config.update(
            candidate_mode="graph",
            policy_mode="standard",
            constraints=config.require("constraints"),
        )
        inputs["initial_candidates"] = file_sha256(
            base / "graph" / model / "bm25/fixture/tune/candidates.jsonl"
        )
        payload = {
            "question_id": ids[0],
            "regeneration_candidates": [],
            "fallback_used": False,
            "regeneration_decisions": [],
            "initial_survivor_indices": [0],
            "selection_candidate_indices": [0],
            "empty_after_initial_filter": False,
            "effective_policy": "entity_path",
        }
        canonical = [payload]
        primary = directory / "records.jsonl"
        usage_key = "regeneration_records"
        entrypoint = "scripts/generate_regeneration_candidates.py"
    else:
        directory = base / "graph" / model / "bm25/fixture/tune"
        stage = "generate_candidates"
        category = "generate_candidates_graph"
        context["mode"] = "graph"
        stage_config.update(mode="graph", generation=config.require("generation"))
        payload = [
            {
                "question_id": ids[0],
                "candidate_index": i,
                "answer": "saved",
                "model_id": model,
                "generation_round": 0,
                "strategy": config.require("generation.strategies")[i],
            }
            for i in range(5)
        ]
        for candidate in payload:
            candidate["metadata"] = {
                "raw_generation_attempts": [
                    {
                        "request_id": f"{model}-{candidate['candidate_index']}",
                        "finish_reason": "stop",
                        "raw_text": "saved raw output",
                    }
                ]
            }
        canonical = payload
        primary = directory / "candidates.jsonl"
        usage_key = "candidates"
        entrypoint = "scripts/generate_candidates.py"
    stage_config["input_hashes"] = inputs
    usage = directory / "usage.jsonl"
    usage_rows = []
    if not restricted:
        for candidate in payload:
            usage_rows.append(
                {
                    "question_id": ids[0],
                    "model_id": model,
                    "stage": "candidate_generation",
                    "requests": 1,
                    "calls": 1,
                    "completions": 1,
                    "metadata": {
                        "request_id": f"{model}-{candidate['candidate_index']}",
                        "finish_reason": "stop",
                        "request_metadata": {
                            key: candidate[key]
                            for key in ("candidate_index", "generation_round", "strategy")
                        },
                    },
                }
            )
    usage_rows.append(
        {
            "question_id": ids[0],
            "model_id": model,
            "calls": 0,
            "requests": 0,
            "completions": 0,
            "stage": "generation_component",
        }
    )
    QuestionArtifactStore(directory, stage=stage, config=stage_config).put(ids[0], payload)
    QuestionArtifactStore(directory / "usage", stage=stage + "_usage", config=stage_config).put(
        ids[0], usage_rows
    )
    write_artifact(
        primary,
        canonical,
        stage=stage,
        config=stage_config,
        input_hashes=inputs,
        metadata={"question_ids_hash": stable_hash(ids)},
    )
    write_artifact(
        usage,
        usage_rows,
        stage=stage + "_usage",
        config=stage_config,
        input_hashes={usage_key: file_sha256(primary)},
    )
    return {
        "task_id": f"{'regen' if restricted else 'initial'}_{model}",
        "category": category,
        "context": context,
        "argv": ["python", str(project / entrypoint)],
        "entrypoint_sha256": file_sha256(project / entrypoint),
        "outputs": [
            {"path": str(primary), "stage": stage},
            {"path": str(usage), "stage": stage + "_usage"},
        ],
        "checkpoint_roots": [str(directory / "items"), str(directory / "usage/items")],
    }


@pytest.fixture
def generation_case(upstream_case):  # noqa: F811
    u = upstream_case
    root, project = u.root, u.project
    source_v5 = u.legacy.target
    names = set(REQUIRED_GENERATION_FILES) | {
        "configs/artifact_dag.yaml",
        "scripts/run_with_evidence.py",
    }
    names |= {row["path"] for row in source_v5["code_inventory"]}
    with tarfile.open(u.source_archive, "r:gz") as handle:
        old_candidate = handle.extractfile("code/src/gcro/candidates/generation.py").read()
    for name in names:
        p = project / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_text(f"# unchanged dependency {name}\n")
    real_project = Path(__file__).resolve().parents[1]
    (project / "configs/base.yaml").write_bytes((real_project / "configs/base.yaml").read_bytes())
    old_tuning = (
        b"for question_id, rows in by_question.items():\n    CandidateScore(\n"
        b"                            question_id,\n    )\n"
    )
    (project / TUNING_PATH).write_bytes(old_tuning)
    (project / "src/gcro/candidates/generation.py").write_bytes(old_candidate)
    source_inventory = [_source_row(project, name) for name in sorted(names)]
    source_v5["code_inventory"] = source_inventory
    source_v5["code_inventory_sha256"] = stable_hash(source_inventory)
    u.legacy.proof["target_code_inventory_sha256"] = stable_hash(source_inventory)
    publish_legacy(u.legacy)
    write_json_artifact(u.source_path, source_v5, stage="snapshot_campaign_inputs", config={})
    _archive(
        u.source_archive, {f"code/{name}": (project / name).read_bytes() for name in sorted(names)}
    )
    (project / "src/gcro/candidates/generation.py").write_text("# v6 candidate transport\n")
    config = ExperimentConfig.from_files(project / "configs/base.yaml")
    data = root / "artifacts/data/fixture"
    write_json(
        data / "ids/tune.json", {"question_ids": ["question-a"], "count": 1, "root_split": "tune"}
    )
    for path, stage in (
        (data / "prepared/tune.jsonl", "prepare_dataset"),
        (root / "artifacts/retrieval/bm25/fixture/tune.jsonl", "retrieval_bm25"),
        (
            root
            / "artifacts/graphs"
            / config.require("kg.cache_namespace")
            / "bm25/fixture/tune/records.jsonl",
            "extract_kg",
        ),
    ):
        write_artifact(path, [{"question_id": "question-a"}], stage=stage, config={})
    inventory_v6 = [_source_row(project, name) for name in sorted(names)]
    u.target["code_inventory"] = inventory_v6
    u.target["code_inventory_sha256"] = stable_hash(inventory_v6)
    journal = u.target["model_transport_environment"]["GCRO_MODEL_JOURNAL_ROOT"]
    u.proof = upstream.build_upstream_import(
        u.source_path, u.source_archive, root, inventory_v6, journal
    )
    publish_upstream(u)
    source_path = root.parent / "v6.json"
    write_json_artifact(source_path, u.target, stage="snapshot_campaign_inputs", config={})
    archive = root.parent / "v6.tar.gz"
    _archive(archive, {f"code/{name}": (project / name).read_bytes() for name in sorted(names)})
    tasks = [_write_generation(root, project, config, f"m{i}", False) for i in range(13)]
    tasks += [_write_generation(root, project, config, f"m{i}", True) for i in range(10)]
    tasks += [
        {
            "task_id": "b90_tune_global_scorer",
            "category": "global_scorer_tuning",
            "argv": ["python", str(project / "scripts/tune_scorer.py")],
        }
    ]
    attempt = "v6-failed"
    attempt_root = root / "evidence/supervisor/attempts" / attempt
    plan = {"phase": "B", "commands": tasks, "configuration": {"base_config_hash": config.hash}}
    for path_key, sha_key, name in (
        ("base_path", "base_sha256", "configs/base.yaml"),
        ("matrix_path", "matrix_sha256", "configs/experiment_matrix.yaml"),
        ("dag_path", "dag_sha256", "configs/artifact_dag.yaml"),
        ("orchestrator_path", "orchestrator_sha256", "scripts/run_campaign.py"),
        ("evidence_wrapper_path", "evidence_wrapper_sha256", "scripts/run_with_evidence.py"),
    ):
        plan["configuration"].update(
            {path_key: str(project / name), sha_key: file_sha256(project / name)}
        )
    write_json_artifact(
        attempt_root / "plans/standard_B.json", plan, stage="campaign_plan", config={}
    )
    state = {
        "attempt_id": attempt,
        "status": "failed",
        "active_phase": "standard_B",
        "error_type": "RuntimeError",
        "error": "Stopped at standard_B: child exited 1",
        "snapshot": str(source_path),
        "identity": {
            "snapshot_sha256": file_sha256(source_path),
            "snapshot_manifest_sha256": file_sha256(upstream._sidecar(source_path)),
        },
        "active_argv": ["python", str(project / "scripts/run_campaign.py"), "--phase", "B"],
        "started_at_utc": "2026-09-05T08:00:00",
        "finished_at_utc": "2026-09-05T09:00:00",
        "return_code": 0,
    }
    state_path = attempt_root / "state.json"
    write_json(state_path, state)
    receipts = []
    for name, argv in (
        ("b90_tune_global_scorer", tasks[-1]["argv"]),
        (f"{attempt}.standard_B", state["active_argv"]),
    ):
        log = root / "logs" / (name + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("real failure fixture\n")
        receipts.append(
            {
                "name": name,
                "command": argv,
                "return_code": 1,
                "started_at_utc": "2026-09-05T08:30:00",
                "finished_at_utc": "2026-09-05T08:45:00",
                "log_path": str(log),
                "log_sha256": file_sha256(log),
            }
        )
    from gcro.io import write_jsonl

    write_jsonl(root / "evidence/execution_receipts.jsonl", receipts)
    rows = generation_artifact_inventory(root)
    backup = root.parent / "preserved.tar.gz"
    _archive(
        backup,
        {
            Path(row["path"]).relative_to(root).as_posix(): Path(row["path"]).read_bytes()
            for row in rows
        },
    )
    (project / TUNING_PATH).write_bytes(
        old_tuning.replace(TUNING_BEFORE, TUNING_AFTER).replace(LOOP_BEFORE, LOOP_AFTER)
    )
    target = deepcopy(u.target)
    target["code_inventory"] = [_source_row(project, name) for name in sorted(names)]
    target["code_inventory_sha256"] = stable_hash(target["code_inventory"])
    proof = build_generation_import(
        source_path, archive, root, target["code_inventory"], journal, state_path, backup
    )
    case = SimpleNamespace(
        root=root,
        project=project,
        source_path=source_path,
        archive=archive,
        target=target,
        proof=proof,
        proof_path=root.parent / "v7-import.json",
        upstream=u,
        backup=backup,
        state_path=state_path,
    )
    _publish(case)
    return case


def test_generation_import_preserves_nested_chain_and_allows_only_later_new_files(generation_case):
    c = generation_case
    proof = validate_artifact_import(c.proof_path, c.target, True)
    assert len(proof["generation_stage_audit"]) == 23
    assert proof["candidate_artifacts_imported"] is True
    assert proof["ancestor_import_chain"][1] == c.upstream.proof["ancestor_import"]
    write_json(c.root / "artifacts/scoring/new.json", {"under_v7": True})
    validate_artifact_import(c.proof_path, c.target)
    with pytest.raises(ValueError, match="Downstream"):
        validate_artifact_import(c.proof_path, c.target, True)


def test_only_the_exact_two_scientific_replacements_are_accepted(generation_case):
    c = generation_case
    target = deepcopy(c.target["code_inventory"])
    next(row for row in target if row["path"] == TUNING_PATH)["sha256"] = "unrelated-change"
    with pytest.raises(ValueError, match="two exact"):
        audit_generation_source(read_json(c.source_path), target, c.archive)


@pytest.mark.parametrize(
    "name",
    [
        "src/gcro/candidates/generation.py",
        "src/gcro/kg/extraction.py",
        "src/gcro/scoring/features.py",
        "src/gcro/scoring/aggregate.py",
        "src/gcro/models/user_adapter.py",
        "configs/base.yaml",
        "src/gcro/upstream_provenance.py",
        "src/gcro/provenance.py",
    ],
)
def test_generation_scientific_or_historical_validator_byte_change_is_rejected(
    generation_case, name
):
    c = generation_case
    target = deepcopy(c.target["code_inventory"])
    next(row for row in target if row["path"] == name)["sha256"] = "changed"
    with pytest.raises(ValueError, match="allowlist"):
        audit_generation_source(read_json(c.source_path), target, c.archive)


@pytest.mark.parametrize(
    "kind",
    [
        "candidate",
        "checkpoint",
        "failed_state",
        "failure_log",
        "ancestor",
        "backup",
        "source_archive",
    ],
)
def test_bound_bytes_cannot_change_even_after_initial_import(generation_case, kind):
    c = generation_case
    paths = {
        "candidate": next((c.root / "artifacts/candidates").rglob("candidates.jsonl")),
        "checkpoint": next((c.root / "artifacts/candidates").rglob("items/*.json")),
        "failed_state": c.state_path,
        "failure_log": Path(c.proof["failure_receipts"][0]["log_path"]),
        "ancestor": c.upstream.proof_path,
        "backup": c.backup,
        "source_archive": c.archive,
    }
    paths[kind].write_bytes(paths[kind].read_bytes() + b"changed")
    with pytest.raises((ValueError, RuntimeError)):
        validate_generation_import(c.proof_path, c.target)


@pytest.mark.parametrize(
    "prefix", ["artifacts/candidates/orphan", "artifacts/scoring", "runs", "results", "audits"]
)
def test_extra_existing_files_never_enter_initial_import(generation_case, prefix):
    c = generation_case
    write_json(c.root / prefix / "foreign.json", {})
    with pytest.raises(ValueError, match="Downstream|exact"):
        validate_generation_import(c.proof_path, c.target, True)


def test_forged_orphan_inventory_cannot_hide_behind_recomputed_hash(generation_case):
    c = generation_case
    p = c.root / "artifacts/candidates/orphan.json"
    write_json(p, {})
    c.proof["artifact_files"].append(_row(p))
    c.proof["artifact_inventory_sha256"] = stable_hash(c.proof["artifact_files"])
    _publish(c)
    with pytest.raises(ValueError, match="orphan"):
        validate_generation_import(c.proof_path, c.target)


def test_both_failure_receipts_required_despite_stale_state_zero(generation_case):
    c = generation_case
    assert read_json(c.state_path)["return_code"] == 0
    c.proof["failure_receipts"] = c.proof["failure_receipts"][:1]
    c.proof["source_failure_receipts_sha256"] = stable_hash(c.proof["failure_receipts"])
    _publish(c)
    with pytest.raises(ValueError, match="Both tuning"):
        validate_generation_import(c.proof_path, c.target)


def test_backup_restores_exact_original_artifacts_without_relabelling(generation_case):
    c = generation_case
    p = next((c.root / "artifacts/candidates").rglob("candidates.jsonl"))
    p.unlink()
    with pytest.raises(ValueError, match="changed"):
        validate_generation_import(c.proof_path, c.target)
    with tarfile.open(c.backup, "r:gz") as handle:
        p.write_bytes(handle.extractfile(p.relative_to(c.root).as_posix()).read())
    validate_generation_import(c.proof_path, c.target, True)


def test_archive_path_escape_and_symlink_rejected(tmp_path):
    p = tmp_path / "bad.tar.gz"
    _archive(p, {"../escape": b"x"})
    with pytest.raises(ValueError, match="escaping"):
        _archive_contents(p)
    with tarfile.open(p, "w:gz") as handle:
        member = tarfile.TarInfo("link")
        member.type = tarfile.SYMTYPE
        member.linkname = "outside"
        handle.addfile(member)
    with pytest.raises(ValueError, match="regular"):
        _archive_contents(p)


def test_checkpoint_identity_and_payload_shape_are_checked(generation_case):
    c = generation_case
    p = next((c.root / "artifacts/candidates/graph").rglob("items/*.json"))
    row = read_json(p)
    row["complete"] = False
    write_json(p, row)
    with pytest.raises(ValueError, match="completeness"):
        _checkpoint_rows(p.parent, ["question-a"], row["stage"], row["config_hash"], flatten=True)


def test_generation_report_distinguishes_v7_reuse_from_prior_v6_restart(generation_case):
    c = generation_case
    target_path = c.root / "evidence/v7.json"
    write_json_artifact(target_path, c.target, stage="snapshot_campaign_inputs", config={})
    write_json(
        c.root / "evidence/supervisor/state.json",
        {
            "snapshot": str(target_path),
            "identity": {
                "snapshot_sha256": file_sha256(target_path),
                "snapshot_manifest_sha256": file_sha256(upstream._sidecar(target_path)),
            },
        },
    )
    text = render_markdown(build_report(c.root, [], []))
    assert "没有重算生成或改写 question_id" in text
    assert "不依据图事实限制 token 或答案" in text
    assert "本次 v6→v7 保留的是其后生成的 v6 候选" in text
    assert "旧候选全部归档重跑" not in text


def test_dispatch_preserves_historical_validator_function_identity(generation_case):
    c = generation_case
    original = (
        legacy.validate_compatible_import,
        upstream.validate_upstream_import,
        legacy.file_sha256,
        legacy._verify_file,
    )
    validate_artifact_import(c.proof_path, c.target)
    validate_artifact_import(c.upstream.proof_path, read_json(c.source_path))
    assert original == (
        legacy.validate_compatible_import,
        upstream.validate_upstream_import,
        legacy.file_sha256,
        legacy._verify_file,
    )


def test_matching_canonical_and_checkpoint_with_wrong_inner_question_is_rejected(generation_case):
    c = generation_case
    path = next((c.root / "artifacts/candidates/graph").rglob("candidates.jsonl"))
    checkpoint = next((path.parent / "items").glob("*.json"))
    value = read_json(checkpoint)
    value["payload"][0]["question_id"] = "another-question"
    write_json(checkpoint, value)
    from gcro.io import write_jsonl

    write_jsonl(path, value["payload"])
    manifest = read_json(upstream._sidecar(path))
    manifest["output_sha256"] = file_sha256(path)
    write_json(upstream._sidecar(path), manifest)
    usage_manifest = read_json(upstream._sidecar(path.parent / "usage.jsonl"))
    usage_manifest["input_hashes"] = {"candidates": file_sha256(path)}
    write_json(upstream._sidecar(path.parent / "usage.jsonl"), usage_manifest)
    with pytest.raises(ValueError, match="Inner candidate"):
        audit_completed_generation(
            read_json(c.source_path), c.root, read_json(c.proof["source_generation_plan"]["path"])
        )


def test_hard_empty_record_cannot_drop_its_required_generation(generation_case):
    from gcro.generation_provenance import _validate_payload_identity

    payload = {
        "question_id": "q",
        "regeneration_candidates": [],
        "regeneration_decisions": [],
        "initial_survivor_indices": [],
        "selection_candidate_indices": [0],
        "empty_after_initial_filter": True,
        "effective_policy": "entity_path",
    }
    with pytest.raises(ValueError, match="empty-set trigger"):
        _validate_payload_identity(
            payload, "q", "generate_restricted_regeneration_candidates", "m", []
        )


def test_usage_cannot_reassign_a_real_attempt_to_another_round(generation_case):
    from gcro.generation_provenance import _validate_attempt_usage
    from gcro.io import iter_jsonl

    c = generation_case
    path = next((c.root / "artifacts/candidates/graph").rglob("candidates.jsonl"))
    candidates = list(iter_jsonl(path))
    usage = list(iter_jsonl(path.parent / "usage.jsonl"))
    usage[0]["metadata"]["request_metadata"]["generation_round"] = 1
    with pytest.raises(ValueError, match="request/slot/round"):
        _validate_attempt_usage(candidates, usage, initial=True)


@pytest.mark.parametrize(
    "mode",
    ["matching_failed_head", "wrong_failed_head", "restored_no_head", "restored_different_policy"],
)
def test_supervisor_generation_gate_preserves_exact_failed_attempt_and_policy(
    tmp_path, monkeypatch, mode
):
    from test_complete_campaign import _args, _fake_process

    import gcro.artifact_imports as dispatcher
    import scripts.run_complete_campaign as supervisor_module

    args = _args(tmp_path)
    first = supervisor_module.Supervisor(args, root=tmp_path)
    _fake_process(monkeypatch, first, fail_at="standard_B")
    with pytest.raises(RuntimeError):
        first.execute()
    previous = read_json(first.state_root / "state.json")
    proof = {
        "protocol": GENERATION_PROTOCOL,
        "campaign_root": str(tmp_path),
        "source_snapshot_path": str(args.snapshot),
        "source_snapshot_sha256": previous["identity"]["snapshot_sha256"],
        "source_snapshot_manifest_sha256": previous["identity"]["snapshot_manifest_sha256"],
        "source_failed_state": _row(first.attempt_root / "state.json"),
        "artifact_files": [],
    }
    snapshot = read_json(args.snapshot)
    snapshot["new_freeze"] = "v7"
    snapshot["compatible_artifact_import"] = {"path": str(tmp_path / "proof.json")}
    write_json_artifact(args.snapshot, snapshot, stage="snapshot_campaign_inputs", config={})
    exact_checks = []

    def validate(path, snapshot=None, require_exact_inventory=False):
        exact_checks.append(require_exact_inventory)
        return proof

    monkeypatch.setattr(dispatcher, "validate_artifact_import", validate)
    args.resume = True
    if mode == "wrong_failed_head":
        previous["unrelated_head"] = True
        write_json(first.state_root / "state.json", previous)
    elif mode.startswith("restored"):
        (first.state_root / "state.json").unlink()
        write_json(tmp_path / "artifacts/restored.json", {})
        if mode == "restored_different_policy":
            args.model_annotations = True
    second = supervisor_module.Supervisor(args, root=tmp_path)
    if mode in {"wrong_failed_head", "restored_different_policy"}:
        with pytest.raises(ValueError, match="failed attempt|source run policy"):
            second._initialize()
    else:
        second._initialize()
        assert second.state["compatible_artifact_import"]["initial_exact_inventory_checked"] is True
    assert exact_checks == [True]


from gcro.io import read_json  # noqa: E402
