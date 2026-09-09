"""Preserve v8 outputs across one missing diversity-source sidecar expectation."""

from __future__ import annotations

import hashlib
import tarfile
from collections import Counter
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

from . import generation_provenance as generation
from . import provenance as legacy
from . import upstream_provenance as upstream
from . import validation_provenance as validation
from .config import ExperimentConfig
from .io import file_sha256, iter_jsonl, read_json, stable_hash, validate_artifact

DIVERSITY_VALIDATION_PROTOCOL = "gcro-diversity-source-sidecar-validation-only-import-v1"
DIVERSITY_VALIDATION_STAGE = "audit_diversity_validation_import"
VALIDATOR_PATH = "scripts/run_campaign.py"
SIDECAR_ANCHOR = (
    b"    if task.category in {\n"
    b'        "gate2_candidate_evaluation",\n'
    b'        "gate2_expansion_candidate_evaluation",\n'
    b"    }:\n"
    b"        return {\n"
    b'            "candidates": file_sha256(_single_argv_value(task, "--candidates")),\n'
)
SIDECAR_INSERTION = (
    b'            "candidates_manifest:0": file_sha256(\n'
    b'                _manifest_path(_single_argv_value(task, "--candidates"))\n'
    b"            ),\n"
)
PLUMBING_FILES = frozenset(
    {
        "src/gcro/diversity_validation_provenance.py",
        "scripts/audit_diversity_validation_import.py",
        "tests/test_diversity_validation_artifact_import.py",
        "src/gcro/artifact_imports.py",
        "scripts/run_complete_campaign.py",
        "scripts/build_experiment_report.py",
        "docs/COMPATIBLE_ARTIFACT_IMPORT.md",
        "docs/RUN_ORDER.md",
        "docs/TAKEOVER_DECISIONS.md",
        "tests/test_diversity_validation_import_launch.py",
        "tests/test_gate_diversity_validation_protocol.py",
    }
)
REQUIRED_FILES = validation.REQUIRED_VALIDATION_FILES | frozenset(
    {
        "src/gcro/validation_provenance.py",
        "scripts/run_statistics.py",
        "scripts/evaluate_candidates.py",
        "scripts/evaluate_gates.py",
        "src/gcro/evaluation/statistics.py",
        "src/gcro/evaluation/candidates.py",
        "src/gcro/experiments/gates.py",
    }
)
NEW_TASKS = (
    "c30_gate2_statistics_llama3-8b-instruct_hotpotqa",
    "c35_gate2_diversity",
)
IMPORT_SCOPE = "unchanged_v8_completed_outputs_including_gate2_statistics_and_diversity"


def audit_diversity_validation_source(source, target_inventory, archive):
    before = upstream._inventory_index(source["code_inventory"])
    after = upstream._inventory_index(target_inventory)
    if stable_hash(source["code_inventory"]) != source["code_inventory_sha256"]:
        raise ValueError("Diversity validation source inventory digest mismatch")
    if not REQUIRED_FILES <= before.keys() & after.keys():
        raise ValueError("Required scientific or historical import dependency absent")
    if before.keys() - after.keys():
        raise ValueError("Diversity validation import cannot delete source files")
    changed = sorted(n for n in before.keys() | after.keys() if before.get(n) != after.get(n))
    if VALIDATOR_PATH not in changed or set(changed) - PLUMBING_FILES - {VALIDATOR_PATH}:
        raise ValueError("Source changes exceed exact sidecar/plumbing allowlist")
    archived = generation._archive_contents(Path(archive), prefix="code/")
    for name, row in before.items():
        if name.startswith(upstream.SOURCE_PREFIXES):
            if archived.get(f"code/{name}") != (row["size_bytes"], row["sha256"]):
                raise ValueError(f"Frozen source archive mismatch: {name}")
    with tarfile.open(archive, "r:gz") as handle:
        stream = handle.extractfile(f"code/{VALIDATOR_PATH}")
        if stream is None:
            raise ValueError("Archived diversity validator is absent")
        old = stream.read()
    if old.count(SIDECAR_ANCHOR) != 1 or SIDECAR_INSERTION in old:
        raise ValueError("Source lacks the unique original Gate2 diversity branch")
    expected = old.replace(SIDECAR_ANCHOR, SIDECAR_ANCHOR + SIDECAR_INSERTION, 1)
    target = after[VALIDATOR_PATH]
    if (len(expected), hashlib.sha256(expected).hexdigest()) != (
        target["size_bytes"],
        target["sha256"],
    ):
        raise ValueError("Validator must equal the one exact candidate-sidecar insertion")
    dependencies = [
        before[n]
        for n in sorted(before)
        if n.startswith(upstream.SOURCE_PREFIXES)
        and n not in PLUMBING_FILES
        and n != VALIDATOR_PATH
    ]
    return {
        "changed_files": changed,
        "source_change_allowlist": sorted(PLUMBING_FILES | {VALIDATOR_PATH}),
        "dependency_files": dependencies,
        "dependency_inventory_sha256": stable_hash(dependencies),
        "old_validator_sha256": before[VALIDATOR_PATH]["sha256"],
        "new_validator_sha256": target["sha256"],
        "exact_insertions": 1,
        "scientific_source_changed": False,
        "interpretation": (
            "Only Gate2 diversity expected inputs add the already-produced candidate manifest SHA"
        ),
    }


def _validate_boundary(proof, source):
    root = Path(proof["campaign_root"])
    state_path = generation._checked(proof["source_failed_state"])
    state = read_json(state_path)
    attempt = state.get("attempt_id")
    if (
        not isinstance(attempt, str)
        or Path(attempt).name != attempt
        or state_path != root / "evidence/supervisor/attempts" / attempt / "state.json"
        or state.get("status") != "failed"
        or state.get("active_phase") != "standard_C"
        or state.get("error") != "Stopped at standard_C: child exited 1"
        or state.get("error_type") != "RuntimeError"
        or state.get("snapshot") != proof["source_snapshot_path"]
        or state.get("identity", {}).get("snapshot_sha256") != proof["source_snapshot_sha256"]
        or state.get("identity", {}).get("snapshot_manifest_sha256")
        != proof["source_snapshot_manifest_sha256"]
    ):
        raise ValueError("Import is not bound to failed v8 standard_C")
    path = generation._checked(proof["source_completed_plan"]["file"])
    if path != state_path.parent / "plans/standard_C.json" or generation._checked(
        proof["source_completed_plan"]["manifest"]
    ) != upstream._sidecar(path):
        raise ValueError("Completed plan is outside the failed source attempt")
    plan = read_json(path)
    manifest = validate_artifact(
        path,
        expected_config={
            k: plan[k] for k in ("campaign_kind", "plan_fingerprint", "phase", "mode")
        },
    )
    if (
        manifest.stage != "campaign_plan"
        or plan.get("phase") != "C"
        or plan.get("campaign_kind") != "pre_gate"
        or len(plan["commands"]) != 14
    ):
        raise ValueError("Unexpected phase C import scope")
    names = [task["task_id"] for task in plan["commands"]]
    if (
        len(names) != len(set(names))
        or tuple(names[:4]) != validation.C_PREFIX
        or tuple(names[4:6]) != NEW_TASKS
    ):
        raise ValueError("Unexpected completed C prefix before the diversity validation failure")
    frozen = upstream._inventory_index(source["code_inventory"])
    project = Path(source["project_root"])
    conf = plan["configuration"]
    for pk, hk, name in (
        ("base_path", "base_sha256", "configs/base.yaml"),
        ("matrix_path", "matrix_sha256", "configs/experiment_matrix.yaml"),
        ("dag_path", "dag_sha256", "configs/artifact_dag.yaml"),
        ("orchestrator_path", "orchestrator_sha256", VALIDATOR_PATH),
        ("evidence_wrapper_path", "evidence_wrapper_sha256", "scripts/run_with_evidence.py"),
    ):
        if conf[pk] != str(project / name) or conf[hk] != frozen[name]["sha256"]:
            raise ValueError("Phase C plan does not match source freeze")
    ledger = Path(proof["source_receipt_ledger_path"])
    if ledger != root / "evidence/execution_receipts.jsonl":
        raise ValueError("Receipt ledger is outside source campaign")
    actual = Counter(stable_hash(r) for r in iter_jsonl(ledger))
    expected = {t["task_id"]: (t["argv"], 0) for t in plan["commands"][4:6]}
    expected[f"{attempt}.standard_C"] = (state["active_argv"], 1)
    receipts = proof["boundary_receipts"]
    if len(receipts) != 3 or {r["name"] for r in receipts} != expected.keys():
        raise ValueError("Missing c30/c35 success or enclosing C failure receipt")
    for r in receipts:
        command, code = expected[r["name"]]
        log = Path(r["log_path"])
        if (
            actual[stable_hash(r)] != 1
            or r.get("command") != command
            or r.get("return_code") != code
            or not state["started_at_utc"]
            <= r["started_at_utc"]
            <= r["finished_at_utc"]
            <= state["finished_at_utc"]
            or not log.is_relative_to(root / "logs")
            or log.is_symlink()
            or str(log.resolve()) != str(log)
            or file_sha256(log) != r["log_sha256"]
        ):
            raise ValueError("Original statistical-production/failure receipt changed")
    if stable_hash(receipts) != proof["boundary_receipts_sha256"]:
        raise ValueError("Boundary receipt digest mismatch")
    return plan


def audit_new_completed_stages(source, root, plan):
    project = Path(source["project_root"])
    runner = validation._load_script(project, "run_campaign")
    config = ExperimentConfig.from_files(project / "configs/base.yaml")
    if config.hash != plan["configuration"]["base_config_hash"]:
        raise ValueError("Completed statistics/diversity base configuration differs")
    paths = runner.CampaignPaths(**{k: Path(v) for k, v in plan["paths"].items()})
    if paths.root != root or paths.project_root != project:
        raise ValueError("Completed stage belongs to another campaign")
    campaign = SimpleNamespace(config=config, paths=paths, resume=True)
    frozen = upstream._inventory_index(source["code_inventory"])
    audit, files = [], set()
    for raw in plan["commands"][4:6]:
        kwargs = {f.name: raw[f.name] for f in fields(runner.CampaignTask) if f.name in raw}
        kwargs.update(
            phase="C",
            outputs=[runner.OutputSpec(**o) for o in raw["outputs"]],
            required_inputs=[runner.OutputSpec(**o) for o in raw["required_inputs"]],
        )
        task = runner.CampaignTask(**kwargs)
        rel = Path(task.argv[1]).relative_to(project).as_posix()
        if raw["entrypoint_sha256"] != frozen[rel]["sha256"] or task.checkpoint_roots:
            raise ValueError("New import stage producer/checkpoint boundary changed")
        if runner.observe_task(campaign, task) != "validated_reusable":
            raise ValueError("Completed statistics/diversity output is not reusable")
        outputs = []
        for spec in task.outputs:
            outputs.append(generation._row(spec.resolved))
            files.update((str(spec.resolved), str(upstream._sidecar(spec.resolved))))
        audit.append(
            {
                "phase": "C",
                "task_id": task.task_id,
                "category": task.category,
                "status": "validated_reusable",
                "outputs": outputs,
            }
        )
    return audit, files


def validate_diversity_validation_import(proof_path, snapshot=None, require_exact_inventory=False):
    path = Path(proof_path).expanduser().resolve()
    manifest, proof = validate_artifact(path), read_json(path)
    if (
        manifest.stage != DIVERSITY_VALIDATION_STAGE
        or manifest.record_count != 1
        or proof.get("protocol") != DIVERSITY_VALIDATION_PROTOCOL
        or proof.get("status") != "passed"
        or proof.get("import_scope") != IMPORT_SCOPE
        or proof.get("candidate_artifacts_imported") is not True
        or proof.get("validation_only_import") is not True
        or proof.get("diversity_validation_only_import") is not True
        or proof.get("records_regenerated") is not False
    ):
        raise ValueError("Not a complete diversity-sidecar validation import proof")
    source_path = Path(proof["source_snapshot_path"])
    if (
        validate_artifact(source_path).stage != "snapshot_campaign_inputs"
        or file_sha256(source_path) != proof["source_snapshot_sha256"]
        or file_sha256(upstream._sidecar(source_path)) != proof["source_snapshot_manifest_sha256"]
        or file_sha256(proof["source_archive_path"]) != proof["source_archive_sha256"]
    ):
        raise ValueError("Diversity source freeze/archive identity changed")
    source = read_json(source_path)
    if stable_hash(proof["target_code_inventory"]) != proof["target_code_inventory_sha256"]:
        raise ValueError("Diversity target inventory digest mismatch")
    if (
        audit_diversity_validation_source(
            source, proof["target_code_inventory"], Path(proof["source_archive_path"])
        )
        != proof["source_change_audit"]
    ):
        raise ValueError("Diversity source-change audit differs")
    mount = source.get("compatible_artifact_import")
    if mount != proof.get("ancestor_import"):
        raise ValueError("Diversity proof must preserve the v8 ancestor mount")
    ancestor = validation.validate_validation_import(mount["path"], snapshot=source)
    if (
        proof.get("ancestor_import_chain") != [mount, *ancestor["ancestor_import_chain"]]
        or ancestor["campaign_root"] != proof["campaign_root"]
    ):
        raise ValueError("Diversity ancestor chain differs")
    plan = _validate_boundary(proof, source)
    indexed = validation._validate_files(proof, ancestor, require_exact_inventory)
    audit, files = audit_new_completed_stages(source, Path(proof["campaign_root"]), plan)
    if proof["completed_stage_audit"] != [*ancestor["completed_stage_audit"], *audit]:
        raise ValueError("Diversity completed-stage closure differs")
    if set(indexed) != {r["path"] for r in ancestor["artifact_files"]} | files:
        raise ValueError("Diversity import has missing or orphan completed-stage files")
    validation._validate_scientific_context(proof, source, snapshot)
    if snapshot is not None:
        upstream._mounted_proof(path, snapshot)
    return proof


def build_diversity_validation_import(
    source_snapshot_path,
    source_archive,
    campaign_root,
    target_inventory,
    target_journal,
    source_failed_state,
    preserved_artifact_backup,
):
    source_snapshot_path = Path(source_snapshot_path).resolve()
    root = Path(campaign_root).resolve()
    source = read_json(source_snapshot_path)
    if validate_artifact(source_snapshot_path).stage != "snapshot_campaign_inputs":
        raise ValueError("Diversity source must be a frozen snapshot")
    state_path = Path(source_failed_state).resolve()
    state = read_json(state_path)
    plan_path = state_path.parent / "plans/standard_C.json"
    ledger = root / "evidence/execution_receipts.jsonl"
    names = {*NEW_TASKS, f"{state['attempt_id']}.standard_C"}
    receipts = [
        r
        for r in iter_jsonl(ledger)
        if r.get("name") in names
        and state["started_at_utc"] <= r["started_at_utc"] <= state["finished_at_utc"]
    ]
    rows = legacy.artifact_file_inventory(root)
    mount = source["compatible_artifact_import"]
    ancestor = read_json(mount["path"])
    proof = {
        "protocol": DIVERSITY_VALIDATION_PROTOCOL,
        "status": "passed",
        "campaign_root": str(root),
        "source_snapshot_path": str(source_snapshot_path),
        "source_snapshot_sha256": file_sha256(source_snapshot_path),
        "source_snapshot_manifest_sha256": file_sha256(upstream._sidecar(source_snapshot_path)),
        "source_archive_path": str(Path(source_archive).resolve()),
        "source_archive_sha256": file_sha256(source_archive),
        "target_code_inventory": target_inventory,
        "target_code_inventory_sha256": stable_hash(target_inventory),
        "scientific_input_identity_sha256": stable_hash(legacy.scientific_input_identity(source)),
        "source_journal_environment": source["model_transport_environment"][
            "GCRO_MODEL_JOURNAL_ROOT"
        ],
        "target_journal_environment": target_journal,
        "source_change_audit": audit_diversity_validation_source(
            source, target_inventory, source_archive
        ),
        "ancestor_import": mount,
        "ancestor_import_chain": [mount, *ancestor["ancestor_import_chain"]],
        "source_failed_state": generation._row(state_path),
        "source_completed_plan": {
            "file": generation._row(plan_path),
            "manifest": generation._row(upstream._sidecar(plan_path)),
        },
        "source_receipt_ledger_path": str(ledger),
        "boundary_receipts": receipts,
        "boundary_receipts_sha256": stable_hash(receipts),
        "preserved_artifact_backup": generation._row(Path(preserved_artifact_backup)),
        "artifact_files": rows,
        "artifact_inventory_sha256": stable_hash(rows),
        "candidate_artifacts_imported": True,
        "validation_only_import": True,
        "diversity_validation_only_import": True,
        "records_regenerated": False,
        "import_scope": IMPORT_SCOPE,
        "interpretation": (
            "Retain all v8 and ancestral outputs/costs, including completed statistics/diversity. "
            "Only a validator's missing candidate-sidecar SHA expectation changes. "
            "No new v8 model output is implied; no generation, tuning, statistics or QA is rerun."
        ),
    }
    plan = _validate_boundary(proof, source)
    audit, _ = audit_new_completed_stages(source, root, plan)
    proof["completed_stage_audit"] = [*ancestor["completed_stage_audit"], *audit]
    return proof
