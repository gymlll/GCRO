"""Preserve completed v7 outputs across two QA-validator protocol-name repairs.

No producer, generation, scoring, tuning, metric, threshold, or historical import
protocol is changed by this proof. Saved outputs are inspected, never rerun.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import tarfile
from collections import Counter
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import generation_provenance as generation
from . import provenance as legacy
from . import upstream_provenance as upstream
from .config import ExperimentConfig
from .io import file_sha256, iter_jsonl, read_json, stable_hash, validate_artifact

VALIDATION_PROTOCOL = "gcro-validation-protocol-name-only-import-v1"
VALIDATION_STAGE = "audit_validation_artifact_import"
VALIDATION_PATH = "scripts/run_campaign.py"
VALIDATION_BEFORE = b'"metric_protocol": "squad_hotpot"'
VALIDATION_AFTER = b'"metric_protocol": "squad_hotpot_explicit_native_abstention_zero_v1"'
PLUMBING_FILES = frozenset(
    {
        "src/gcro/validation_provenance.py",
        "scripts/audit_validation_artifact_import.py",
        "tests/test_validation_artifact_import.py",
        "src/gcro/artifact_imports.py",
        "scripts/run_complete_campaign.py",
        "scripts/build_experiment_report.py",
        "docs/COMPATIBLE_ARTIFACT_IMPORT.md",
        "docs/RUN_ORDER.md",
        "docs/TAKEOVER_DECISIONS.md",
        "tests/test_validation_import_launch.py",
        "tests/test_gate_qa_validation_protocol.py",
    }
)
REQUIRED_VALIDATION_FILES = generation.REQUIRED_GENERATION_FILES | frozenset(
    {
        "src/gcro/generation_provenance.py",
        "scripts/run_baselines.py",
        "scripts/run_gcro.py",
        "scripts/evaluate_predictions.py",
        "src/gcro/evaluation/qa.py",
    }
)
IMPORT_SCOPE = "unchanged_v7_data_generation_tuning_gate1_gate2_baselines_and_qa"
C_PREFIX = (
    "c01_gate1_run_gcro",
    "c02_gate1_decision",
    "c10_gate2_baselines_llama3-8b-instruct_bm25_hotpotqa_gate_hotpotqa",
    "c20_gate2_qa_llama3-8b-instruct_hotpotqa",
)


def audit_validation_source(source, target_inventory, archive: Path) -> dict[str, Any]:
    before = upstream._inventory_index(source["code_inventory"])
    after = upstream._inventory_index(target_inventory)
    if stable_hash(source["code_inventory"]) != source["code_inventory_sha256"]:
        raise ValueError("Validation source inventory digest mismatch")
    if not REQUIRED_VALIDATION_FILES <= before.keys() & after.keys():
        raise ValueError("Required validation/scientific dependency is absent")
    if before.keys() - after.keys():
        raise ValueError("Validation import cannot delete source files")
    changed = sorted(n for n in before.keys() | after.keys() if before.get(n) != after.get(n))
    if VALIDATION_PATH not in changed or set(changed) - PLUMBING_FILES - {VALIDATION_PATH}:
        raise ValueError("Source changes exceed exact validator/plumbing allowlist")
    archived = generation._archive_contents(archive, prefix="code/")
    for name, row in before.items():
        if name.startswith(upstream.SOURCE_PREFIXES):
            if archived.get(f"code/{name}") != (row["size_bytes"], row["sha256"]):
                raise ValueError(f"Frozen source archive mismatch: {name}")
    with tarfile.open(archive, "r:gz") as handle:
        stream = handle.extractfile(f"code/{VALIDATION_PATH}")
        if stream is None:
            raise ValueError("Archived validator is absent")
        old = stream.read()
    if old.count(VALIDATION_BEFORE) != 2 or VALIDATION_AFTER in old:
        raise ValueError("Source validator lacks exactly two original protocol literals")
    expected = old.replace(VALIDATION_BEFORE, VALIDATION_AFTER)
    new = after[VALIDATION_PATH]
    if (len(expected), hashlib.sha256(expected).hexdigest()) != (
        new["size_bytes"],
        new["sha256"],
    ):
        raise ValueError("Validator must equal exactly the two protocol-name replacements")
    dependencies = [
        before[n]
        for n in sorted(before)
        if n.startswith(upstream.SOURCE_PREFIXES)
        and n not in PLUMBING_FILES
        and n != VALIDATION_PATH
    ]
    return {
        "changed_files": changed,
        "source_change_allowlist": sorted(PLUMBING_FILES | {VALIDATION_PATH}),
        "dependency_files": dependencies,
        "dependency_inventory_sha256": stable_hash(dependencies),
        "old_validator_sha256": before[VALIDATION_PATH]["sha256"],
        "new_validator_sha256": new["sha256"],
        "exact_literal_replacement_count": 2,
        "scientific_source_changed": False,
        "interpretation": (
            "Only validator expected metric_protocol names match unchanged QA producer"
        ),
    }


def _validate_files(proof, ancestor, require_exact_inventory=False) -> dict[str, Any]:
    root = Path(proof["campaign_root"])
    if not root.is_absolute() or str(root.resolve()) != str(root):
        raise ValueError("Validation campaign root must be canonical")
    rows = proof["artifact_files"]
    if not rows or stable_hash(rows) != proof["artifact_inventory_sha256"]:
        raise ValueError("Validation artifact inventory digest mismatch")
    indexed = {}
    roots = legacy.compatible_import_inventory_roots(root)
    for row in rows:
        path = generation._checked(row)
        if str(path) in indexed or not any(path.is_relative_to(p) for p in roots):
            raise ValueError("Duplicate or out-of-bound validation artifact")
        indexed[str(path)] = row
    if any(indexed.get(r["path"]) != r for r in ancestor["artifact_files"]):
        raise ValueError("Ancestor generated artifact bytes are missing or changed")
    generation._validate_backup(generation._checked(proof["preserved_artifact_backup"]), root, rows)
    if require_exact_inventory and legacy.artifact_file_inventory(root) != rows:
        raise ValueError("Existing namespace differs from exact validation import inventory")
    return indexed


def _validate_scientific_context(proof, source, snapshot=None) -> None:
    identity = stable_hash(legacy.scientific_input_identity(source))
    sj = source["model_transport_environment"]["GCRO_MODEL_JOURNAL_ROOT"]
    tj = proof["target_journal_environment"]
    if (
        identity != proof["scientific_input_identity_sha256"]
        or sj != proof["source_journal_environment"]
        or {k: v for k, v in sj.items() if k != "effective_value"}
        != {k: v for k, v in tj.items() if k != "effective_value"}
    ):
        raise ValueError("Only the effective journal location may change")
    if snapshot is not None and (
        snapshot.get("code_inventory") != proof["target_code_inventory"]
        or snapshot.get("code_inventory_sha256") != proof["target_code_inventory_sha256"]
        or stable_hash(legacy.scientific_input_identity(snapshot)) != identity
        or snapshot.get("model_transport_environment", {}).get("GCRO_MODEL_JOURNAL_ROOT") != tj
    ):
        raise ValueError("Target freeze changes scientific inputs or source inventory")


def _load_script(project: Path, name: str):
    module_name = f"_validation_import_{name}"
    spec = importlib.util.spec_from_file_location(module_name, project / "scripts" / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ValueError("Cannot inspect frozen stage validator")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _validate_failure(proof, source) -> dict[str, dict[str, Any]]:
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
        or state.get("error_type") != "RuntimeError"
        or state.get("error") != "Stopped at standard_C: child exited 1"
        or state.get("snapshot") != proof["source_snapshot_path"]
        or state.get("identity", {}).get("snapshot_sha256") != proof["source_snapshot_sha256"]
        or state.get("identity", {}).get("snapshot_manifest_sha256")
        != proof["source_snapshot_manifest_sha256"]
    ):
        raise ValueError("Validation import is not bound to failed v7 standard_C")
    if set(proof["source_plans"]) != {"A", "B", "C"}:
        raise ValueError("Validation import requires all three frozen phase plans")
    frozen = upstream._inventory_index(source["code_inventory"])
    project = Path(source["project_root"])
    plans = {}
    for phase in "ABC":
        entry = proof["source_plans"][phase]
        path = generation._checked(entry["file"])
        if path != state_path.parent / "plans" / f"standard_{phase}.json":
            raise ValueError("Phase plan is not from failed source attempt")
        if generation._checked(entry["manifest"]) != upstream._sidecar(path):
            raise ValueError("Phase plan sidecar mismatch")
        plan = read_json(path)
        manifest = validate_artifact(
            path,
            expected_config={
                k: plan[k] for k in ("campaign_kind", "plan_fingerprint", "phase", "mode")
            },
        )
        if (
            manifest.stage != "campaign_plan"
            or plan.get("phase") != phase
            or plan.get("campaign_kind") != "pre_gate"
            or len(plan["commands"]) != {"A": 19, "B": 28, "C": 14}[phase]
        ):
            raise ValueError("Unexpected frozen phase plan scope")
        conf = plan["configuration"]
        for pk, hk, name in (
            ("base_path", "base_sha256", "configs/base.yaml"),
            ("matrix_path", "matrix_sha256", "configs/experiment_matrix.yaml"),
            ("dag_path", "dag_sha256", "configs/artifact_dag.yaml"),
            ("orchestrator_path", "orchestrator_sha256", VALIDATION_PATH),
            ("evidence_wrapper_path", "evidence_wrapper_sha256", "scripts/run_with_evidence.py"),
        ):
            if conf[pk] != str(project / name) or conf[hk] != frozen[name]["sha256"]:
                raise ValueError("Phase plan differs from source freeze")
        names = [task["task_id"] for task in plan["commands"]]
        if len(names) != len(set(names)):
            raise ValueError("Phase plan has duplicate tasks")
        plans[phase] = plan
    if tuple(t["task_id"] for t in plans["C"]["commands"][:4]) != C_PREFIX:
        raise ValueError("Unexpected completed phase C prefix")
    ledger = Path(proof["source_receipt_ledger_path"])
    if ledger != root / "evidence/execution_receipts.jsonl":
        raise ValueError("Receipt ledger is outside source campaign")
    actual = Counter(stable_hash(row) for row in iter_jsonl(ledger))
    expected = {t["task_id"]: (t["argv"], 0) for t in plans["C"]["commands"][:4]}
    tune = next(t for t in plans["B"]["commands"] if t["task_id"] == "b90_tune_global_scorer")
    expected[tune["task_id"]] = (tune["argv"], 0)
    expected[f"{attempt}.standard_C"] = (state["active_argv"], 1)
    receipts = proof["boundary_receipts"]
    if len(receipts) != len(expected) or {r["name"] for r in receipts} != expected.keys():
        raise ValueError("Missing successful production or enclosing failed C receipts")
    for receipt in receipts:
        command, code = expected[receipt["name"]]
        log = Path(receipt["log_path"])
        if (
            actual[stable_hash(receipt)] != 1
            or receipt.get("return_code") != code
            or receipt.get("command") != command
            or not state["started_at_utc"]
            <= receipt["started_at_utc"]
            <= receipt["finished_at_utc"]
            <= state["finished_at_utc"]
            or not log.is_relative_to(root / "logs")
            or log.is_symlink()
            or str(log.resolve()) != str(log)
            or file_sha256(log) != receipt["log_sha256"]
        ):
            raise ValueError("Source production/failure receipt changed")
    if stable_hash(receipts) != proof["boundary_receipts_sha256"]:
        raise ValueError("Source receipt digest changed")
    return plans


def _baseline_checkpoints(project, campaign, task) -> tuple[dict[str, Any], set[str]]:
    """Repeat only the producer's deterministic checkpoint-to-ledger materialization."""
    producer = _load_script(project, "run_baselines")
    argv = task.argv

    def arg(flag, default=None):
        return argv[argv.index(flag) + 1] if flag in argv else default

    methods = producer._unique_methods([argv[i + 1] for i, v in enumerate(argv) if v == "--method"])
    if methods != ["self_consistency", "multi_prompt_no_graph", "full_gcro"]:
        raise ValueError("Validator-only import requires the completed Gate2 method family")
    args = SimpleNamespace(
        model_id=arg("--model-id"),
        deterministic_seed=int(arg("--deterministic-seed", 42)),
        self_consistency_seeds=producer._parse_seeds(arg("--self-consistency-seeds", "42,43,44")),
        tot_seeds=producer._parse_seeds(arg("--tot-seeds", "42,43,44")),
        max_output_tokens=int(arg("--max-output-tokens", 256)),
        max_json_repairs=int(arg("--max-json-repairs", 1)),
        retrieval_top_k=int(arg("--retrieval-top-k", 5)),
        tot_depth=int(arg("--tot-depth", 2)),
        tot_samples_per_parent=int(arg("--tot-samples-per-parent", 3)),
        tot_beam_width=int(arg("--tot-beam-width", 2)),
        tot_generation_temperature=float(arg("--tot-generation-temperature", 0.7)),
        tot_evaluation_temperature=float(arg("--tot-evaluation-temperature", 0)),
        tot_document_scope=arg("--tot-document-scope", "evidence"),
        tot_maximum_http_requests=(
            None
            if arg("--tot-maximum-http-requests") is None
            else int(arg("--tot-maximum-http-requests"))
        ),
        gateway_factory=arg("--gateway-factory"),
        batched_gateway_factory=arg("--batched-gateway-factory"),
        gcro_executor_factory=arg("--gcro-executor-factory"),
        official_adapter_config=arg("--official-adapter-config"),
        retrieval=arg("--retrieval"),
    )
    result_path, usage_path, candidates_path = [spec.resolved for spec in task.outputs]
    result_manifest = validate_artifact(result_path)
    inputs = result_manifest.input_hashes
    hashes = {
        k.removeprefix("gcro_executor_"): v
        for k, v in inputs.items()
        if k.startswith("gcro_executor_")
    }
    run_config = producer._run_config(args, methods, gcro_executor_input_hashes=hashes)
    selection = read_json(arg("--selection-ids"))
    ids = selection["question_ids"]
    run_config.update(
        dataset=selection["dataset"],
        selection=selection["name"],
        root_split=selection["root_split"],
        selection_ids_sha256=stable_hash(ids),
    )
    for path in (result_path, usage_path, candidates_path):
        validate_artifact(path, expected_config=run_config)
    checkpoint_config = {"run_config": run_config, "input_hashes": inputs}
    directory = Path(arg("--checkpoint-dir"))
    results, usage, candidates, files = [], [], [], set()
    for qid in ids:
        for method in methods:
            seeds = args.self_consistency_seeds if method == "self_consistency" else (None,)
            for seed in seeds:
                identity = {
                    "question_id": qid,
                    "method": method,
                    "replicate_id": "deterministic" if seed is None else f"generation_seed_{seed}",
                    "generation_seed": seed,
                }
                path = producer._checkpoint_path(directory, identity)
                manifest = validate_artifact(path, expected_config=checkpoint_config)
                if (
                    manifest.stage != "run_baselines_checkpoint"
                    or manifest.record_count != 1
                    or manifest.input_hashes != inputs
                ):
                    raise ValueError("Baseline checkpoint manifest does not match frozen run")
                result, trace, slots = producer._load_checkpoint(
                    path, checkpoint_config=checkpoint_config, identity=identity
                )
                if (
                    result.get("question_id") != qid
                    or result.get("registry_method") != method
                    or result.get("replicate_id") != identity["replicate_id"]
                    or result.get("generation_seed")
                    != (args.deterministic_seed if method == "multi_prompt_no_graph" else seed)
                ):
                    raise ValueError("Baseline checkpoint payload identity mismatch")
                results.append(result)
                usage.extend(trace)
                candidates.extend(slots)
                files.update((str(path), str(upstream._sidecar(path))))
    for row in usage:
        row["generation_source_sha256"] = result_manifest.output_sha256
        row["generation_source_stage"] = "run_baselines"
        if not isinstance(row.get("metadata"), dict):
            raise ValueError("Baseline usage metadata is not an object")
        row["metadata"]["generation_source_sha256"] = result_manifest.output_sha256
        row["metadata"]["generation_source_stage"] = "run_baselines"
    for rows, path in ((results, result_path), (usage, usage_path), (candidates, candidates_path)):
        if rows != list(iter_jsonl(path)) or len(rows) != validate_artifact(path).record_count:
            raise ValueError("Baseline finalization differs from original checkpoints")
    return {
        "checkpoint_unit_count": len(results),
        "usage_record_count": len(usage),
        "candidate_record_count": len(candidates),
        "usage_materialization": (
            "unchanged producer adds result SHA/stage at top level and metadata"
        ),
    }, files


def audit_completed_stages(source, root, plans) -> tuple[list[dict[str, Any]], set[str]]:
    project = Path(source["project_root"])
    runner = _load_script(project, "run_campaign")
    cfg = ExperimentConfig.from_files(project / "configs/base.yaml")
    audits, owned = [], set()
    frozen = upstream._inventory_index(source["code_inventory"])
    for phase in "ABC":
        plan = plans[phase]
        if cfg.hash != plan["configuration"]["base_config_hash"]:
            raise ValueError("Completed stage base configuration differs")
        paths = runner.CampaignPaths(**{k: Path(v) for k, v in plan["paths"].items()})
        if paths.root != root or paths.project_root != project:
            raise ValueError("Completed stage paths differ from source campaign")
        campaign = SimpleNamespace(config=cfg, paths=paths, resume=True)
        selected = plan["commands"] if phase != "C" else plan["commands"][:4]
        for raw in selected:
            kwargs = {f.name: raw[f.name] for f in fields(runner.CampaignTask) if f.name in raw}
            kwargs.update(
                phase=phase,
                outputs=[runner.OutputSpec(**v) for v in raw["outputs"]],
                required_inputs=[runner.OutputSpec(**v) for v in raw["required_inputs"]],
            )
            task = runner.CampaignTask(**kwargs)
            rel = Path(task.argv[1]).relative_to(project).as_posix()
            if raw["entrypoint_sha256"] != frozen[rel]["sha256"]:
                raise ValueError("Completed stage producer differs from source freeze")
            if runner.observe_task(campaign, task) != "validated_reusable":
                raise ValueError(f"Completed source stage cannot be validated: {task.task_id}")
            outputs = []
            for spec in task.outputs:
                outputs.append(generation._row(spec.resolved))
                owned.add(str(spec.resolved))
                if spec.stage is not None:
                    owned.add(str(upstream._sidecar(spec.resolved)))
            extra = {}
            if task.category == "gate1_gcro":
                ids = read_json(paths.artifact_root / "data/hotpotqa/ids/gate_hotpotqa.json")[
                    "question_ids"
                ]
                primary, prediction, usage = [o.resolved for o in task.outputs]
                mh = validate_artifact(primary).config_hash
                rows, item_files = generation._checkpoint_rows(
                    Path(task.checkpoint_roots[0]), ids, "run_gcro", mh, flatten=False
                )
                trace, usage_files = generation._checkpoint_rows(
                    Path(task.checkpoint_roots[1]), ids, "run_gcro_usage", mh, flatten=True
                )
                if (
                    rows != list(iter_jsonl(primary))
                    or [r["prediction"] for r in rows] != list(iter_jsonl(prediction))
                    or trace != list(iter_jsonl(usage))
                ):
                    raise ValueError("Gate1 finalized outputs differ from question checkpoints")
                owned |= item_files | usage_files
                extra = {"checkpoint_question_count": len(rows), "usage_record_count": len(trace)}
            elif task.category == "gate2_baselines":
                extra, files = _baseline_checkpoints(project, campaign, task)
                owned |= files
            audits.append(
                {
                    "phase": phase,
                    "task_id": task.task_id,
                    "category": task.category,
                    "status": "validated_reusable",
                    "outputs": outputs,
                    **extra,
                }
            )
    return audits, owned


def validate_validation_import(proof_path, snapshot=None, require_exact_inventory=False):
    path = Path(proof_path).expanduser().resolve()
    manifest, proof = validate_artifact(path), read_json(path)
    if (
        manifest.stage != VALIDATION_STAGE
        or manifest.record_count != 1
        or proof.get("protocol") != VALIDATION_PROTOCOL
        or proof.get("status") != "passed"
        or proof.get("import_scope") != IMPORT_SCOPE
        or proof.get("candidate_artifacts_imported") is not True
        or proof.get("validation_only_import") is not True
        or proof.get("records_regenerated") is not False
    ):
        raise ValueError("Not a complete validator-only import proof")
    source_path = Path(proof["source_snapshot_path"])
    if (
        validate_artifact(source_path).stage != "snapshot_campaign_inputs"
        or file_sha256(source_path) != proof["source_snapshot_sha256"]
        or file_sha256(upstream._sidecar(source_path)) != proof["source_snapshot_manifest_sha256"]
        or file_sha256(proof["source_archive_path"]) != proof["source_archive_sha256"]
    ):
        raise ValueError("Validation source freeze/archive identity changed")
    source = read_json(source_path)
    target = proof["target_code_inventory"]
    if stable_hash(target) != proof["target_code_inventory_sha256"]:
        raise ValueError("Validation target inventory digest mismatch")
    if (
        audit_validation_source(source, target, Path(proof["source_archive_path"]))
        != proof["source_change_audit"]
    ):
        raise ValueError("Validation source-change audit differs")
    mount = source.get("compatible_artifact_import")
    if mount != proof.get("ancestor_import"):
        raise ValueError("Validation proof must retain source generation import")
    ancestor = generation.validate_generation_import(mount["path"], snapshot=source)
    if (
        proof.get("ancestor_import_chain") != [mount, *ancestor["ancestor_import_chain"]]
        or ancestor["campaign_root"] != proof["campaign_root"]
    ):
        raise ValueError("Validation ancestor chain differs")
    plans = _validate_failure(proof, source)
    indexed = _validate_files(proof, ancestor, require_exact_inventory)
    audits, owned = audit_completed_stages(source, Path(proof["campaign_root"]), plans)
    if audits != proof["completed_stage_audit"]:
        raise ValueError("Completed validation-stage audit changed")
    if set(indexed) != {r["path"] for r in ancestor["artifact_files"]} | owned:
        raise ValueError("Validation import contains orphan or missing completed-stage files")
    _validate_scientific_context(proof, source, snapshot)
    if snapshot is not None:
        upstream._mounted_proof(path, snapshot)
    return proof


def build_validation_import(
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
        raise ValueError("Validation source must be a frozen snapshot")
    state_path = Path(source_failed_state).resolve()
    state = read_json(state_path)
    plans = {
        p: {
            "file": generation._row(state_path.parent / "plans" / f"standard_{p}.json"),
            "manifest": generation._row(
                upstream._sidecar(state_path.parent / "plans" / f"standard_{p}.json")
            ),
        }
        for p in "ABC"
    }
    names = {*C_PREFIX, "b90_tune_global_scorer", f"{state['attempt_id']}.standard_C"}
    ledger = root / "evidence/execution_receipts.jsonl"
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
        "protocol": VALIDATION_PROTOCOL,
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
        "source_change_audit": audit_validation_source(
            source, target_inventory, Path(source_archive)
        ),
        "ancestor_import": mount,
        "ancestor_import_chain": [mount, *ancestor["ancestor_import_chain"]],
        "source_failed_state": generation._row(state_path),
        "source_plans": plans,
        "source_receipt_ledger_path": str(ledger),
        "boundary_receipts": receipts,
        "boundary_receipts_sha256": stable_hash(receipts),
        "preserved_artifact_backup": generation._row(Path(preserved_artifact_backup)),
        "artifact_files": rows,
        "artifact_inventory_sha256": stable_hash(rows),
        "candidate_artifacts_imported": True,
        "validation_only_import": True,
        "import_scope": IMPORT_SCOPE,
        "records_regenerated": False,
        "interpretation": (
            "Retain all v7 saved outputs/costs; only two expected QA protocol names change. "
            "No model, metric, tuning, or Gate decision is rerun by this proof."
        ),
    }
    loaded = _validate_failure(proof, source)
    proof["completed_stage_audit"], _ = audit_completed_stages(source, root, loaded)
    return proof
