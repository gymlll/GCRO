"""Import completed v6 generation at the failed, still-unpublished tuning boundary.

This is a third protocol. Neither historical import protocol is widened, and no
candidate is parsed again, generated again, relabelled, or assigned a new cost.
"""

from __future__ import annotations

import hashlib
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

from . import provenance as legacy
from . import upstream_provenance as upstream
from .config import ExperimentConfig
from .io import file_sha256, iter_jsonl, read_json, stable_hash, validate_artifact

GENERATION_PROTOCOL = "gcro-unchanged-generation-before-tuning-import-v1"
GENERATION_STAGE = "audit_generation_artifact_import"
TUNING_PATH = "src/gcro/scoring/tune.py"
TUNING_BEFORE = b"CandidateScore(\n                            question_id,"
TUNING_AFTER = b"CandidateScore(\n                            row.candidate.question_id,"
LOOP_BEFORE = b"for question_id, rows in by_question.items():"
LOOP_AFTER = b"for rows in by_question.values():"
PLUMBING_FILES = frozenset(
    {
        "src/gcro/generation_provenance.py",
        "src/gcro/artifact_imports.py",
        "scripts/audit_generation_artifact_import.py",
        "scripts/snapshot_campaign_inputs.py",
        "scripts/verify_campaign_input_freeze.py",
        "scripts/run_complete_campaign.py",
        "scripts/build_experiment_report.py",
        "tests/test_generation_artifact_import.py",
        "tests/test_scoring.py",
        "docs/COMPATIBLE_ARTIFACT_IMPORT.md",
        "docs/RUN_ORDER.md",
        "docs/TAKEOVER_DECISIONS.md",
    }
)
REQUIRED_GENERATION_FILES = upstream.REQUIRED_UPSTREAM_FILES | frozenset(
    {
        TUNING_PATH,
        "src/gcro/upstream_provenance.py",
        "src/gcro/scoring/aggregate.py",
        "src/gcro/scoring/features.py",
        "src/gcro/scoring/scorer.py",
        "src/gcro/candidates/generation.py",
        "src/gcro/candidates/parser.py",
        "src/gcro/prompting/strategies.py",
        "src/gcro/candidates/grammar.py",
        "scripts/generate_candidates.py",
        "scripts/generate_regeneration_candidates.py",
        "scripts/run_campaign.py",
        "scripts/tune_scorer.py",
    }
)
IMPORT_SCOPE = "unchanged_data_retrieval_kg_plans_and_completed_generation_before_tuning"


def _row(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def _checked(row: dict[str, Any]) -> Path:
    raw = Path(row["path"])
    if not raw.is_absolute() or str(raw.resolve()) != row["path"] or raw.is_symlink():
        raise ValueError("Import evidence path is not a canonical regular file")
    return legacy._verify_file(row)


def _archive_contents(archive: Path, prefix: str = "") -> dict[str, tuple[int, str]]:
    result = {}
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle:
            name = member.name
            if name in result or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Archive has duplicate or escaping member names")
            if not member.isfile():
                if prefix and member.isdir():
                    continue
                raise ValueError("Import archive must contain regular files")
            stream = handle.extractfile(member)
            if stream is None:
                raise ValueError("Archive member cannot be read")
            content = stream.read()
            result[name] = (len(content), hashlib.sha256(content).hexdigest())
    return result


def audit_generation_source(
    source: dict[str, Any],
    target_inventory: list[dict[str, Any]],
    archive: Path,
) -> dict[str, Any]:
    before = upstream._inventory_index(source["code_inventory"])
    after = upstream._inventory_index(target_inventory)
    if stable_hash(source["code_inventory"]) != source["code_inventory_sha256"]:
        raise ValueError("Source inventory digest mismatch")
    if not REQUIRED_GENERATION_FILES <= before.keys() & after.keys():
        raise ValueError("Required generation dependency absent from frozen inventory")
    if before.keys() - after.keys():
        raise ValueError("Generation import cannot delete source files")
    changed = sorted(
        name for name in before.keys() | after.keys() if before.get(name) != after.get(name)
    )
    if TUNING_PATH not in changed or set(changed) - PLUMBING_FILES - {TUNING_PATH}:
        raise ValueError("Source changes exceed the exact tuning/plumbing allowlist")
    archived = _archive_contents(archive, prefix="code/")
    for name, row in before.items():
        if name.startswith(upstream.SOURCE_PREFIXES):
            if archived.get(f"code/{name}") != (row["size_bytes"], row["sha256"]):
                raise ValueError(f"Frozen source archive mismatch: {name}")
    with tarfile.open(archive, "r:gz") as handle:
        stream = handle.extractfile(f"code/{TUNING_PATH}")
        assert stream is not None
        old = stream.read()
    if old.count(TUNING_BEFORE) != 1 or old.count(LOOP_BEFORE) != 1:
        raise ValueError("Frozen tuning source lacks the two exact declared replacements")
    expected = old.replace(TUNING_BEFORE, TUNING_AFTER, 1).replace(LOOP_BEFORE, LOOP_AFTER, 1)
    new = after[TUNING_PATH]
    if (len(expected), hashlib.sha256(expected).hexdigest()) != (
        new["size_bytes"],
        new["sha256"],
    ):
        raise ValueError(
            "Tuning source must equal the two exact tuning identity/iteration replacements"
        )
    dependencies = [
        before[name]
        for name in sorted(before)
        if name.startswith(upstream.SOURCE_PREFIXES)
        and name not in PLUMBING_FILES
        and name != TUNING_PATH
    ]
    return {
        "changed_files": changed,
        "source_change_allowlist": sorted(PLUMBING_FILES | {TUNING_PATH}),
        "dependency_files": dependencies,
        "dependency_inventory_sha256": stable_hash(dependencies),
        "scientific_change": (
            "CandidateScore uses original question_id; iteration uses unchanged ordered values"
        ),
        "old_tuning_sha256": before[TUNING_PATH]["sha256"],
        "new_tuning_sha256": new["sha256"],
        "generation_scientific_source_changed": False,
    }


def generation_artifact_inventory(root: Path) -> list[dict[str, Any]]:
    rows = legacy.artifact_file_inventory(root)
    allowed = tuple(
        root.resolve() / "artifacts" / name
        for name in (*upstream.UPSTREAM_DIRECTORIES, "candidates")
    )
    if not rows:
        raise ValueError("Generation import has no existing artifacts")
    for row in rows:
        if not any(Path(row["path"]).is_relative_to(parent) for parent in allowed):
            raise ValueError(f"Downstream/non-generation product is still active: {row['path']}")
    return rows


def _validate_backup(backup: Path, root: Path, rows: list[dict[str, Any]]) -> None:
    expected = {
        Path(row["path"]).relative_to(root).as_posix(): (row["size_bytes"], row["sha256"])
        for row in rows
    }
    if _archive_contents(backup) != expected:
        raise ValueError("Preserved artifact backup differs from the exact imported bytes")


def _validate_failure(proof: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    root = Path(proof["campaign_root"])
    state_path = _checked(proof["source_failed_state"])
    state = read_json(state_path)
    attempt = state.get("attempt_id")
    if (
        not isinstance(attempt, str)
        or Path(attempt).name != attempt
        or state_path != root / "evidence/supervisor/attempts" / attempt / "state.json"
        or state.get("status") != "failed"
        or state.get("active_phase") != "standard_B"
        or state.get("error_type") != "RuntimeError"
        or state.get("error") != "Stopped at standard_B: child exited 1"
        or state.get("identity", {}).get("snapshot_sha256") != proof["source_snapshot_sha256"]
        or state.get("identity", {}).get("snapshot_manifest_sha256")
        != proof["source_snapshot_manifest_sha256"]
        or state.get("snapshot") != proof["source_snapshot_path"]
    ):
        raise ValueError("Import is not bound to the failed v6 standard_B attempt")
    plan_path = _checked(proof["source_generation_plan"])
    if _checked(proof["source_generation_plan_manifest"]) != upstream._sidecar(plan_path):
        raise ValueError("Generation plan manifest path mismatch")
    if (
        plan_path != state_path.parent / "plans/standard_B.json"
        or validate_artifact(plan_path).stage != "campaign_plan"
    ):
        raise ValueError("Generation plan does not belong to the failed attempt")
    plan = read_json(plan_path)
    if plan.get("phase") != "B":
        raise ValueError("Generation import requires the original phase B plan")
    project = Path(source["project_root"])
    inventory = upstream._inventory_index(source["code_inventory"])
    config = plan["configuration"]
    for path_key, sha_key, name in (
        ("base_path", "base_sha256", "configs/base.yaml"),
        ("matrix_path", "matrix_sha256", "configs/experiment_matrix.yaml"),
        ("dag_path", "dag_sha256", "configs/artifact_dag.yaml"),
        ("orchestrator_path", "orchestrator_sha256", "scripts/run_campaign.py"),
        ("evidence_wrapper_path", "evidence_wrapper_sha256", "scripts/run_with_evidence.py"),
    ):
        if config[path_key] != str(project / name) or config[sha_key] != inventory[name]["sha256"]:
            raise ValueError("Phase B plan source binding differs from frozen v6")
    tasks = {task["task_id"]: task for task in plan["commands"]}
    if len(tasks) != len(plan["commands"]) or "b90_tune_global_scorer" not in tasks:
        raise ValueError("Phase B plan lacks a unique tuning boundary")
    ledger = Path(proof["source_receipt_ledger_path"])
    if ledger != root / "evidence/execution_receipts.jsonl":
        raise ValueError("Failure receipt ledger is outside the original campaign")
    actual = Counter(stable_hash(row) for row in iter_jsonl(ledger))
    receipts = proof["failure_receipts"]
    expected_commands = {
        "b90_tune_global_scorer": tasks["b90_tune_global_scorer"]["argv"],
        f"{attempt}.standard_B": state["active_argv"],
    }
    if len(receipts) != 2 or {row["name"] for row in receipts} != expected_commands.keys():
        raise ValueError("Both tuning and enclosing phase B failure receipts are required")
    for receipt in receipts:
        log = Path(receipt["log_path"])
        if (
            actual[stable_hash(receipt)] != 1
            or receipt.get("return_code") != 1
            or receipt.get("command") != expected_commands[receipt["name"]]
            or not state["started_at_utc"]
            <= receipt["started_at_utc"]
            <= receipt["finished_at_utc"]
            <= state["finished_at_utc"]
            or not log.is_relative_to(root / "logs")
            or log.is_symlink()
            or str(log.resolve()) != str(log)
            or file_sha256(log) != receipt["log_sha256"]
        ):
            raise ValueError("Original failed receipt or log evidence changed")
    if proof.get("source_failure_receipts_sha256") != stable_hash(receipts):
        raise ValueError("Failure receipt identity mismatch")
    return plan


def _checkpoint_rows(
    directory: Path,
    ids: list[str],
    stage: str,
    config_hash: str,
    *,
    flatten: bool,
    model: str | None = None,
    strategies: list[str] | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    rows, files = [], set()
    for qid in ids:
        path = directory / f"{stable_hash(qid)[:24]}.json"
        value = read_json(path)
        if (
            value.get("question_id") != qid
            or value.get("stage") != stage
            or value.get("config_hash") != config_hash
            or value.get("complete") is not True
        ):
            raise ValueError("Generation checkpoint identity/completeness mismatch")
        payload = value["payload"]
        if model is not None:
            _validate_payload_identity(payload, qid, stage, model, strategies or [])
        if flatten:
            if not isinstance(payload, list):
                raise ValueError("Flat generation/usage checkpoint must contain a list")
            rows.extend(payload)
        else:
            if not isinstance(payload, dict) or payload.get("question_id") != qid:
                raise ValueError(
                    "Restricted generation checkpoint must contain its question record"
                )
            rows.append(payload)
        files.add(str(path))
    return rows, files


def _validate_payload_identity(payload, qid, stage, model, strategies) -> None:
    def candidate_identity(candidate, index, round_number, strategy):
        if (
            not isinstance(candidate, dict)
            or candidate.get("question_id") != qid
            or candidate.get("model_id") != model
            or type(candidate.get("candidate_index")) is not int
            or candidate["candidate_index"] != index
            or type(candidate.get("generation_round")) is not int
            or candidate["generation_round"] != round_number
            or candidate.get("strategy") != strategy
        ):
            raise ValueError("Inner candidate question/model/slot/round/strategy mismatch")

    if stage.endswith("_usage"):
        if not isinstance(payload, list) or any(
            not isinstance(row, dict)
            or row.get("question_id") != qid
            or row.get("model_id") != model
            for row in payload
        ):
            raise ValueError("Inner usage question/model identity mismatch")
    elif stage == "generate_candidates":
        if not isinstance(payload, list) or len(payload) != 5 or len(strategies) != 5:
            raise ValueError("Initial checkpoint must retain its five candidate slots")
        for index, candidate in enumerate(payload):
            candidate_identity(candidate, index, 0, strategies[index])
    else:
        if not isinstance(payload, dict) or payload.get("question_id") != qid:
            raise ValueError("Restricted checkpoint question mismatch")
        candidates = payload.get("regeneration_candidates")
        decisions = payload.get("regeneration_decisions")
        if (
            not isinstance(candidates, list)
            or len(candidates) > 1
            or not isinstance(decisions, list)
            or len(decisions) != len(candidates)
        ):
            raise ValueError("Restricted candidate/decision cardinality mismatch")
        initial = payload.get("initial_survivor_indices")
        selected = payload.get("selection_candidate_indices")
        for indices, allowed in (
            (initial, set(range(5))),
            (selected, set(range(5 + len(candidates)))),
        ):
            if (
                not isinstance(indices, list)
                or any(type(i) is not int for i in indices)
                or len(indices) != len(set(indices))
                or not set(indices) <= allowed
            ):
                raise ValueError("Restricted checkpoint has invalid selection indices")
        empty = payload.get("empty_after_initial_filter")
        if type(empty) is not bool or empty != (not initial):
            raise ValueError("Restricted checkpoint initial trigger mismatch")
        if bool(candidates) != (empty and payload.get("effective_policy") != "soft_only"):
            raise ValueError("Restricted candidate cardinality differs from its empty-set trigger")
        if not selected:
            raise ValueError("Completed restricted selection must be non-empty")
        for candidate, decision in zip(candidates, decisions, strict=True):
            candidate_identity(candidate, 5, 1, "restricted_regeneration")
            if (
                not isinstance(decision, dict)
                or decision.get("question_id") != qid
                or decision.get("candidate_index") != 5
                or decision.get("policy") != payload.get("effective_policy")
            ):
                raise ValueError("Restricted decision identity mismatch")


def _validate_attempt_usage(rows, usage_rows, *, initial: bool) -> None:
    expected = {}
    for row in rows:
        candidates = [row] if initial else row["regeneration_candidates"]
        for candidate in candidates:
            attempts = candidate.get("metadata", {}).get("raw_generation_attempts")
            if not isinstance(attempts, list) or not attempts:
                raise ValueError("Completed candidate lacks original generation attempts")
            for attempt in attempts:
                request_id = attempt.get("request_id")
                if not isinstance(request_id, str) or not request_id or request_id in expected:
                    raise ValueError("Candidate attempt request identity missing or duplicated")
                expected[request_id] = (
                    candidate["question_id"],
                    candidate["candidate_index"],
                    candidate["generation_round"],
                    candidate["strategy"],
                    attempt["finish_reason"],
                )
    observed = {}
    for usage in usage_rows:
        if usage["stage"].endswith("_component"):
            if any(usage.get(key) != 0 for key in ("calls", "requests", "completions")):
                raise ValueError("Wall-clock component cannot claim a model request")
            continue
        metadata = usage.get("metadata", {})
        request = metadata.get("request_metadata", {})
        request_id = metadata.get("request_id")
        if (
            not isinstance(request_id, str)
            or not request_id
            or request_id in observed
            or usage.get("requests", 0) <= 0
        ):
            raise ValueError("Generation usage request identity missing or duplicated")
        observed[request_id] = (
            usage["question_id"],
            request.get("candidate_index"),
            request.get("generation_round"),
            request.get("strategy"),
            metadata.get("finish_reason"),
        )
    if observed != expected:
        raise ValueError("Generation attempts and usage disagree on request/slot/round/finish")


def audit_completed_generation(
    source: dict[str, Any],
    root: Path,
    plan: dict[str, Any],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Check saved outputs and checkpoints; never instantiate a model or rerun constraints."""
    config = ExperimentConfig.from_files(Path(source["project_root"]) / "configs/base.yaml")
    if config.hash != plan["configuration"]["base_config_hash"]:
        raise ValueError("Generation plan base config mismatch")
    audits, files, counts = [], set(), Counter()
    frozen = upstream._inventory_index(source["code_inventory"])
    for task in plan["commands"]:
        category = task["category"]
        initial = category.startswith("generate_candidates_")
        restricted = category in {
            "restricted_regeneration_standard",
            "restricted_regeneration_no_path_information",
        }
        if not (initial or restricted):
            continue
        counts["initial" if initial else "restricted"] += 1
        context = task["context"]
        dataset, selection, retriever, model = (
            str(context[key]) for key in ("dataset", "selection", "retriever", "model")
        )
        if any(
            Path(value).name != value or value in {".", "..", ""}
            for value in (dataset, selection, retriever, model)
        ):
            raise ValueError("Generation task contains an escaping context")
        data_root = root / "artifacts/data" / dataset
        ids_path = data_root / "ids" / f"{selection}.json"
        selection_payload = read_json(ids_path)
        ids = selection_payload["question_ids"]
        if not ids or len(ids) != len(set(ids)) or selection_payload["count"] != len(ids):
            raise ValueError("Generation selection IDs are incomplete or duplicated")
        prepared = data_root / "prepared" / f"{selection_payload['root_split']}.jsonl"
        retrieval = root / "artifacts/retrieval" / retriever / dataset / f"{selection}.jsonl"
        graphs = (
            root
            / "artifacts/graphs"
            / str(config.require("kg.cache_namespace"))
            / retriever
            / dataset
            / selection
            / "records.jsonl"
        )
        inputs = {
            "prepared": file_sha256(prepared),
            "id_selection": file_sha256(ids_path),
            "retrieval": file_sha256(retrieval),
        }
        stage_config = {
            "config_hash": config.hash,
            "dataset": dataset,
            "selection": selection,
            "retriever": retriever,
            "model": model,
        }
        base = root / "artifacts/candidates"
        if initial:
            mode = context["mode"]
            if mode not in {"graph", "graph_no_path", "no_graph"}:
                raise ValueError("Unsupported initial candidate mode")
            if mode != "no_graph":
                inputs["graphs"] = file_sha256(graphs)
            directory = base / mode / model / retriever / dataset / selection
            primary = directory / "candidates.jsonl"
            stage = "generate_candidates"
            stage_config.update(mode=mode, generation=config.require("generation"))
            usage_key = "candidates"
            entrypoint = "scripts/generate_candidates.py"
        else:
            mode, policy = context["candidate_mode"], context["policy_mode"]
            if mode not in {"graph", "graph_no_path"} or policy not in {
                "standard",
                "no_path_information",
            }:
                raise ValueError("Unsupported restricted generation mode")
            inputs.update(
                graphs=file_sha256(graphs),
                initial_candidates=file_sha256(
                    base / mode / model / retriever / dataset / selection / "candidates.jsonl"
                ),
            )
            directory = (
                base / "restricted" / policy / mode / model / retriever / dataset / selection
            )
            primary = directory / "records.jsonl"
            stage = "generate_restricted_regeneration_candidates"
            stage_config.update(
                candidate_mode=mode, policy_mode=policy, constraints=config.require("constraints")
            )
            usage_key = "regeneration_records"
            entrypoint = "scripts/generate_regeneration_candidates.py"
        stage_config["input_hashes"] = inputs
        usage = directory / "usage.jsonl"
        expected_outputs = [
            {"path": str(primary), "stage": stage},
            {"path": str(usage), "stage": stage + "_usage"},
        ]
        checkpoint_roots = [str(directory / "items"), str(directory / "usage/items")]
        if (
            task["outputs"] != expected_outputs
            or task["checkpoint_roots"] != checkpoint_roots
            or task["argv"][1] != str(Path(source["project_root"]) / entrypoint)
            or task["entrypoint_sha256"] != frozen[entrypoint]["sha256"]
        ):
            raise ValueError("Generation task output/checkpoint/source boundary is inconsistent")
        manifest = validate_artifact(primary, expected_config=stage_config)
        usage_manifest = validate_artifact(usage, expected_config=stage_config)
        expected_count = (
            len(ids) * int(config.require("generation.candidates_per_question"))
            if initial
            else len(ids)
        )
        if (
            manifest.stage != stage
            or manifest.input_hashes != inputs
            or manifest.record_count != expected_count
            or (manifest.metadata or {}).get("question_ids_hash") != stable_hash(ids)
            or usage_manifest.stage != stage + "_usage"
            or usage_manifest.input_hashes != {usage_key: file_sha256(primary)}
        ):
            raise ValueError("Generation manifest stage/count/inputs mismatch")
        rows, item_files = _checkpoint_rows(
            directory / "items",
            ids,
            stage,
            manifest.config_hash,
            flatten=initial,
            model=model,
            strategies=config.require("generation.strategies"),
        )
        usage_rows, usage_files = _checkpoint_rows(
            directory / "usage/items",
            ids,
            stage + "_usage",
            usage_manifest.config_hash,
            flatten=True,
            model=model,
        )
        if (
            rows != list(iter_jsonl(primary))
            or len(rows) != expected_count
            or usage_rows != list(iter_jsonl(usage))
            or len(usage_rows) != usage_manifest.record_count
        ):
            raise ValueError("Final generation/usage artifact differs from checkpoint payloads")
        _validate_attempt_usage(rows, usage_rows, initial=initial)
        owned = (
            item_files
            | usage_files
            | {
                str(primary),
                str(upstream._sidecar(primary)),
                str(usage),
                str(upstream._sidecar(usage)),
            }
        )
        if files & owned:
            raise ValueError("Generation task file ownership overlaps")
        files |= owned
        audits.append(
            {
                "task_id": task["task_id"],
                "stage": stage,
                "question_count": len(ids),
                "record_count": len(rows),
                "usage_record_count": len(usage_rows),
                "checkpoint_file_count": len(item_files | usage_files),
                "config_hash": manifest.config_hash,
                "input_hashes": inputs,
                "output_sha256": manifest.output_sha256,
                "usage_sha256": usage_manifest.output_sha256,
            }
        )
    if counts != {"initial": 13, "restricted": 10}:
        raise ValueError("Generation import requires all 13 initial and 10 restricted tasks")
    return audits, files


def validate_generation_import(
    proof_path: str | Path,
    snapshot: dict[str, Any] | None = None,
    require_exact_inventory: bool = False,
) -> dict[str, Any]:
    path = Path(proof_path).expanduser().resolve()
    manifest, proof = validate_artifact(path), read_json(path)
    if (
        manifest.stage != GENERATION_STAGE
        or manifest.record_count != 1
        or proof.get("protocol") != GENERATION_PROTOCOL
        or proof.get("status") != "passed"
        or proof.get("import_scope") != IMPORT_SCOPE
        or proof.get("candidate_artifacts_imported") is not True
    ):
        raise ValueError("Not a complete pre-tuning generation import proof")
    source_path = Path(proof["source_snapshot_path"])
    if (
        validate_artifact(source_path).stage != "snapshot_campaign_inputs"
        or file_sha256(source_path) != proof["source_snapshot_sha256"]
        or file_sha256(upstream._sidecar(source_path)) != proof["source_snapshot_manifest_sha256"]
        or file_sha256(proof["source_archive_path"]) != proof["source_archive_sha256"]
    ):
        raise ValueError("Generation source freeze/archive identity changed")
    source = read_json(source_path)
    target = proof["target_code_inventory"]
    if stable_hash(target) != proof["target_code_inventory_sha256"]:
        raise ValueError("Generation target source inventory digest mismatch")
    if (
        audit_generation_source(source, target, Path(proof["source_archive_path"]))
        != proof["source_change_audit"]
    ):
        raise ValueError("Generation source-change audit is inconsistent")
    root = Path(proof["campaign_root"])
    if not root.is_absolute() or str(root.resolve()) != str(root):
        raise ValueError("Generation campaign root must be canonical")
    ancestor_mount = source.get("compatible_artifact_import")
    if ancestor_mount != proof.get("ancestor_import"):
        raise ValueError("Generation proof must preserve the v6 ancestor import")
    ancestor = upstream.validate_upstream_import(ancestor_mount["path"], snapshot=source)
    if proof.get("ancestor_import_chain") != [ancestor_mount, ancestor["ancestor_import"]]:
        raise ValueError("Generation proof ancestor chain is inconsistent")
    if Path(ancestor["campaign_root"]) != root:
        raise ValueError("Ancestor import belongs to another campaign")
    plan = _validate_failure(proof, source)
    rows = proof["artifact_files"]
    if not rows or stable_hash(rows) != proof["artifact_inventory_sha256"]:
        raise ValueError("Generation artifact inventory digest mismatch")
    indexed = {}
    for row in rows:
        artifact = _checked(row)
        if str(artifact) in indexed or not artifact.is_relative_to(root / "artifacts"):
            raise ValueError("Duplicate or out-of-bound generation artifact")
        indexed[str(artifact)] = row
    ancestor_rows = {row["path"]: row for row in ancestor["artifact_files"]}
    if any(indexed.get(name) != row for name, row in ancestor_rows.items()):
        raise ValueError("Ancestor imported bytes are missing or changed")
    audits, generation_files = audit_completed_generation(source, root, plan)
    if audits != proof["generation_stage_audit"]:
        raise ValueError("Completed generation stage audit changed")
    if set(indexed) != set(ancestor_rows) | generation_files:
        raise ValueError(
            "Import has orphan files or lacks part of the completed generation closure"
        )
    backup = _checked(proof["preserved_artifact_backup"])
    _validate_backup(backup, root, rows)
    if require_exact_inventory and generation_artifact_inventory(root) != rows:
        raise ValueError("Existing namespace differs from the exact generation import inventory")
    scientific = stable_hash(legacy.scientific_input_identity(source))
    source_journal = source["model_transport_environment"]["GCRO_MODEL_JOURNAL_ROOT"]
    journal = proof["target_journal_environment"]
    if (
        scientific != proof["scientific_input_identity_sha256"]
        or source_journal != proof["source_journal_environment"]
        or {k: v for k, v in source_journal.items() if k != "effective_value"}
        != {k: v for k, v in journal.items() if k != "effective_value"}
    ):
        raise ValueError("Only the effective journal location may change")
    if snapshot is not None:
        upstream._mounted_proof(path, snapshot)
        if (
            snapshot.get("code_inventory") != target
            or snapshot.get("code_inventory_sha256") != proof["target_code_inventory_sha256"]
            or stable_hash(legacy.scientific_input_identity(snapshot)) != scientific
            or snapshot.get("model_transport_environment", {}).get("GCRO_MODEL_JOURNAL_ROOT")
            != journal
        ):
            raise ValueError("Target freeze changes generation/scientific inputs")
    return proof


def build_generation_import(
    source_snapshot_path: Path,
    source_archive: Path,
    campaign_root: Path,
    target_inventory: list[dict[str, Any]],
    target_journal: dict[str, Any],
    source_failed_state: Path,
    preserved_artifact_backup: Path,
) -> dict[str, Any]:
    source_snapshot_path, root = source_snapshot_path.resolve(), campaign_root.resolve()
    source = read_json(source_snapshot_path)
    if validate_artifact(source_snapshot_path).stage != "snapshot_campaign_inputs":
        raise ValueError("Generation source must be a frozen snapshot")
    state = read_json(source_failed_state)
    plan_path = source_failed_state.resolve().parent / "plans/standard_B.json"
    names = {"b90_tune_global_scorer", f"{state['attempt_id']}.standard_B"}
    ledger = root / "evidence/execution_receipts.jsonl"
    receipts = [
        row
        for row in iter_jsonl(ledger)
        if row.get("name") in names
        and state["started_at_utc"] <= row["started_at_utc"] <= state["finished_at_utc"]
    ]
    rows = generation_artifact_inventory(root)
    proof = {
        "protocol": GENERATION_PROTOCOL,
        "status": "passed",
        "campaign_root": str(root),
        "source_snapshot_path": str(source_snapshot_path),
        "source_snapshot_sha256": file_sha256(source_snapshot_path),
        "source_snapshot_manifest_sha256": file_sha256(upstream._sidecar(source_snapshot_path)),
        "source_archive_path": str(source_archive.resolve()),
        "source_archive_sha256": file_sha256(source_archive),
        "target_code_inventory": target_inventory,
        "target_code_inventory_sha256": stable_hash(target_inventory),
        "scientific_input_identity_sha256": stable_hash(legacy.scientific_input_identity(source)),
        "source_journal_environment": source["model_transport_environment"][
            "GCRO_MODEL_JOURNAL_ROOT"
        ],
        "target_journal_environment": target_journal,
        "source_change_audit": audit_generation_source(source, target_inventory, source_archive),
        "ancestor_import": source["compatible_artifact_import"],
        "ancestor_import_chain": [
            source["compatible_artifact_import"],
            read_json(source["compatible_artifact_import"]["path"])["ancestor_import"],
        ],
        "source_failed_state": _row(source_failed_state),
        "source_generation_plan": _row(plan_path),
        "source_generation_plan_manifest": _row(upstream._sidecar(plan_path)),
        "source_receipt_ledger_path": str(ledger),
        "failure_receipts": receipts,
        "source_failure_receipts_sha256": stable_hash(receipts),
        "preserved_artifact_backup": _row(preserved_artifact_backup),
        "artifact_files": rows,
        "artifact_inventory_sha256": stable_hash(rows),
        "candidate_artifacts_imported": True,
        "import_scope": IMPORT_SCOPE,
        "records_regenerated": False,
        "interpretation": (
            "Retain all v6 candidate/usage/checkpoint bytes and their original costs. "
            "Only two CPU tuning identity/iteration expressions change. "
            "No old tuning or downstream result is imported."
        ),
    }
    plan = _validate_failure(proof, source)
    proof["generation_stage_audit"], _ = audit_completed_generation(source, root, plan)
    return proof
