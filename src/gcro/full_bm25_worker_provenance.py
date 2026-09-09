"""Preserve completed v10 experiments across the sole full-campaign BM25 worker fix.

This proof reads published outputs and materializes checkpoint ledgers in memory.
It never retrieves, generates, tunes, scores, or rewrites scientific artifacts.
"""

from __future__ import annotations

import hashlib
import tarfile
from collections import Counter
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

from . import generation_provenance as generation
from . import native_numeric_provenance as native
from . import provenance as legacy
from . import upstream_provenance as upstream
from . import validation_provenance as validation
from .baselines.workers.common import _path_identity_component
from .config import ExperimentConfig
from .io import file_sha256, iter_jsonl, read_json, stable_hash, validate_artifact

FULL_BM25_WORKER_PROTOCOL = "gcro-full-bm25-worker-dispatch-only-import-v1"
FULL_BM25_WORKER_STAGE = "audit_full_bm25_worker_import"
DISPATCH_PATH = "scripts/run_full_campaign.py"
WORKER_BEFORE = (
    b'            "--retriever",\n            context.retriever,\n'
    b'            "--workers",\n            str(self.workers),\n'
    b"        ]\n        checkpoint_roots: list[str] = []\n"
)
WORKER_AFTER = WORKER_BEFORE.replace(
    b"str(self.workers)", b'str(self.workers if context.retriever == "bge_rerank" else 1)'
)
PLUMBING_FILES = frozenset(
    {
        "src/gcro/full_bm25_worker_provenance.py",
        "scripts/audit_full_bm25_worker_import.py",
        "tests/test_full_bm25_worker_artifact_import.py",
        "tests/test_full_bm25_worker_dispatch.py",
        "tests/test_full_bm25_worker_import_launch.py",
        "tests/test_full_campaign_orchestrator.py",
        "src/gcro/artifact_imports.py",
        "scripts/run_complete_campaign.py",
        "scripts/build_experiment_report.py",
        "docs/COMPATIBLE_ARTIFACT_IMPORT.md",
        "docs/RUN_ORDER.md",
        "docs/TAKEOVER_DECISIONS.md",
    }
)
REQUIRED_FILES = native.REQUIRED_FILES | frozenset(
    {
        DISPATCH_PATH,
        "src/gcro/native_numeric_provenance.py",
        "scripts/build_retrieval_cache.py",
    }
)
NEW_TASKS = {
    "standard_C": (
        native.PARTIAL_TASK,
        "c20_gate3_small_reference_qa_qwen2.5-7b-instruct_hotpotqa",
        "c30_gate3_small_reference_statistics_qwen2.5-7b-instruct_hotpotqa",
        "c90_gate3_decision_hotpotqa_small_qwen2.5-7b-instruct",
    ),
    "gate2_dev1000_A": ("a30_retrieval_bm25_hotpotqa_gate_expanded",),
    "gate2_dev1000_B": (
        "b10_graph_fixed7b_hotpotqa_gate_expanded",
        "b20_candidates_graph_llama3-8b-instruct_bm25_hotpotqa_gate_expanded",
        "b20_candidates_no_graph_llama3-8b-instruct_bm25_hotpotqa_gate_expanded",
        "b30_regeneration_standard_llama3-8b-instruct_bm25_hotpotqa_gate_expanded",
    ),
    "gate2_dev1000_C": (
        "c10_gate2_expansion_baselines_llama3-8b-instruct_bm25_hotpotqa_gate_expanded",
        "c20_gate2_expansion_qa_llama3-8b-instruct_hotpotqa",
        "c30_gate2_expansion_statistics_llama3-8b-instruct_hotpotqa",
        "c35_gate2_expansion_diversity",
        "c40_gate2_expansion_decision",
    ),
}
PLAN_COUNTS = {
    "standard_A": 19,
    "standard_B": 28,
    "standard_C": 14,
    "gate2_dev1000_A": 1,
    "gate2_dev1000_B": 4,
    "gate2_dev1000_C": 5,
}
FAILED_TASK = "d10_retrieval_bm25_hotpotqa_test"
FAILURE_TEXT = "--workers greater than one applies only to BGE retrieval"
IMPORT_SCOPE = "unchanged_v10_completed_ABC_and_expanded_ABC_before_first_full_D_output"


def audit_full_bm25_worker_source(source, target_inventory, archive):
    before = upstream._inventory_index(source["code_inventory"])
    after = upstream._inventory_index(target_inventory)
    if stable_hash(source["code_inventory"]) != source["code_inventory_sha256"]:
        raise ValueError("BM25 worker source inventory digest mismatch")
    if not REQUIRED_FILES <= before.keys() & after.keys() or before.keys() - after.keys():
        raise ValueError("Required scientific or historical import dependency absent")
    changed = sorted(n for n in before.keys() | after.keys() if before.get(n) != after.get(n))
    if DISPATCH_PATH not in changed or set(changed) - PLUMBING_FILES - {DISPATCH_PATH}:
        raise ValueError("Source changes exceed exact BM25 dispatch/plumbing allowlist")
    archived = generation._archive_contents(Path(archive), prefix="code/")
    for name, row in before.items():
        if name.startswith(upstream.SOURCE_PREFIXES) and archived.get(f"code/{name}") != (
            row["size_bytes"],
            row["sha256"],
        ):
            raise ValueError(f"Frozen source archive mismatch: {name}")
    with tarfile.open(archive, "r:gz") as handle:
        stream = handle.extractfile(f"code/{DISPATCH_PATH}")
        if stream is None:
            raise ValueError("Archived full campaign dispatcher absent")
        old = stream.read()
    if old.count(WORKER_BEFORE) != 1 or WORKER_AFTER in old:
        raise ValueError("Source lacks the unique original retrieval worker anchor")
    expected = old.replace(WORKER_BEFORE, WORKER_AFTER, 1)
    if (len(expected), hashlib.sha256(expected).hexdigest()) != (
        after[DISPATCH_PATH]["size_bytes"],
        after[DISPATCH_PATH]["sha256"],
    ):
        raise ValueError("Full campaign source must equal the one exact BM25 worker replacement")
    dependencies = [
        before[n]
        for n in sorted(before)
        if n.startswith(upstream.SOURCE_PREFIXES) and n not in PLUMBING_FILES and n != DISPATCH_PATH
    ]
    return {
        "changed_files": changed,
        "source_change_allowlist": sorted(PLUMBING_FILES | {DISPATCH_PATH}),
        "dependency_files": dependencies,
        "dependency_inventory_sha256": stable_hash(dependencies),
        "old_dispatch_sha256": before[DISPATCH_PATH]["sha256"],
        "new_dispatch_sha256": after[DISPATCH_PATH]["sha256"],
        "exact_replacements": 1,
        "generation_scoring_QA_and_retrieval_algorithms_changed": False,
        "previous_published_outputs_equivalent": True,
        "interpretation": (
            "Only dispatch BM25 with its existing supported single worker; preserve BGE "
            "worker count and every scientific producer byte."
        ),
    }


def _task(runner, raw):
    kwargs = {f.name: raw[f.name] for f in fields(runner.CampaignTask) if f.name in raw}
    kwargs.update(
        outputs=[runner.OutputSpec(**v) for v in raw["outputs"]],
        required_inputs=[runner.OutputSpec(**v) for v in raw["required_inputs"]],
    )
    return runner.CampaignTask(**kwargs)


def _validate_failed_state(proof):
    root = Path(proof["campaign_root"])
    state_path = generation._checked(proof["source_failed_state"])
    state = read_json(state_path)
    attempt = state.get("attempt_id")
    if (
        not isinstance(attempt, str)
        or Path(attempt).name != attempt
        or state_path != root / "evidence/supervisor/attempts" / attempt / "state.json"
        or state.get("status") != "failed"
        or state.get("active_phase") != "full_D"
        or state.get("error") != "Stopped at full_D: child exited 1"
        or state.get("error_type") != "RuntimeError"
        or state.get("snapshot") != proof["source_snapshot_path"]
        or state.get("identity", {}).get("snapshot_sha256") != proof["source_snapshot_sha256"]
        or state.get("identity", {}).get("snapshot_manifest_sha256")
        != proof["source_snapshot_manifest_sha256"]
    ):
        raise ValueError("Import is not bound to the failed full_D source attempt")
    # The original supervisor retains return_code=0 from its last successful child.
    # Failure is established by unchanged state status/error AND actual rc=1 receipts.
    return state_path, state


def _validate_boundary(proof, source):
    root, project = Path(proof["campaign_root"]), Path(source["project_root"])
    state_path, state = _validate_failed_state(proof)
    frozen = upstream._inventory_index(source["code_inventory"])
    if set(proof["source_plans"]) != set(PLAN_COUNTS) | {"full_D"}:
        raise ValueError("Source plan closure must contain six completed plans and failed full_D")
    plans = {}
    for name, bound in proof["source_plans"].items():
        path = generation._checked(bound["file"])
        if path != state_path.parent / "plans" / f"{name}.json" or generation._checked(
            bound["manifest"]
        ) != upstream._sidecar(path):
            raise ValueError("Plan is outside the failed source attempt")
        plan = read_json(path)
        keys = (
            ("plan_fingerprint", "phase", "mode")
            if name == "full_D"
            else ("campaign_kind", "plan_fingerprint", "phase", "mode")
        )
        manifest = validate_artifact(path, expected_config={k: plan[k] for k in keys})
        names = [t["task_id"] for t in plan["commands"]]
        if (
            manifest.stage != ("full_campaign_plan" if name == "full_D" else "campaign_plan")
            or plan["phase"] != name[-1]
            or len(names) != len(set(names))
        ):
            raise ValueError("Invalid frozen plan stage, phase or task identities")
        conf = plan["configuration"]
        for key, rel in (
            ("base", "configs/base.yaml"),
            ("matrix", "configs/experiment_matrix.yaml"),
            ("dag", "configs/artifact_dag.yaml"),
        ):
            if conf[f"{key}_sha256"] != frozen[rel]["sha256"]:
                raise ValueError("Plan scientific configuration differs from source freeze")
        if name != "full_D":
            if len(names) != PLAN_COUNTS[name] or plan.get("campaign_kind") != (
                "pre_gate" if name.startswith("standard_") else "gate2_inconclusive_expansion"
            ):
                raise ValueError("Unexpected completed source plan scope")
            for key, rel in (
                ("base", "configs/base.yaml"),
                ("matrix", "configs/experiment_matrix.yaml"),
                ("dag", "configs/artifact_dag.yaml"),
                ("orchestrator", "scripts/run_campaign.py"),
                ("evidence_wrapper", "scripts/run_with_evidence.py"),
            ):
                if (
                    conf[f"{key}_path"] != str(project / rel)
                    or conf[f"{key}_sha256"] != frozen[rel]["sha256"]
                ):
                    raise ValueError("Completed plan source path/hash mismatch")
            if name in NEW_TASKS and tuple(names[-len(NEW_TASKS[name]) :]) != NEW_TASKS[name]:
                raise ValueError("Completed task names differ from the declared v10 boundary")
        plans[name] = plan
    failed = plans["full_D"]["commands"][0]
    expected_argv = [
        str(project / "scripts/build_retrieval_cache.py"),
        "--config",
        str(project / "configs/base.yaml"),
        "--data-root",
        str(root / "artifacts/data"),
        "--output-root",
        str(root / "artifacts/retrieval"),
        "--dataset",
        "hotpotqa",
        "--selection",
        "test",
        "--retriever",
        "bm25",
        "--workers",
        "32",
    ]
    if (
        failed["task_id"] != FAILED_TASK
        or failed["argv"][1:] != expected_argv
        or failed["entrypoint_sha256"] != frozen["scripts/build_retrieval_cache.py"]["sha256"]
        or state["active_argv"][1] != str(project / DISPATCH_PATH)
        or native._arg(SimpleNamespace(argv=state["active_argv"]), "--phase") != "D"
        or native._arg(SimpleNamespace(argv=state["active_argv"]), "--plan-output")
        != str(state_path.parent / "plans/full_D.json")
        or plans["full_D"]["configuration"]["official_config_sha256"]
        != state["identity"]["official_config_sha256"]
    ):
        raise ValueError("Failure is not the original first BM25 worker CLI rejection")
    ledger = Path(proof["source_receipt_ledger_path"])
    if ledger != root / "evidence/execution_receipts.jsonl":
        raise ValueError("Receipt ledger is outside source campaign")
    actual = Counter(stable_hash(r) for r in iter_jsonl(ledger))
    expected = {
        raw["task_id"]: (raw["argv"], 0)
        for name, ids in NEW_TASKS.items()
        for raw in plans[name]["commands"]
        if raw["task_id"] in ids
    }
    for phase in NEW_TASKS:
        started = [
            e
            for e in state["events"]
            if e.get("event") == "stage_started" and e.get("active_phase") == phase
        ]
        finished = [
            e
            for e in state["events"]
            if e.get("event") == "stage_finished" and e.get("active_phase") == phase
        ]
        if len(started) != 1 or len(finished) != 1 or finished[0].get("return_code") != 0:
            raise ValueError("Completed source phase lacks its unique successful event pair")
        command = started[0]["active_argv"]
        if (
            command[1] != str(project / "scripts/run_campaign.py")
            or native._arg(SimpleNamespace(argv=command), "--phase") != phase[-1]
            or native._arg(SimpleNamespace(argv=command), "--plan-output")
            != str(state_path.parent / "plans" / f"{phase}.json")
        ):
            raise ValueError("Completed enclosing phase command differs from bound source plan")
        expected[f"{state['attempt_id']}.{phase}"] = (command, 0)
    expected[FAILED_TASK] = (failed["argv"], 1)
    expected[f"{state['attempt_id']}.full_D"] = (state["active_argv"], 1)
    receipts = proof["boundary_receipts"]
    if len(receipts) != len(expected) or {r["name"] for r in receipts} != expected.keys():
        raise ValueError("Missing completed child or actual BM25/whole-D failure receipts")
    for row in receipts:
        command, code = expected[row["name"]]
        log = Path(row["log_path"])
        if (
            actual[stable_hash(row)] != 1
            or row["command"] != command
            or row["return_code"] != code
            or not native._timestamp(state["started_at_utc"])
            <= native._timestamp(row["started_at_utc"])
            <= native._timestamp(row["finished_at_utc"])
            <= native._timestamp(state["finished_at_utc"])
            or not log.is_relative_to(root / "logs")
            or log.is_symlink()
            or str(log.resolve()) != str(log)
            or file_sha256(log) != row["log_sha256"]
        ):
            raise ValueError("Original successful/failed receipt or log changed")
        if row["name"] == FAILED_TASK and FAILURE_TEXT not in log.read_text():
            raise ValueError("Failure log lacks the exact pre-retrieval CLI guard")
    if stable_hash(receipts) != proof["boundary_receipts_sha256"]:
        raise ValueError("Boundary receipt digest mismatch")
    return plans, state


def _model_checkpoints(task, campaign, indexed):
    primary, usage = [spec.resolved for spec in task.outputs]
    manifest, usage_manifest = validate_artifact(primary), validate_artifact(usage)
    context = task.context
    ids = read_json(
        campaign.paths.root
        / "artifacts/data"
        / context["dataset"]
        / "ids"
        / f"{context['selection']}.json"
    )["question_ids"]
    if len(ids) != 1000 or len(set(ids)) != 1000 or context["selection"] != "gate_expanded":
        raise ValueError("Expanded model checkpoint scope is not the fixed 1000 IDs")
    initial = task.category.startswith("generate_candidates_")
    graph = task.category == "extract_fixed_7b_graph"
    model = context.get("model")
    rows, item_files = generation._checkpoint_rows(
        Path(task.checkpoint_roots[0]),
        ids,
        manifest.stage,
        manifest.config_hash,
        flatten=initial,
        model=model if not graph else None,
        strategies=campaign.config.require("generation.strategies"),
    )
    trace, trace_files = generation._checkpoint_rows(
        Path(task.checkpoint_roots[1]),
        ids,
        usage_manifest.stage,
        usage_manifest.config_hash,
        flatten=True,
        model=model if not graph else None,
    )
    owned = item_files | trace_files
    actual = {
        p for p in indexed if any(Path(p).is_relative_to(Path(d)) for d in task.checkpoint_roots)
    }
    if (
        actual != owned
        or rows != list(iter_jsonl(primary))
        or trace != list(iter_jsonl(usage))
        or len(trace) != usage_manifest.record_count
    ):
        raise ValueError("Expanded checkpoint/canonical/usage closure mismatch")
    if graph:
        for row in rows:
            if row.get("analysis", {}).get("question_id") != row["question_id"]:
                raise ValueError("Inner graph analysis question identity mismatch")
        if any(r.get("question_id") not in set(ids) for r in trace):
            raise ValueError("Graph usage question identity mismatch")
    else:
        generation._validate_attempt_usage(rows, trace, initial=initial)
    return {
        "question_count": len(ids),
        "checkpoint_file_count": len(owned),
        "usage_record_count": len(trace),
        "record_count": len(rows),
    }, owned


def _expanded_ledger_context(task):
    """Keep method replicates and inner candidate identities distinct after materialization."""
    result_path, usage_path, candidates_path = [spec.resolved for spec in task.outputs]
    results = list(iter_jsonl(result_path))
    expected_context = {
        "model_id": "llama3-8b-instruct",
        "dataset": "hotpotqa",
        "selection": "gate_expanded",
        "split": "gate_dev",
        "retriever": "bm25",
    }
    keys = ("question_id", "registry_method", "replicate_id")
    context_keys = (
        *keys,
        *expected_context,
        "method",
        "pool_hash",
        "evidence_hash",
        "ranked_evidence_hash",
    )
    by_key = {}
    for row in results:
        key = tuple(row[k] for k in keys)
        if key in by_key or any(row.get(k) != v for k, v in expected_context.items()):
            raise ValueError("Expanded result method/replicate context mismatch")
        by_key[key] = row
    slots = {key: [] for key in by_key}
    for path in (usage_path, candidates_path):
        for row in iter_jsonl(path):
            key = tuple(row.get(k) for k in keys)
            result = by_key.get(key)
            if result is None or any(row.get(k) != result.get(k) for k in context_keys):
                raise ValueError("Expanded inner usage/candidate context differs from result")
            if path == candidates_path:
                if row.get("generation_seed") != result.get("generation_seed"):
                    raise ValueError("Expanded candidate seed differs from its method replicate")
                slots[key].append((row.get("candidate_index"), row.get("generation_round")))
    for key, identities in slots.items():
        if (
            len(identities) != len(set(identities))
            or identities[:5] != [(i, 0) for i in range(5)]
            or (key[1] != "full_gcro" and len(identities) != 5)
            or (key[1] == "full_gcro" and identities[5:] not in ([], [(5, 1)]))
        ):
            raise ValueError(
                "Expanded candidates must preserve five slots and optional sole regeneration"
            )


def _assert_closure(indexed, ancestor, owned, full_plan):
    old = {r["path"] for r in ancestor["artifact_files"]}
    if set(indexed) != old | owned:
        raise ValueError("Import contains missing or orphan files outside completed v10 stages")
    root_prefixes = {}
    for task in full_plan["commands"]:
        for spec in task["outputs"]:
            if spec["path"] in indexed or str(upstream._sidecar(Path(spec["path"]))) in indexed:
                raise ValueError(
                    "Failed full_D plan must have no published output in source inventory"
                )
        for directory in task.get("checkpoint_roots", []):
            root = Path(directory)
            root_prefixes.setdefault(root.anchor, {}).setdefault(len(root.parts), set()).add(
                root.parts
            )
    # This campaign runs on POSIX. Anchor matching preserves Path.is_relative_to's
    # distinction between relative '.' and absolute '/' (including the '//' anchor).
    # Every inventory path is split once; prefix sets preserve lexical '..' semantics.
    for name in indexed:
        path = Path(name)
        if any(
            path.parts[:depth] in prefixes
            for depth, prefixes in root_prefixes.get(path.anchor, {}).items()
        ):
            raise ValueError("Failed full_D plan must have no source checkpoints")


def _native_workspaces(proof, source, raw, state, indexed, ancestor, results, items):
    """Bind only 171 newly committed workspaces; old 11 remain unknown-cost attempts."""
    old_files = {r["path"] for r in ancestor["artifact_files"]}
    task = SimpleNamespace(argv=raw["argv"])
    ids = read_json(native._arg(task, "--selection-ids"))["question_ids"]
    adapter = read_json(native._arg(task, "--official-adapter-config"))["lightrag_controlled"]
    command = adapter["command"]
    workspace_root = Path(command[command.index("--workspace-root") + 1])
    if not workspace_root.is_relative_to(Path(proof["campaign_root"]) / "runs"):
        raise ValueError("Native workspace root is outside campaign")
    namespace = raw["environment"]["GCRO_OFFICIAL_RUN_NAMESPACE"]
    namespace_component = _path_identity_component(namespace, label="GCRO_OFFICIAL_RUN_NAMESPACE")
    model = raw["context"]["model"]
    model_root = (
        workspace_root
        / namespace_component
        / _path_identity_component("lightrag_controlled", label="method")
        / _path_identity_component(model, label="model_id")
    )
    scope_files = {p for p in set(indexed) - old_files if Path(p).is_relative_to(model_root)}
    manifests = sorted(Path(p) for p in scope_files if Path(p).name == "gcro_request_manifest.json")
    if len(manifests) != 171 or len(ids) != 300 or model != "qwen2.5-7b-instruct":
        raise ValueError("New native attempts must be the 171 remaining Qwen7 questions")
    committed = {
        r["question_id"]: r for r in results if r["registry_method"] == "lightrag_controlled"
    }
    runtime = {"__name__": "_bm25_worker_archived_runtime", "__file__": native.RUNTIME_PATH}
    # Frozen stdlib-only module; no factories, model requests or parser replay invoked.
    exec(
        compile(
            native._archived_runtime(proof["source_archive_path"]), native.RUNTIME_PATH, "exec"
        ),
        runtime,
    )
    expected_runtime = native._runtime_manifest(model, adapter, runtime)
    seen, rows = set(), []
    for path in manifests:
        request = read_json(path)
        qid = request.get("question_id")
        if qid not in ids[129:] or qid in seen or qid not in committed:
            raise ValueError(
                "New native attempt is not uniquely committed in the remaining selection"
            )
        seen.add(qid)
        item, workspace = items[qid], path.parent
        key = item.isolated_workspace_key(item.evidence_documents, namespace="lightrag_controlled")
        expected = {
            "question_id": qid,
            "question_pool_hash": item.question_pool_hash,
            "corpus_hash": item.evidence_hash,
            "workspace_key": key,
            "method": "lightrag_controlled",
            "model_id": model,
            "run_namespace": namespace,
            "namespace_component": namespace_component,
            "request_id": f"{qid}:lightrag_controlled:{key[:16]}",
            "protocol_version": "gcro-official-baseline-v1",
            "state": "started",
            "attempt_id": workspace.name,
        }
        started, complete_path, runtime_path = [
            workspace / name
            for name in (
                "gcro_attempt_started.json",
                "gcro_attempt_complete.json",
                "gcro_official_runtime_manifest.json",
            )
        ]
        if (
            any(request.get(k) != v for k, v in expected.items())
            or workspace.parent != model_root / key / "attempts"
            or not workspace.name.startswith("attempt-")
            or any(str(p) not in scope_files for p in (started, complete_path, runtime_path))
            or read_json(started) != request
            or read_json(runtime_path) != expected_runtime
        ):
            raise ValueError("New native request/evidence/runtime identity mismatch")
        complete = read_json(complete_path)
        if (
            complete.get("state") != "complete"
            or any(
                complete.get(k) != request[k]
                for k in (
                    "protocol_version",
                    "request_id",
                    "method",
                    "model_id",
                    "workspace_key",
                    "worker_pid",
                )
            )
            or len(complete.get("response_sha256", "")) != 64
            or not native._timestamp(state["started_at_utc"])
            <= native._timestamp(request["started_at_utc"])
            <= native._timestamp(complete["completed_at_utc"])
            <= native._timestamp(state["finished_at_utc"])
        ):
            raise ValueError("New native attempt completion or launch interval mismatch")
        data = workspace / "lightrag_state" / key
        docs_path, cache_path = (
            data / "kv_store_full_docs.json",
            data / "kv_store_llm_response_cache.json",
        )
        if any(str(p) not in scope_files for p in (docs_path, cache_path)):
            raise ValueError("New native evidence/query cache missing")
        docs = read_json(docs_path)
        expected_docs = {
            d.document_id: native._native_document_text(
                f"Title: {d.title.strip()}\n\n{d.text.strip()}"
                if d.title.strip()
                else d.text.strip()
            )
            for d in item.evidence_documents
        }
        if (
            not 1 <= len(expected_docs) <= 5
            or set(docs) != set(expected_docs)
            or any(
                docs[k].get("content") != v or docs[k].get("file_path") != k
                for k, v in expected_docs.items()
            )
        ):
            raise ValueError("New native documents differ from original shared evidence")
        query = [(k, v) for k, v in read_json(cache_path).items() if ":query:" in k]
        if len(query) != 1 or query[0][1].get("original_prompt") != item.question.strip():
            raise ValueError("New native query cache question mismatch")
        raw_text = query[0][1].get("return")
        metadata = committed[qid]["metadata"]
        if (
            not isinstance(raw_text, str)
            or metadata.get("native_raw_response") != raw_text
            or metadata.get("workspace") != str(workspace)
        ):
            raise ValueError("New native raw response does not match its committed checkpoint")
        rows.append(
            {
                "question_id": qid,
                "workspace": str(workspace),
                "request_manifest": generation._row(path),
                "complete_marker": generation._row(complete_path),
                "runtime_manifest": generation._row(runtime_path),
                "query_cache": generation._row(cache_path),
                "raw_response_sha256": hashlib.sha256(raw_text.encode()).hexdigest(),
                "committed_result_available_for_resume": True,
            }
        )
    if seen != set(ids[129:]) or scope_files != {
        p for p in scope_files if any(Path(p).is_relative_to(m.parent) for m in manifests)
    }:
        raise ValueError("New native workspace closure has missing questions or orphan files")
    old_native = ancestor["native_workspace_audit"]
    if (
        old_native["uncommitted_attempt_count"] != 11
        or old_native["uncommitted_usage_tokens"] is not None
    ):
        raise ValueError("Historical unknown native costs must remain unknown")
    return {
        "new_committed_attempt_count": 171,
        "new_uncommitted_attempt_count": 0,
        "historical_attempt_count": old_native["native_attempt_count"],
        "historical_uncommitted_attempt_count": 11,
        "historical_uncommitted_usage_tokens": None,
        "historical_uncommitted_state_reused": False,
        "historical_native_audit_sha256": stable_hash(old_native),
        "total_preserved_attempt_count": old_native["native_attempt_count"] + 171,
        "total_committed_native_question_count": old_native["committed_native_answer_count"] + 171,
        "new_attempts": rows,
        "new_workspace_files_sha256": stable_hash([indexed[p] for p in sorted(scope_files)]),
        "interpretation": (
            "171 new physical attempts have committed result checkpoints; original 11 "
            "uncommitted attempts remain separate evidence with unknown provider costs, "
            "not recovered responses. Native parser and runtime are unchanged from v10."
        ),
    }, scope_files


def audit_completed_stages(proof, source, plans, state, indexed, ancestor):
    root, project = Path(proof["campaign_root"]), Path(source["project_root"])
    runner = validation._load_script(project, "run_campaign")
    config = ExperimentConfig.from_files(project / "configs/base.yaml")
    frozen = upstream._inventory_index(source["code_inventory"])
    audits, observations, owned, native_scope = [], [], set(), None
    for name in PLAN_COUNTS:
        plan = plans[name]
        paths = runner.CampaignPaths(**{k: Path(v) for k, v in plan["paths"].items()})
        if (
            paths.root != root
            or paths.project_root != project
            or config.hash != plan["configuration"]["base_config_hash"]
        ):
            raise ValueError("Completed campaign paths/config differ from frozen source")
        campaign = SimpleNamespace(config=config, paths=paths, resume=True)
        for raw in plan["commands"]:
            task = _task(runner, raw)
            rel = Path(task.argv[1]).relative_to(project).as_posix()
            if (
                raw["entrypoint_sha256"] != frozen[rel]["sha256"]
                or runner.observe_task(campaign, task) != "validated_reusable"
            ):
                raise ValueError(f"Completed task cannot be validated: {task.task_id}")
            observations.append(
                {"plan": name, "task_id": task.task_id, "status": "validated_reusable"}
            )
            if task.task_id not in NEW_TASKS.get(name, ()):
                continue
            extra = {}
            if task.task_id == native.PARTIAL_TASK:
                extra, files, results, items = native._baseline_checkpoints(
                    project, task, indexed, partial=False
                )
                owned |= files
                native_scope = (raw, results, items)
            elif task.task_id == NEW_TASKS["gate2_dev1000_C"][0]:
                extra, files = validation._baseline_checkpoints(project, campaign, task)
                if extra["checkpoint_unit_count"] != 5000:
                    raise ValueError(
                        "Expanded baseline requires 1000 × five method/replicate units"
                    )
                if {
                    p
                    for p in indexed
                    if any(Path(p).is_relative_to(Path(d)) for d in task.checkpoint_roots)
                } != files:
                    raise ValueError("Expanded baseline checkpoint directory is not exact")
                _expanded_ledger_context(task)
                owned |= files
            elif task.checkpoint_roots:
                if name != "gate2_dev1000_B":
                    raise ValueError("Unexpected new checkpoint task")
                extra, files = _model_checkpoints(task, campaign, indexed)
                owned |= files
            for spec in task.outputs:
                owned.update((str(spec.resolved), str(upstream._sidecar(spec.resolved))))
            audits.append(
                {
                    "phase": plan["phase"],
                    "task_id": task.task_id,
                    "category": task.category,
                    "status": "validated_reusable",
                    "outputs": [generation._row(s.resolved) for s in task.outputs],
                    **extra,
                }
            )
    if len(observations) != 71 or len(audits) != 14 or native_scope is None:
        raise ValueError("Expected 71 completed observations and exactly 14 newly completed tasks")
    raw, results, items = native_scope
    native_audit, native_files = _native_workspaces(
        proof, source, raw, state, indexed, ancestor, results, items
    )
    old_partial = ancestor["partial_checkpoint_audit"]
    small = next(a for a in audits if a["task_id"] == native.PARTIAL_TASK)
    if (
        old_partial["checkpoint_unit_count"] != 387
        or small["checkpoint_unit_count"] != 900
        or small["question_ids"][:129] != old_partial["question_ids"]
        or not set(old_partial["checkpoint_files"]) <= set(small["checkpoint_files"])
    ):
        raise ValueError(
            "Original 129 × three partial units were not preserved in the completed batch"
        )
    partial = {
        "status": "previous_partial_now_completed",
        "original_committed_question_count": 129,
        "original_checkpoint_unit_count": 387,
        "current_committed_question_count": 300,
        "current_checkpoint_unit_count": 900,
        "canonical_output_published": True,
        "original_partial_audit_sha256": stable_hash(old_partial),
        "original_checkpoint_bytes_preserved": True,
    }
    return audits, observations, partial, native_audit, owned | native_files


def validate_full_bm25_worker_import(proof_path, snapshot=None, require_exact_inventory=False):
    path = Path(proof_path).expanduser().resolve()
    manifest, proof = validate_artifact(path), read_json(path)
    if (
        manifest.stage != FULL_BM25_WORKER_STAGE
        or manifest.record_count != 1
        or proof.get("protocol") != FULL_BM25_WORKER_PROTOCOL
        or proof.get("status") != "passed"
        or proof.get("import_scope") != IMPORT_SCOPE
        or proof.get("candidate_artifacts_imported") is not True
        or proof.get("full_bm25_worker_only_import") is not True
        or proof.get("records_regenerated") is not False
    ):
        raise ValueError("Not a complete full-BM25-worker import proof")
    source_path = Path(proof["source_snapshot_path"])
    if (
        validate_artifact(source_path).stage != "snapshot_campaign_inputs"
        or file_sha256(source_path) != proof["source_snapshot_sha256"]
        or file_sha256(upstream._sidecar(source_path)) != proof["source_snapshot_manifest_sha256"]
        or file_sha256(proof["source_archive_path"]) != proof["source_archive_sha256"]
    ):
        raise ValueError("BM25 worker source freeze/archive identity changed")
    source = read_json(source_path)
    if (
        stable_hash(proof["target_code_inventory"]) != proof["target_code_inventory_sha256"]
        or audit_full_bm25_worker_source(
            source, proof["target_code_inventory"], proof["source_archive_path"]
        )
        != proof["source_change_audit"]
    ):
        raise ValueError("BM25 worker source-change audit differs")
    mount = source.get("compatible_artifact_import")
    if mount != proof.get("ancestor_import"):
        raise ValueError("BM25 worker proof must preserve the original v10 mount")
    ancestor = native.validate_native_numeric_import(mount["path"], snapshot=source)
    if (
        proof.get("ancestor_import_chain") != [mount, *ancestor["ancestor_import_chain"]]
        or ancestor["campaign_root"] != proof["campaign_root"]
    ):
        raise ValueError("BM25 worker ancestor chain differs")
    plans, state = _validate_boundary(proof, source)
    indexed = validation._validate_files(proof, ancestor, require_exact_inventory)
    audits, observations, partial, native_audit, owned = audit_completed_stages(
        proof, source, plans, state, indexed, ancestor
    )
    if (
        proof["completed_stage_audit"] != [*ancestor["completed_stage_audit"], *audits]
        or proof["completed_task_observations"] != observations
        or proof["partial_checkpoint_audit"] != partial
        or proof["native_workspace_audit"] != native_audit
    ):
        raise ValueError("BM25 worker completed/checkpoint/workspace audit differs")
    _assert_closure(indexed, ancestor, owned, plans["full_D"])
    validation._validate_scientific_context(proof, source, snapshot)
    if snapshot is not None:
        upstream._mounted_proof(path, snapshot)
    return proof


def build_full_bm25_worker_import(
    source_snapshot_path,
    source_archive,
    campaign_root,
    target_inventory,
    target_journal,
    source_failed_state,
    preserved_artifact_backup,
):
    source_path, root = Path(source_snapshot_path).resolve(), Path(campaign_root).resolve()
    source = read_json(source_path)
    if validate_artifact(source_path).stage != "snapshot_campaign_inputs":
        raise ValueError("BM25 worker source must be a frozen snapshot")
    state_path = Path(source_failed_state).resolve()
    state = read_json(state_path)
    ledger = root / "evidence/execution_receipts.jsonl"
    names = {n for values in NEW_TASKS.values() for n in values} | {
        FAILED_TASK,
        f"{state['attempt_id']}.full_D",
        *(f"{state['attempt_id']}.{phase}" for phase in NEW_TASKS),
    }
    receipts = [
        r
        for r in iter_jsonl(ledger)
        if r.get("name") in names
        and state["started_at_utc"] <= r["started_at_utc"] <= state["finished_at_utc"]
    ]
    rows = legacy.artifact_file_inventory(root)
    mount = source["compatible_artifact_import"]
    ancestor = read_json(mount["path"])
    plans = {
        name: {
            "file": generation._row(state_path.parent / "plans" / f"{name}.json"),
            "manifest": generation._row(
                upstream._sidecar(state_path.parent / "plans" / f"{name}.json")
            ),
        }
        for name in (*PLAN_COUNTS, "full_D")
    }
    proof = {
        "protocol": FULL_BM25_WORKER_PROTOCOL,
        "status": "passed",
        "campaign_root": str(root),
        "source_snapshot_path": str(source_path),
        "source_snapshot_sha256": file_sha256(source_path),
        "source_snapshot_manifest_sha256": file_sha256(upstream._sidecar(source_path)),
        "source_archive_path": str(Path(source_archive).resolve()),
        "source_archive_sha256": file_sha256(source_archive),
        "target_code_inventory": target_inventory,
        "target_code_inventory_sha256": stable_hash(target_inventory),
        "scientific_input_identity_sha256": stable_hash(legacy.scientific_input_identity(source)),
        "source_journal_environment": source["model_transport_environment"][
            "GCRO_MODEL_JOURNAL_ROOT"
        ],
        "target_journal_environment": target_journal,
        "source_change_audit": audit_full_bm25_worker_source(
            source, target_inventory, source_archive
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
        "full_bm25_worker_only_import": True,
        "records_regenerated": False,
        "import_scope": IMPORT_SCOPE,
        "interpretation": (
            "Preserve all completed standard A/B/C and Gate2 expanded A/B/C bytes. The "
            "failed first full-D command rejected unsupported BM25 workers before output "
            "or model calls. Original partial checkpoints now form a complete batch; 11 "
            "older uncommitted native attempts remain separate unknown-cost evidence. "
            "This proof performs no retrieval, generation, tuning, QA or statistical "
            "recomputation."
        ),
    }
    plans, state = _validate_boundary(proof, source)
    indexed = {r["path"]: r for r in rows}
    audits, observations, partial, native_audit, owned = audit_completed_stages(
        proof, source, plans, state, indexed, ancestor
    )
    _assert_closure(indexed, ancestor, owned, plans["full_D"])
    proof.update(
        completed_stage_audit=[*ancestor["completed_stage_audit"], *audits],
        completed_task_observations=observations,
        partial_checkpoint_audit=partial,
        native_workspace_audit=native_audit,
    )
    return proof
