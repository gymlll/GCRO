"""Preserve v9 outputs across exact native JSON-number lexeme acceptance.

Committed outputs are revalidated, never regenerated. Native workspaces without a
committed checkpoint remain attempt evidence; their missing provider cost is unknown.
"""

from __future__ import annotations

import hashlib
import html
import re
import tarfile
from collections import Counter
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from . import diversity_validation_provenance as diversity
from . import generation_provenance as generation
from . import provenance as legacy
from . import upstream_provenance as upstream
from . import validation_provenance as validation
from .baselines import group_retrieval_hits, project_baseline_input
from .baselines.workers.common import _path_identity_component
from .config import ExperimentConfig
from .io import file_sha256, iter_jsonl, read_json, stable_hash, validate_artifact

NATIVE_NUMERIC_PROTOCOL = "gcro-native-numeric-short-answer-lexeme-import-v1"
NATIVE_NUMERIC_STAGE = "audit_native_numeric_import"
RUNTIME_PATH = "deployments/official_baselines/gcro_official_runtime.py"
NUMERIC_BEFORE = b"        value = json.loads(text)\n"
NUMERIC_AFTER = b"        value = json.loads(text, parse_int=str, parse_float=str)\n"
PLUMBING_FILES = frozenset(
    {
        "src/gcro/native_numeric_provenance.py",
        "scripts/audit_native_numeric_import.py",
        "tests/test_native_numeric_artifact_import.py",
        "tests/test_native_numeric_short_answer.py",
        "tests/test_native_numeric_import_launch.py",
        "src/gcro/artifact_imports.py",
        "scripts/run_complete_campaign.py",
        "scripts/build_experiment_report.py",
        "docs/COMPATIBLE_ARTIFACT_IMPORT.md",
        "docs/RUN_ORDER.md",
        "docs/TAKEOVER_DECISIONS.md",
        "docs/OFFICIAL_GRAPH_RUNTIME.md",
    }
)
REQUIRED_FILES = diversity.REQUIRED_FILES | frozenset(
    {
        RUNTIME_PATH,
        "src/gcro/diversity_validation_provenance.py",
        "src/gcro/baselines/official.py",
        "src/gcro/baselines/workers/common.py",
        "src/gcro/baselines/workers/lightrag_worker.py",
        "scripts/run_baselines.py",
    }
)
NEW_TASKS = (
    "c40_gate2_decision",
    "c10_gate3_large_baselines_qwen2.5-32b-instruct_bm25_hotpotqa_gate_hotpotqa",
    "c20_gate3_large_qa_qwen2.5-32b-instruct_hotpotqa",
    "c30_gate3_large_statistics_qwen2.5-32b-instruct_hotpotqa",
)
PARTIAL_TASK = "c10_gate3_small_reference_baselines_qwen2.5-7b-instruct_bm25_hotpotqa_gate_hotpotqa"
FAILED_QUESTION = "5ae1d32a554299492dc91b9c"
IMPORT_SCOPE = "unchanged_v9_completed_outputs_and_committed_partial_checkpoints"


def _archived_runtime(archive):
    with tarfile.open(archive, "r:gz") as handle:
        stream = handle.extractfile(f"code/{RUNTIME_PATH}")
        if stream is None:
            raise ValueError("Archived native runtime is absent")
        return stream.read()


def audit_native_numeric_source(source, target_inventory, archive):
    before = upstream._inventory_index(source["code_inventory"])
    after = upstream._inventory_index(target_inventory)
    if stable_hash(source["code_inventory"]) != source["code_inventory_sha256"]:
        raise ValueError("Native numeric source inventory digest mismatch")
    if not REQUIRED_FILES <= before.keys() & after.keys() or before.keys() - after.keys():
        raise ValueError("Required scientific or historical import dependency absent")
    changed = sorted(n for n in before.keys() | after.keys() if before.get(n) != after.get(n))
    if RUNTIME_PATH not in changed or set(changed) - PLUMBING_FILES - {RUNTIME_PATH}:
        raise ValueError("Source changes exceed exact numeric-parser/plumbing allowlist")
    archived = generation._archive_contents(Path(archive), prefix="code/")
    for name, row in before.items():
        if name.startswith(upstream.SOURCE_PREFIXES):
            if archived.get(f"code/{name}") != (row["size_bytes"], row["sha256"]):
                raise ValueError(f"Frozen source archive mismatch: {name}")
    old = _archived_runtime(archive)
    if old.count(NUMERIC_BEFORE) != 1 or NUMERIC_AFTER in old:
        raise ValueError("Source lacks the unique original native answer parser line")
    expected = old.replace(NUMERIC_BEFORE, NUMERIC_AFTER, 1)
    target = after[RUNTIME_PATH]
    if (len(expected), hashlib.sha256(expected).hexdigest()) != (
        target["size_bytes"],
        target["sha256"],
    ):
        raise ValueError("Native runtime must equal the one exact numeric-lexeme replacement")
    dependencies = [
        before[n]
        for n in sorted(before)
        if n.startswith(upstream.SOURCE_PREFIXES) and n not in PLUMBING_FILES and n != RUNTIME_PATH
    ]
    return {
        "changed_files": changed,
        "source_change_allowlist": sorted(PLUMBING_FILES | {RUNTIME_PATH}),
        "dependency_files": dependencies,
        "dependency_inventory_sha256": stable_hash(dependencies),
        "old_runtime_sha256": before[RUNTIME_PATH]["sha256"],
        "new_runtime_sha256": target["sha256"],
        "exact_replacements": 1,
        "parser_acceptance_changed": True,
        "previous_published_outputs_equivalent": True,
        "generation_prompts_budgets_scoring_and_QA_changed": False,
        "interpretation": (
            "Accept already emitted JSON-number lexemes as answer text; retain existing strings, "
            "all other parsing branches, native calls, prompts, budgets and scientific outputs. "
            "Published native answers are separately replayed under both parsers."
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
        raise ValueError("Import is not bound to failed v9 standard_C")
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
    names = [t["task_id"] for t in plan["commands"]]
    if (
        manifest.stage != "campaign_plan"
        or plan.get("phase") != "C"
        or plan.get("campaign_kind") != "pre_gate"
        or len(names) != 14
        or len(names) != len(set(names))
        or tuple(names[:6]) != (*validation.C_PREFIX, *diversity.NEW_TASKS)
        or tuple(names[6:10]) != NEW_TASKS
        or names[10] != PARTIAL_TASK
    ):
        raise ValueError("Unexpected completed/partial native failure scope")
    frozen = upstream._inventory_index(source["code_inventory"])
    project = Path(source["project_root"])
    conf = plan["configuration"]
    for pk, hk, name in (
        ("base_path", "base_sha256", "configs/base.yaml"),
        ("matrix_path", "matrix_sha256", "configs/experiment_matrix.yaml"),
        ("dag_path", "dag_sha256", "configs/artifact_dag.yaml"),
        ("orchestrator_path", "orchestrator_sha256", "scripts/run_campaign.py"),
        ("evidence_wrapper_path", "evidence_wrapper_sha256", "scripts/run_with_evidence.py"),
    ):
        if conf[pk] != str(project / name) or conf[hk] != frozen[name]["sha256"]:
            raise ValueError("Phase C plan does not match source freeze")
    ledger = Path(proof["source_receipt_ledger_path"])
    if ledger != root / "evidence/execution_receipts.jsonl":
        raise ValueError("Receipt ledger is outside source campaign")
    actual = Counter(stable_hash(r) for r in iter_jsonl(ledger))
    expected = {t["task_id"]: (t["argv"], 0) for t in plan["commands"][6:10]}
    expected[PARTIAL_TASK] = (plan["commands"][10]["argv"], 1)
    expected[f"{attempt}.standard_C"] = (state["active_argv"], 1)
    receipts = proof["boundary_receipts"]
    if len(receipts) != 6 or {r["name"] for r in receipts} != expected.keys():
        raise ValueError("Missing completed stages or native/whole-C failure receipt")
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
            raise ValueError("Original native-production/failure receipt changed")
        if r["name"] == PARTIAL_TASK and (
            "Native query JSON has no non-empty short answer" not in log.read_text()
        ):
            raise ValueError("Native failure log does not contain the original parser failure")
    if stable_hash(receipts) != proof["boundary_receipts_sha256"]:
        raise ValueError("Boundary receipt digest mismatch")
    return plan, state


def _task(runner, raw):
    kwargs = {f.name: raw[f.name] for f in fields(runner.CampaignTask) if f.name in raw}
    kwargs.update(
        phase="C",
        outputs=[runner.OutputSpec(**v) for v in raw["outputs"]],
        required_inputs=[runner.OutputSpec(**v) for v in raw["required_inputs"]],
    )
    return runner.CampaignTask(**kwargs)


def _arg(task, flag, default=None):
    return task.argv[task.argv.index(flag) + 1] if flag in task.argv else default


def _baseline_configuration(project, task):
    """Reconstruct original checkpoint input/config hashes without loading a model."""
    producer = validation._load_script(project, "run_baselines")
    methods = producer._unique_methods(
        [task.argv[i + 1] for i, value in enumerate(task.argv) if value == "--method"]
    )
    if methods != ["lightrag_controlled", "multi_prompt_no_graph", "full_gcro"]:
        raise ValueError("Native import requires the frozen Gate3 three-method family")
    args = SimpleNamespace(
        model_id=_arg(task, "--model-id"),
        deterministic_seed=int(_arg(task, "--deterministic-seed", 42)),
        self_consistency_seeds=producer._parse_seeds(
            _arg(task, "--self-consistency-seeds", "42,43,44")
        ),
        tot_seeds=producer._parse_seeds(_arg(task, "--tot-seeds", "42,43,44")),
        max_output_tokens=int(_arg(task, "--max-output-tokens", 256)),
        max_json_repairs=int(_arg(task, "--max-json-repairs", 1)),
        retrieval_top_k=int(_arg(task, "--retrieval-top-k", 5)),
        tot_depth=int(_arg(task, "--tot-depth", 2)),
        tot_samples_per_parent=int(_arg(task, "--tot-samples-per-parent", 3)),
        tot_beam_width=int(_arg(task, "--tot-beam-width", 2)),
        tot_generation_temperature=float(_arg(task, "--tot-generation-temperature", 0.7)),
        tot_evaluation_temperature=float(_arg(task, "--tot-evaluation-temperature", 0)),
        tot_document_scope=_arg(task, "--tot-document-scope", "evidence"),
        tot_maximum_http_requests=None,
        gateway_factory=_arg(task, "--gateway-factory"),
        batched_gateway_factory=_arg(task, "--batched-gateway-factory"),
        gcro_executor_factory=_arg(task, "--gcro-executor-factory"),
        official_adapter_config=_arg(task, "--official-adapter-config"),
        retrieval=_arg(task, "--retrieval"),
    )
    payload = task.context["executor_config_payload"]
    executor_path = Path(task.context["executor_config_path"])
    m = validate_artifact(
        executor_path,
        expected_config={"task_id": task.task_id, "payload_sha256": stable_hash(payload)},
    )
    if m.stage != "campaign_executor_config" or read_json(executor_path) != payload:
        raise ValueError("Native baseline executor differs from its source plan")
    hashes = {
        k: file_sha256(payload[k])
        for k in (
            "experiment_config",
            "retrieval",
            "graphs",
            "candidates",
            "regeneration_candidates",
            "weights",
        )
    }
    hashes["executor_config"] = file_sha256(executor_path)
    inputs = {
        "questions": file_sha256(_arg(task, "--input")),
        "selection_ids": file_sha256(_arg(task, "--selection-ids")),
        "retrieval": file_sha256(args.retrieval),
        "official_adapter_config": file_sha256(args.official_adapter_config),
        **{f"gcro_executor_{k}": v for k, v in hashes.items()},
    }
    selection = read_json(_arg(task, "--selection-ids"))
    ids = selection["question_ids"]
    if len(ids) != 300 or len(set(ids)) != 300 or selection["name"] != "gate_hotpotqa":
        raise ValueError("Native import requires the original complete 300-question selection")
    run_config = producer._run_config(args, methods, gcro_executor_input_hashes=hashes)
    run_config.update(
        dataset=selection["dataset"],
        selection=selection["name"],
        root_split=selection["root_split"],
        selection_ids_sha256=stable_hash(ids),
    )
    retrieval = group_retrieval_hits(iter_jsonl(args.retrieval), maximum_hits_per_question=5)
    items = {
        r["question_id"]: project_baseline_input(
            r,
            evidence_override=retrieval[r["question_id"]].documents,
            retriever_override=retrieval[r["question_id"]].retriever,
        )
        for r in iter_jsonl(_arg(task, "--input"))
    }
    if set(items) != set(ids) or set(retrieval) != set(ids):
        raise ValueError("Native input/retrieval does not match the fixed Gate selection")
    return producer, args, methods, ids, items, run_config, inputs


def _check_payload_context(result, usage, slots, *, item, model, method):
    published = "gcro" if method == "full_gcro" else method
    expected = {
        "question_id": item.question_id,
        "method": published,
        "registry_method": method,
        "dataset": "hotpotqa",
        "selection": "gate_hotpotqa",
        "split": "tune",
        "model_id": model,
        "retriever": "bm25",
        "replicate_id": "deterministic",
        "pool_hash": item.pool_hash,
        "evidence_hash": item.evidence_hash,
        "ranked_evidence_hash": item.ranked_evidence_hash,
    }
    for row in [result, *usage, *slots]:
        if any(row.get(k) != v for k, v in expected.items()):
            raise ValueError("Native baseline checkpoint payload identity/context mismatch")
    expected_seed = None if method == "full_gcro" else 42
    if result.get("generation_seed") != expected_seed or any(
        row.get("generation_seed") != expected_seed for row in slots
    ):
        raise ValueError("Native baseline checkpoint changed its generation seed")
    identities = [(row.get("candidate_index"), row.get("generation_round")) for row in slots]
    if len(identities) != len(set(identities)) or any(
        not isinstance(index, int) or index < 0 or round_ not in (0, 1)
        for index, round_ in identities
    ):
        raise ValueError("Native baseline candidate slots are duplicated or malformed")


def _baseline_checkpoints(project, task, indexed, *, partial):
    producer, args, methods, ids, items, run_config, inputs = _baseline_configuration(project, task)
    count = 129 if partial else 300
    if partial and ids[129] != FAILED_QUESTION:
        raise ValueError("Partial committed prefix does not end at the actual failed question")
    directory = Path(_arg(task, "--checkpoint-dir"))
    checkpoint_config = {"run_config": run_config, "input_hashes": inputs}
    results, usage, candidates, files = [], [], [], set()
    for qid in ids[:count]:
        for method in methods:
            identity = {
                "question_id": qid,
                "method": method,
                "replicate_id": "deterministic",
                "generation_seed": None,
            }
            path = producer._checkpoint_path(directory, identity)
            if str(path) not in indexed or str(upstream._sidecar(path)) not in indexed:
                raise ValueError("Committed native checkpoint is missing from source inventory")
            manifest = validate_artifact(path, expected_config=checkpoint_config)
            if (
                manifest.stage != "run_baselines_checkpoint"
                or manifest.record_count != 1
                or manifest.input_hashes != inputs
            ):
                raise ValueError("Native checkpoint manifest does not match the frozen run")
            result, trace, slots = producer._load_checkpoint(
                path, checkpoint_config=checkpoint_config, identity=identity
            )
            _check_payload_context(
                result, trace, slots, item=items[qid], model=args.model_id, method=method
            )
            results.append(result)
            usage.extend(trace)
            candidates.extend(slots)
            files.update((str(path), str(upstream._sidecar(path))))
    if {p for p in indexed if Path(p).is_relative_to(directory)} != files:
        raise ValueError("Source checkpoint inventory exceeds the exact committed prefix")
    output_paths = [spec.resolved for spec in task.outputs]
    if partial:
        if any(str(p) in indexed or str(upstream._sidecar(p)) in indexed for p in output_paths):
            raise ValueError(
                "Partial native batch must not be represented as completed canonical output"
            )
    else:
        result_sha = file_sha256(output_paths[0])
        for row in usage:
            row.update(generation_source_sha256=result_sha, generation_source_stage="run_baselines")
            if not isinstance(row.get("metadata"), dict):
                raise ValueError("Baseline usage metadata is malformed")
            row["metadata"].update(
                generation_source_sha256=result_sha, generation_source_stage="run_baselines"
            )
        for rows, path in zip((results, usage, candidates), output_paths, strict=True):
            manifest = validate_artifact(path, expected_config=run_config)
            if rows != list(iter_jsonl(path)) or len(rows) != manifest.record_count:
                raise ValueError("Native canonical result/usage/candidates differ from checkpoints")
    return (
        {
            "task_id": task.task_id,
            "status": "committed_partial_only" if partial else "validated_reusable",
            "committed_question_count": count,
            "checkpoint_unit_count": len(results),
            "usage_record_count": len(usage),
            "candidate_record_count": len(candidates),
            "question_ids": ids[:count],
            "question_ids_sha256": stable_hash(ids[:count]),
            "checkpoint_files": sorted(files),
            "canonical_output_published": not partial,
            "usage_materialization": (
                "unchanged producer adds result SHA/stage at top level and metadata"
            ),
        },
        files,
        results,
        items,
    )


def _runtime_namespaces(archive):
    old = _archived_runtime(archive)
    namespaces = []
    for label, content in (("old", old), ("new", old.replace(NUMERIC_BEFORE, NUMERIC_AFTER, 1))):
        namespace = {"__name__": f"_native_numeric_audit_{label}", "__file__": RUNTIME_PATH}
        # Frozen deployment module imports only stdlib; its factories are not invoked.
        exec(compile(content, f"archived:{label}:{RUNTIME_PATH}", "exec"), namespace)
        namespaces.append(namespace)
    return namespaces


def _runtime_manifest(expected_model, adapter, old_runtime):
    env = adapter["environment"]
    return {
        "family": "lightrag",
        "runtime_contract_version": old_runtime["RUNTIME_CONTRACT_VERSION"],
        "model_id": expected_model,
        "temperature": 0.0,
        "provider_max_output_tokens": 256,
        "provider_max_output_tokens_scope": "final_answer_only",
        "intermediate_output_tokens": int(env["GCRO_OFFICIAL_INTERMEDIATE_MAX_OUTPUT_TOKENS"]),
        "intermediate_context_tokens": int(env["GCRO_OFFICIAL_CONTEXT_TOKENS"]),
        "intermediate_prompt_reserve_tokens": 2048,
        "seed": 42,
        "context_tokens": int(env["GCRO_OFFICIAL_CONTEXT_TOKENS"]),
        "query_mode": env["GCRO_LIGHTRAG_QUERY_MODE"],
        "top_k": int(env["GCRO_LIGHTRAG_TOP_K"]),
        "chunk_tokens": int(env["GCRO_OFFICIAL_CHUNK_TOKENS"]),
        "chunk_overlap_tokens": int(env["GCRO_OFFICIAL_CHUNK_OVERLAP_TOKENS"]),
        "embedding_model_id": old_runtime["BGE_MODEL_ID"],
        "embedding_dimension": old_runtime["BGE_DIMENSION"],
        "query_embedding_prefix": old_runtime["BGE_QUERY_PREFIX"],
        "reranker_enabled": False,
        "provider_retry_attempts": 0,
        "answer_format_protocol": old_runtime["SHORT_ANSWER_PROTOCOL"],
        "native_final_response_type": old_runtime["SHORT_ANSWER_FORMAT"],
        "native_final_response_format": {"type": "json_object"},
        "native_final_user_prompt": old_runtime["SHORT_ANSWER_FORMAT"],
        "answer_parser": "strict_native_json_answer_field",
        "method_preserved": ["native_indexing", "native_graph_search", "original_usage"],
        "method_modified": ["native_final_answer_format"],
    }


def _timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _native_document_text(value):
    """Replay pinned LightRAG pipeline.py's sanitize_text_for_encoding before storage."""
    value = html.unescape(value.strip())
    value = re.sub(r"[\uD800-\uDFFF\uFFFE\uFFFF]", "", value)
    return re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", value).strip()


def audit_native_workspaces(proof, plan, state, indexed, scopes):
    old_runtime, new_runtime = _runtime_namespaces(proof["source_archive_path"])
    audit, owned, replay = [], set(), []
    for raw_task, results, items in scopes:
        task_model = raw_task["context"]["model"]
        partial = raw_task["task_id"] == PARTIAL_TASK
        expected_count = 140 if partial else 300
        ids = read_json(
            next(
                v
                for i, v in enumerate(raw_task["argv"])
                if i and raw_task["argv"][i - 1] == "--selection-ids"
            )
        )["question_ids"]
        adapter_path = next(
            v
            for i, v in enumerate(raw_task["argv"])
            if i and raw_task["argv"][i - 1] == "--official-adapter-config"
        )
        adapter = read_json(adapter_path)["lightrag_controlled"]
        command = adapter["command"]
        root = Path(command[command.index("--workspace-root") + 1])
        if not root.is_relative_to(Path(proof["campaign_root"]) / "runs"):
            raise ValueError("Native workspace root is outside the frozen campaign")
        namespace = raw_task["environment"]["GCRO_OFFICIAL_RUN_NAMESPACE"]
        namespace_component = _path_identity_component(
            namespace, label="GCRO_OFFICIAL_RUN_NAMESPACE"
        )
        model_root = (
            root
            / namespace_component
            / _path_identity_component("lightrag_controlled", label="method")
            / _path_identity_component(task_model, label="model_id")
        )
        scope_files = {p for p in indexed if Path(p).is_relative_to(model_root)}
        manifests = sorted(
            Path(p) for p in scope_files if Path(p).name == "gcro_request_manifest.json"
        )
        if len(manifests) != expected_count:
            raise ValueError("Native attempt count differs from the preserved source boundary")
        committed = {r["question_id"]: r for r in results if r["method"] == "lightrag_controlled"}
        rows, seen_ids, complete_count = [], set(), 0
        for manifest_path in manifests:
            workspace = manifest_path.parent
            manifest = read_json(manifest_path)
            qid = manifest.get("question_id")
            if qid not in items or qid in seen_ids:
                raise ValueError("Native attempt repeats or leaves the fixed question selection")
            seen_ids.add(qid)
            item = items[qid]
            key = item.isolated_workspace_key(
                item.evidence_documents, namespace="lightrag_controlled"
            )
            expected = {
                "question_id": qid,
                "question_pool_hash": item.question_pool_hash,
                "corpus_hash": item.evidence_hash,
                "workspace_key": key,
                "method": "lightrag_controlled",
                "model_id": task_model,
                "run_namespace": namespace,
                "namespace_component": namespace_component,
                "request_id": f"{qid}:lightrag_controlled:{key[:16]}",
                "protocol_version": "gcro-official-baseline-v1",
                "state": "started",
                "attempt_id": workspace.name,
            }
            started_path = workspace / "gcro_attempt_started.json"
            runtime_path = workspace / "gcro_official_runtime_manifest.json"
            if (
                any(manifest.get(k) != v for k, v in expected.items())
                or workspace.parent != model_root / key / "attempts"
                or not workspace.name.startswith("attempt-")
                or str(started_path) not in indexed
                or read_json(started_path) != manifest
                or not _timestamp(state["started_at_utc"])
                <= _timestamp(manifest["started_at_utc"])
                <= _timestamp(state["finished_at_utc"])
                or str(runtime_path) not in indexed
                or read_json(runtime_path) != _runtime_manifest(task_model, adapter, old_runtime)
            ):
                raise ValueError("Native workspace request/runtime identity or budget mismatch")
            complete_path = workspace / "gcro_attempt_complete.json"
            complete = read_json(complete_path) if str(complete_path) in indexed else None
            if complete is not None:
                if (
                    any(
                        complete.get(k) != manifest[k]
                        for k in (
                            "protocol_version",
                            "request_id",
                            "method",
                            "model_id",
                            "workspace_key",
                            "worker_pid",
                        )
                    )
                    or complete.get("state") != "complete"
                    or not _timestamp(manifest["started_at_utc"])
                    <= _timestamp(complete["completed_at_utc"])
                    <= _timestamp(state["finished_at_utc"])
                    or len(complete.get("response_sha256", "")) != 64
                ):
                    raise ValueError("Native complete marker identity changed")
                complete_count += 1
            elif not partial or qid != FAILED_QUESTION:
                raise ValueError("Unexpected native incomplete workspace")
            data_root = workspace / "lightrag_state" / key
            docs_path = data_root / "kv_store_full_docs.json"
            cache_path = data_root / "kv_store_llm_response_cache.json"
            if str(docs_path) not in indexed or str(cache_path) not in indexed:
                raise ValueError("Native source evidence/cache is absent")
            docs = read_json(docs_path)
            expected_docs = {
                d.document_id: _native_document_text(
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
                raise ValueError("Native workspace evidence differs from shared top-five documents")
            cached = [(k, v) for k, v in read_json(cache_path).items() if ":query:" in k]
            # Pinned LightRAG query_validation.py normalizes query whitespace with strip().
            if len(cached) != 1 or cached[0][1].get("original_prompt") != item.question.strip():
                raise ValueError("Native answer cache does not match the original question")
            cache_key, cache_row = cached[0]
            raw = cache_row.get("return")
            if not isinstance(raw, str):
                raise ValueError("Native cache final response must be actual text")
            if qid in committed:
                result = committed[qid]
                if (
                    complete is None
                    or result["metadata"].get("workspace") != str(workspace)
                    or result["metadata"].get("native_raw_response") != raw
                ):
                    raise ValueError("Committed native result differs from its physical workspace")
                old_answer = old_runtime["parse_short_answer_json"](raw)
                new_answer = new_runtime["parse_short_answer_json"](raw)
                if old_answer != new_answer or old_answer != result["answer"]:
                    raise ValueError(
                        "Previously committed native answer changes under numeric parsing"
                    )
                replay.append(
                    {
                        "model_id": task_model,
                        "question_id": qid,
                        "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                        "answer_sha256": stable_hash(old_answer),
                        "equivalent": True,
                    }
                )
            elif qid == FAILED_QUESTION:
                try:
                    old_runtime["parse_short_answer_json"](raw)
                except old_runtime["RuntimeConfigurationError"] as exc:
                    if str(exc) != "Native query JSON has no non-empty short answer":
                        raise ValueError("Original native failure is different") from exc
                else:
                    raise ValueError("Original failed response unexpectedly passed old parsing")
                if (
                    raw != '{"answer": 2011}'
                    or new_runtime["parse_short_answer_json"](raw) != "2011"
                ):
                    raise ValueError("Actual failure is not the preserved integer answer lexeme")
            rows.append(
                {
                    "question_id": qid,
                    "workspace": str(workspace),
                    "request_manifest": generation._row(manifest_path),
                    "runtime_manifest": generation._row(runtime_path),
                    "complete_marker": None if complete is None else generation._row(complete_path),
                    "native_cache_file": generation._row(cache_path),
                    "query_cache_key": cache_key,
                    "raw_response_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                    "committed_checkpoint": qid in committed,
                    "committed_result_available_for_resume": qid in committed,
                    "uncommitted_provider_tokens": None,
                    "uncommitted_usage_policy": None
                    if qid in committed
                    else "unknown_not_zero; fresh_attempt_required",
                }
            )
        if seen_ids != set(ids[:expected_count]) or complete_count != (139 if partial else 300):
            raise ValueError("Native attempts differ from the exact source prefix/state counts")
        covered = {
            p for p in scope_files if any(Path(p).is_relative_to(m.parent) for m in manifests)
        }
        if covered != scope_files:
            raise ValueError("Orphan file outside a declared native attempt")
        owned |= scope_files
        audit.append(
            {
                "task_id": raw_task["task_id"],
                "model_id": task_model,
                "attempt_count": len(rows),
                "complete_marker_count": complete_count,
                "committed_checkpoint_count": len(committed),
                "uncommitted_attempt_count": len(rows) - len(committed),
                "uncommitted_complete_marker_count": complete_count - len(committed),
                "uncommitted_usage_tokens": None if partial else 0,
                "uncommitted_state_reused": False,
                "attempts": rows,
                "workspace_files_sha256": stable_hash([indexed[p] for p in sorted(scope_files)]),
                "evidence_materialization": (
                    "original title/text rendering followed by pinned LightRAG "
                    "sanitize_text_for_encoding; exact document ID set, maximum five"
                ),
            }
        )
    if len(replay) != 429:
        raise ValueError("Native parser equivalence must cover all 429 committed native answers")
    return {
        "models": audit,
        "native_attempt_count": 440,
        "committed_native_answer_count": 429,
        "uncommitted_attempt_count": 11,
        "uncommitted_usage_tokens": None,
        "previous_published_outputs_equivalent": True,
        "parser_replay": replay,
        "parser_replay_sha256": stable_hash(replay),
    }, owned


def audit_new_stages(proof, source, plan, state, indexed):
    project = Path(source["project_root"])
    root = Path(proof["campaign_root"])
    runner = validation._load_script(project, "run_campaign")
    config = ExperimentConfig.from_files(project / "configs/base.yaml")
    paths = runner.CampaignPaths(**{k: Path(v) for k, v in plan["paths"].items()})
    if (
        config.hash != plan["configuration"]["base_config_hash"]
        or paths.root != root
        or paths.project_root != project
    ):
        raise ValueError("Native import stage configuration or campaign root differs")
    campaign = SimpleNamespace(config=config, paths=paths, resume=True)
    frozen = upstream._inventory_index(source["code_inventory"])
    audit, files, scopes = [], set(), []
    for raw in plan["commands"][6:10]:
        task = _task(runner, raw)
        rel = Path(task.argv[1]).relative_to(project).as_posix()
        if (
            raw["entrypoint_sha256"] != frozen[rel]["sha256"]
            or runner.observe_task(campaign, task) != "validated_reusable"
        ):
            raise ValueError("Completed native stage cannot be validated under unchanged producer")
        extra = {}
        if raw["task_id"] == NEW_TASKS[1]:
            extra, checkpoint_files, results, items = _baseline_checkpoints(
                project, task, indexed, partial=False
            )
            files |= checkpoint_files
            scopes.append((raw, results, items))
        elif task.checkpoint_roots:
            raise ValueError("Unexpected checkpoint roots for completed analysis stage")
        outputs = [generation._row(spec.resolved) for spec in task.outputs]
        for spec in task.outputs:
            files.update((str(spec.resolved), str(upstream._sidecar(spec.resolved))))
        audit.append(
            {
                "phase": "C",
                "task_id": task.task_id,
                "category": task.category,
                "status": "validated_reusable",
                "outputs": outputs,
                **extra,
            }
        )
    raw = plan["commands"][10]
    task = _task(runner, raw)
    if raw["entrypoint_sha256"] != frozen["scripts/run_baselines.py"]["sha256"]:
        raise ValueError("Partial baseline producer changed")
    partial, checkpoint_files, results, items = _baseline_checkpoints(
        project, task, indexed, partial=True
    )
    files |= checkpoint_files
    scopes.append((raw, results, items))
    native, native_files = audit_native_workspaces(proof, plan, state, indexed, scopes)
    return audit, partial, native, files | native_files


def validate_native_numeric_import(proof_path, snapshot=None, require_exact_inventory=False):
    path = Path(proof_path).expanduser().resolve()
    manifest, proof = validate_artifact(path), read_json(path)
    if (
        manifest.stage != NATIVE_NUMERIC_STAGE
        or manifest.record_count != 1
        or proof.get("protocol") != NATIVE_NUMERIC_PROTOCOL
        or proof.get("status") != "passed"
        or proof.get("import_scope") != IMPORT_SCOPE
        or proof.get("candidate_artifacts_imported") is not True
        or proof.get("native_numeric_only_import") is not True
        or proof.get("records_regenerated") is not False
    ):
        raise ValueError("Not a complete native-numeric compatibility import proof")
    source_path = Path(proof["source_snapshot_path"])
    if (
        validate_artifact(source_path).stage != "snapshot_campaign_inputs"
        or file_sha256(source_path) != proof["source_snapshot_sha256"]
        or file_sha256(upstream._sidecar(source_path)) != proof["source_snapshot_manifest_sha256"]
        or file_sha256(proof["source_archive_path"]) != proof["source_archive_sha256"]
    ):
        raise ValueError("Native numeric source freeze/archive identity changed")
    source = read_json(source_path)
    if stable_hash(proof["target_code_inventory"]) != proof["target_code_inventory_sha256"]:
        raise ValueError("Native numeric target inventory digest mismatch")
    if (
        audit_native_numeric_source(
            source, proof["target_code_inventory"], proof["source_archive_path"]
        )
        != proof["source_change_audit"]
    ):
        raise ValueError("Native numeric source-change audit differs")
    mount = source.get("compatible_artifact_import")
    if mount != proof.get("ancestor_import"):
        raise ValueError("Native numeric proof must preserve the v9 ancestor mount")
    ancestor = diversity.validate_diversity_validation_import(mount["path"], snapshot=source)
    if (
        proof.get("ancestor_import_chain") != [mount, *ancestor["ancestor_import_chain"]]
        or ancestor["campaign_root"] != proof["campaign_root"]
    ):
        raise ValueError("Native numeric ancestor chain differs")
    plan, state = _validate_boundary(proof, source)
    indexed = validation._validate_files(proof, ancestor, require_exact_inventory)
    audit, partial, native, files = audit_new_stages(proof, source, plan, state, indexed)
    if (
        proof["completed_stage_audit"] != [*ancestor["completed_stage_audit"], *audit]
        or proof["partial_checkpoint_audit"] != partial
        or proof["native_workspace_audit"] != native
    ):
        raise ValueError("Native numeric completed/partial/workspace audit differs")
    if set(indexed) != {r["path"] for r in ancestor["artifact_files"]} | files:
        raise ValueError("Native numeric import has missing or orphan source-stage files")
    validation._validate_scientific_context(proof, source, snapshot)
    if snapshot is not None:
        upstream._mounted_proof(path, snapshot)
    return proof


def build_native_numeric_import(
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
        raise ValueError("Native numeric source must be a frozen snapshot")
    state_path = Path(source_failed_state).resolve()
    state = read_json(state_path)
    plan_path = state_path.parent / "plans/standard_C.json"
    ledger = root / "evidence/execution_receipts.jsonl"
    names = {*NEW_TASKS, PARTIAL_TASK, f"{state['attempt_id']}.standard_C"}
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
        "protocol": NATIVE_NUMERIC_PROTOCOL,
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
        "source_change_audit": audit_native_numeric_source(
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
        "native_numeric_only_import": True,
        "records_regenerated": False,
        "import_scope": IMPORT_SCOPE,
        "interpretation": (
            "Retain every v9/ancestral artifact byte, completed Gate2 decision and Qwen32 outputs, "
            "and only the 129×3 committed Qwen7 checkpoints. Native cache files/complete markers "
            "without checkpoints are attempt evidence, not recoverable full responses or costs. "
            "Eleven uncommitted native attempts require fresh attempts; old tokens remain unknown. "
            "No weights, QA, statistics or model outputs are recomputed by this proof."
        ),
    }
    plan, state = _validate_boundary(proof, source)
    indexed = {r["path"]: r for r in rows}
    audit, partial, native, _ = audit_new_stages(proof, source, plan, state, indexed)
    proof.update(
        completed_stage_audit=[*ancestor["completed_stage_audit"], *audit],
        partial_checkpoint_audit=partial,
        native_workspace_audit=native,
    )
    return proof
