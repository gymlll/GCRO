#!/usr/bin/env python3
"""Build a Chinese report from validated formal plans and measured artifacts only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gcro.baselines.structured_output import (
    BASELINE_FORMAT_PROTOCOL,
    BASELINE_PARSE_PROTOCOL,
    parse_baseline_output,
)
from gcro.candidates.parser import CANDIDATE_PARSE_PROTOCOL
from gcro.evaluation.kg_quality import evaluate_graph_construction_outcomes
from gcro.exceptions import ArtifactError
from gcro.io import file_sha256, read_json, validate_artifact, write_json_artifact

STAGES = {
    "run_baselines": "基线适用边界",
    "extract_kg": "KG抽取可用性",
    "evaluate_predictions": "QA",
    "run_statistics": "CI与显著性",
    "evaluate_gate_decision": "Gate",
    "evaluate_constraints": "约束行为",
    "evaluate_scorer_report": "Scorer",
    "evaluate_weight_sensitivity_system_report": "Scorer",
    "scorer_weights": "Scorer",
    "evaluate_costs": "成本",
    "build_accuracy_cost_tidy": "成本",
    "evaluate_reliability": "可靠性",
    "evaluate_global_reliability_alignment": "可靠性人工对齐",
    "evaluate_kg_quality_automatic": "KG质量",
    "evaluate_kg_human_precision": "KG人工精度",
    "build_noise_tidy": "图噪声",
    "validate_ablation_grid": "消融",
    "evaluate_candidate_diversity": "候选多样性",
    "evaluate_router": "路由",
    "evaluate_e2_report": "E2",
    "evaluate_self_extraction_diagnostic": "32B自抽取诊断",
}
EVIDENCE = {
    "R1-1 / R2-4 / R3-1": ("QA", "候选多样性", "消融"),
    "R1-3 / R2-2 / R3-9": ("成本",),
    "R1-4 / R2-3": ("约束行为", "Gate"),
    "R1-5": ("可靠性", "可靠性人工对齐"),
    "R1-6 / R3-5": ("Scorer", "路由"),
    "R2-1": ("Scorer",),
    "R2-2 / R3-6": ("KG质量", "KG抽取可用性", "KG人工精度", "图噪声"),
    "R2-4 / R3-3": ("QA", "32B自抽取诊断"),
    "R2-4 / R3-8": ("基线适用边界", "成本"),
    "R3-4": ("CI与显著性",),
    "R3-7": ("消融",),
}
CONTEXT_FIELDS = {
    "dataset",
    "model_id",
    "model",
    "method",
    "selection",
    "split",
    "retriever",
    "replicate_id",
    "policy",
    "report_point",
    "variant",
    "noise_kind",
    "noise_rate",
    "comparison",
    "method_a",
    "method_b",
    "stratum",
}
SKIP_METRICS = {
    "per_question",
    "question_ids",
    "input_hashes",
    "input_artifacts",
    "configuration",
    "trials",
    "bootstrap_samples",
    "out_of_fold_predictions",
    "per_candidate",
    "paths",
}
EXCLUDED_PARTS = {"smoke", "smoke_tests", "fixtures", "tmp", "checkpoints"}


def _manifest_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _eligible(path: Path, root: Path) -> bool:
    if not _inside(path, root):
        return False
    return not any(part.casefold() in EXCLUDED_PARTS for part in path.relative_to(root).parts)


def inspect_artifact(path: Path, stage: str | None, root: Path) -> dict[str, Any]:
    """Never accept a partial pair, changed checksum, or a smoke artifact as evidence."""
    row: dict[str, Any] = {"path": str(path), "expected_stage": stage, "status": "missing"}
    if not _eligible(path, root):
        return {**row, "status": "excluded", "reason": "outside formal root or smoke/tmp namespace"}
    if not path.is_file():
        return row
    try:
        if stage is None and not _manifest_path(path).exists():
            return {**row, "status": "file_present", "sha256": file_sha256(path)}
        manifest = validate_artifact(path)
        if stage is not None and manifest.stage != stage:
            raise ValueError(f"stage mismatch: {manifest.stage} != {stage}")
        metadata = manifest.metadata or {}
        if any(metadata.get(key) is True for key in ("smoke", "synthetic", "dry_run", "mock")):
            raise ValueError("non-experimental artifact metadata")
        return {
            **row,
            "status": "verified",
            "stage": manifest.stage,
            "sha256": manifest.output_sha256,
            "manifest_sha256": file_sha256(_manifest_path(path)),
            "input_hashes": manifest.input_hashes,
            "metadata": metadata,
            "record_count": manifest.record_count,
        }
    except (ArtifactError, ValueError, TypeError, KeyError, OSError) as exc:
        return {**row, "status": "invalid", "reason": str(exc)}


def _condition(condition: Any, root: Path) -> str:
    if not condition:
        return "true"
    if not isinstance(condition, Mapping) or not condition.get("path"):
        return "invalid"
    path = Path(str(condition["path"])).resolve()
    row = inspect_artifact(path, None, root)
    if row["status"] != "verified":
        return "unknown"
    if condition.get("kind") == "artifact_nonempty":
        return "true" if row["record_count"] > 0 else "false"
    if condition.get("kind") == "gate_status" and row["stage"] == "evaluate_gate_decision":
        payload = read_json(path)
        return (
            "true"
            if payload.get("decision", {}).get("status") == condition.get("status")
            else "false"
        )
    return "invalid"


def _load_plan(path: Path, root: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    index = inspect_artifact(path, "full_campaign_plan", root)
    if index["status"] != "verified":
        return index, None
    try:
        payload = read_json(path)
        if payload.get("artifact_kind") != "gcro_post_gate_full_campaign_plan":
            raise ValueError("not a formal post-Gate campaign plan")
        if Path(payload["paths"]["root"]).resolve() != root:
            raise ValueError("plan belongs to a different campaign root")
        for name, hash_key in (
            ("config", "base_sha256"),
            ("matrix", "matrix_sha256"),
            ("dag", "dag_sha256"),
        ):
            source = payload["paths"].get(name)
            expected = payload["configuration"].get(hash_key)
            if not source or not expected or file_sha256(source) != expected:
                raise ValueError(f"plan {name} configuration is missing or stale")
        if not isinstance(payload.get("commands"), list):
            raise ValueError("plan has no command inventory")
        return index, payload
    except (ArtifactError, ValueError, TypeError, KeyError, OSError) as exc:
        return {**index, "status": "invalid", "reason": str(exc)}, None


def _check_task(task: Mapping[str, Any], root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = [
        inspect_artifact(Path(item["path"]).resolve(), item.get("stage"), root)
        for item in task.get("outputs", [])
    ]
    result = {key: task.get(key) for key in ("task_id", "phase", "category", "experiment_blocks")}
    result["execution_policy"] = task.get("execution_policy", "automatic")
    condition = _condition(task.get("condition"), root)
    result["condition_state"] = condition
    if condition == "false":
        result["status"] = "not_triggered"
    elif condition != "true":
        result["status"] = "conditional_pending"
    elif result["execution_policy"] == "human_blocked":
        result["status"] = "human_not_supplied"
    elif result["execution_policy"] != "automatic":
        result["status"] = "plan_only"
    elif not rows or any(row["status"] not in {"verified", "file_present"} for row in rows):
        result["status"] = "incomplete"
    else:
        result["status"] = "complete"
        try:
            observed_hashes = {
                value for row in rows for value in row.get("input_hashes", {}).values()
            }
            has_manifests = any(row["status"] == "verified" for row in rows)
            inputs = list(task.get("required_inputs", []))
            for conditional in task.get("conditional_args", []):
                source = Path(conditional["source"]).resolve()
                if source.exists() and validate_artifact(source).record_count > 0:
                    argv = conditional.get("argv", [])
                    for i, value in enumerate(argv[:-1]):
                        if value == "--input":
                            inputs.append(
                                {"path": argv[i + 1], "stage": "run_reliability_response_level"}
                            )
            for required in inputs:
                source = Path(required["path"]).resolve()
                if required.get("stage"):
                    source_row = inspect_artifact(source, required["stage"], root)
                    if source_row["status"] != "verified":
                        raise ValueError(
                            f"required input is not formal verified evidence: {source}"
                        )
                digest = file_sha256(source)
                if (
                    has_manifests
                    and required.get("bind_to_output", True)
                    and digest not in observed_hashes
                ):
                    raise ValueError(f"output not bound to current required input: {source}")
            argv = task.get("argv", [])
            expected_entrypoint = task.get("entrypoint_sha256")
            if (
                expected_entrypoint
                and len(argv) > 1
                and file_sha256(argv[1]) != expected_entrypoint
            ):
                raise ValueError("entrypoint changed after plan publication")
        except (ArtifactError, ValueError, TypeError, KeyError, OSError) as exc:
            result.update(status="invalid", reason=str(exc))
    result["output_count"] = len(rows)
    result["verified_output_count"] = sum(row["status"] == "verified" for row in rows)
    return result, [
        {**row, "task_id": result["task_id"], "task_status": result["status"]} for row in rows
    ]


def numeric_rows(payload: Any, artifact: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Copy scalar observations exactly; do not recompute or infer a favorable result."""
    result: list[dict[str, Any]] = []
    context = {
        key: value
        for key, value in artifact.get("metadata", {}).items()
        if key in CONTEXT_FIELDS and isinstance(value, (str, int, float))
    }

    def walk(value: Any, prefix: str, inherited: dict[str, Any]) -> None:
        if isinstance(value, Mapping):
            local = {
                **inherited,
                **{
                    key: item
                    for key, item in value.items()
                    if key in CONTEXT_FIELDS and isinstance(item, (str, int, float))
                },
            }
            for key, item in value.items():
                if key not in SKIP_METRICS:
                    walk(item, f"{prefix}.{key}" if prefix else str(key), local)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{prefix}[{index}]", inherited)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if math.isfinite(value):
                result.append(
                    {
                        "family": STAGES.get(str(artifact.get("stage")), "模型辅助标注"),
                        "artifact": artifact["path"],
                        "stage": artifact.get("stage"),
                        **inherited,
                        "metric": prefix,
                        "value": value,
                    }
                )

    walk(payload, "", context)
    return result


def _baseline_serialization_record(record: Mapping[str, Any]) -> dict[str, int] | None:
    """Use only separately saved baseline generation/vote records, never final-branch copies."""
    expected = {
        "base_llm": (1, 0), "naive_rag": (1, 0), "cot_rag": (1, 0),
        "self_consistency": (5, 0), "tot_5_request": (9, 2),
    }.get(record["method"])
    if expected is None:
        return None
    result = {
        "denominator_questions": 1,
        "questions_with_eof_recovery": 0,
        "questions_without_complete_serialization_evidence": 0,
        "incomplete_reasoning_count": 0,
        "incomplete_thought_count": 0,
    }
    details = record.get("metadata", {}).get("baseline_serialization")
    if details is not None and not isinstance(details, Mapping):
        raise ValueError("baseline_serialization must be a separate metadata object")
    for category, expected_count in zip(("generation", "vote"), expected, strict=True):
        rows = (details or {}).get(f"{category}_records")
        if rows is not None and not isinstance(rows, list):
            raise ValueError("Baseline serialization records must be lists")
        rows = rows or []
        if len(rows) > expected_count:
            raise ValueError("Baseline serialization records exceed the frozen completion count")
        result.update({
            f"expected_{category}_completions": expected_count,
            f"denominator_{category}_completions": len(rows),
            f"missing_{category}_records": expected_count - len(rows),
            f"unknown_{category}_protocol_records": 0,
            f"incomplete_{category}_metadata_records": 0,
            f"verified_{category}_completions": 0,
            f"recorded_complete_{category}_json_count": 0,
            f"recorded_{category}_eof_recovery_count": 0,
        })
        identities = set()
        for item in rows:
            if not isinstance(item, Mapping):
                raise ValueError("Baseline serialization completion must be an object")
            if (
                item.get("baseline_parse_protocol") != BASELINE_PARSE_PROTOCOL
                or item.get("baseline_format_protocol") != BASELINE_FORMAT_PROTOCOL
            ):
                result[f"unknown_{category}_protocol_records"] += 1
                continue
            attempts = item.get("raw_generation_attempts")
            if (
                not isinstance(item.get("partial_serialization"), bool)
                or not isinstance(attempts, list) or len(attempts) != 1
                or not isinstance(attempts[0], Mapping)
                or not isinstance(attempts[0].get("raw_text"), str)
                or not isinstance(attempts[0].get("request_id"), str)
                or not attempts[0]["request_id"]
                or item.get("json_repair_calls") != 0
            ):
                result[f"incomplete_{category}_metadata_records"] += 1
                continue
            attempt = attempts[0]
            identity = (attempt["request_id"], attempt.get("completion_index", 0))
            if identity in identities:
                raise ValueError("Duplicate baseline serialization completion")
            identities.add(identity)
            raw = attempt["raw_text"]
            if (
                hashlib.sha256(raw.encode("utf-8")).hexdigest() != item.get("raw_text_sha256")
                or attempt.get("finish_reason") != item.get("finish_reason")
            ):
                raise ValueError("Baseline serialization status is not bound to its raw response")
            kind = (
                "ranked_candidate_ids" if category == "vote"
                else "answer_thought" if record["method"] == "tot_5_request"
                else "answer_reasoning"
            )
            if item.get("baseline_schema_kind") != kind:
                raise ValueError("Baseline serialization schema kind is inconsistent")
            _, parsed = parse_baseline_output(raw, kind=kind, finish_reason=item["finish_reason"])
            if item["partial_serialization"] != parsed["partial_serialization"]:
                raise ValueError("Baseline EOF claim does not match strict raw parsing")
            partial = item["partial_serialization"]
            if partial and category == "vote":
                raise ValueError("ToT votes cannot use EOF recovery")
            result[f"verified_{category}_completions"] += 1
            result[f"recorded_complete_{category}_json_count"] += int(not partial)
            result[f"recorded_{category}_eof_recovery_count"] += int(partial)
            if partial:
                result["questions_with_eof_recovery"] = 1
                result["incomplete_reasoning_count"] += int(
                    parsed.get("incomplete_reasoning") is True
                )
                result["incomplete_thought_count"] += int(parsed.get("incomplete_thought") is True)
    evidence_complete = all(
        result[f"verified_{category}_completions"] == result[f"expected_{category}_completions"]
        for category in ("generation", "vote")
    )
    if not evidence_complete:
        result["questions_without_complete_serialization_evidence"] = 1
    elif (details or {}).get("partial_generation_count") != result[
        "recorded_generation_eof_recovery_count"
    ]:
        raise ValueError("Baseline reported EOF total differs from the saved completion records")
    return result


def baseline_outcomes(payload: Iterable[Any], artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Count explicit native outcomes; never infer failure from an answer or exception text."""
    if isinstance(payload, (str, bytes, Mapping)):
        raise ValueError("run_baselines outcomes require result rows")
    fields = ("dataset", "model_id", "retriever", "method", "selection", "replicate_id")
    groups: dict[tuple[str, ...], dict[str, Any]] = {}
    identities: set[tuple[str, ...]] = set()
    flags = ("method_failure", "native_query_skipped", "native_no_answer", "abstained")
    for record in payload:
        if not isinstance(record, Mapping):
            raise ValueError("baseline result is not an object")
        context = tuple(str(record.get(field, "")).strip() for field in fields)
        question_id = str(record.get("question_id", "")).strip()
        if (
            not all(context)
            or not question_id
            or any(not isinstance(record.get(field), str) for field in fields)
        ):
            raise ValueError(
                "baseline outcomes lack question/dataset/model/method/selection identity"
            )
        identity = (*context, question_id)
        if identity in identities:
            raise ValueError("duplicate baseline observation would inflate the failure denominator")
        identities.add(identity)
        metadata = record.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("baseline result metadata is not an object")
        if any(key in metadata and not isinstance(metadata[key], bool) for key in flags):
            raise ValueError("native outcome flags must be explicit booleans")
        native_empty = metadata.get("method_failure") is True
        no_answer = metadata.get("native_no_answer") is True
        query_skipped = metadata.get("native_query_skipped") is True
        if native_empty and not (
            record["method"].startswith("graphrag_")
            and metadata.get("failure_kind") == "native_empty_graph"
            and query_skipped
            and metadata.get("native_graph_construction_succeeded") is False
            and isinstance(metadata.get("native_failure_errors"), list)
            and metadata["native_failure_errors"]
            and metadata.get("abstained") is True
            and record.get("answer") == "unknown"
            and not no_answer
        ):
            raise ValueError("non-native or malformed method failure; not an ordinary QA answer")
        if query_skipped and not native_empty:
            raise ValueError(
                "native query skip is not bound to an explicit native empty-graph failure"
            )
        if no_answer and not (
            record["method"].startswith(("graphrag_", "lightrag_"))
            and record.get("answer") == "unknown"
            and metadata.get("abstained") is True
        ):
            raise ValueError("malformed native no-answer result")
        # HTTP/OOM/config errors are raised by the baseline runner and have no completed row.
        # A failure-like record outside the sanctioned native-empty case cannot enter a denominator.
        if (metadata.get("failure_kind") and not native_empty) or any(
            metadata.get(key) for key in ("http_error", "transport_error", "environment_error")
        ):
            raise ValueError("infrastructure failure cannot be counted as a baseline QA outcome")
        group = groups.setdefault(
            context,
            {
                **dict(zip(fields, context, strict=True)),
                "artifact": artifact["path"],
                "artifact_sha256": artifact["sha256"],
                "artifact_manifest_sha256": artifact["manifest_sha256"],
                "denominator_questions": 0,
                "method_failure_count": 0,
                "native_empty_graph_count": 0,
                "native_query_skipped_count": 0,
                "native_no_answer_count": 0,
                "abstained_count": 0,
                "failure_or_native_no_answer_count": 0,
                "candidate_serialization": {
                    "source_stage": "run_baselines",
                    "scope": "candidates_saved_in_this_method_result_artifact",
                    "is_campaign_wide_generation_rate": False,
                    "denominator_candidates": 0,
                    "protocol_recorded_candidates": 0,
                    "partial_serialization_count": 0,
                    "incomplete_reasoning_count": 0,
                    "missing_fields_candidate_count": 0,
                    "incomplete_fields_candidate_count": 0,
                    "affected_question_count": 0,
                    "recorded_initial_candidate_count": 0,
                    "recorded_regeneration_candidate_count": 0,
                    "partial_initial_candidate_count": 0,
                    "partial_regeneration_candidate_count": 0,
                },
            },
        )
        group["denominator_questions"] += 1
        baseline_serialization = _baseline_serialization_record(record)
        if baseline_serialization is not None:
            total = group.setdefault("baseline_serialization", {
                "source_stage": "run_baselines",
                "scope": "generation_records_and_vote_records_of_completed_method_results",
                "final_candidate_copies_counted_again": False,
                "is_campaign_wide_generation_rate": False,
            })
            for key, value in baseline_serialization.items():
                total[key] = total.get(key, 0) + value
        for flag in flags:
            group[f"{flag}_count"] += int(metadata.get(flag) is True)
        group["native_empty_graph_count"] += int(native_empty)
        group["failure_or_native_no_answer_count"] += int(native_empty or no_answer)
        serialization = group["candidate_serialization"]
        question_affected = False
        candidates = record.get("candidates", [])
        if not isinstance(candidates, list):
            raise ValueError("baseline candidates must be a list for serialization counts")
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                raise ValueError("baseline candidate must be an object")
            serialization["denominator_candidates"] += 1
            details = candidate.get("metadata", {})
            if not isinstance(details, Mapping):
                raise ValueError("candidate serialization metadata must be an object")
            if details.get("candidate_parse_protocol") != CANDIDATE_PARSE_PROTOCOL:
                if details.get("partial_serialization") is True:
                    raise ValueError("partial serialization has no recognized parsing protocol")
                continue
            if not isinstance(details.get("partial_serialization"), bool):
                raise ValueError("candidate serialization status must be an explicit boolean")
            serialization["protocol_recorded_candidates"] += 1
            is_regeneration = int(candidate.get("generation_round", 0)) > 0
            generation_kind = "regeneration" if is_regeneration else "initial"
            serialization[f"recorded_{generation_kind}_candidate_count"] += 1
            if details["partial_serialization"]:
                attempts = details.get("raw_generation_attempts", [])
                if (
                    not isinstance(attempts, list)
                    or len(attempts) < 2
                    or attempts[-1].get("finish_reason") != "length"
                    or details.get("json_repair_calls") != len(attempts) - 1
                    or not str(candidate.get("answer", "")).strip()
                ):
                    raise ValueError("partial candidate lacks final length/actual repair evidence")
                question_affected = True
                serialization["partial_serialization_count"] += 1
                serialization[f"partial_{generation_kind}_candidate_count"] += 1
                serialization["incomplete_reasoning_count"] += int(
                    details.get("incomplete_reasoning") is True
                )
                serialization["missing_fields_candidate_count"] += int(
                    bool(details.get("missing_fields"))
                )
                serialization["incomplete_fields_candidate_count"] += int(
                    bool(details.get("incomplete_fields"))
                )
        serialization["affected_question_count"] += int(question_affected)
    if not groups:
        raise ValueError("run_baselines outcomes require non-empty result rows")
    for group in groups.values():
        baseline_serialization = group.get("baseline_serialization")
        if baseline_serialization is not None:
            complete_evidence = not baseline_serialization[
                "questions_without_complete_serialization_evidence"
            ]
            observed = baseline_serialization["denominator_generation_completions"]
            recovered = baseline_serialization["recorded_generation_eof_recovery_count"]
            baseline_serialization.update(
                status="available" if complete_evidence else "missing_or_unknown_metadata",
                generation_eof_recovery_count=recovered if complete_evidence else None,
                generation_eof_recovery_rate=(
                    recovered / observed if complete_evidence and observed else None
                ),
            )
        for key, value in list(group.items()):
            if key.endswith("_count"):
                group[key.removesuffix("_count") + "_rate"] = value / group["denominator_questions"]
        serialization = group["candidate_serialization"]
        total = serialization["denominator_candidates"]
        complete = total > 0 and serialization["protocol_recorded_candidates"] == total
        serialization.update(
            status="available" if complete else "missing_or_inapplicable_parsing_metadata",
            denominator_questions=group["denominator_questions"],
            candidates_without_protocol=total - serialization["protocol_recorded_candidates"],
            partial_serialization_rate=(
                serialization["partial_serialization_count"] / total if complete else None
            ),
            affected_question_rate=(
                serialization["affected_question_count"] / group["denominator_questions"]
                if complete else None
            ),
        )
    return {
        "denominator_protocol": (
            "unique_question_per_dataset_model_retriever_method_selection_replicate"
        ),
        "infrastructure_errors": "not completed answers; runner errors remain failed tasks",
        "unknown_answer_without_native_flags_is_not_inferred_as_failure": True,
        "groups": [groups[key] for key in sorted(groups)],
    }


def compatible_import_provenance(root: Path) -> dict[str, Any] | None:
    """Disclose the current supervisor's explicitly mounted, validated old artifacts."""

    state_path = root / "evidence" / "supervisor" / "state.json"
    if not state_path.is_file():
        return None
    state = read_json(state_path)
    snapshot_path = Path(state["snapshot"]).expanduser().resolve()
    snapshot_manifest = validate_artifact(snapshot_path)
    if (
        snapshot_manifest.stage != "snapshot_campaign_inputs"
        or file_sha256(snapshot_path) != state["identity"]["snapshot_sha256"]
        or file_sha256(_manifest_path(snapshot_path))
        != state["identity"]["snapshot_manifest_sha256"]
    ):
        raise ValueError("Report supervisor snapshot identity is inconsistent")
    snapshot = read_json(snapshot_path)
    if "compatible_artifact_import" not in snapshot:
        return None
    mounted = snapshot["compatible_artifact_import"]
    if not isinstance(mounted, dict) or not mounted.get("path"):
        raise ValueError("Report snapshot compatible artifact import is malformed")
    from gcro.artifact_imports import validate_artifact_import

    proof = validate_artifact_import(Path(mounted["path"]), snapshot=snapshot)
    if Path(proof["campaign_root"]).resolve() != root.resolve():
        raise ValueError("Report import proof belongs to a different campaign root")
    audit = proof.get("source_change_audit", {})
    return {
        **mounted,
        "protocol": proof.get("protocol"),
        "status": "verified_explicit_compatible_import",
        "current_snapshot_path": str(snapshot_path),
        "current_snapshot_sha256": file_sha256(snapshot_path),
        "source_snapshot_path": proof["source_snapshot_path"],
        "source_snapshot_sha256": proof["source_snapshot_sha256"],
        "source_snapshot_manifest_sha256": proof["source_snapshot_manifest_sha256"],
        "source_archive_path": proof["source_archive_path"],
        "source_archive_sha256": proof["source_archive_sha256"],
        "parser_equivalence_path": proof.get("parser_equivalence_path"),
        "parser_equivalence_sha256": proof.get("parser_equivalence_sha256"),
        "parser_equivalence_manifest_sha256": proof.get("parser_equivalence_manifest_sha256"),
        "ancestor_import": proof.get("ancestor_import"),
        "historical_source_view": proof.get("historical_source_view"),
        "upstream_dependency_inventory_sha256": audit.get("dependency_inventory_sha256"),
        "upstream_dependency_file_count": len(audit.get("dependency_files", [])),
        "candidate_artifacts_imported": proof.get("candidate_artifacts_imported"),
        "validation_only_import": proof.get("validation_only_import", False),
        "diversity_validation_only_import": proof.get("diversity_validation_only_import", False),
        "native_numeric_only_import": proof.get("native_numeric_only_import", False),
        "full_bm25_worker_only_import": proof.get("full_bm25_worker_only_import", False),
        "partial_checkpoint_audit": proof.get("partial_checkpoint_audit"),
        "native_workspace_audit": proof.get("native_workspace_audit"),
        "completed_stage_audit": proof.get("completed_stage_audit"),
        "source_journal_environment": proof.get("source_journal_environment"),
        "target_journal_environment": proof.get("target_journal_environment"),
        "generation_stage_audit": proof.get("generation_stage_audit"),
        "source_failed_state": proof.get("source_failed_state"),
        "preserved_artifact_backup": proof.get("preserved_artifact_backup"),
        "ancestor_import_chain": proof.get("ancestor_import_chain"),
        "imported_file_count": len(proof["artifact_files"]),
        "records_regenerated": False,
        "scope": "Only the proof's exact path/SHA inventory is imported from the old freeze; "
        "later products are generated under the current freeze.",
    }


def build_report(root: Path, plans: list[Path], model_reports: list[Path]) -> dict[str, Any]:
    compatible_import = compatible_import_provenance(root)
    plan_index: list[dict[str, Any]] = []
    tasks: dict[str, dict[str, Any]] = {}
    phase_coverage: set[str] = set()
    gate_specs: dict[str, dict[str, Any]] = {}
    for path in plans:
        row, payload = _load_plan(path.resolve(), root)
        plan_index.append(row)
        if payload is None:
            continue
        for task in payload["commands"]:
            identity = str(task["task_id"])
            if identity in tasks and tasks[identity].get("outputs") != task.get("outputs"):
                raise ValueError(f"conflicting task plans: {identity}")
            tasks[identity] = task
            phase_coverage.add(str(task.get("phase")))
        for spec in payload.get("gate_inputs", []):
            gate_specs[str(spec["path"])] = spec
        for key in (
            "gate1_expansion_decision",
            "gate2_expansion_decision",
            "gate3_expansion_decision",
        ):
            spec = payload.get(key)
            if isinstance(spec, Mapping):
                gate_specs[str(spec["path"])] = dict(spec)
    # Phase plans may differ in resume/annotation hashes; base/matrix/dag are already revalidated.
    task_rows: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    for task in tasks.values():
        row, outputs = _check_task(task, root)
        task_rows.append(row)
        artifacts.extend(outputs)
        for required in task.get("required_inputs", []):
            if required.get("stage") in STAGES:
                source = inspect_artifact(Path(required["path"]).resolve(), required["stage"], root)
                artifacts.append({
                    **source,
                    # A published input graph remains evidence even if a later
                    # consuming experiment has not completed yet.
                    "task_status": (
                        "complete" if required["stage"] == "extract_kg" else row["status"]
                    ),
                })
    for spec in gate_specs.values():
        artifacts.append(inspect_artifact(Path(spec["path"]).resolve(), spec.get("stage"), root))
    expected_paths = {row["path"] for row in artifacts}
    results_root = root / "results"
    if results_root.is_dir():
        for sidecar in sorted(results_root.rglob("*.manifest.json")):
            path = Path(str(sidecar)[: -len(".manifest.json")]).resolve()
            if str(path) not in expected_paths:
                row = inspect_artifact(path, None, root)
                artifacts.append(
                    {**row, "status": "unplanned", "reason": "not covered by supplied formal plans"}
                )
    numerical: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in artifacts:
        if (
            row["status"] != "verified"
            or row.get("stage") not in STAGES
            or row.get("task_status", "complete") != "complete"
            or row["path"] in seen
        ):
            continue
        seen.add(row["path"])
        path = Path(row["path"])
        try:
            if row["stage"] in {"run_baselines", "extract_kg"} and path.suffix == ".jsonl":
                with path.open(encoding="utf-8") as handle:
                    records = (json.loads(line) for line in handle if line.strip())
                    if row["stage"] == "run_baselines":
                        payload = baseline_outcomes(records, row)
                    else:
                        payload = evaluate_graph_construction_outcomes(records)
            elif path.suffix == ".jsonl":
                payload = [
                    json.loads(line) for line in path.read_text().splitlines() if line.strip()
                ]
            elif path.suffix == ".json":
                payload = read_json(path)
            else:
                continue
            if row["stage"] == "run_baselines" and path.suffix != ".jsonl":
                payload = baseline_outcomes(payload, row)
            if row["stage"] == "extract_kg":
                if path.suffix != ".jsonl":
                    payload = evaluate_graph_construction_outcomes(payload)
                payload.update(
                    **{
                        key: value for key, value in row.get("metadata", {}).items()
                        if key in CONTEXT_FIELDS
                    },
                    artifact=row["path"],
                    artifact_sha256=row["sha256"],
                    artifact_manifest_sha256=row["manifest_sha256"],
                )
            numerical.extend(numeric_rows(payload, row))
            summaries.append(
                {
                    "family": STAGES[row["stage"]],
                    "artifact": row["path"],
                    "stage": row["stage"],
                    "payload": payload,
                }
            )
        except (ValueError, OSError) as exc:
            row.update(status="invalid", reason=f"report payload unreadable: {exc}")
    auxiliary: list[dict[str, Any]] = []
    for path in model_reports:
        row = inspect_artifact(path.resolve(), None, root)
        if row["status"] == "verified":
            row["label_source"] = "model_assisted_not_human"
            # Regardless of the supplied stage, model-assisted files cannot become human evidence.
            row["reported_stage"] = row.pop("stage")
            row["stage"] = "model_assisted_annotation"
            numerical.extend(numeric_rows(read_json(path), row))
        auxiliary.append(row)
    automatic = [row for row in task_rows if row["execution_policy"] == "automatic"]
    phases_complete = {"D", "E", "F"} <= phase_coverage
    complete = (
        bool(automatic)
        and phases_complete
        and len(gate_specs) >= 3
        and all(row["status"] in {"complete", "not_triggered"} for row in automatic)
        and all(row["status"] == "verified" for row in plan_index)
        and all(row["status"] == "verified" for row in artifacts if row["path"] in gate_specs)
        and all(
            row["status"] not in {"invalid", "excluded"}
            for row in artifacts
            if row["path"] in expected_paths
        )
    )
    families = Counter(row["family"] for row in summaries)
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "campaign_root": str(root),
        "compatible_artifact_import": compatible_import,
        "status": "automatic_complete" if complete else "in_progress",
        "title": "GCRO TCSS 自动实验报告" if complete else "GCRO TCSS 实验进展报告",
        "phase_coverage": sorted(phase_coverage),
        "required_phases_covered": phases_complete,
        "automatic_task_counts": dict(Counter(row["status"] for row in automatic)),
        "human_task_counts": dict(
            Counter(
                row["status"] for row in task_rows if row["execution_policy"] == "human_blocked"
            )
        ),
        "family_artifact_counts": dict(families),
        "plans": plan_index,
        "tasks": task_rows,
        "artifacts": artifacts,
        "measurements": numerical,
        "summaries": summaries,
        "model_assisted_reports": auxiliary,
        "baseline_outcomes": [
            group
            for row in summaries
            if row["stage"] == "run_baselines"
            for group in row["payload"]["groups"]
        ],
        "kg_extraction_outcomes": [
            row["payload"] for row in summaries if row["stage"] == "extract_kg"
        ],
        "query_analysis_outcomes": [
            {
                **{key: value for key, value in row["payload"].items()
                   if key in CONTEXT_FIELDS or key.startswith("artifact")},
                **row["payload"]["query_analysis_outcomes"],
            }
            for row in summaries if row["stage"] == "extract_kg"
        ],
        "candidate_serialization_outcomes": [
            {
                **{key: value for key, value in group.items()
                   if key in CONTEXT_FIELDS or key.startswith("artifact")},
                **group["candidate_serialization"],
            }
            for row in summaries if row["stage"] == "run_baselines"
            for group in row["payload"]["groups"]
            if group["candidate_serialization"]["protocol_recorded_candidates"] > 0
        ],
        "baseline_serialization_outcomes": [
            {
                **{key: value for key, value in group.items()
                   if key in CONTEXT_FIELDS or key.startswith("artifact")},
                **group["baseline_serialization"],
            }
            for row in summaries if row["stage"] == "run_baselines"
            for group in row["payload"]["groups"] if "baseline_serialization" in group
        ],
        "reviewer_evidence": [
            {
                "comments": key,
                "families": list(value),
                "available_families": [family for family in value if families[family]],
            }
            for key, value in EVIDENCE.items()
        ],
        "limitations": [
            "自动实验完成状态与人工证据是否齐全分开统计；"
            "没有人工标签不能报告人工 precision 或 Cohen κ。",
            "DeepSeek-v4-pro 等 API 标注只属于模型辅助证据，不等价于独立人工标注。",
            "未在正式计划中登记或未通过产物哈希验证的结果不进入科学结论；smoke 只用于运行验证。",
            "任何缺失数值均表示尚无合格产物，不能解释为零效果、零错误率或实验通过。",
            "完整答案的 EOF 尾截断恢复会保留已输出 reasoning 前缀，但可缺少引用或实体；"
            "这些缺失仍按原软评分定义处理，不能称整个候选无损。恢复计数不是图约束过滤数。",
            "问题分析格式失败保留空 seed/comparison，可能触发空硬集、再生和 soft fallback；"
            "这类失败导致的候选淘汰不能单独解释为语义图证据有效性的验证。",
            "审稿映射表示现有实验材料位置，不代表审稿问题已解决；论文措辞与文献修订需单独核对。",
        ],
    }


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_markdown(report: Mapping[str, Any]) -> str:
    complete = report["status"] == "automatic_complete"
    lines = [
        f"# {report['title']}",
        "",
        f"生成时间：{report['created_at_utc']}",
        "",
        "自动实验状态："
        + ("正式计划中的自动任务已完成。" if complete else "尚未完成，以下为进展快照。"),
        f"数据目录：`{report['campaign_root']}`",
        "",
        "仅抄录已验证的正式实验数值；不要求结果支持预期主张。",
        "",
        "## 执行覆盖",
        "",
        f"已读取阶段：{', '.join(report['phase_coverage']) or '无'}；"
        f"自动任务状态：`{json.dumps(report['automatic_task_counts'], ensure_ascii=False)}`。",
        "",
        "人工证据缺失不阻断自动任务状态，但会限制 KG 精度和可靠性验证的论文结论。",
        "",
    ]
    compatible_import = report.get("compatible_artifact_import")
    if compatible_import is not None:
        lines += [
            "## 已审核的旧版本产物导入",
            "",
            f"本次运行显式导入了 {compatible_import['imported_file_count']} 个既有文件；"
            "文件数包含产物、断点和用量证据，不是问题数。这些记录保留原有内容和调用成本，"
            "没有在新版本中重新生成。后续新增产物由当前冻结版本生成。",
            "",
            f"旧冻结：`{compatible_import['source_snapshot_path']}`；"
            f"SHA-256：`{compatible_import['source_snapshot_sha256']}`。",
            "",
            f"导入证明：`{compatible_import['path']}`；"
            f"SHA-256：`{compatible_import['sha256']}`。",
            "",
            "导入以证明中的精确路径和文件哈希为边界；首次启动核对完整既有产物清单，"
            "此后每阶段验证导入文件未变。这是显式审核导入，不是普通跨版本断点续跑。",
            "",
        ]
        if compatible_import.get("full_bm25_worker_only_import") is True:
            failed = compatible_import["source_failed_state"]
            backup = compatible_import["preserved_artifact_backup"]
            lines += [
                "v10 已完成标准 A–C 及 Gate2 的唯一一次 dev-1000 扩展，累计 71 项完整任务。"
                "主实验 D 的首个 BM25 检索命令误传 32 个 worker，被检索 CLI 在计算开始前拒绝；"
                "该次 D 未产生检索结果或模型调用。v11 仅将完整调度器的 BM25 worker 参数改为 1，"
                "BGE 检索和其他模型任务仍使用既定并发。检索算法、证据池、生成、预算、评分、"
                "权重、统计和 Gate 规则均未改变；已完成结果保持原字节并经精确来源证明复用。",
                "",
                "本轮导入包含 Qwen7 已完成的 300 题三方法正式结果；祖先证明中的 387 个局部"
                "断点只是 v9 的历史边界，不能继续据此把已经完成的 v10 批次记为未完成。"
                "六层历史导入证明各自按原冻结清单核验，未放宽历史验收规则。",
                "",
                "v9 留存的 11 次未提交 LightRAG 原生尝试仍缺少完整 provider 响应和持久化用量。"
                "这些历史尝试的 tokens、finish reason、精确 HTTP 数和阶段耗时无法恢复，"
                "不能补零或估作实测；新版本也不能声称已精确统计所有物理尝试的累计成本。"
                "正式方法成本使用绑定的用量记录；已知工程开销与未知历史开销分别说明。"
                "核心模型 journal 与原生 SDK 用量是不同证据来源，不能相互替代或重复计数。",
                "",
                "Gate2 扩展在独立 gate_expanded 命名空间完整重跑 1000 题，包括原 tune500 和"
                "此前未使用的 dev500，包含初始同序 300 题且与 test1000 无交集。"
                "初始 300 题结果另行保留，扩展没有拼接旧预测，也不能记成只新增 700 题调用。"
                "B 阶段 no_graph 缓存与 C 阶段无图方法是两条真实生成流；相同逻辑请求编号"
                "不代表同一次物理调用。方法表使用 C 的预测和用量，B 缓存另属工程开销。"
                "GCRO 的本地缓存选择虽为零新模型调用，仍须计入绑定的 KG、首轮和再生成成本。",
                "",
                "开发集 Gate1 的 36/120 初轮正确候选保留率是 H+ 上的候选保留指标，"
                "不是最终 QA 准确率。Gate3 diagnose 由预设点估计阈值触发，不等于显著规模退化"
                "或已证实 KG 抽取瓶颈；固定 300 题自提图诊断及 test 结果应各据其正式产物解释。"
                "Gate2 扩展主比较区间为 [−0.031, 0.003]，状态按冻结分类器为 inconclusive，"
                "且唯一扩样已用尽。原产物通用 rationale 中声称覆盖 meaningful improvement 的"
                "文字不适用于该区间：上界 0.003 未达预设正向门槛 0.005；本说明纠正措辞，"
                "保留原始数值和状态。对 SC 的负向次比较单独报告，不替换主比较。",
                "",
                f"来源失败状态：`{failed['path']}`；SHA-256：`{failed['sha256']}`。",
                f"完整产物备份：`{backup['path']}`；SHA-256：`{backup['sha256']}`。",
                "",
                "完整历史来源链：",
                "",
            ]
            for ancestor in compatible_import["ancestor_import_chain"]:
                lines += [f"- `{ancestor['path']}`；SHA-256：`{ancestor['sha256']}`。"]
            lines += [""]
        elif compatible_import.get("native_numeric_only_import") is True:
            failed = compatible_import["source_failed_state"]
            backup = compatible_import["preserved_artifact_backup"]
            lines += [
                "v9 已完成 Gate2 决策、Qwen32 的 300 题三方法基线、QA 和配对统计，"
                "以及 Qwen7 前 129 题的三方法断点。随后 LightRAG 原生响应为完整的 "
                '`{"answer":2011}`，解析器把数值字段误报为没有非空字符串答案。'
                "本次只让最终答案 JSON 解析保留数字的原词法文本；2011、2011.0、1e3 "
                "各自原样保留，字符串路径、生成提示、预算、原生算法及 QA 公式均未改动。"
                "布尔值、null、空答案和非法 JSON 不进入该数值兼容分支。",
                "",
                "已提交的 57 项完整任务产物及 387 个 Qwen7 方法断点保持原字节，"
                "对应已保存的调用成本只计一次；该局部断点不表示 Qwen7 整批已经完成。"
                "所有旧原生工作区也保留，但没有完整响应的完成标记不能替代方法断点。",
                "",
                "v9 的 Qwen7 共启动 140 个 LightRAG 工作区，139 个有原生完成标记，"
                "129 个已有正式断点；余下 10 个完成工作区和 1 个解析失败工作区缺少"
                "完整响应与持久化 provider 用量。这 11 次旧尝试的 tokens、finish reason "
                "和精确 HTTP 数无法恢复，不能补零、估算为实测或纳入已有断点的成本。"
                "恢复仅重跑未提交断点的逻辑单元，不按答案质量选择重跑结果。"
                "因此正式方法结果的成本可按其保存的 usage 计算，但累计执行开销存在这段"
                "未知额外成本，不能声称已精确统计所有物理尝试。",
                "",
                "历史请求 journal 与原生 SDK 用量分开保留：launch_v6 候选、launch_v7 "
                "Gate2、launch_v9 Gate3 及 launch_v10 后续请求各有来源；原生官方 SDK "
                "调用并不全部写入核心模型 journal，应读取其正式结果中的原生用量。",
                "",
                f"来源失败状态：`{failed['path']}`；SHA-256：`{failed['sha256']}`。",
                "",
                f"完整产物备份：`{backup['path']}`；SHA-256：`{backup['sha256']}`。",
                "",
                "来源证明绑定 v9 的四项新完成任务成功回执、Qwen7 子任务及 C 阶段失败回执，"
                "逐项回放已发布原生答案以验证新旧解析结果相同。此前五层历史证明保持各自"
                "冻结版本，权重、Gate1/2、候选、图与数据均保留。完整来源链如下：",
                "",
            ]
            for ancestor in compatible_import["ancestor_import_chain"]:
                lines += [f"- `{ancestor['path']}`；SHA-256：`{ancestor['sha256']}`。"]
            lines += [""]
        elif compatible_import.get("validation_only_import") is True:
            failed = compatible_import["source_failed_state"]
            backup = compatible_import["preserved_artifact_backup"]
            diversity_repair = compatible_import.get("diversity_validation_only_import") is True
            lines += [
                (
                    "本次导入保留 v8 已发布的 Gate2 配对统计和候选多样性，连同此前已审核的"
                    "全局调参、Gate1、Gate2 基线及问答评分。v8 在多样性产物成功写出后，"
                    "因编排器预期来源哈希集合遗漏 candidates_manifest:0 而停止。此次仅在"
                    "验收集合中补入原候选文件 sidecar 的精确 SHA，不放宽来源检查；"
                    "producer、评分、统计公式、权重、模型及 Gate 阈值均保持原字节。"
                    if diversity_repair else
                    "本次导入保留 v7 已完成的全局调参、Gate1、Gate2 基线及问答评分，"
                "连同此前已审核的候选、图和数据来源。v7 在 QA 产物写出后，因编排器"
                "后验检查仍使用旧指标协议名而停止；本次仅将该检查的两个协议名字面量"
                "同步为评分程序已经使用的版本。生成、评分计算、权重和 Gate 阈值均未改变。"
                ),
                "",
                "已发布的模型输出、权重、题级评分、manifest 和原用量均保持原字节，"
                "没有为修复验收名称而重跑生成、调参或改写评分。新阶段从这些已核验产物继续。",
                "",
                (
                    "请求 journal 按各次冻结保留来源：候选生成位于 launch_v6，Gate2 新模型"
                    "请求位于 launch_v7，launch_v8 仅完成本地统计而无新增模型请求，接续请求"
                    "位于 launch_v9。不能只扫描当前 journal 代表全部调用；导入用量按原 "
                    "usage 计入一次，不复制请求或重复累计成本。"
                    if diversity_repair else
                    "请求 journal 按各次冻结保留来源：候选生成位于 launch_v6，已完成的 "
                "Gate2 新请求位于 launch_v7，接续请求位于 launch_v8。仅统计当前 journal "
                "不能代表全部正式调用；导入用量依原 usage 计入一次，不复制请求或累计两次。"
                ),
                "",
                f"来源失败状态：`{failed['path']}`；SHA-256：`{failed['sha256']}`。"
                + (
                    "证明同时绑定统计、多样性子步骤的成功回执与 C 阶段失败回执及日志。"
                    if diversity_repair else
                    "证明同时绑定 QA 子步骤的成功回执与 enclosing C 阶段的失败回执及日志。"
                ),
                "",
                f"完整产物备份：`{backup['path']}`；SHA-256：`{backup['sha256']}`。",
                "",
                "历史导入证明继续分别按原协议核验；其中 v6→v7 的两处 CPU 调参修复"
                "属于先前历史，本次保留其已完成权重。四字段 grammar 仍只约束 JSON "
                "格式，未按图事实限制答案。完整来源链如下：",
                "",
            ]
            for ancestor in compatible_import["ancestor_import_chain"]:
                lines += [f"- `{ancestor['path']}`；SHA-256：`{ancestor['sha256']}`。"]
            lines += [""]
        elif compatible_import.get("candidate_artifacts_imported") is True:
            failed = compatible_import["source_failed_state"]
            backup = compatible_import["preserved_artifact_backup"]
            lines += [
                "本次显式保留 v6 已完成的 13 组首轮候选、10 组 restricted 再生及其用量和题级断点；"
                "这些候选原字节和原生成成本继续使用，没有重算生成或改写 question_id。"
                "只重执行此前失败的 CPU 调参，修复池分组名与原始 question_id 的对应关系；"
                "未导入旧调参权重、Gate 或下游结果。",
                "",
                "请求 journal 保留各自来源：已导入生成请求仍在原 launch_v6，新增请求写入 "
                "launch_v7。仅扫描当前 launch_v7 journal 不能代表全部正式生成请求；"
                "导入记录的用量只按原 usage 计入一次，不复制请求或重复累计成本。",
                "",
                f"来源失败状态：`{failed['path']}`；SHA-256：`{failed['sha256']}`。"
                "证明同时绑定该次调参及整阶段 B 的非零退出 receipt 和原始日志。",
                "",
                f"完整产物备份：`{backup['path']}`；SHA-256：`{backup['sha256']}`。",
                "",
                "当前生成、KG、约束流程、模型和配置与 v6 逐字节不变。四字段 grammar "
                "仍仅约束 JSON 结构，不依据图事实限制 token 或答案；graph、no_graph、再生和"
                "三个 backbone 共用，raw、repair、partial 统计定义不变。",
                "",
                "更早的 v5 候选归档重跑属于 v5→v6 历史；本次 v6→v7 保留的是其后生成的 v6 候选。"
                "以下两层旧证明继续按各自原协议核验，KG 来源链保持完整：",
                "",
            ]
            for ancestor in compatible_import["ancestor_import_chain"]:
                lines += [f"- `{ancestor['path']}`；SHA-256：`{ancestor['sha256']}`。"]
            lines += [""]
        elif compatible_import.get("ancestor_import") is not None:
            ancestor = compatible_import["ancestor_import"]
            lines += [
                f"本次依据 {compatible_import['upstream_dependency_file_count']} 个上游依赖文件"
                "逐字节不变的证明复用数据、检索、KG 和准备计划；依赖清单 SHA-256："
                f"`{compatible_import['upstream_dependency_inventory_sha256']}`。",
                "",
                f"嵌套来源证明：`{ancestor['path']}`；SHA-256：`{ancestor['sha256']}`。"
                "该旧证明及其逐次解析等价审计仍被完整校验，KG 来源链保持不变。",
                "",
                "新候选四字段 grammar 仅约束 JSON 结构，不依据图事实限制 token 或答案；"
                "graph、no_graph、再生和三个 backbone 共用。旧候选全部归档重跑，"
                "不进入新版本结果；raw、repair、partial 的统计定义保持不变。",
                "",
            ]
            historical = compatible_import.get("historical_source_view")
            if historical is not None:
                lines += [
                    f"祖先解析审计中的 {historical['historical_source_file_count']} "
                    "个已列源码输入，"
                    "使用原冻结源码归档的历史只读视图核验；每行同时匹配审计记录、旧冻结清单和"
                    "归档字节。当前候选或基线代码发生了已声明修改，不能称其当前字节与旧版相同。",
                    "",
                    f"历史源码归档：`{historical['archive_path']}`；"
                    f"SHA-256：`{historical['archive_sha256']}`。"
                    "原始响应、图、用量及其他非源码证据仍按原实文件路径逐一核验。",
                    "",
                ]
        else:
            lines += [
                f"逐次解析等价审计：`{compatible_import['parser_equivalence_path']}`；"
                f"SHA-256：`{compatible_import['parser_equivalence_sha256']}`。",
                "",
            ]
    for family in dict.fromkeys(STAGES.values()):
        sources = [row for row in report["summaries"] if row["family"] == family]
        lines += [f"## {family}", ""]
        if not sources:
            lines += ["尚无通过校验的正式汇总；不能据此判断效果。", ""]
            continue
        if family == "基线适用边界":
            lines += [
                "分母为同一数据集、模型、检索器、方法、selection 与重复编号中的全部问题；"
                "空图和原生无答案记录保留在 QA 分母内。",
                "",
                "`method_failure/native_empty_graph` 表示原生构图未产生可用图并跳过查询；"
                "`native_no_answer` 表示原生查询未返回答案，两者分别统计。"
                "无最终生成请求的原生返回仍保留实际构图/查询成本。",
                "",
                "HTTP、OOM、配置和环境错误属于运行失败，不能当作普通回答或算法性拒答；"
                "仅有字符串 unknown 而没有明确原生标志的答案不计入以下失败计数。",
                "",
                "| 数据/模型/检索/方法/集合/重复 | 分母 | 空图失败 | "
                "跳过查询 | 原生无答案 | 来源 |",
                "|---|---:|---:|---:|---:|---|",
            ]
            for outcome in report["baseline_outcomes"]:
                context = "/".join(
                    outcome[key]
                    for key in (
                        "dataset",
                        "model_id",
                        "retriever",
                        "method",
                        "selection",
                        "replicate_id",
                    )
                )
                lines.append(
                    f"| {_cell(context)} | {outcome['denominator_questions']} | "
                    f"{outcome['native_empty_graph_count']} | "
                    f"{outcome['native_query_skipped_count']} | "
                    f"{outcome['native_no_answer_count']} | "
                    f"[{Path(outcome['artifact']).name}]({outcome['artifact']}) |"
                )
            lines += [
                "",
                "完整计数、比例、来源 SHA-256 见 baseline_outcomes.csv 与 report.json。",
                "",
            ]
            continue
        if family == "KG抽取可用性":
            lines += [
                "文档格式失败率以全部尝试抽取的检索文档为分母；受影响问题比例以全部问题为分母。"
                "固定修复次数耗尽后，失败文档保留原始响应并贡献零条可用事实，其余文档继续合并。"
                "有效空输出与格式失败分开记录，题目始终保留，GCRO 最终回答仍正常计分。",
                "",
                "截断仅依据明确的 finish_reason=length；缺失 finish reason 另列数量。"
                "原始证据路径、哈希和完整比例见 kg_extraction_outcomes.csv / report.json。",
                "",
            ]
        if family == "Gate":
            for row in sources:
                payload = row["payload"]
                decision = payload.get("decision", {})
                lines += [
                    f"- `{payload.get('gate', 'Gate')}`：`{decision.get('status', '未记录')}`；"
                    f"{decision.get('required_action', '')}；"
                    f"来源：[{Path(row['artifact']).name}]({row['artifact']})"
                ]
            lines.append("")
        lines += ["| 数据/模型/方法 | 指标原始字段 | 原始数值 | 来源 |", "|---|---|---:|---|"]
        rows = [row for row in report["measurements"] if row["family"] == family]
        # Keep the narrative readable; the machine CSV and JSON retain every copied scalar.
        selected = [
            row
            for row in rows
            if not any(
                token in row["metric"]
                for token in (
                    "seed",
                    "resamples",
                    "n_questions",
                    "question_count",
                    "fold",
                    "threshold",
                )
            )
        ]
        for row in selected[:60]:
            context = "/".join(
                str(row[key])
                for key in ("dataset", "model_id", "method", "selection")
                if row.get(key) is not None
            )
            value = format(row["value"], ".8g")
            lines.append(
                f"| {_cell(context)} | `{_cell(row['metric'])}` | {value} | "
                f"[{Path(row['artifact']).name}]({row['artifact']}) |"
            )
        lines += [
            "",
            f"本节共有 {len(rows)} 个原始标量；完整数据见 measurements.csv / report.json。",
            "",
        ]
    lines += [
        "## 问题分析可用性",
        "",
        "问题分析与逐文档 KG 抽取分别统计，分母是正式 KG 产物中的全部问题。"
        "固定修复耗尽时保留失败响应与空 seed/comparison，不猜实体或比较关系。"
        "空分析沿原硬资格、再生及 soft fallback 流程运行；"
        "不能把格式失败造成的候选淘汰解释为语义图证据有效性的验证。",
        "",
        "| 数据/检索/集合 | 问题分母 | 分析失败 | 失败率 | 修复问题 | 修复率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for outcome in report["query_analysis_outcomes"]:
        context = "/".join(str(outcome.get(key, "")) for key in
                           ("dataset", "retriever", "selection"))
        lines.append(
            f"| {_cell(context)} | {outcome['denominator_questions']} | "
            f"{outcome['failed_question_count']} | {outcome['query_analysis_failure_rate']} | "
            f"{outcome['repaired_question_count']} | {outcome['query_analysis_repair_rate']} |"
        )
    lines += [
        "",
        "None 表示历史字段缺失，不能填零；完整原始计数、路径与哈希见 query_analysis_outcomes.csv。",
        "",
        "## 候选尾截断恢复",
        "",
        "仅对修复已实际耗尽且最终 finish_reason=length 的严格合法 JSON 前缀恢复完整答案；"
        "保留已输出的 reasoning 解码前缀和完整列表项，不补全答案、实体或引用。"
        "候选槽位与图资格判定保持原样；不完整辅助字段可能改变现有软评分，恢复数不计作图过滤。",
        "",
        "各方法分别以其产物中的全部候选实例、全部问题为分母；"
        "同一缓存候选可能被不同方法复用，因此各行不能相加解释为独立生成调用数。"
        "完整来源路径、哈希及比例见 candidate_serialization_outcomes.csv。",
        "本节范围仅为正式计划 run_baselines 结果保存的 GCRO、无图等方法候选及其中的再生候选。"
        "它不覆盖仅存在于 generate_candidates/select_candidates 的独立 Gate 产物，"
        "不能称为全 campaign 的截断或生成调用发生率；CSV 分列初始与再生候选数量。",
        "",
        "| 数据/模型/方法/集合 | 候选分母 | 恢复候选 | reasoning未闭合 | 受影响问题/分母 |",
        "|---|---:|---:|---:|---:|",
    ]
    for outcome in report["candidate_serialization_outcomes"]:
        context = "/".join(str(outcome.get(key, "")) for key in
                           ("dataset", "model_id", "method", "selection"))
        lines.append(
            f"| {_cell(context)} | {outcome['denominator_candidates']} | "
            f"{outcome['partial_serialization_count']} | {outcome['incomplete_reasoning_count']} | "
            f"{outcome['affected_question_count']}/{outcome['denominator_questions']} |"
        )
    if not report["candidate_serialization_outcomes"]:
        lines += ["", "尚无包含解析协议留证的正式基线候选产物；不能据此报告零截断恢复。"]
    lines += [
        "",
        "## 基线输出格式与 EOF 恢复",
        "",
        "独立读取完成方法结果中 baseline_serialization 的 generation_records 和 vote_records。"
        "Base/Naive/CoT 每题一次生成、SC 五次；完整 ToT 留证含九个 thought completion 和"
        "两个 vote completion，最终候选分支副本不重复计数。下表分母只计实际保存的记录；"
        "缺失数按既定契约核对，不补造输出，也不代表整个 campaign 的生成发生率。",
        "",
        "基线合法 EOF 恢复只作用于已经完整输出 answer 的严格前缀，保留实际 reasoning/thought"
        "文本前缀，不添加模型请求或 JSON repair；投票禁止 EOF 恢复。它与上一节 GCRO"
        "候选的修复耗尽条件不同。统计重新核对原文哈希和解析状态；元数据缺失或协议未知时，"
        "全量恢复数和恢复率为 None，同时保留已验证恢复数。",
        "",
        "| 数据/模型/方法/集合 | 生成记录 | 已验证恢复 | 全量恢复数/率 | "
        "缺失生成/未知协议/元数据不全 | 投票记录/缺失/未知协议 |",
        "|---|---:|---:|---|---|---|",
    ]
    for outcome in report.get("baseline_serialization_outcomes", []):
        context = "/".join(str(outcome.get(key, "")) for key in
                           ("dataset", "model_id", "method", "selection"))
        lines.append(
            f"| {_cell(context)} | {outcome['denominator_generation_completions']} | "
            f"{outcome['recorded_generation_eof_recovery_count']} | "
            f"{outcome['generation_eof_recovery_count']}/"
            f"{outcome['generation_eof_recovery_rate']} | "
            f"{outcome['missing_generation_records']}/{outcome['unknown_generation_protocol_records']}"
            f"/{outcome['incomplete_generation_metadata_records']} | "
            f"{outcome['denominator_vote_completions']}/{outcome['missing_vote_records']}/"
            f"{outcome['unknown_vote_protocol_records']} |"
        )
    if not report.get("baseline_serialization_outcomes"):
        lines += ["", "尚无适用的正式方法结果，不能据此报告零基线格式失败或零 EOF 恢复。"]
    lines += ["", "完整状态、分母、缺失字段和来源 SHA 见 baseline_serialization_outcomes.csv。"]
    lines += ["",
        "## 模型辅助标注",
        "",
        f"已登记 {len(report['model_assisted_reports'])} 份 API 辅助报告；与人工证据分开列示。",
        "",
    ]
    for row in report["model_assisted_reports"]:
        lines.append(
            f"- [{Path(row['path']).name}]({row['path']})：{row['status']}，标签来源为模型。"
        )
    lines += ["", "## 审稿证据映射", "", "| 意见 | 所需证据 | 当前有产物的证据 |", "|---|---|---|"]
    for row in report["reviewer_evidence"]:
        lines.append(
            f"| {row['comments']} | {'、'.join(row['families'])} | "
            f"{'、'.join(row['available_families']) or '缺失'} |"
        )
    lines += ["", "## 未完成任务与局限", ""]
    pending = [row for row in report["tasks"] if row["status"] not in {"complete", "not_triggered"}]
    lines += [f"- `{row['task_id']}`：{row['status']}。" for row in pending]
    lines += [f"- {item}" for item in report["limitations"]]
    invalid_plans = [row for row in report["plans"] if row["status"] != "verified"]
    lines += [
        f"- 计划未通过校验：`{row['path']}`，{row.get('reason', row['status'])}。"
        for row in invalid_plans
    ]
    if not report["required_phases_covered"]:
        lines.append("- 尚未提供覆盖 D、E、F 的最终正式计划，不能声明全部自动实验完成。")
    return "\n".join(lines) + "\n"


def _csv(path: Path, rows: list[dict[str, Any]], default_columns: list[str]) -> None:
    columns = list(dict.fromkeys(default_columns + [key for row in rows for key in row]))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in row.items()
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, action="append", default=[])
    parser.add_argument("--model-annotation-report", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.campaign_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if not _inside(output, root) or output == root / "results":
        parser.error("output-dir must be a dedicated directory inside campaign-root")
    output.mkdir(parents=True, exist_ok=True)
    report = build_report(root, args.plan, args.model_annotation_report)
    inputs = {f"plan_{i}": file_sha256(path) for i, path in enumerate(args.plan) if path.is_file()}
    inputs.update({row["path"]: row["sha256"] for row in report["artifacts"] if row.get("sha256")})
    compatible_import = report.get("compatible_artifact_import")
    if compatible_import is not None:
        inputs.update({
            "compatible_artifact_import": compatible_import["sha256"],
            "compatible_artifact_import_manifest": compatible_import["manifest_sha256"],
            "compatible_import_source_snapshot": compatible_import["source_snapshot_sha256"],
            "compatible_import_current_snapshot": compatible_import["current_snapshot_sha256"],
        })
        if compatible_import.get("parser_equivalence_sha256") is not None:
            inputs["compatible_import_parser_equivalence"] = compatible_import[
                "parser_equivalence_sha256"
            ]
        if compatible_import.get("ancestor_import") is not None:
            inputs["compatible_import_ancestor"] = compatible_import["ancestor_import"]["sha256"]
            inputs["compatible_import_upstream_dependencies"] = compatible_import[
                "upstream_dependency_inventory_sha256"
            ]
    write_json_artifact(
        output / "report.json",
        report,
        stage="experiment_report",
        config={"protocol": "formal_plan_manifest_report_v1", "root": str(root)},
        input_hashes=inputs,
        metadata={"status": report["status"]},
    )
    (output / "实验报告.md").write_text(render_markdown(report), encoding="utf-8")
    _csv(
        output / "measurements.csv",
        report["measurements"],
        ["family", "artifact", "metric", "value"],
    )
    _csv(output / "artifact_index.csv", report["artifacts"], ["path", "status", "stage", "sha256"])
    _csv(output / "task_index.csv", report["tasks"], ["task_id", "phase", "status"])
    _csv(
        output / "query_analysis_outcomes.csv",
        report["query_analysis_outcomes"],
        ["dataset", "retriever", "selection", "denominator_questions", "failed_question_count",
         "query_analysis_failure_rate", "repaired_question_count", "query_analysis_repair_rate",
         "artifact", "artifact_sha256"],
    )
    _csv(
        output / "candidate_serialization_outcomes.csv",
        report["candidate_serialization_outcomes"],
        ["dataset", "model_id", "method", "selection", "denominator_candidates",
         "partial_serialization_count", "incomplete_reasoning_count", "denominator_questions",
         "affected_question_count", "artifact", "artifact_sha256"],
    )
    _csv(
        output / "baseline_serialization_outcomes.csv",
        report["baseline_serialization_outcomes"],
        ["dataset", "model_id", "method", "selection", "denominator_questions",
         "denominator_generation_completions", "recorded_generation_eof_recovery_count",
         "generation_eof_recovery_count", "generation_eof_recovery_rate",
         "missing_generation_records", "unknown_generation_protocol_records",
         "incomplete_generation_metadata_records", "denominator_vote_completions",
         "missing_vote_records", "unknown_vote_protocol_records", "artifact", "artifact_sha256"],
    )
    _csv(
        output / "kg_extraction_outcomes.csv",
        report["kg_extraction_outcomes"],
        [
            "dataset", "selection", "retriever", "denominator_questions",
            "denominator_documents", "failed_document_count", "document_extraction_failure_rate",
            "affected_question_count", "affected_question_rate", "document_repair_rate",
            "response_truncation_rate", "artifact", "artifact_sha256",
        ],
    )
    _csv(
        output / "baseline_outcomes.csv",
        report["baseline_outcomes"],
        [
            "dataset",
            "model_id",
            "retriever",
            "method",
            "selection",
            "replicate_id",
            "denominator_questions",
            "method_failure_count",
            "native_no_answer_count",
            "artifact",
            "artifact_sha256",
        ],
    )
    print(
        json.dumps(
            {"status": report["status"], "report": str(output / "实验报告.md")}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
