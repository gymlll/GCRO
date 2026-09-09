#!/usr/bin/env python3
"""Apply frozen Gate 1--3 rules to provenance-locked experiment artifacts."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import IDSelection, load_id_selection
from gcro.evaluation.constraints import build_constraint_questions, flatten_question_results
from gcro.evaluation.gate_metrics import bootstrap_gate1_metrics
from gcro.evaluation.statistics import BootstrapResult
from gcro.experiments.gates import (
    FrozenGateProtocol,
    Gate3AnalysisPhase,
    GateAnalysisPhase,
    GateDecision,
    GateMatrixKey,
    assert_gate_context,
    decide_gate1,
    decide_gate2_with_inconclusive_expansion,
    decide_gate3_with_scaling_diagnostic,
    decide_paired_accuracy_gate,
    frozen_gate_protocol,
)
from gcro.io import (
    ArtifactManifest,
    file_sha256,
    iter_jsonl,
    read_json,
    stable_hash,
    validate_artifact,
    write_json_artifact,
)

GATE_METHODS = {
    "gate1_constraint_validity": {"gcro"},
    "gate2_graph_contribution": {
        "gcro",
        "multi_prompt_no_graph",
        "self_consistency",
    },
    "gate3_large_backbone": {
        "gcro",
        "multi_prompt_no_graph",
        "lightrag_controlled",
    },
}

GATE3_PRIMARY_PAIR = ("gcro", "lightrag_controlled")
GATE3_MECHANISM_DIAGNOSTIC_PAIR = ("gcro", "multi_prompt_no_graph")

GATE_LABELS = {
    "gate1_constraint_validity": "Gate 1",
    "gate2_graph_contribution": "Gate 2",
    "gate3_large_backbone": "Gate 3",
}


def _comparison_key(pair: tuple[str, str]) -> str:
    return f"{pair[0]}_vs_{pair[1]}"


def _method_pair(raw: object, *, label: str) -> tuple[str, str]:
    if (
        not isinstance(raw, list)
        or len(raw) != 2
        or not all(isinstance(value, str) and value for value in raw)
    ):
        raise ValueError(f"{label} must contain exactly two non-empty method names")
    return raw[0], raw[1]


def _gate_expansion_policy(
    experiment: ExperimentConfig,
    matrix_key: GateMatrixKey,
) -> dict[str, object]:
    """Load the common, one-shot HotpotQA dev-1000 safety policy."""

    label = GATE_LABELS[matrix_key]
    block = experiment.require(f"experiment_matrix.{matrix_key}")
    if not isinstance(block, dict):
        raise ValueError(f"{matrix_key} must be an object")
    if block.get("datasets") != ["hotpotqa"] or block.get("selection") != "gate_hotpotqa":
        raise ValueError(
            f"{label} decision scope must remain HotpotQA/gate_hotpotqa (tune prefix 300)"
        )
    expansion = block.get("inconclusive_expansion")
    if not isinstance(expansion, dict):
        raise ValueError(f"{label} must declare its inconclusive expansion policy")
    expected_expansion = {
        "trigger_status": "inconclusive",
        "selection": "gate_expanded",
        "root_split": "gate_dev",
        "total_questions": int(experiment.require("splits.subsets.gate_expanded.size")),
        "reuse_frozen_methods_and_thresholds": True,
        "allow_interim_method_changes": False,
        "allow_held_out_test_decision": False,
    }
    _require_exact_mapping(
        expansion,
        expected_expansion,
        label=f"{label} inconclusive expansion",
    )
    if expected_expansion["total_questions"] != 1000:
        raise ValueError(f"{label} expansion must remain the complete dev-1000 selection")
    initial_spec = experiment.require("splits.subsets.gate_hotpotqa")
    if initial_spec != {
        "parent": "tune",
        "size": 300,
        "datasets": ["hotpotqa"],
    }:
        raise ValueError(f"{label} initial selection must remain the tune-prefix 300")
    return {
        "initial_selection": "gate_hotpotqa",
        "initial_questions": 300,
        "expansion": dict(expansion),
        "maximum_expansions": 1,
    }


def _gate3_policy(experiment: ExperimentConfig) -> dict[str, object]:
    """Load and fail-close the sealed Gate-3 comparison/expansion policy."""

    block = experiment.require("experiment_matrix.gate3_large_backbone")
    if not isinstance(block, dict):
        raise ValueError("gate3_large_backbone must be an object")
    common_policy = _gate_expansion_policy(experiment, "gate3_large_backbone")
    primary_pair = _method_pair(
        block.get("primary_comparison"),
        label="gate3_large_backbone.primary_comparison",
    )
    mechanism_pair = _method_pair(
        block.get("mechanism_diagnostic_comparison"),
        label="gate3_large_backbone.mechanism_diagnostic_comparison",
    )
    if primary_pair != GATE3_PRIMARY_PAIR:
        raise ValueError("Gate 3 primary comparison must be GCRO vs controlled LightRAG")
    if mechanism_pair != GATE3_MECHANISM_DIAGNOSTIC_PAIR:
        raise ValueError("Gate 3 no-graph pair is frozen as a secondary mechanism diagnostic")

    diagnostic_spec = experiment.require("splits.subsets.self_extraction_diagnostic")
    if diagnostic_spec != {
        "parent": "gate_hotpotqa",
        "size": 300,
        "datasets": ["hotpotqa"],
    }:
        raise ValueError(
            "Gate 3 self-extraction diagnostic must reuse the same tune-prefix 300 IDs"
        )
    return {
        "primary_pair": primary_pair,
        "primary_comparison": _comparison_key(primary_pair),
        "mechanism_diagnostic_pair": mechanism_pair,
        "mechanism_diagnostic_comparison": _comparison_key(mechanism_pair),
        **common_policy,
    }


def _bootstrap(raw: Mapping[str, Any]) -> BootstrapResult:
    fields = {
        "estimate",
        "ci_lower",
        "ci_upper",
        "p_value_two_sided",
        "n_questions",
        "requested_resamples",
        "effective_resamples",
        "seed",
        "confidence_level",
    }
    missing = fields - set(raw)
    if missing:
        raise ValueError(f"Bootstrap record is missing fields: {sorted(missing)}")
    return BootstrapResult(**{field: raw[field] for field in fields})


def _manifest_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def _validate_stage(
    path: Path,
    expected_stage: str,
    *,
    expected_records: int | None = None,
) -> ArtifactManifest:
    manifest = validate_artifact(path)
    if manifest.stage != expected_stage:
        raise ValueError(
            f"Unexpected artifact stage for {path}: {manifest.stage!r} != {expected_stage!r}"
        )
    if expected_records is not None and manifest.record_count != expected_records:
        raise ValueError(
            f"Artifact record count differs for {path}: {manifest.record_count} != "
            f"{expected_records}"
        )
    invalid_hashes = {
        key: value
        for key, value in manifest.input_hashes.items()
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value)
    }
    if not manifest.input_hashes or invalid_hashes:
        raise ValueError(
            f"Artifact {path} must declare valid upstream SHA-256 hashes; invalid={invalid_hashes}"
        )
    return manifest


def _require_input_hash(
    manifest: ArtifactManifest,
    key: str,
    expected: str,
    *,
    label: str,
) -> None:
    observed = manifest.input_hashes.get(key)
    if observed != expected:
        raise ValueError(
            f"{label} manifest input hash {key!r} does not match the frozen input: "
            f"{observed!r} != {expected!r}"
        )


def _require_exact_mapping(
    observed: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    label: str,
) -> None:
    mismatches = {
        key: {"observed": observed.get(key), "expected": value}
        for key, value in expected.items()
        if observed.get(key) != value
    }
    if mismatches:
        raise ValueError(f"{label} provenance mismatch: {mismatches}")


def _validate_protocol_methods(protocol: FrozenGateProtocol) -> None:
    expected = GATE_METHODS[protocol.matrix_key]
    observed = set(protocol.methods)
    if observed != expected:
        raise ValueError(
            f"{protocol.matrix_key} method set has drifted from the preregistered design: "
            f"observed={sorted(observed)}, expected={sorted(expected)}"
        )


def _validate_selection(
    selection: IDSelection,
    protocol: FrozenGateProtocol,
    experiment: ExperimentConfig,
    selection_path: Path,
    *,
    expansion_policy: Mapping[str, Any] | None = None,
) -> None:
    if expansion_policy is None:
        expected_name = protocol.selection
        expected_root = "tune"
        subset_spec = experiment.require(f"splits.subsets.{expected_name}")
        if not isinstance(subset_spec, dict):
            raise ValueError(f"Missing frozen subset specification for {expected_name}")
        expected_parent = str(subset_spec.get("parent", ""))
        expected_size = int(subset_spec.get("size", -1))
        expected_rule = "prefix_of_parent_selection"
        expected_slice = None
    else:
        expected_name = str(expansion_policy["selection"])
        expected_root = str(expansion_policy["root_split"])
        expected_parent = "source_unused_plus_tune"
        expected_size = int(expansion_policy["total_questions"])
        expected_rule = "tune_plus_unused_source_permutation_slice"
        expected_slice = None

    if (
        selection.dataset != protocol.dataset
        or selection.name != expected_name
        or selection.root_split != expected_root
    ):
        raise ValueError(
            f"Published selection does not match {protocol.matrix_key}: "
            f"selection={selection}, expected_name={expected_name!r}, "
            f"expected_root={expected_root!r}, matrix={protocol.to_dict()}"
        )
    if selection.parent != expected_parent or len(selection.question_ids) != expected_size:
        raise ValueError(
            f"Published selection shape differs from the frozen subset specification: "
            f"parent={selection.parent!r}/{expected_parent!r}, "
            f"count={len(selection.question_ids)}/{expected_size}"
        )
    raw_selection = read_json(selection_path)
    if not isinstance(raw_selection, dict):
        raise ValueError("Published selection must contain a JSON object")
    _require_exact_mapping(
        raw_selection,
        {
            "dataset": protocol.dataset,
            "name": expected_name,
            "parent": expected_parent,
            "root_split": expected_root,
            "count": expected_size,
            "seed": int(experiment.require("seed")),
            "selection_rule": expected_rule,
            "source_permutation_slice": expected_slice,
            "ids_sha256": stable_hash(selection.question_ids),
        },
        label="published selection",
    )
    if expansion_policy is not None:
        _require_exact_mapping(
            raw_selection,
            {"source_unused_permutation_slice": [1500, 2000]},
            label="expanded development selection",
        )


def _statistics_report(
    path: Path,
    *,
    config_sha256: str,
    matrix_sha256: str,
    primary_metric: str,
    comparison_family: str,
    gate3_small_reference: bool = False,
    gate2_inconclusive_expansion: bool = False,
    gate3_inconclusive_expansion: bool = False,
) -> tuple[dict[str, Any], ArtifactManifest]:
    manifest = _validate_stage(path, "run_statistics", expected_records=1)
    _require_input_hash(manifest, "config", config_sha256, label="statistics")
    _require_input_hash(manifest, "matrix_config", matrix_sha256, label="statistics")
    report = read_json(path)
    if not isinstance(report, dict):
        raise ValueError("Statistics artifact must contain a JSON object")
    expected_report = {
        "metric": primary_metric,
        "paired_unit": "question_id",
        "deterministic_repetitions": 1,
        "comparison_family": comparison_family,
        "gate3_small_reference": gate3_small_reference,
        "gate2_inconclusive_expansion": gate2_inconclusive_expansion,
        "gate3_inconclusive_expansion": gate3_inconclusive_expansion,
    }
    _require_exact_mapping(report, expected_report, label="statistics report")
    if not isinstance(report.get("strata"), list):
        raise ValueError("Statistics artifact lacks a strata list")
    expected_manifest = {
        "n_strata": len(report["strata"]),
        "comparison_family": comparison_family,
        "gate3_small_reference": gate3_small_reference,
    }
    if gate3_inconclusive_expansion:
        expected_manifest["gate3_inconclusive_expansion"] = True
    if gate2_inconclusive_expansion:
        expected_manifest["gate2_inconclusive_expansion"] = True
    _require_exact_mapping(
        manifest.metadata or {},
        expected_manifest,
        label="statistics manifest",
    )
    scores_hash = manifest.input_hashes.get("scores", "")
    if len(scores_hash) != 64 or any(
        character not in "0123456789abcdef" for character in scores_hash
    ):
        raise ValueError("Statistics manifest lacks a valid upstream scores SHA-256")
    return report, manifest


def _select_comparison(
    report: Mapping[str, Any],
    comparison: str,
    *,
    dataset: str,
    selection: str,
    selection_set_sha256: str,
    model_id: str,
    retriever: str,
    n_questions: int,
) -> tuple[BootstrapResult, dict[str, object]]:
    expected_context = {
        "dataset": dataset,
        "selection": selection,
        "selection_id_set_sha256": selection_set_sha256,
        "observed_question_id_set_sha256": selection_set_sha256,
        "model_id": model_id,
        "retriever": retriever,
        "n_questions": n_questions,
    }
    matched: list[dict[str, Any]] = []
    for raw in report.get("strata", []):
        if not isinstance(raw, dict):
            raise ValueError("Every statistics stratum must be a JSON object")
        context_matches = all(raw.get(key) == value for key, value in expected_context.items())
        if context_matches and comparison in raw.get("comparisons", {}):
            matched.append(raw)
    if len(matched) != 1:
        available = [
            {
                "dataset": row.get("dataset"),
                "selection": row.get("selection"),
                "model_id": row.get("model_id"),
                "retriever": row.get("retriever"),
                "selection_id_set_sha256": row.get("selection_id_set_sha256"),
                "comparisons": sorted(row.get("comparisons", {})),
            }
            for row in report.get("strata", [])
            if isinstance(row, dict)
        ]
        raise ValueError(
            f"Expected exactly one matrix-compatible statistics stratum for "
            f"{comparison!r}; found {len(matched)}. Available={available}"
        )
    stratum = matched[0]
    comparisons = stratum.get("comparisons")
    if not isinstance(comparisons, dict) or not isinstance(comparisons.get(comparison), dict):
        raise ValueError(f"Malformed statistics comparison {comparison!r}")
    comparison_record = comparisons[comparison]
    context: dict[str, object] = dict(expected_context)
    context.update(
        {
            "comparison": comparison,
            "metric": report.get("metric"),
            "method_a": comparison_record.get("method_a"),
            "method_b": comparison_record.get("method_b"),
        }
    )
    return _bootstrap(comparison_record), context


def _gate3_decision_context(
    *,
    primary_result: BootstrapResult,
    primary_context: Mapping[str, object],
    mechanism_result: BootstrapResult,
    mechanism_context: Mapping[str, object],
    small_primary_result: BootstrapResult,
    small_primary_context: Mapping[str, object],
    effect_epsilon: float,
    trigger_gain_drop: float,
    analysis_phase: Gate3AnalysisPhase,
    policy: Mapping[str, object],
) -> tuple[GateDecision, dict[str, object]]:
    """Bind the Gate status solely to GCRO-vs-LightRAG evidence."""

    if (primary_context.get("method_a"), primary_context.get("method_b")) != (
        "gcro",
        "lightrag_controlled",
    ):
        raise ValueError("Gate 3 primary comparison must be clean GCRO vs controlled LightRAG")
    if (
        small_primary_context.get("method_a"),
        small_primary_context.get("method_b"),
    ) != ("gcro", "lightrag_controlled"):
        raise ValueError(
            "Gate 3 small-backbone scaling reference must use GCRO vs controlled LightRAG"
        )
    if (mechanism_context.get("method_a"), mechanism_context.get("method_b")) != (
        "gcro",
        "multi_prompt_no_graph",
    ):
        raise ValueError("Gate 3 secondary mechanism diagnostic must be clean GCRO vs no-graph")
    expansion = policy.get("expansion")
    if not isinstance(expansion, Mapping):
        raise ValueError("Gate 3 policy lacks a validated expansion object")
    decision = decide_gate3_with_scaling_diagnostic(
        primary_result,
        small_backbone_gain=small_primary_result.estimate,
        effect_epsilon=effect_epsilon,
        trigger_gain_drop=trigger_gain_drop,
        analysis_phase=analysis_phase,
        inconclusive_expansion_selection=str(expansion["selection"]),
        inconclusive_expansion_total_questions=int(expansion["total_questions"]),
    )
    return decision, {
        "comparison_roles": {
            "gate_status_and_scaling_trigger": list(GATE3_PRIMARY_PAIR),
            "secondary_mechanism_diagnostic_only": list(GATE3_MECHANISM_DIAGNOSTIC_PAIR),
        },
        "primary_controlled_lightrag": {
            "context": dict(primary_context),
            "bootstrap": asdict(primary_result),
            "decision": decision.to_dict(),
            "affects_gate_status": True,
        },
        "secondary_no_graph_mechanism": {
            "context": dict(mechanism_context),
            "bootstrap": asdict(mechanism_result),
            "affects_gate_status": False,
        },
        "small_backbone_primary_reference": {
            "context": dict(small_primary_context),
            "bootstrap": asdict(small_primary_result),
            "affects_scaling_trigger": True,
        },
    }


def _validate_input_artifact_summary(
    *,
    report: Mapping[str, Any],
    decision_manifest: ArtifactManifest,
    name: str,
    expected_stage: str,
) -> ArtifactManifest:
    artifacts = report.get("input_artifacts")
    summary = artifacts.get(name) if isinstance(artifacts, Mapping) else None
    if not isinstance(summary, Mapping):
        raise ValueError(f"Initial Gate decision lacks {name} artifact provenance")
    raw_path = summary.get("path")
    raw_manifest_path = summary.get("manifest_path")
    if not isinstance(raw_path, str) or not isinstance(raw_manifest_path, str):
        raise ValueError(f"Initial Gate decision has malformed {name} paths")
    artifact_path = Path(raw_path).expanduser().resolve()
    artifact_manifest_path = Path(raw_manifest_path).expanduser().resolve()
    if artifact_manifest_path != _manifest_path(artifact_path):
        raise ValueError(f"Initial Gate decision has a noncanonical {name} sidecar path")
    manifest = _validate_stage(artifact_path, expected_stage)
    artifact_sha = file_sha256(artifact_path)
    manifest_sha = file_sha256(artifact_manifest_path)
    _require_exact_mapping(
        summary,
        {
            "path": str(artifact_path),
            "sha256": artifact_sha,
            "manifest_path": str(artifact_manifest_path),
            "manifest_sha256": manifest_sha,
            "stage": expected_stage,
            "record_count": manifest.record_count,
            "config_hash": manifest.config_hash,
            "input_hashes": dict(manifest.input_hashes),
            "metadata": dict(manifest.metadata or {}),
        },
        label=f"initial Gate {name} summary",
    )
    _require_input_hash(decision_manifest, name, artifact_sha, label="initial Gate decision")
    _require_input_hash(
        decision_manifest,
        f"{name}_manifest",
        manifest_sha,
        label="initial Gate decision",
    )
    return manifest


def _validate_initial_inconclusive_decision(
    path: Path,
    *,
    experiment: ExperimentConfig,
    protocol: FrozenGateProtocol,
    policy: Mapping[str, object],
    expansion_selection: IDSelection,
    config_sha256: str,
    matrix_sha256: str,
) -> tuple[dict[str, Any], ArtifactManifest]:
    """Require a valid initial inconclusive artifact before dev-1000 expansion."""

    label = GATE_LABELS[protocol.matrix_key]
    manifest = _validate_stage(path, "evaluate_gate_decision", expected_records=1)
    _require_input_hash(manifest, "config", config_sha256, label=f"initial {label} decision")
    _require_input_hash(
        manifest,
        "matrix_config",
        matrix_sha256,
        label=f"initial {label} decision",
    )
    report = read_json(path)
    if not isinstance(report, dict):
        raise ValueError(f"Initial {label} decision must contain a JSON object")
    if report.get("input_hashes") != dict(manifest.input_hashes):
        raise ValueError(f"Initial {label} payload and sidecar input hashes differ")
    _require_exact_mapping(
        report,
        {
            "gate": protocol.matrix_key,
            "frozen_protocol": protocol.to_dict(),
            "analysis_phase": "initial_300",
        },
        label=f"initial {label} decision",
    )
    policy_key = (
        "gate3_policy"
        if protocol.matrix_key == "gate3_large_backbone"
        else "inconclusive_expansion_policy"
    )
    reported_policy = report.get(policy_key)
    if not isinstance(reported_policy, Mapping) or reported_policy.get(
        "expansion"
    ) != policy.get("expansion"):
        raise ValueError(f"Initial {label} decision has a different expansion policy")
    configuration = report.get("configuration")
    if not isinstance(configuration, Mapping):
        raise ValueError(f"Initial {label} decision lacks configuration provenance")
    _require_exact_mapping(
        configuration,
        {"config_sha256": config_sha256, "matrix_config_sha256": matrix_sha256},
        label=f"initial {label} configuration",
    )
    decision = report.get("decision")
    if not isinstance(decision, Mapping) or decision.get("status") != "inconclusive":
        raise ValueError(f"{label} dev-1000 expansion requires an initial status of inconclusive")
    inputs = report.get("inputs")
    if protocol.matrix_key == "gate2_graph_contribution":
        primary = inputs.get("primary_no_graph") if isinstance(inputs, Mapping) else None
        primary_context = primary.get("context") if isinstance(primary, Mapping) else None
        if not isinstance(primary_context, Mapping) or (
            primary_context.get("method_a"),
            primary_context.get("method_b"),
        ) != ("gcro", "multi_prompt_no_graph"):
            raise ValueError("Initial Gate 2 decision was not based on GCRO vs no-graph")
    elif protocol.matrix_key == "gate3_large_backbone":
        primary = (
            inputs.get("primary_controlled_lightrag") if isinstance(inputs, Mapping) else None
        )
        primary_context = primary.get("context") if isinstance(primary, Mapping) else None
        if not isinstance(primary_context, Mapping) or (
            primary_context.get("method_a"),
            primary_context.get("method_b"),
        ) != GATE3_PRIMARY_PAIR:
            raise ValueError(
                "Initial Gate 3 decision was not based on GCRO vs controlled LightRAG"
            )
    selection_record = report.get("selection")
    if not isinstance(selection_record, Mapping):
        raise ValueError(f"Initial {label} decision lacks selection provenance")
    _require_exact_mapping(
        selection_record,
        {
            "dataset": protocol.dataset,
            "name": protocol.selection,
            "root_split": "tune",
            "question_count": 300,
        },
        label=f"initial {label} selection",
    )
    initial_selection_path_raw = selection_record.get("path")
    if not isinstance(initial_selection_path_raw, str) or not initial_selection_path_raw:
        raise ValueError(f"Initial {label} decision lacks its selection path")
    initial_selection_path = Path(initial_selection_path_raw).expanduser().resolve()
    if file_sha256(initial_selection_path) != manifest.input_hashes.get("selection_ids"):
        raise ValueError(f"Initial {label} selection changed after its decision was published")
    initial_selection = load_id_selection(initial_selection_path)
    _validate_selection(initial_selection, protocol, experiment, initial_selection_path)
    if expansion_selection.question_ids[: len(initial_selection.question_ids)] != (
        initial_selection.question_ids
    ):
        raise ValueError(f"{label} dev-1000 expansion must preserve the initial 300-ID prefix")

    expected_artifacts = {
        "gate1_constraint_validity": {
            "examples": "materialize_selection",
            "question_results": "run_gcro",
        },
        "gate2_graph_contribution": {
            "statistics": "run_statistics",
            "diversity": "evaluate_candidate_diversity",
        },
        "gate3_large_backbone": {
            "statistics": "run_statistics",
            "small_backbone_statistics": "run_statistics",
        },
    }[protocol.matrix_key]
    for name, expected_stage in expected_artifacts.items():
        _validate_input_artifact_summary(
            report=report,
            decision_manifest=manifest,
            name=name,
            expected_stage=expected_stage,
        )
    return report, manifest


def _row_payload(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = raw.get("result", raw)
    if not isinstance(payload, Mapping):
        raise ValueError("Question-result payload must be an object")
    return payload


def _validate_gate1_inputs(
    *,
    examples_path: Path,
    results_path: Path,
    selection_path: Path,
    selection: IDSelection,
    protocol: FrozenGateProtocol,
    expected_candidates: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], ArtifactManifest, ArtifactManifest]:
    selection_sha256 = file_sha256(selection_path)
    ordered_hash = stable_hash(selection.question_ids)
    root_selection = selection.parent == "source"
    examples_manifest = _validate_stage(
        examples_path,
        "prepare_dataset" if root_selection else "materialize_selection",
        expected_records=len(selection.question_ids),
    )
    _require_input_hash(
        examples_manifest,
        "id_selection" if root_selection else "ids",
        selection_sha256,
        label="Gate 1 examples",
    )
    expected_examples_metadata = (
        {
            "dataset": protocol.dataset,
            "split": selection.root_split,
            "selected_count": len(selection.question_ids),
            "question_ids_sha256": ordered_hash,
        }
        if root_selection
        else {
            "ordered_exact_selection": True,
            "question_count": len(selection.question_ids),
        }
    )
    _require_exact_mapping(
        examples_manifest.metadata or {},
        expected_examples_metadata,
        label="Gate 1 examples manifest",
    )
    results_manifest = _validate_stage(
        results_path,
        "run_gcro",
        expected_records=len(selection.question_ids),
    )
    _require_input_hash(
        results_manifest,
        "id_selection",
        selection_sha256,
        label="Gate 1 question results",
    )
    _require_exact_mapping(
        results_manifest.metadata or {},
        {
            "dataset": protocol.dataset,
            "selection": selection.name,
            "retriever": protocol.retriever,
            "model_id": protocol.model_id,
            "question_count": len(selection.question_ids),
            "question_ids_hash": ordered_hash,
        },
        label="Gate 1 question-results manifest",
    )

    example_rows = [dict(row) for row in iter_jsonl(examples_path)]
    result_rows = [dict(row) for row in iter_jsonl(results_path)]
    if [str(row.get("question_id", "")) for row in example_rows] != selection.question_ids:
        raise ValueError("Gate 1 examples do not preserve the exact published ID order")
    result_ids = [str(_row_payload(row).get("question_id", "")) for row in result_rows]
    if result_ids != selection.question_ids:
        raise ValueError("Gate 1 question results do not preserve the exact published ID order")
    if any(
        str(row.get("dataset", "")) != protocol.dataset
        or str(row.get("split", "")) != selection.root_split
        for row in example_rows
    ):
        raise ValueError("Gate 1 examples have a mismatched dataset/root split")

    for raw in result_rows:
        row = _row_payload(raw)
        question_id = str(row.get("question_id", ""))
        prediction = row.get("prediction")
        if not isinstance(prediction, Mapping):
            raise ValueError(f"Gate 1 result {question_id} lacks a prediction object")
        constraint_run = row.get("constraint_run")
        if not isinstance(constraint_run, Mapping):
            raise ValueError(f"Gate 1 result {question_id} lacks a constraint-run object")
        metadata = prediction.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ValueError(f"Gate 1 prediction {question_id} lacks provenance metadata")
        _require_exact_mapping(
            prediction,
            {
                "question_id": question_id,
                "method": "gcro",
                "model_id": protocol.model_id,
            },
            label=f"Gate 1 prediction {question_id}",
        )
        _require_exact_mapping(
            constraint_run,
            {"question_id": question_id},
            label=f"Gate 1 constraint run {question_id}",
        )
        _require_exact_mapping(
            metadata,
            {
                "dataset": protocol.dataset,
                "split": selection.root_split,
                "retriever": protocol.retriever,
                "generation_seed": "deterministic",
            },
            label=f"Gate 1 prediction metadata {question_id}",
        )
        forbidden = {
            key: metadata[key]
            for key in (
                "noise_kind",
                "noise_rate",
                "ablation",
                "ablation_variant",
                "variant",
            )
            if key in metadata and metadata[key] not in (None, "", "clean", "full")
        }
        if forbidden:
            raise ValueError(f"Gate 1 accepts only clean GCRO results: {forbidden}")
        candidates = row.get("initial_candidates")
        if not isinstance(candidates, list) or len(candidates) != expected_candidates:
            raise ValueError(
                f"Gate 1 {question_id} requires exactly {expected_candidates} initial candidates"
            )
        nested_candidates = constraint_run.get("initial_candidates")
        if not isinstance(nested_candidates, list) or stable_hash(nested_candidates) != stable_hash(
            candidates
        ):
            raise ValueError(
                f"Gate 1 top-level and constraint-run candidates differ for {question_id}"
            )
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                raise ValueError(f"Gate 1 candidate for {question_id} is not an object")
            if (
                str(candidate.get("question_id", "")) != question_id
                or str(candidate.get("model_id", "")) != protocol.model_id
                or int(candidate.get("generation_round", -1)) != 0
            ):
                raise ValueError(f"Gate 1 candidate provenance differs for question {question_id}")
    return example_rows, result_rows, examples_manifest, results_manifest


def _validate_diversity(
    path: Path,
    *,
    selection_path: Path,
    selection: IDSelection,
    protocol: FrozenGateProtocol,
    expected_candidates: int,
    expected_sc_seeds: set[str],
    deterministic_seed: int,
    inconclusive_expansion: bool = False,
) -> tuple[dict[str, Any], ArtifactManifest]:
    manifest = _validate_stage(path, "evaluate_candidate_diversity", expected_records=1)
    _require_input_hash(
        manifest,
        "selection_ids",
        file_sha256(selection_path),
        label="Gate 2 diversity",
    )
    diversity = read_json(path)
    if not isinstance(diversity, dict):
        raise ValueError("Gate 2 diversity artifact must contain a JSON object")
    selection_set = set(selection.question_ids)
    expected_context = {
        "dataset": protocol.dataset,
        "selection": selection.name,
        "selection_id_set_sha256": stable_hash(sorted(selection_set)),
        "model_id": protocol.model_id,
        "retriever": protocol.retriever,
        "question_ids_hash": stable_hash(selection.question_ids),
        "source_stage": "run_baselines_candidates",
        "include_regeneration": False,
        "method_override": None,
        "comparison_family": "gate2",
    }
    if inconclusive_expansion:
        expected_context["gate2_inconclusive_expansion"] = True
    _require_exact_mapping(diversity, expected_context, label="Gate 2 diversity report")
    _require_exact_mapping(
        manifest.metadata or {},
        expected_context,
        label="Gate 2 diversity manifest",
    )
    if diversity.get("model_ids") != [protocol.model_id] or diversity.get("retrievers") != [
        protocol.retriever
    ]:
        raise ValueError("Gate 2 diversity must contain one matrix model/retriever context")
    by_method = diversity.get("by_method")
    if not isinstance(by_method, dict) or set(by_method) != set(protocol.methods):
        raise ValueError(
            "Gate 2 diversity methods must exactly equal the matrix methods: "
            f"observed={sorted(by_method) if isinstance(by_method, dict) else type(by_method)}, "
            f"expected={sorted(protocol.methods)}"
        )
    per_question = diversity.get("per_question")
    if not isinstance(per_question, list) or not per_question:
        raise ValueError("Gate 2 diversity artifact lacks per-question rows")
    identities: dict[tuple[str, str], set[str]] = {}
    seeds_by_method: dict[str, set[str]] = {}
    seen: set[tuple[str, str, str]] = set()
    for raw in per_question:
        if not isinstance(raw, dict):
            raise ValueError("Gate 2 diversity per-question rows must be objects")
        method = str(raw.get("method", ""))
        replicate_id = str(raw.get("replicate_id", ""))
        question_id = str(raw.get("question_id", ""))
        identity = (method, replicate_id, question_id)
        if identity in seen:
            raise ValueError(f"Duplicate Gate 2 diversity row: {identity}")
        seen.add(identity)
        if method not in set(protocol.methods):
            raise ValueError(f"Unexpected Gate 2 diversity method: {method!r}")
        if int(raw.get("candidate_instances", -1)) != expected_candidates:
            raise ValueError(
                f"Gate 2 requires {expected_candidates} round-zero candidates for {identity}"
            )
        distinct = int(raw.get("distinct_normalized_answers", -1))
        if not 0 <= distinct <= expected_candidates:
            raise ValueError(f"Invalid Gate 2 diversity count for {identity}: {distinct}")
        identities.setdefault((method, replicate_id), set()).add(question_id)
        seed = raw.get("generation_seed")
        seeds_by_method.setdefault(method, set()).add(
            "deterministic" if seed is None else str(seed)
        )
    for diversity_identity, ids in identities.items():
        if ids != selection_set:
            raise ValueError(
                f"Gate 2 diversity identity {diversity_identity} does not exactly match "
                "published IDs"
            )
    deterministic_methods = {"gcro", "multi_prompt_no_graph"}
    for method in deterministic_methods:
        observed_seeds = seeds_by_method.get(method, set())
        if (
            {replicate for candidate, replicate in identities if candidate == method}
            != {"deterministic"}
            or len(observed_seeds) != 1
            or not observed_seeds <= {"deterministic", str(deterministic_seed)}
        ):
            raise ValueError(f"Gate 2 method {method} must have one deterministic replicate")
    observed_sc_replicates = {
        replicate for method, replicate in identities if method == "self_consistency"
    }
    expected_sc_replicates = {f"generation_seed_{seed}" for seed in expected_sc_seeds}
    if (
        observed_sc_replicates != expected_sc_replicates
        or seeds_by_method.get("self_consistency") != expected_sc_seeds
    ):
        raise ValueError(
            "Gate 2 self-consistency must preserve exactly the frozen generation seeds: "
            f"replicates={sorted(observed_sc_replicates)}, seeds="
            f"{sorted(seeds_by_method.get('self_consistency', set()))}"
        )
    return diversity, manifest


def _artifact_summary(path: Path, manifest: ArtifactManifest) -> dict[str, object]:
    return {
        "path": str(path.resolve()),
        "sha256": file_sha256(path),
        "manifest_path": str(_manifest_path(path).resolve()),
        "manifest_sha256": file_sha256(_manifest_path(path)),
        "stage": manifest.stage,
        "record_count": manifest.record_count,
        "config_hash": manifest.config_hash,
        "input_hashes": dict(manifest.input_hashes),
        "metadata": dict(manifest.metadata or {}),
    }


def _base_input_hashes(args: argparse.Namespace) -> dict[str, str]:
    return {
        "config": file_sha256(args.config),
        "matrix_config": file_sha256(args.matrix_config),
        "selection_ids": file_sha256(args.selection_ids),
    }


def _add_statistics_context_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        help="optional assertion; the experiment matrix remains authoritative",
    )
    parser.add_argument(
        "--model-id",
        help="optional assertion; the experiment matrix remains authoritative",
    )
    parser.add_argument(
        "--retriever",
        help="optional assertion; the experiment matrix remains authoritative",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    parser.add_argument("--output", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="gate", required=True)

    gate1 = subparsers.add_parser("gate1")
    gate1.add_argument("--examples", type=Path, required=True)
    gate1.add_argument("--question-results", type=Path, required=True)
    gate1.add_argument("--selection-ids", type=Path, required=True)
    gate1.add_argument("--expected-candidates", type=int, default=5)
    gate1.add_argument("--inconclusive-expansion", action="store_true")
    gate1.add_argument("--initial-decision", type=Path)

    gate2 = subparsers.add_parser("gate2")
    _add_statistics_context_arguments(gate2)
    gate2.add_argument(
        "--no-graph-comparison",
        default="gcro_vs_multi_prompt_no_graph",
    )
    gate2.add_argument(
        "--sc-comparison",
        default="gcro_vs_self_consistency",
    )
    gate2.add_argument("--diversity", type=Path, required=True)
    gate2.add_argument("--selection-ids", type=Path, required=True)
    gate2.add_argument("--inconclusive-expansion", action="store_true")
    gate2.add_argument("--initial-decision", type=Path)

    gate3 = subparsers.add_parser("gate3")
    _add_statistics_context_arguments(gate3)
    gate3.add_argument(
        "--comparison",
        default=_comparison_key(GATE3_PRIMARY_PAIR),
    )
    gate3.add_argument(
        "--no-graph-comparison",
        default=_comparison_key(GATE3_MECHANISM_DIAGNOSTIC_PAIR),
    )
    gate3.add_argument("--small-backbone-statistics", type=Path, required=True)
    gate3.add_argument("--small-backbone-model-id", required=True)
    gate3.add_argument("--selection-ids", type=Path, required=True)
    gate3.add_argument(
        "--small-backbone-comparison",
        default=_comparison_key(GATE3_PRIMARY_PAIR),
    )
    gate3.add_argument(
        "--inconclusive-expansion",
        action="store_true",
        help="run the one permitted full dev-1000 follow-up after an inconclusive initial Gate 3",
    )
    gate3.add_argument(
        "--initial-decision",
        type=Path,
        help="manifest-backed initial Gate-3 decision; required only for the dev-1000 expansion",
    )

    args = parser.parse_args()
    experiment = ExperimentConfig.from_files(args.config, args.matrix_config)
    selection = load_id_selection(args.selection_ids)
    selection_set_sha256 = stable_hash(sorted(selection.question_ids))
    ordered_selection_sha256 = stable_hash(selection.question_ids)
    matrix_key = cast(
        GateMatrixKey,
        {
            "gate1": "gate1_constraint_validity",
            "gate2": "gate2_graph_contribution",
            "gate3": "gate3_large_backbone",
        }[args.gate],
    )
    gate_policy = (
        _gate3_policy(experiment)
        if args.gate == "gate3"
        else _gate_expansion_policy(experiment, matrix_key)
    )
    inconclusive_expansion = bool(getattr(args, "inconclusive_expansion", False))
    initial_decision_path = getattr(args, "initial_decision", None)
    if inconclusive_expansion != (initial_decision_path is not None):
        raise ValueError(
            "--inconclusive-expansion and --initial-decision must be supplied together"
        )
    protocol = frozen_gate_protocol(
        experiment,
        matrix_key,
        dataset=selection.dataset,
    )
    _validate_protocol_methods(protocol)
    expansion_policy = None
    if inconclusive_expansion:
        raw_expansion = gate_policy["expansion"]
        if not isinstance(raw_expansion, Mapping):
            raise ValueError(f"{GATE_LABELS[matrix_key]} expansion policy is malformed")
        expansion_policy = raw_expansion
    _validate_selection(
        selection,
        protocol,
        experiment,
        args.selection_ids,
        expansion_policy=expansion_policy,
    )
    if args.gate in {"gate2", "gate3"}:
        assert_gate_context(
            protocol,
            dataset=args.dataset,
            model_id=args.model_id,
            retriever=args.retriever,
        )

    input_hashes = _base_input_hashes(args)
    input_artifacts: dict[str, object] = {}
    frozen_candidates = int(experiment.require("generation.candidates_per_question"))
    analysis_phase: GateAnalysisPhase = (
        "inconclusive_expansion_1000" if inconclusive_expansion else "initial_300"
    )

    if args.gate == "gate1":
        if args.expected_candidates != frozen_candidates:
            raise ValueError(f"Gate 1 requires {frozen_candidates} initial candidates per question")
        example_rows, result_rows, examples_manifest, results_manifest = _validate_gate1_inputs(
            examples_path=args.examples,
            results_path=args.question_results,
            selection_path=args.selection_ids,
            selection=selection,
            protocol=protocol,
            expected_candidates=frozen_candidates,
        )
        candidates, decisions, predictions = flatten_question_results(result_rows)
        questions = build_constraint_questions(
            example_rows,
            candidates,
            decisions,
            predictions,
            expected_candidates=frozen_candidates,
        )
        enrichment, retention = bootstrap_gate1_metrics(
            questions,
            n_resamples=int(experiment.require("statistics.clustered_bootstrap_resamples")),
            confidence_level=float(experiment.require("statistics.confidence_level")),
            seed=int(experiment.require("seed")),
        )
        decision = decide_gate1(
            enrichment,
            retention,
            enrichment_epsilon=float(experiment.require("gates.effect_epsilon.enrichment_ratio")),
            minimum_oracle_retention=float(
                experiment.require("gates.gate1.minimum_oracle_retention")
            ),
            analysis_phase=analysis_phase,
            inconclusive_expansion_selection=str(
                cast(Mapping[str, object], gate_policy["expansion"])["selection"]
            ),
            inconclusive_expansion_total_questions=int(
                cast(Mapping[str, object], gate_policy["expansion"])["total_questions"]
            ),
        )
        context: dict[str, object] = {
            "enrichment_bootstrap": asdict(enrichment),
            "oracle_retention_bootstrap": asdict(retention),
        }
        input_hashes.update(
            {
                "examples": file_sha256(args.examples),
                "examples_manifest": file_sha256(_manifest_path(args.examples)),
                "question_results": file_sha256(args.question_results),
                "question_results_manifest": file_sha256(_manifest_path(args.question_results)),
            }
        )
        input_artifacts = {
            "examples": _artifact_summary(args.examples, examples_manifest),
            "question_results": _artifact_summary(args.question_results, results_manifest),
        }
    elif args.gate == "gate2":
        if (
            args.no_graph_comparison != "gcro_vs_multi_prompt_no_graph"
            or args.sc_comparison != "gcro_vs_self_consistency"
        ):
            raise ValueError(
                "Gate 2 comparison keys are derived from the frozen method pairs and "
                "cannot be overridden"
            )
        primary_metric = str(experiment.require("gates.gate2.primary_metric"))
        statistics, statistics_manifest = _statistics_report(
            args.statistics,
            config_sha256=input_hashes["config"],
            matrix_sha256=input_hashes["matrix_config"],
            primary_metric=primary_metric,
            comparison_family="gate2",
            gate2_inconclusive_expansion=inconclusive_expansion,
        )
        no_graph_result, no_graph_context = _select_comparison(
            statistics,
            args.no_graph_comparison,
            dataset=protocol.dataset,
            selection=selection.name,
            selection_set_sha256=selection_set_sha256,
            model_id=protocol.model_id,
            retriever=protocol.retriever,
            n_questions=len(selection.question_ids),
        )
        sc_result, sc_context = _select_comparison(
            statistics,
            args.sc_comparison,
            dataset=protocol.dataset,
            selection=selection.name,
            selection_set_sha256=selection_set_sha256,
            model_id=protocol.model_id,
            retriever=protocol.retriever,
            n_questions=len(selection.question_ids),
        )
        if (no_graph_context["method_a"], no_graph_context["method_b"]) != (
            "gcro",
            "multi_prompt_no_graph",
        ):
            raise ValueError("Gate 2 primary comparison must be clean GCRO vs no-graph")
        if (sc_context["method_a"], sc_context["method_b"]) != (
            "gcro",
            "self_consistency",
        ):
            raise ValueError("Gate 2 secondary comparison must be clean GCRO vs SC")
        diversity, diversity_manifest = _validate_diversity(
            args.diversity,
            selection_path=args.selection_ids,
            selection=selection,
            protocol=protocol,
            expected_candidates=frozen_candidates,
            expected_sc_seeds={
                str(value)
                for value in experiment.require("baselines.self_consistency.generation_seeds")
            },
            deterministic_seed=int(experiment.require("seed")),
            inconclusive_expansion=inconclusive_expansion,
        )
        epsilon = float(experiment.require("gates.effect_epsilon.exact_match"))
        decision = decide_gate2_with_inconclusive_expansion(
            no_graph_result,
            effect_epsilon=epsilon,
            analysis_phase=analysis_phase,
            inconclusive_expansion_selection=str(
                cast(Mapping[str, object], gate_policy["expansion"])["selection"]
            ),
            inconclusive_expansion_total_questions=int(
                cast(Mapping[str, object], gate_policy["expansion"])["total_questions"]
            ),
        )
        context = {
            "primary_no_graph": {
                "context": no_graph_context,
                "bootstrap": asdict(no_graph_result),
                "decision": decision.to_dict(),
            },
            "secondary_self_consistency": {
                "context": sc_context,
                "bootstrap": asdict(sc_result),
                "decision": decide_paired_accuracy_gate(
                    sc_result,
                    gate="gate2_end_to_end",
                    effect_epsilon=epsilon,
                ).to_dict(),
            },
            "candidate_diversity": {
                method: diversity["by_method"][method] for method in sorted(protocol.methods)
            },
        }
        input_hashes.update(
            {
                "statistics": file_sha256(args.statistics),
                "statistics_manifest": file_sha256(_manifest_path(args.statistics)),
                "diversity": file_sha256(args.diversity),
                "diversity_manifest": file_sha256(_manifest_path(args.diversity)),
            }
        )
        input_artifacts = {
            "statistics": _artifact_summary(args.statistics, statistics_manifest),
            "diversity": _artifact_summary(args.diversity, diversity_manifest),
        }
    else:
        if (
            args.comparison != gate_policy["primary_comparison"]
            or args.no_graph_comparison != gate_policy["mechanism_diagnostic_comparison"]
            or args.small_backbone_comparison != gate_policy["primary_comparison"]
        ):
            raise ValueError(
                "Gate 3 comparison keys are derived from the frozen method pairs and "
                "cannot be overridden"
            )
        primary_metric = str(experiment.require("gates.gate3.primary_metric"))
        statistics, statistics_manifest = _statistics_report(
            args.statistics,
            config_sha256=input_hashes["config"],
            matrix_sha256=input_hashes["matrix_config"],
            primary_metric=primary_metric,
            comparison_family="gate3",
            gate3_inconclusive_expansion=inconclusive_expansion,
        )
        small_statistics, small_statistics_manifest = _statistics_report(
            args.small_backbone_statistics,
            config_sha256=input_hashes["config"],
            matrix_sha256=input_hashes["matrix_config"],
            primary_metric=primary_metric,
            comparison_family="gate3",
            gate3_small_reference=True,
            gate3_inconclusive_expansion=inconclusive_expansion,
        )
        allowed_small_models = {
            str(value) for value in experiment.require("experiment_matrix.primary_qa.backbones")
        }
        if (
            args.small_backbone_model_id not in allowed_small_models
            or args.small_backbone_model_id == protocol.model_id
        ):
            raise ValueError(
                "Gate 3 small-backbone reference must be a configured primary-QA "
                f"backbone distinct from {protocol.model_id}; allowed="
                f"{sorted(allowed_small_models)}"
            )
        analysis_selection = selection.name
        primary_result, primary_context = _select_comparison(
            statistics,
            args.comparison,
            dataset=protocol.dataset,
            selection=analysis_selection,
            selection_set_sha256=selection_set_sha256,
            model_id=protocol.model_id,
            retriever=protocol.retriever,
            n_questions=len(selection.question_ids),
        )
        mechanism_result, mechanism_context = _select_comparison(
            statistics,
            args.no_graph_comparison,
            dataset=protocol.dataset,
            selection=analysis_selection,
            selection_set_sha256=selection_set_sha256,
            model_id=protocol.model_id,
            retriever=protocol.retriever,
            n_questions=len(selection.question_ids),
        )
        small_primary_result, small_primary_context = _select_comparison(
            small_statistics,
            args.small_backbone_comparison,
            dataset=protocol.dataset,
            selection=analysis_selection,
            selection_set_sha256=selection_set_sha256,
            model_id=args.small_backbone_model_id,
            retriever=protocol.retriever,
            n_questions=len(selection.question_ids),
        )
        epsilon = float(experiment.require("gates.effect_epsilon.exact_match"))
        decision, context = _gate3_decision_context(
            primary_result=primary_result,
            primary_context=primary_context,
            mechanism_result=mechanism_result,
            mechanism_context=mechanism_context,
            small_primary_result=small_primary_result,
            small_primary_context=small_primary_context,
            effect_epsilon=epsilon,
            trigger_gain_drop=float(
                experiment.require("gates.gate3.trigger_self_extraction_when_gain_drop_at_least")
            ),
            analysis_phase=analysis_phase,
            policy=gate_policy,
        )
        input_hashes.update(
            {
                "statistics": file_sha256(args.statistics),
                "statistics_manifest": file_sha256(_manifest_path(args.statistics)),
                "small_backbone_statistics": file_sha256(args.small_backbone_statistics),
                "small_backbone_statistics_manifest": file_sha256(
                    _manifest_path(args.small_backbone_statistics)
                ),
            }
        )
        input_artifacts = {
            "statistics": _artifact_summary(args.statistics, statistics_manifest),
            "small_backbone_statistics": _artifact_summary(
                args.small_backbone_statistics,
                small_statistics_manifest,
            ),
        }

    if inconclusive_expansion:
        assert initial_decision_path is not None
        _, initial_decision_manifest = _validate_initial_inconclusive_decision(
            initial_decision_path,
            experiment=experiment,
            protocol=protocol,
            policy=gate_policy,
            expansion_selection=selection,
            config_sha256=input_hashes["config"],
            matrix_sha256=input_hashes["matrix_config"],
        )
        initial_key = f"initial_{args.gate}_decision"
        input_hashes.update(
            {
                initial_key: file_sha256(initial_decision_path),
                f"{initial_key}_manifest": file_sha256(
                    _manifest_path(initial_decision_path)
                ),
            }
        )
        input_artifacts[initial_key] = _artifact_summary(
            initial_decision_path,
            initial_decision_manifest,
        )

    output: dict[str, object] = {
        "gate": protocol.matrix_key,
        "config_hash": experiment.hash,
        "configuration": {
            "config_path": str(args.config.resolve()),
            "config_sha256": input_hashes["config"],
            "matrix_config_path": str(args.matrix_config.resolve()),
            "matrix_config_sha256": input_hashes["matrix_config"],
        },
        "frozen_protocol": protocol.to_dict(),
        "selection": {
            "path": str(args.selection_ids.resolve()),
            "dataset": selection.dataset,
            "name": selection.name,
            "root_split": selection.root_split,
            "question_count": len(selection.question_ids),
            "ordered_question_ids_sha256": ordered_selection_sha256,
            "question_id_set_sha256": selection_set_sha256,
        },
        "decision": decision.to_dict(),
        "inputs": context,
        "input_artifacts": input_artifacts,
        "input_hashes": input_hashes,
        "interpretation_policy": "frozen_configured_thresholds_v1",
        "analysis_phase": analysis_phase,
    }
    if args.gate == "gate3":
        output["gate3_policy"] = gate_policy
    else:
        output["inconclusive_expansion_policy"] = gate_policy
    write_json_artifact(
        args.output,
        output,
        stage="evaluate_gate_decision",
        config={
            "config_hash": experiment.hash,
            "gate": protocol.matrix_key,
            "frozen_protocol": protocol.to_dict(),
            "selection_ids_sha256": ordered_selection_sha256,
            "selection_id_set_sha256": selection_set_sha256,
            "interpretation_policy": "frozen_configured_thresholds_v1",
            "analysis_phase": analysis_phase,
        },
        input_hashes=input_hashes,
        metadata={
            "gate": protocol.matrix_key,
            "dataset": protocol.dataset,
            "selection": selection.name,
            "model_id": protocol.model_id,
            "retriever": protocol.retriever,
            "methods": list(protocol.methods),
            "question_count": len(selection.question_ids),
            "question_ids_hash": ordered_selection_sha256,
            "selection_id_set_sha256": selection_set_sha256,
            "analysis_phase": analysis_phase,
        },
    )


if __name__ == "__main__":
    main()
