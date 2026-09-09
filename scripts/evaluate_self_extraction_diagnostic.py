#!/usr/bin/env python3
"""Evaluate the conditional Gate-3 fixed-vs-self graph-extraction diagnostic.

All score, prediction, graph, and Gate inputs are checksum/manifest validated.
The report is emitted only when the Gate-3 decision explicitly requests the
``diagnose`` branch and both arms contain the same ordered HotpotQA 300 IDs.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import IDSelection, load_id_selection
from gcro.evaluation.self_extraction import (
    CONTROL_METHOD,
    DIAGNOSTIC_PROTOCOL_VERSION,
    GCRO_METHOD,
    evaluate_self_extraction_diagnostic,
)
from gcro.io import (
    ArtifactManifest,
    ensure_distinct_output_paths,
    file_sha256,
    iter_jsonl,
    read_json,
    stable_hash,
    validate_artifact,
    write_artifact,
    write_json_artifact,
)

EXPECTED_DATASET = "hotpotqa"
EXPECTED_MODEL = "qwen2.5-32b-instruct"
EXPECTED_RETRIEVER = "bm25"
EXPECTED_FIXED_EXTRACTOR = "qwen2.5-7b-instruct"
EXPECTED_SELF_EXTRACTOR = EXPECTED_MODEL
EXPECTED_FIXED_NAMESPACE = "fixed_qwen25_7b"
EXPECTED_SELF_NAMESPACE = "diagnostic_qwen25_32b_self_extraction"
EXPECTED_QUESTIONS = 300


def _manifest_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def _valid_sha256(value: object) -> bool:
    text = str(value)
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def _artifact_summary(path: Path, manifest: ArtifactManifest) -> dict[str, object]:
    return {
        "path": str(path.resolve()),
        "sha256": manifest.output_sha256,
        "manifest_path": str(_manifest_path(path).resolve()),
        "manifest_sha256": file_sha256(_manifest_path(path)),
        "stage": manifest.stage,
        "record_count": manifest.record_count,
        "config_hash": manifest.config_hash,
        "input_hashes": dict(manifest.input_hashes),
        "metadata": dict(manifest.metadata or {}),
    }


def _validate_manifest(
    path: Path,
    *,
    stage: str | Sequence[str],
    record_count: int | None = None,
) -> ArtifactManifest:
    manifest = validate_artifact(path)
    expected = {stage} if isinstance(stage, str) else set(stage)
    if manifest.stage not in expected:
        raise ValueError(
            f"Unexpected artifact stage for {path}: {manifest.stage!r}; expected={sorted(expected)}"
        )
    if record_count is not None and manifest.record_count != record_count:
        raise ValueError(
            f"Unexpected record count for {path}: {manifest.record_count} != {record_count}"
        )
    invalid = {
        key: value for key, value in manifest.input_hashes.items() if not _valid_sha256(value)
    }
    if invalid:
        raise ValueError(f"Artifact manifest contains invalid input SHA-256 values: {invalid}")
    return manifest


def _require_mapping(value: object, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _require_exact(observed: Mapping[str, Any], expected: Mapping[str, Any], *, label: str) -> None:
    mismatches = {
        key: {"observed": observed.get(key), "expected": value}
        for key, value in expected.items()
        if observed.get(key) != value
    }
    if mismatches:
        raise ValueError(f"{label} provenance mismatch: {mismatches}")


def _validate_selection_pair(
    fixed_path: Path,
    self_path: Path,
    *,
    experiment: ExperimentConfig,
) -> tuple[IDSelection, IDSelection]:
    fixed = load_id_selection(fixed_path)
    self_selection = load_id_selection(self_path)
    _require_exact(
        {
            "dataset": fixed.dataset,
            "name": fixed.name,
            "parent": fixed.parent,
            "root_split": fixed.root_split,
            "count": len(fixed.question_ids),
        },
        {
            "dataset": EXPECTED_DATASET,
            "name": "gate_hotpotqa",
            "parent": "tune",
            "root_split": "tune",
            "count": EXPECTED_QUESTIONS,
        },
        label="fixed-extractor selection",
    )
    _require_exact(
        {
            "dataset": self_selection.dataset,
            "name": self_selection.name,
            "parent": self_selection.parent,
            "root_split": self_selection.root_split,
            "count": len(self_selection.question_ids),
        },
        {
            "dataset": EXPECTED_DATASET,
            "name": "self_extraction_diagnostic",
            "parent": "gate_hotpotqa",
            "root_split": "tune",
            "count": EXPECTED_QUESTIONS,
        },
        label="self-extractor selection",
    )
    if fixed.question_ids != self_selection.question_ids:
        fixed_set = set(fixed.question_ids)
        self_set = set(self_selection.question_ids)
        raise ValueError(
            "Fixed/self diagnostic selections must contain the identical ordered ID list; "
            f"missing_self={sorted(fixed_set - self_set)[:5]}, "
            f"extra_self={sorted(self_set - fixed_set)[:5]}"
        )
    raw_fixed = _require_mapping(read_json(fixed_path), label="fixed selection")
    raw_self = _require_mapping(read_json(self_path), label="self selection")
    common_expected = {
        "seed": int(experiment.require("seed")),
        "selection_rule": "prefix_of_parent_selection",
        "source_permutation_slice": None,
        "ids_sha256": stable_hash(fixed.question_ids),
    }
    _require_exact(raw_fixed, common_expected, label="fixed selection file")
    _require_exact(raw_self, common_expected, label="self selection file")
    return fixed, self_selection


def _gate3_protocol() -> dict[str, object]:
    return {
        "matrix_key": "gate3_large_backbone",
        "dataset": EXPECTED_DATASET,
        "selection": "gate_hotpotqa",
        "retriever": EXPECTED_RETRIEVER,
        "model_id": EXPECTED_MODEL,
        "methods": ["lightrag_controlled", "multi_prompt_no_graph", "gcro"],
    }


def _gate3_expansion_policy(experiment: ExperimentConfig) -> dict[str, object]:
    block = experiment.require("experiment_matrix.gate3_large_backbone")
    if not isinstance(block, Mapping):
        raise ValueError("Gate-3 matrix block must be an object")
    expansion = block.get("inconclusive_expansion")
    expected = {
        "trigger_status": "inconclusive",
        "selection": "gate_expanded",
        "root_split": "gate_dev",
        "total_questions": 1000,
        "reuse_frozen_methods_and_thresholds": True,
        "allow_interim_method_changes": False,
        "allow_held_out_test_decision": False,
    }
    if not isinstance(expansion, Mapping) or dict(expansion) != expected:
        raise ValueError("Gate-3 expansion policy is not the sealed one-time dev-1000 policy")
    return expected


def _validate_gate3_contexts(
    report: Mapping[str, Any],
    *,
    selection_name: str,
    label: str,
) -> None:
    inputs = _require_mapping(report.get("inputs"), label=f"{label} inputs")
    primary = _require_mapping(
        inputs.get("primary_controlled_lightrag"),
        label=f"{label} primary comparison",
    )
    small = _require_mapping(
        inputs.get("small_backbone_primary_reference"),
        label=f"{label} small-backbone comparison",
    )
    primary_context = _require_mapping(
        primary.get("context"),
        label=f"{label} primary context",
    )
    small_context = _require_mapping(
        small.get("context"),
        label=f"{label} small-backbone context",
    )
    shared = {
        "dataset": EXPECTED_DATASET,
        "selection": selection_name,
        "retriever": EXPECTED_RETRIEVER,
        "method_a": "gcro",
        "method_b": "lightrag_controlled",
    }
    _require_exact(
        primary_context,
        {**shared, "model_id": EXPECTED_MODEL},
        label=f"{label} primary context",
    )
    _require_exact(
        small_context,
        {**shared, "model_id": EXPECTED_FIXED_EXTRACTOR},
        label=f"{label} small-backbone context",
    )


def _validate_gate3_decision_artifact(
    path: Path,
    *,
    selection: IDSelection,
    selection_path: Path,
    experiment: ExperimentConfig,
    config_path: Path,
    matrix_path: Path,
    analysis_phase: str,
    expected_status: str,
    label: str,
) -> tuple[dict[str, Any], ArtifactManifest]:
    manifest = _validate_manifest(path, stage="evaluate_gate_decision", record_count=1)
    report = dict(_require_mapping(read_json(path), label=label))
    expected_protocol = _gate3_protocol()
    _require_exact(
        report,
        {
            "gate": "gate3_large_backbone",
            "config_hash": experiment.hash,
            "analysis_phase": analysis_phase,
            "frozen_protocol": expected_protocol,
            "interpretation_policy": "frozen_configured_thresholds_v1",
        },
        label=label,
    )
    if report.get("input_hashes") != dict(manifest.input_hashes):
        raise ValueError(f"{label} payload and sidecar input hashes differ")
    decision = _require_mapping(report.get("decision"), label=f"{label} decision")
    if decision.get("status") != expected_status:
        raise ValueError(
            f"{label} requires status={expected_status}; observed={decision.get('status')!r}"
        )
    decision_metadata = _require_mapping(
        decision.get("metadata"),
        label=f"{label} decision metadata",
    )
    _require_exact(
        decision_metadata,
        {
            "analysis_phase": analysis_phase,
            "primary_comparison": ["gcro", "lightrag_controlled"],
            "inconclusive_expansion": {
                "selection": "gate_expanded",
                "root_split": "gate_dev",
                "total_questions": 1000,
                "maximum_expansions": 1,
                "allow_interim_method_changes": False,
                "allow_held_out_test_decision": False,
            },
        },
        label=f"{label} decision metadata",
    )
    selection_report = _require_mapping(report.get("selection"), label=f"{label} selection")
    _require_exact(
        selection_report,
        {
            "path": str(selection_path.resolve()),
            "dataset": EXPECTED_DATASET,
            "name": selection.name,
            "root_split": selection.root_split,
            "question_count": len(selection.question_ids),
            "ordered_question_ids_sha256": stable_hash(selection.question_ids),
            "question_id_set_sha256": stable_hash(sorted(selection.question_ids)),
        },
        label=f"{label} selection",
    )
    configuration = _require_mapping(report.get("configuration"), label=f"{label} configuration")
    _require_exact(
        configuration,
        {
            "config_sha256": file_sha256(config_path),
            "matrix_config_sha256": file_sha256(matrix_path),
        },
        label=f"{label} configuration",
    )
    _require_exact(
        manifest.input_hashes,
        {
            "config": file_sha256(config_path),
            "matrix_config": file_sha256(matrix_path),
            "selection_ids": file_sha256(selection_path),
        },
        label=f"{label} manifest inputs",
    )
    expected_manifest_config = {
        "config_hash": experiment.hash,
        "gate": "gate3_large_backbone",
        "frozen_protocol": expected_protocol,
        "selection_ids_sha256": stable_hash(selection.question_ids),
        "selection_id_set_sha256": stable_hash(sorted(selection.question_ids)),
        "interpretation_policy": "frozen_configured_thresholds_v1",
    }
    if manifest.config_hash != stable_hash(expected_manifest_config):
        raise ValueError(f"{label} manifest configuration is not the frozen Gate-3 protocol")
    policy = _require_mapping(report.get("gate3_policy"), label=f"{label} policy")
    _require_exact(
        policy,
        {
            "expansion": _gate3_expansion_policy(experiment),
            "maximum_expansions": 1,
        },
        label=f"{label} policy",
    )
    _validate_gate3_contexts(report, selection_name=selection.name, label=label)
    _require_exact(
        manifest.metadata or {},
        {
            "gate": "gate3_large_backbone",
            "dataset": EXPECTED_DATASET,
            "selection": selection.name,
            "model_id": EXPECTED_MODEL,
            "retriever": EXPECTED_RETRIEVER,
            "methods": expected_protocol["methods"],
            "question_count": len(selection.question_ids),
            "question_ids_hash": stable_hash(selection.question_ids),
            "selection_id_set_sha256": stable_hash(sorted(selection.question_ids)),
            "analysis_phase": analysis_phase,
        },
        label=f"{label} manifest metadata",
    )
    return report, manifest


def _validate_expansion_selection(
    path: Path,
    *,
    fixed_selection: IDSelection,
    experiment: ExperimentConfig,
) -> IDSelection:
    expansion = load_id_selection(path)
    if (
        expansion.dataset != EXPECTED_DATASET
        or expansion.name != "gate_expanded"
        or expansion.parent != "source_unused_plus_tune"
        or expansion.root_split != "gate_dev"
        or len(expansion.question_ids) != 1000
        or expansion.question_ids[:EXPECTED_QUESTIONS] != fixed_selection.question_ids
    ):
        raise ValueError(
            "Gate-3 expansion selection must be HotpotQA dev-1000 with the original "
            "gate_hotpotqa 300 as its ordered prefix"
        )
    raw = _require_mapping(read_json(path), label="Gate-3 expansion selection")
    _require_exact(
        raw,
        {
            "dataset": EXPECTED_DATASET,
            "name": "gate_expanded",
            "parent": "source_unused_plus_tune",
            "root_split": "gate_dev",
            "count": 1000,
            "seed": int(experiment.require("seed")),
            "selection_rule": "tune_plus_unused_source_permutation_slice",
            "source_permutation_slice": None,
            "source_unused_permutation_slice": [1500, 2000],
            "ids_sha256": stable_hash(expansion.question_ids),
        },
        label="Gate-3 expansion selection",
    )
    return expansion


def _validate_gate_trigger(
    path: Path,
    *,
    selection: IDSelection,
    selection_path: Path,
    experiment: ExperimentConfig,
    config_path: Path,
    matrix_path: Path,
    initial_gate_decision_path: Path | None = None,
    expansion_selection_path: Path | None = None,
) -> tuple[dict[str, Any], ArtifactManifest]:
    raw = _require_mapping(read_json(path), label="Gate-3 decision")
    analysis_phase = str(raw.get("analysis_phase", ""))
    if analysis_phase == "initial_300":
        if initial_gate_decision_path is not None or expansion_selection_path is not None:
            raise ValueError("Initial Gate-3 trigger must not declare expansion-only inputs")
        return _validate_gate3_decision_artifact(
            path,
            selection=selection,
            selection_path=selection_path,
            experiment=experiment,
            config_path=config_path,
            matrix_path=matrix_path,
            analysis_phase="initial_300",
            expected_status="diagnose",
            label="Initial Gate-3 decision",
        )
    if analysis_phase != "inconclusive_expansion_1000":
        raise ValueError(f"Unknown Gate-3 analysis phase: {analysis_phase!r}")
    if initial_gate_decision_path is None or expansion_selection_path is None:
        raise ValueError(
            "Expanded Gate-3 trigger requires --initial-gate-decision and --expansion-selection-ids"
        )
    initial_path = initial_gate_decision_path.expanduser().resolve()
    expansion_path = expansion_selection_path.expanduser().resolve()
    if initial_path == path.expanduser().resolve():
        raise ValueError("Initial and expanded Gate-3 decisions must be distinct artifacts")
    expanded_selection = _validate_expansion_selection(
        expansion_path,
        fixed_selection=selection,
        experiment=experiment,
    )
    _initial_report, initial_manifest = _validate_gate3_decision_artifact(
        initial_path,
        selection=selection,
        selection_path=selection_path,
        experiment=experiment,
        config_path=config_path,
        matrix_path=matrix_path,
        analysis_phase="initial_300",
        expected_status="inconclusive",
        label="Initial inconclusive Gate-3 decision",
    )
    report, manifest = _validate_gate3_decision_artifact(
        path,
        selection=expanded_selection,
        selection_path=expansion_path,
        experiment=experiment,
        config_path=config_path,
        matrix_path=matrix_path,
        analysis_phase="inconclusive_expansion_1000",
        expected_status="diagnose",
        label="Expanded Gate-3 decision",
    )
    expected_initial = {
        "path": str(initial_path),
        "sha256": initial_manifest.output_sha256,
        "manifest_path": str(_manifest_path(initial_path).resolve()),
        "manifest_sha256": file_sha256(_manifest_path(initial_path)),
        "stage": "evaluate_gate_decision",
        "record_count": 1,
    }
    _require_exact(
        manifest.input_hashes,
        {
            "initial_gate3_decision": initial_manifest.output_sha256,
            "initial_gate3_decision_manifest": file_sha256(_manifest_path(initial_path)),
        },
        label="Expanded Gate-3 manifest initial binding",
    )
    input_artifacts = _require_mapping(
        report.get("input_artifacts"),
        label="Expanded Gate-3 input artifacts",
    )
    initial_artifact = _require_mapping(
        input_artifacts.get("initial_gate3_decision"),
        label="Expanded Gate-3 initial artifact",
    )
    _require_exact(
        initial_artifact,
        expected_initial,
        label="Expanded Gate-3 initial artifact",
    )
    return report, manifest


def _validate_graph(
    path: Path,
    *,
    selection: IDSelection,
    selection_path: Path,
    config: ExperimentConfig,
    expected_extractor: str,
    expected_namespace: str,
) -> tuple[list[dict[str, Any]], ArtifactManifest]:
    manifest = _validate_manifest(path, stage="extract_kg", record_count=EXPECTED_QUESTIONS)
    if manifest.input_hashes.get("id_selection") != file_sha256(selection_path):
        raise ValueError(f"Graph artifact is not bound to its selection file: {path}")
    if (
        config.require("kg.extractor_model") != expected_extractor
        or config.require("kg.cache_namespace") != expected_namespace
    ):
        raise ValueError(
            f"Graph configuration is not {expected_extractor}/{expected_namespace}: {path}"
        )
    expected_config = {
        "config_hash": config.hash,
        "dataset": selection.dataset,
        "selection": selection.name,
        "retriever": EXPECTED_RETRIEVER,
        "kg": config.require("kg"),
        "query_graph": config.require("query_graph"),
        "input_hashes": dict(manifest.input_hashes),
    }
    if manifest.config_hash != stable_hash(expected_config):
        raise ValueError(f"Graph manifest configuration hash does not match frozen inputs: {path}")

    rows = [dict(row) for row in iter_jsonl(path)]
    if len(rows) != manifest.record_count:
        raise ValueError(f"Graph rows disagree with manifest record count: {path}")
    observed_ids: list[str] = []
    for row in rows:
        question_id = str(row.get("question_id", ""))
        analysis = _require_mapping(row.get("analysis"), label=f"graph analysis/{question_id}")
        graph = _require_mapping(row.get("graph"), label=f"graph payload/{question_id}")
        query_graph = _require_mapping(row.get("query_graph"), label=f"query graph/{question_id}")
        nested_ids = {
            question_id,
            str(analysis.get("question_id", "")),
            str(graph.get("question_id", "")),
            str(query_graph.get("question_id", "")),
        }
        if nested_ids != {question_id} or not question_id:
            raise ValueError(f"Graph record contains mixed/empty question IDs: {nested_ids}")
        if (
            str(analysis.get("model_id", "")) != expected_extractor
            or str(graph.get("extractor_id", "")) != expected_extractor
        ):
            raise ValueError(
                f"Graph extractor identity mismatch for {question_id}: "
                f"analysis={analysis.get('model_id')!r}, graph={graph.get('extractor_id')!r}"
            )
        observed_ids.append(question_id)
    if observed_ids != selection.question_ids:
        raise ValueError(f"Graph artifact does not follow the published selection order: {path}")
    return rows, manifest


@dataclass(slots=True)
class ScoreSource:
    scores_path: Path
    scores_manifest: ArtifactManifest
    rows: list[dict[str, object]]
    prediction_path: Path
    prediction_manifest: ArtifactManifest
    prediction_rows: list[dict[str, object]]
    generation_source_sha256: str
    generation_source_stage: str
    question_results_path: Path | None = None
    question_results_manifest: ArtifactManifest | None = None


def _validate_score_source(
    scores_path: Path,
    prediction_path: Path,
    *,
    selection: IDSelection,
    selection_path: Path,
    method: str,
    question_results_path: Path | None = None,
) -> ScoreSource:
    scores_manifest = _validate_manifest(
        scores_path,
        stage="evaluate_predictions_question_scores",
    )
    prediction_manifest = _validate_manifest(
        prediction_path,
        stage=("run_baselines", "gcro_predictions"),
    )
    if scores_manifest.input_hashes.get("predictions") != prediction_manifest.output_sha256:
        raise ValueError(
            f"Score artifact is not bound to its supplied prediction source: {scores_path}"
        )
    if scores_manifest.input_hashes.get("selection_ids") != file_sha256(selection_path):
        raise ValueError(f"Score artifact is not bound to its selection IDs: {scores_path}")
    metadata = scores_manifest.metadata or {}
    _require_exact(
        metadata,
        {
            "dataset": EXPECTED_DATASET,
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "selection_id_set_sha256": stable_hash(sorted(selection.question_ids)),
            "source_prediction_stage": prediction_manifest.stage,
        },
        label=f"score manifest/{method}",
    )
    if metadata.get("models") != [EXPECTED_MODEL] or metadata.get("retrievers") != [
        EXPECTED_RETRIEVER
    ]:
        raise ValueError(f"Score manifest model/retriever context drift: {scores_path}")
    methods = metadata.get("methods")
    if not isinstance(methods, list) or method not in methods:
        raise ValueError(f"Score manifest does not declare method {method!r}: {scores_path}")

    prediction_metadata = prediction_manifest.metadata or {}
    _require_exact(
        prediction_metadata,
        {
            "dataset": EXPECTED_DATASET,
            "selection": selection.name,
            "model_id": EXPECTED_MODEL,
            "retriever": EXPECTED_RETRIEVER,
            "question_ids_hash": stable_hash(selection.question_ids),
        },
        label=f"prediction manifest/{method}",
    )

    question_results_manifest: ArtifactManifest | None = None
    if prediction_manifest.stage == "run_baselines":
        if question_results_path is not None:
            raise ValueError("--*-question-results is valid only for gcro_predictions sources")
        if prediction_manifest.input_hashes.get("selection_ids") != file_sha256(selection_path):
            raise ValueError("Baseline prediction source is not bound to its selection IDs")
        generation_source_sha256 = prediction_manifest.output_sha256
        generation_source_stage = "run_baselines"
    else:
        if question_results_path is None:
            raise ValueError("gcro_predictions score sources require the matching question results")
        question_results_manifest = _validate_manifest(
            question_results_path,
            stage="run_gcro",
            record_count=EXPECTED_QUESTIONS,
        )
        if (
            prediction_manifest.input_hashes.get("question_results")
            != question_results_manifest.output_sha256
        ):
            raise ValueError("gcro_predictions is not bound to the supplied question results")
        _require_exact(
            question_results_manifest.metadata or {},
            {
                "dataset": EXPECTED_DATASET,
                "selection": selection.name,
                "model_id": EXPECTED_MODEL,
                "retriever": EXPECTED_RETRIEVER,
                "question_ids_hash": stable_hash(selection.question_ids),
            },
            label="GCRO question-results manifest",
        )
        generation_source_sha256 = question_results_manifest.output_sha256
        generation_source_stage = "run_gcro"
    if (
        metadata.get("generation_source_sha256") != generation_source_sha256
        or metadata.get("generation_source_stage") != generation_source_stage
    ):
        raise ValueError("Score manifest canonical generation source does not match its chain")

    rows = [dict(row) for row in iter_jsonl(scores_path)]
    prediction_rows = [dict(row) for row in iter_jsonl(prediction_path)]
    if len(rows) != scores_manifest.record_count:
        raise ValueError(f"Score row count disagrees with its manifest: {scores_path}")
    if len(prediction_rows) != prediction_manifest.record_count:
        raise ValueError(f"Prediction row count disagrees with its manifest: {prediction_path}")
    selected_rows = [row for row in rows if str(row.get("method", "")) == method]
    source_rows = [row for row in prediction_rows if str(row.get("method", "")) == method]
    if len(selected_rows) != EXPECTED_QUESTIONS or len(source_rows) != EXPECTED_QUESTIONS:
        raise ValueError(
            f"Method {method} must have exactly {EXPECTED_QUESTIONS} score/source rows: "
            f"scores={len(selected_rows)}, source={len(source_rows)}"
        )
    score_ids = [str(row.get("question_id", "")) for row in selected_rows]
    source_ids = [str(row.get("question_id", "")) for row in source_rows]
    if set(score_ids) != set(selection.question_ids) or set(source_ids) != set(
        selection.question_ids
    ):
        raise ValueError(f"Score/prediction method rows do not cover the published IDs: {method}")
    for row in selected_rows:
        if (
            row.get("generation_source_sha256") != generation_source_sha256
            or row.get("generation_source_stage") != generation_source_stage
        ):
            raise ValueError(f"Question score generation provenance drift for {method}")
    return ScoreSource(
        scores_path=scores_path,
        scores_manifest=scores_manifest,
        rows=rows,
        prediction_path=prediction_path,
        prediction_manifest=prediction_manifest,
        prediction_rows=prediction_rows,
        generation_source_sha256=generation_source_sha256,
        generation_source_stage=generation_source_stage,
        question_results_path=question_results_path,
        question_results_manifest=question_results_manifest,
    )


def _bind_gcro_to_graph(
    source: ScoreSource,
    graph_manifest: ArtifactManifest,
    *,
    selection_path: Path,
    config_path: Path,
    override_path: Path | None,
) -> None:
    graph_hash = graph_manifest.output_sha256
    prediction_manifest = source.prediction_manifest
    if prediction_manifest.stage == "run_baselines":
        required = {
            "gcro_executor_graphs": graph_hash,
            "gcro_executor_experiment_config": file_sha256(config_path),
        }
        if override_path is not None:
            required["gcro_executor_config_override"] = file_sha256(override_path)
        elif "gcro_executor_config_override" in prediction_manifest.input_hashes:
            raise ValueError("Fixed-extractor baseline unexpectedly declares a config override")
        _require_exact(
            prediction_manifest.input_hashes,
            required,
            label="artifact-backed GCRO graph chain",
        )
        gcro_rows = [
            row for row in source.prediction_rows if str(row.get("method", "")) == GCRO_METHOD
        ]
        artifact_backed = []
        for row in gcro_rows:
            metadata = row.get("metadata")
            artifact_backed.append(
                isinstance(metadata, Mapping) and metadata.get("artifact_backed") is True
            )
        if not all(artifact_backed):
            raise ValueError("Baseline GCRO rows must be explicitly artifact-backed")
    else:
        results_manifest = source.question_results_manifest
        if results_manifest is None:
            raise ValueError("Direct GCRO predictions lack question-result provenance")
        _require_exact(
            results_manifest.input_hashes,
            {
                "graphs": graph_hash,
                "id_selection": file_sha256(selection_path),
            },
            label="direct GCRO graph chain",
        )


def _score_source_summary(source: ScoreSource) -> dict[str, object]:
    summary: dict[str, object] = {
        "scores": _artifact_summary(source.scores_path, source.scores_manifest),
        "prediction_source": _artifact_summary(source.prediction_path, source.prediction_manifest),
        "canonical_generation_source": {
            "stage": source.generation_source_stage,
            "sha256": source.generation_source_sha256,
        },
    }
    if source.question_results_path is not None and source.question_results_manifest is not None:
        summary["question_results"] = _artifact_summary(
            source.question_results_path,
            source.question_results_manifest,
        )
    return summary


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-decision", type=Path, required=True)
    parser.add_argument(
        "--initial-gate-decision",
        type=Path,
        help="Required only when --gate-decision is the one-time dev-1000 expansion.",
    )
    parser.add_argument(
        "--expansion-selection-ids",
        type=Path,
        help="Canonical HotpotQA dev-1000 IDs used by an expanded Gate-3 decision.",
    )
    parser.add_argument("--fixed-selection-ids", type=Path, required=True)
    parser.add_argument("--self-selection-ids", type=Path, required=True)
    parser.add_argument("--fixed-scores", type=Path, required=True)
    parser.add_argument("--fixed-prediction-source", type=Path, required=True)
    parser.add_argument("--fixed-question-results", type=Path)
    parser.add_argument("--fixed-graphs", type=Path, required=True)
    parser.add_argument("--self-scores", type=Path, required=True)
    parser.add_argument("--self-prediction-source", type=Path, required=True)
    parser.add_argument("--self-question-results", type=Path)
    parser.add_argument("--self-graphs", type=Path, required=True)
    parser.add_argument(
        "--fixed-control-scores",
        type=Path,
        help="Optional QA score artifact containing multi_prompt_no_graph for the fixed arm.",
    )
    parser.add_argument("--fixed-control-prediction-source", type=Path)
    parser.add_argument("--self-control-scores", type=Path)
    parser.add_argument("--self-control-prediction-source", type=Path)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    parser.add_argument(
        "--diagnostic-config-override",
        type=Path,
        default=default_config_path().with_name("self_extraction_32b.override.yaml"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--question-effects-output",
        type=Path,
        help="Defaults to <output-stem>.question_effects.jsonl.",
    )
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    output = args.output.expanduser().resolve()
    effects_output = (
        args.question_effects_output.expanduser().resolve()
        if args.question_effects_output is not None
        else output.with_name(f"{output.stem}.question_effects.jsonl")
    )
    control_values = (
        args.fixed_control_scores,
        args.fixed_control_prediction_source,
        args.self_control_scores,
        args.self_control_prediction_source,
    )
    if any(value is not None for value in control_values) and not all(
        value is not None for value in control_values
    ):
        raise ValueError(
            "Dual controls require all four --fixed/--self-control-scores/prediction-source paths"
        )

    artifact_inputs = [
        args.gate_decision,
        *([args.initial_gate_decision] if args.initial_gate_decision is not None else []),
        *([args.expansion_selection_ids] if args.expansion_selection_ids is not None else []),
        args.fixed_selection_ids,
        args.self_selection_ids,
        args.fixed_scores,
        args.fixed_prediction_source,
        args.fixed_graphs,
        args.self_scores,
        args.self_prediction_source,
        args.self_graphs,
        args.config,
        args.matrix_config,
        args.diagnostic_config_override,
        *([args.fixed_question_results] if args.fixed_question_results is not None else []),
        *([args.self_question_results] if args.self_question_results is not None else []),
        *[value for value in control_values if value is not None],
    ]
    ensure_distinct_output_paths((output, effects_output), artifact_inputs)

    base_config = ExperimentConfig.from_files(args.config)
    experiment = ExperimentConfig.from_files(args.config, args.matrix_config)
    self_config = ExperimentConfig.from_files(args.config, args.diagnostic_config_override)
    matrix_block = experiment.require("experiment_matrix.gate3_large_backbone")
    if not isinstance(matrix_block, Mapping):
        raise ValueError("Gate-3 experiment matrix block must be an object")
    _require_exact(
        matrix_block,
        {
            "datasets": [EXPECTED_DATASET],
            "selection": "gate_hotpotqa",
            "retriever": EXPECTED_RETRIEVER,
            "backbones": [EXPECTED_MODEL],
            "methods": ["lightrag_controlled", "multi_prompt_no_graph", "gcro"],
            "conditional_diagnostic": {
                "selection": "self_extraction_diagnostic",
                "extractor": EXPECTED_SELF_EXTRACTOR,
            },
        },
        label="Gate-3 experiment matrix",
    )
    if float(experiment.require("statistics.confidence_level")) != 0.95:
        raise ValueError("Self-extraction diagnostic requires the frozen 95% confidence level")

    fixed_selection, self_selection = _validate_selection_pair(
        args.fixed_selection_ids,
        args.self_selection_ids,
        experiment=experiment,
    )
    gate_report, gate_manifest = _validate_gate_trigger(
        args.gate_decision,
        selection=fixed_selection,
        selection_path=args.fixed_selection_ids,
        experiment=experiment,
        config_path=args.config,
        matrix_path=args.matrix_config,
        initial_gate_decision_path=args.initial_gate_decision,
        expansion_selection_path=args.expansion_selection_ids,
    )
    _, fixed_graph_manifest = _validate_graph(
        args.fixed_graphs,
        selection=fixed_selection,
        selection_path=args.fixed_selection_ids,
        config=base_config,
        expected_extractor=EXPECTED_FIXED_EXTRACTOR,
        expected_namespace=EXPECTED_FIXED_NAMESPACE,
    )
    _, self_graph_manifest = _validate_graph(
        args.self_graphs,
        selection=self_selection,
        selection_path=args.self_selection_ids,
        config=self_config,
        expected_extractor=EXPECTED_SELF_EXTRACTOR,
        expected_namespace=EXPECTED_SELF_NAMESPACE,
    )

    fixed_source = _validate_score_source(
        args.fixed_scores,
        args.fixed_prediction_source,
        selection=fixed_selection,
        selection_path=args.fixed_selection_ids,
        method=GCRO_METHOD,
        question_results_path=args.fixed_question_results,
    )
    self_source = _validate_score_source(
        args.self_scores,
        args.self_prediction_source,
        selection=self_selection,
        selection_path=args.self_selection_ids,
        method=GCRO_METHOD,
        question_results_path=args.self_question_results,
    )
    _bind_gcro_to_graph(
        fixed_source,
        fixed_graph_manifest,
        selection_path=args.fixed_selection_ids,
        config_path=args.config,
        override_path=None,
    )
    _bind_gcro_to_graph(
        self_source,
        self_graph_manifest,
        selection_path=args.self_selection_ids,
        config_path=args.config,
        override_path=args.diagnostic_config_override,
    )

    fixed_control_source: ScoreSource | None = None
    self_control_source: ScoreSource | None = None
    if all(value is not None for value in control_values):
        assert args.fixed_control_scores is not None
        assert args.fixed_control_prediction_source is not None
        assert args.self_control_scores is not None
        assert args.self_control_prediction_source is not None
        fixed_control_source = _validate_score_source(
            args.fixed_control_scores,
            args.fixed_control_prediction_source,
            selection=fixed_selection,
            selection_path=args.fixed_selection_ids,
            method=CONTROL_METHOD,
        )
        self_control_source = _validate_score_source(
            args.self_control_scores,
            args.self_control_prediction_source,
            selection=self_selection,
            selection_path=args.self_selection_ids,
            method=CONTROL_METHOD,
        )
        if (
            fixed_control_source.prediction_manifest.stage != "run_baselines"
            or self_control_source.prediction_manifest.stage != "run_baselines"
        ):
            raise ValueError("No-graph diagnostic controls must come from run_baselines artifacts")

    resamples = int(experiment.require("statistics.paired_bootstrap_resamples"))
    confidence = float(experiment.require("statistics.confidence_level"))
    seed = int(experiment.require("seed"))
    control_tolerance = float(experiment.require("gates.effect_epsilon.exact_match"))
    report, question_effects = evaluate_self_extraction_diagnostic(
        fixed_source.rows,
        self_source.rows,
        question_ids=fixed_selection.question_ids,
        fixed_selection=fixed_selection.name,
        self_selection=self_selection.name,
        fixed_control_rows=(
            fixed_control_source.rows if fixed_control_source is not None else None
        ),
        self_control_rows=(self_control_source.rows if self_control_source is not None else None),
        n_resamples=resamples,
        confidence_level=confidence,
        seed=seed,
        control_drift_tolerance=control_tolerance,
    )

    input_paths: dict[str, Path] = {
        "gate_decision": args.gate_decision,
        "gate_decision_manifest": _manifest_path(args.gate_decision),
        "fixed_selection_ids": args.fixed_selection_ids,
        "self_selection_ids": args.self_selection_ids,
        "fixed_graphs": args.fixed_graphs,
        "fixed_graphs_manifest": _manifest_path(args.fixed_graphs),
        "self_graphs": args.self_graphs,
        "self_graphs_manifest": _manifest_path(args.self_graphs),
        "fixed_scores": args.fixed_scores,
        "fixed_scores_manifest": _manifest_path(args.fixed_scores),
        "fixed_prediction_source": args.fixed_prediction_source,
        "fixed_prediction_source_manifest": _manifest_path(args.fixed_prediction_source),
        "self_scores": args.self_scores,
        "self_scores_manifest": _manifest_path(args.self_scores),
        "self_prediction_source": args.self_prediction_source,
        "self_prediction_source_manifest": _manifest_path(args.self_prediction_source),
        "config": args.config,
        "matrix_config": args.matrix_config,
        "diagnostic_config_override": args.diagnostic_config_override,
    }
    if args.initial_gate_decision is not None:
        input_paths["initial_gate_decision"] = args.initial_gate_decision
        input_paths["initial_gate_decision_manifest"] = _manifest_path(args.initial_gate_decision)
    if args.expansion_selection_ids is not None:
        input_paths["expansion_selection_ids"] = args.expansion_selection_ids
    optional_paths = {
        "fixed_question_results": args.fixed_question_results,
        "self_question_results": args.self_question_results,
        "fixed_control_scores": args.fixed_control_scores,
        "fixed_control_prediction_source": args.fixed_control_prediction_source,
        "self_control_scores": args.self_control_scores,
        "self_control_prediction_source": args.self_control_prediction_source,
    }
    for name, path in optional_paths.items():
        if path is None:
            continue
        input_paths[name] = path
        if name not in {"fixed_selection_ids", "self_selection_ids"}:
            candidate_manifest = _manifest_path(path)
            if candidate_manifest.is_file():
                input_paths[f"{name}_manifest"] = candidate_manifest
    input_hashes = {name: file_sha256(path) for name, path in input_paths.items()}

    provenance: dict[str, object] = {
        "gate_decision": _artifact_summary(args.gate_decision, gate_manifest),
        "gate_status": gate_report["decision"],
        "gate_trigger": {
            "analysis_phase": gate_report["analysis_phase"],
            "selection": gate_report["selection"],
            "effective_decision_sha256": gate_manifest.output_sha256,
            "diagnostic_question_scope": "frozen_gate_hotpotqa_300",
        },
        "fixed_graphs": _artifact_summary(args.fixed_graphs, fixed_graph_manifest),
        "self_graphs": _artifact_summary(args.self_graphs, self_graph_manifest),
        "fixed_gcro": _score_source_summary(fixed_source),
        "self_gcro": _score_source_summary(self_source),
        "selections": {
            "fixed": {
                "path": str(args.fixed_selection_ids.resolve()),
                "sha256": file_sha256(args.fixed_selection_ids),
                "name": fixed_selection.name,
                "parent": fixed_selection.parent,
                "ordered_question_ids_sha256": stable_hash(fixed_selection.question_ids),
            },
            "self": {
                "path": str(args.self_selection_ids.resolve()),
                "sha256": file_sha256(args.self_selection_ids),
                "name": self_selection.name,
                "parent": self_selection.parent,
                "ordered_question_ids_sha256": stable_hash(self_selection.question_ids),
            },
        },
        "configuration": {
            "config_path": str(args.config.resolve()),
            "config_sha256": file_sha256(args.config),
            "matrix_config_path": str(args.matrix_config.resolve()),
            "matrix_config_sha256": file_sha256(args.matrix_config),
            "diagnostic_override_path": str(args.diagnostic_config_override.resolve()),
            "diagnostic_override_sha256": file_sha256(args.diagnostic_config_override),
            "base_config_hash": base_config.hash,
            "combined_matrix_config_hash": experiment.hash,
            "self_extraction_config_hash": self_config.hash,
        },
    }
    if fixed_control_source is not None and self_control_source is not None:
        provenance["fixed_no_graph_control"] = _score_source_summary(fixed_control_source)
        provenance["self_no_graph_control"] = _score_source_summary(self_control_source)

    # Detect mutation between validation/evaluation and publication.
    changed = {
        name: {"validated": digest, "current": file_sha256(input_paths[name])}
        for name, digest in input_hashes.items()
        if file_sha256(input_paths[name]) != digest
    }
    if changed:
        raise ValueError(f"Diagnostic inputs changed before publication: {changed}")

    effects_config = {
        "protocol_version": DIAGNOSTIC_PROTOCOL_VERSION,
        "config_hash": experiment.hash,
        "gate_decision_sha256": gate_manifest.output_sha256,
        "gate_analysis_phase": gate_report["analysis_phase"],
        "dataset": EXPECTED_DATASET,
        "reasoning_model_id": EXPECTED_MODEL,
        "retriever": EXPECTED_RETRIEVER,
        "fixed_extractor": EXPECTED_FIXED_EXTRACTOR,
        "self_extractor": EXPECTED_SELF_EXTRACTOR,
        "question_ids_sha256": stable_hash(fixed_selection.question_ids),
        "resamples": resamples,
        "confidence_level": confidence,
        "seed": seed,
        "dual_controls": fixed_control_source is not None,
    }
    effects_manifest = write_artifact(
        effects_output,
        question_effects,
        stage="evaluate_self_extraction_diagnostic_question_effects",
        config=effects_config,
        input_hashes=input_hashes,
        metadata={
            "gate_status": "diagnose",
            "gate_analysis_phase": gate_report["analysis_phase"],
            "diagnostic_question_scope": "frozen_gate_hotpotqa_300",
            "dataset": EXPECTED_DATASET,
            "fixed_selection": fixed_selection.name,
            "self_selection": self_selection.name,
            "selection_ids_sha256": stable_hash(fixed_selection.question_ids),
            "question_id_set_sha256": stable_hash(sorted(fixed_selection.question_ids)),
            "reasoning_model_id": EXPECTED_MODEL,
            "retriever": EXPECTED_RETRIEVER,
            "fixed_extractor": EXPECTED_FIXED_EXTRACTOR,
            "self_extractor": EXPECTED_SELF_EXTRACTOR,
            "dual_controls": fixed_control_source is not None,
            "paired_unit": "question_id",
        },
    )
    report["provenance"] = provenance
    report["question_effects_artifact"] = _artifact_summary(effects_output, effects_manifest)
    report_input_hashes = {
        **input_hashes,
        "question_effects": effects_manifest.output_sha256,
        "question_effects_manifest": file_sha256(_manifest_path(effects_output)),
    }
    write_json_artifact(
        output,
        report,
        stage="evaluate_self_extraction_diagnostic",
        config={
            **effects_config,
            "question_effects_sha256": effects_manifest.output_sha256,
        },
        input_hashes=report_input_hashes,
        metadata={
            "gate": "gate3_large_backbone",
            "gate_status": "diagnose",
            "gate_analysis_phase": gate_report["analysis_phase"],
            "diagnostic_question_scope": "frozen_gate_hotpotqa_300",
            "diagnostic_only": True,
            "provenance_complete": True,
            "dataset": EXPECTED_DATASET,
            "question_count": EXPECTED_QUESTIONS,
            "reasoning_model_id": EXPECTED_MODEL,
            "retriever": EXPECTED_RETRIEVER,
            "fixed_extractor": EXPECTED_FIXED_EXTRACTOR,
            "self_extractor": EXPECTED_SELF_EXTRACTOR,
            "dual_controls": fixed_control_source is not None,
            "paired_unit": "question_id",
            "metrics": ["exact_match", "token_f1"],
        },
    )


if __name__ == "__main__":
    main()
