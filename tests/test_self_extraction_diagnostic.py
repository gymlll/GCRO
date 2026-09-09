from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from gcro.config import ExperimentConfig
from gcro.data import load_id_selection
from gcro.evaluation.self_extraction import evaluate_self_extraction_diagnostic
from gcro.io import (
    SCHEMA_VERSION,
    file_sha256,
    stable_hash,
    write_artifact,
    write_json,
    write_json_artifact,
)
from scripts.evaluate_self_extraction_diagnostic import (
    EXPECTED_FIXED_NAMESPACE,
    EXPECTED_MODEL,
    EXPECTED_QUESTIONS,
    EXPECTED_SELF_NAMESPACE,
    _bind_gcro_to_graph,
    _validate_gate_trigger,
    _validate_graph,
    _validate_score_source,
    _validate_selection_pair,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "configs" / "base.yaml"
OVERRIDE = PROJECT_ROOT / "configs" / "self_extraction_32b.override.yaml"
MATRIX = PROJECT_ROOT / "configs" / "experiment_matrix.yaml"


def _ids() -> list[str]:
    return [f"q{index:03d}" for index in range(EXPECTED_QUESTIONS)]


def test_artifact_dag_declares_independent_conditional_evaluator() -> None:
    dag = yaml.safe_load((PROJECT_ROOT / "configs" / "artifact_dag.yaml").read_text())
    stage = dag["stages"]["self_extraction_diagnostic_evaluation"]
    assert stage["entrypoint"] == "scripts/evaluate_self_extraction_diagnostic.py"
    assert stage["conditional_on"] == "gate3_decision.status == diagnose"
    assert stage["artifact_stages"] == [
        "evaluate_self_extraction_diagnostic",
        "evaluate_self_extraction_diagnostic_question_effects",
    ]
    assert (
        "self_extraction_diagnostic_evaluation"
        in dag["experiment_pipelines"]["gate3_large_backbone"]
    )


def _scores(
    *,
    selection: str,
    method: str,
    exact_match: float,
    token_f1: float,
) -> list[dict[str, object]]:
    ids = _ids()
    return [
        {
            "dataset": "hotpotqa",
            "selection": selection,
            "model_id": EXPECTED_MODEL,
            "retriever": "bm25",
            "split": "tune",
            "replicate_id": "deterministic",
            "generation_seed": "deterministic",
            "question_id": question_id,
            "method": method,
            "selection_ids_sha256": stable_hash(ids),
            "selection_id_set_sha256": stable_hash(sorted(ids)),
            "generation_source_sha256": stable_hash([selection, method]),
            "generation_source_stage": "run_baselines",
            "exact_match": exact_match,
            "token_f1": token_f1,
        }
        for question_id in ids
    ]


def test_self_extraction_reports_paired_em_f1_and_difference_in_differences() -> None:
    fixed = _scores(
        selection="gate_hotpotqa",
        method="gcro",
        exact_match=0.0,
        token_f1=0.4,
    )
    self_rows = _scores(
        selection="self_extraction_diagnostic",
        method="gcro",
        exact_match=1.0,
        token_f1=0.7,
    )
    fixed_control = _scores(
        selection="gate_hotpotqa",
        method="multi_prompt_no_graph",
        exact_match=0.5,
        token_f1=0.5,
    )
    self_control = _scores(
        selection="self_extraction_diagnostic",
        method="multi_prompt_no_graph",
        exact_match=0.5,
        token_f1=0.5,
    )

    report, effects = evaluate_self_extraction_diagnostic(
        fixed,
        self_rows,
        question_ids=_ids(),
        fixed_selection="gate_hotpotqa",
        self_selection="self_extraction_diagnostic",
        fixed_control_rows=fixed_control,
        self_control_rows=self_control,
        n_resamples=50,
        seed=7,
    )

    assert report["design"]["paired_unit"] == "question_id"
    assert report["direct_effect"]["exact_match"]["delta_self_minus_fixed"] == 1.0
    assert report["direct_effect"]["token_f1"]["delta_self_minus_fixed"] == pytest.approx(0.3)
    assert report["control_drift"]["status"] == "no_detectable_drift"
    assert (
        report["difference_in_differences"]["metrics"]["exact_match"]["difference_in_differences"]
        == 1.0
    )
    assert effects[0]["difference_in_differences_token_f1"] == pytest.approx(0.3)
    assert len(effects) == EXPECTED_QUESTIONS


def test_self_extraction_flags_control_drift_and_rejects_half_control() -> None:
    fixed = _scores(selection="gate_hotpotqa", method="gcro", exact_match=0.5, token_f1=0.5)
    self_rows = _scores(
        selection="self_extraction_diagnostic",
        method="gcro",
        exact_match=0.6,
        token_f1=0.6,
    )
    fixed_control = _scores(
        selection="gate_hotpotqa",
        method="multi_prompt_no_graph",
        exact_match=0.2,
        token_f1=0.2,
    )
    self_control = _scores(
        selection="self_extraction_diagnostic",
        method="multi_prompt_no_graph",
        exact_match=0.4,
        token_f1=0.4,
    )
    report, _ = evaluate_self_extraction_diagnostic(
        fixed,
        self_rows,
        question_ids=_ids(),
        fixed_selection="gate_hotpotqa",
        self_selection="self_extraction_diagnostic",
        fixed_control_rows=fixed_control,
        self_control_rows=self_control,
        n_resamples=10,
    )
    assert report["control_drift"]["status"] == "drift_detected"
    assert report["difference_in_differences"]["interpretation"] == (
        "caution_control_drift_detected"
    )
    with pytest.raises(ValueError, match="both extractor arms"):
        evaluate_self_extraction_diagnostic(
            fixed,
            self_rows,
            question_ids=_ids(),
            fixed_selection="gate_hotpotqa",
            self_selection="self_extraction_diagnostic",
            fixed_control_rows=fixed_control,
            n_resamples=10,
        )


def _write_selection(path: Path, *, name: str, parent: str) -> None:
    ids = _ids()
    write_json(
        path,
        {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": "gcro_question_id_selection",
            "dataset": "hotpotqa",
            "name": name,
            "parent": parent,
            "root_split": "tune",
            "count": len(ids),
            "seed": 42,
            "selection_rule": "prefix_of_parent_selection",
            "source_permutation_slice": None,
            "ids_sha256": stable_hash(ids),
            "question_ids": ids,
        },
    )


def _write_graph(
    path: Path,
    selection_path: Path,
    *,
    config: ExperimentConfig,
    extractor: str,
) -> None:
    selection_name = str(Path(selection_path).stem)
    input_hashes = {
        "prepared": stable_hash("prepared"),
        "id_selection": file_sha256(selection_path),
        "retrieval": stable_hash(["retrieval", selection_name]),
    }
    stage_config = {
        "config_hash": config.hash,
        "dataset": "hotpotqa",
        "selection": selection_name,
        "retriever": "bm25",
        "kg": config.require("kg"),
        "query_graph": config.require("query_graph"),
        "input_hashes": input_hashes,
    }
    rows = [
        {
            "question_id": question_id,
            "analysis": {"question_id": question_id, "model_id": extractor},
            "graph": {"question_id": question_id, "extractor_id": extractor},
            "query_graph": {"question_id": question_id},
        }
        for question_id in _ids()
    ]
    write_artifact(
        path,
        rows,
        stage="extract_kg",
        config=stage_config,
        input_hashes=input_hashes,
    )


def test_selection_and_graph_identity_are_strictly_bound(tmp_path: Path) -> None:
    fixed_ids = tmp_path / "gate_hotpotqa.json"
    self_ids = tmp_path / "self_extraction_diagnostic.json"
    _write_selection(fixed_ids, name="gate_hotpotqa", parent="tune")
    _write_selection(
        self_ids,
        name="self_extraction_diagnostic",
        parent="gate_hotpotqa",
    )
    base = ExperimentConfig.from_files(CONFIG)
    self_config = ExperimentConfig.from_files(CONFIG, OVERRIDE)
    fixed, self_selection = _validate_selection_pair(
        fixed_ids,
        self_ids,
        experiment=base,
    )
    fixed_graph = tmp_path / "fixed_graph.jsonl"
    self_graph = tmp_path / "self_graph.jsonl"
    _write_graph(
        fixed_graph,
        fixed_ids,
        config=base,
        extractor="qwen2.5-7b-instruct",
    )
    _write_graph(
        self_graph,
        self_ids,
        config=self_config,
        extractor=EXPECTED_MODEL,
    )
    _validate_graph(
        fixed_graph,
        selection=fixed,
        selection_path=fixed_ids,
        config=base,
        expected_extractor="qwen2.5-7b-instruct",
        expected_namespace=EXPECTED_FIXED_NAMESPACE,
    )
    _validate_graph(
        self_graph,
        selection=self_selection,
        selection_path=self_ids,
        config=self_config,
        expected_extractor=EXPECTED_MODEL,
        expected_namespace=EXPECTED_SELF_NAMESPACE,
    )
    bad_graph = tmp_path / "bad_identity_graph.jsonl"
    _write_graph(
        bad_graph,
        fixed_ids,
        config=base,
        extractor=EXPECTED_MODEL,
    )
    with pytest.raises(ValueError, match="extractor identity mismatch"):
        _validate_graph(
            bad_graph,
            selection=fixed,
            selection_path=fixed_ids,
            config=base,
            expected_extractor="qwen2.5-7b-instruct",
            expected_namespace=EXPECTED_FIXED_NAMESPACE,
        )


def _write_gate_decision(
    path: Path,
    selection_path: Path,
    *,
    experiment: ExperimentConfig,
    status: str,
) -> None:
    ids = _ids()
    protocol = {
        "matrix_key": "gate3_large_backbone",
        "dataset": "hotpotqa",
        "selection": "gate_hotpotqa",
        "retriever": "bm25",
        "model_id": EXPECTED_MODEL,
        "methods": ["lightrag_controlled", "multi_prompt_no_graph", "gcro"],
    }
    expansion = experiment.require("experiment_matrix.gate3_large_backbone.inconclusive_expansion")
    input_hashes = {
        "config": file_sha256(CONFIG),
        "matrix_config": file_sha256(MATRIX),
        "selection_ids": file_sha256(selection_path),
    }
    decision_metadata = {
        "analysis_phase": "initial_300",
        "primary_comparison": ["gcro", "lightrag_controlled"],
        "inconclusive_expansion": {
            "selection": "gate_expanded",
            "root_split": "gate_dev",
            "total_questions": 1000,
            "maximum_expansions": 1,
            "allow_interim_method_changes": False,
            "allow_held_out_test_decision": False,
        },
    }
    shared_context = {
        "dataset": "hotpotqa",
        "selection": "gate_hotpotqa",
        "retriever": "bm25",
        "method_a": "gcro",
        "method_b": "lightrag_controlled",
    }
    report = {
        "gate": "gate3_large_backbone",
        "config_hash": experiment.hash,
        "analysis_phase": "initial_300",
        "frozen_protocol": protocol,
        "decision": {"status": status, "metadata": decision_metadata},
        "selection": {
            "path": str(selection_path.resolve()),
            "dataset": "hotpotqa",
            "name": "gate_hotpotqa",
            "root_split": "tune",
            "question_count": len(ids),
            "ordered_question_ids_sha256": stable_hash(ids),
            "question_id_set_sha256": stable_hash(sorted(ids)),
        },
        "configuration": {
            "config_sha256": file_sha256(CONFIG),
            "matrix_config_sha256": file_sha256(MATRIX),
        },
        "gate3_policy": {
            "expansion": expansion,
            "maximum_expansions": 1,
        },
        "inputs": {
            "primary_controlled_lightrag": {
                "context": {**shared_context, "model_id": EXPECTED_MODEL}
            },
            "small_backbone_primary_reference": {
                "context": {
                    **shared_context,
                    "model_id": "qwen2.5-7b-instruct",
                }
            },
        },
        "input_hashes": input_hashes,
        "interpretation_policy": "frozen_configured_thresholds_v1",
    }
    manifest_config = {
        "config_hash": experiment.hash,
        "gate": "gate3_large_backbone",
        "frozen_protocol": protocol,
        "selection_ids_sha256": stable_hash(ids),
        "selection_id_set_sha256": stable_hash(sorted(ids)),
        "interpretation_policy": "frozen_configured_thresholds_v1",
    }
    write_json_artifact(
        path,
        report,
        stage="evaluate_gate_decision",
        config=manifest_config,
        input_hashes=input_hashes,
        metadata={
            "gate": "gate3_large_backbone",
            "dataset": "hotpotqa",
            "selection": "gate_hotpotqa",
            "model_id": EXPECTED_MODEL,
            "retriever": "bm25",
            "methods": protocol["methods"],
            "question_count": len(ids),
            "question_ids_hash": stable_hash(ids),
            "selection_id_set_sha256": stable_hash(sorted(ids)),
            "analysis_phase": "initial_300",
        },
    )


def _write_expansion_selection(
    path: Path,
    *,
    prefix: list[str] | None = None,
) -> list[str]:
    fixed_prefix = list(prefix if prefix is not None else _ids())
    ids = [*fixed_prefix, *[f"q{index:03d}" for index in range(300, 1000)]]
    for name, peer_ids in (
        ("tune", ids[:500]),
        ("test", [f"heldout{index:04d}" for index in range(1000)]),
    ):
        write_json(path.with_name(f"{name}.json"), {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": "gcro_question_id_selection",
            "dataset": "hotpotqa", "name": name, "parent": "source",
            "root_split": name, "count": len(peer_ids),
            "ids_sha256": stable_hash(peer_ids), "question_ids": peer_ids,
        })
    write_json(
        path,
        {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": "gcro_question_id_selection",
            "dataset": "hotpotqa",
            "name": "gate_expanded",
            "parent": "source_unused_plus_tune",
            "root_split": "gate_dev",
            "count": 1000,
            "seed": 42,
            "selection_rule": "tune_plus_unused_source_permutation_slice",
            "source_permutation_slice": None,
            "source_unused_permutation_slice": [1500, 2000],
            "ids_sha256": stable_hash(ids),
            "question_ids": ids,
        },
    )
    return ids


def _write_expanded_gate_decision(
    path: Path,
    expansion_selection_path: Path,
    initial_path: Path,
    *,
    experiment: ExperimentConfig,
    initial_sha256: str | None = None,
) -> None:
    selection = load_id_selection(expansion_selection_path)
    ids = selection.question_ids
    protocol = {
        "matrix_key": "gate3_large_backbone",
        "dataset": "hotpotqa",
        "selection": "gate_hotpotqa",
        "retriever": "bm25",
        "model_id": EXPECTED_MODEL,
        "methods": ["lightrag_controlled", "multi_prompt_no_graph", "gcro"],
    }
    expansion = experiment.require("experiment_matrix.gate3_large_backbone.inconclusive_expansion")
    initial_manifest_path = initial_path.with_suffix(initial_path.suffix + ".manifest.json")
    bound_initial_sha = initial_sha256 or file_sha256(initial_path)
    input_hashes = {
        "config": file_sha256(CONFIG),
        "matrix_config": file_sha256(MATRIX),
        "selection_ids": file_sha256(expansion_selection_path),
        "statistics": "a" * 64,
        "statistics_manifest": "b" * 64,
        "small_backbone_statistics": "c" * 64,
        "small_backbone_statistics_manifest": "d" * 64,
        "initial_gate3_decision": bound_initial_sha,
        "initial_gate3_decision_manifest": file_sha256(initial_manifest_path),
    }
    shared_context = {
        "dataset": "hotpotqa",
        "selection": "gate_expanded",
        "retriever": "bm25",
        "method_a": "gcro",
        "method_b": "lightrag_controlled",
    }
    report = {
        "gate": "gate3_large_backbone",
        "config_hash": experiment.hash,
        "analysis_phase": "inconclusive_expansion_1000",
        "frozen_protocol": protocol,
        "decision": {
            "status": "diagnose",
            "metadata": {
                "analysis_phase": "inconclusive_expansion_1000",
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
        },
        "selection": {
            "path": str(expansion_selection_path.resolve()),
            "dataset": "hotpotqa",
            "name": "gate_expanded",
            "root_split": "gate_dev",
            "question_count": 1000,
            "ordered_question_ids_sha256": stable_hash(ids),
            "question_id_set_sha256": stable_hash(sorted(ids)),
        },
        "configuration": {
            "config_sha256": file_sha256(CONFIG),
            "matrix_config_sha256": file_sha256(MATRIX),
        },
        "gate3_policy": {
            "expansion": expansion,
            "maximum_expansions": 1,
        },
        "inputs": {
            "primary_controlled_lightrag": {
                "context": {**shared_context, "model_id": EXPECTED_MODEL}
            },
            "small_backbone_primary_reference": {
                "context": {
                    **shared_context,
                    "model_id": "qwen2.5-7b-instruct",
                }
            },
        },
        "input_artifacts": {
            "initial_gate3_decision": {
                "path": str(initial_path.resolve()),
                "sha256": bound_initial_sha,
                "manifest_path": str(initial_manifest_path.resolve()),
                "manifest_sha256": file_sha256(initial_manifest_path),
                "stage": "evaluate_gate_decision",
                "record_count": 1,
            }
        },
        "input_hashes": input_hashes,
        "interpretation_policy": "frozen_configured_thresholds_v1",
    }
    write_json_artifact(
        path,
        report,
        stage="evaluate_gate_decision",
        config={
            "config_hash": experiment.hash,
            "gate": "gate3_large_backbone",
            "frozen_protocol": protocol,
            "selection_ids_sha256": stable_hash(ids),
            "selection_id_set_sha256": stable_hash(sorted(ids)),
            "interpretation_policy": "frozen_configured_thresholds_v1",
        },
        input_hashes=input_hashes,
        metadata={
            "gate": "gate3_large_backbone",
            "dataset": "hotpotqa",
            "selection": "gate_expanded",
            "model_id": EXPECTED_MODEL,
            "retriever": "bm25",
            "methods": protocol["methods"],
            "question_count": 1000,
            "question_ids_hash": stable_hash(ids),
            "selection_id_set_sha256": stable_hash(sorted(ids)),
            "analysis_phase": "inconclusive_expansion_1000",
        },
    )


def test_gate_status_must_explicitly_trigger_diagnostic(tmp_path: Path) -> None:
    fixed_ids_path = tmp_path / "gate_hotpotqa.json"
    _write_selection(fixed_ids_path, name="gate_hotpotqa", parent="tune")
    experiment = ExperimentConfig.from_files(CONFIG, MATRIX)
    self_ids_path = tmp_path / "self_extraction_diagnostic.json"
    _write_selection(
        self_ids_path,
        name="self_extraction_diagnostic",
        parent="gate_hotpotqa",
    )
    fixed_selection, _ = _validate_selection_pair(
        fixed_ids_path,
        self_ids_path,
        experiment=experiment,
    )
    diagnose = tmp_path / "diagnose.json"
    _write_gate_decision(
        diagnose,
        fixed_ids_path,
        experiment=experiment,
        status="diagnose",
    )
    _validate_gate_trigger(
        diagnose,
        selection=fixed_selection,
        selection_path=fixed_ids_path,
        experiment=experiment,
        config_path=CONFIG,
        matrix_path=MATRIX,
    )

    not_triggered = tmp_path / "continue.json"
    _write_gate_decision(
        not_triggered,
        fixed_ids_path,
        experiment=experiment,
        status="continue",
    )
    with pytest.raises(ValueError, match="status=diagnose"):
        _validate_gate_trigger(
            not_triggered,
            selection=fixed_selection,
            selection_path=fixed_ids_path,
            experiment=experiment,
            config_path=CONFIG,
            matrix_path=MATRIX,
        )


def test_expanded_gate_diagnose_trigger_is_sha_bound_but_diagnostic_stays_300(
    tmp_path: Path,
) -> None:
    fixed_ids_path = tmp_path / "gate_hotpotqa.json"
    _write_selection(fixed_ids_path, name="gate_hotpotqa", parent="tune")
    fixed_selection = load_id_selection(fixed_ids_path)
    experiment = ExperimentConfig.from_files(CONFIG, MATRIX)
    initial = tmp_path / "initial_inconclusive.json"
    _write_gate_decision(
        initial,
        fixed_ids_path,
        experiment=experiment,
        status="inconclusive",
    )
    tune_ids = tmp_path / "gate_expanded.json"
    expanded_ids = _write_expansion_selection(tune_ids)
    expanded = tmp_path / "expanded_diagnose.json"
    _write_expanded_gate_decision(
        expanded,
        tune_ids,
        initial,
        experiment=experiment,
    )

    report, _manifest = _validate_gate_trigger(
        expanded,
        selection=fixed_selection,
        selection_path=fixed_ids_path,
        experiment=experiment,
        config_path=CONFIG,
        matrix_path=MATRIX,
        initial_gate_decision_path=initial,
        expansion_selection_path=tune_ids,
    )

    assert report["analysis_phase"] == "inconclusive_expansion_1000"
    assert report["selection"]["question_count"] == 1000
    assert expanded_ids[:EXPECTED_QUESTIONS] == fixed_selection.question_ids
    assert len(fixed_selection.question_ids) == EXPECTED_QUESTIONS


def test_expanded_gate_trigger_rejects_wrong_initial_sha_and_wrong_300_prefix(
    tmp_path: Path,
) -> None:
    fixed_ids_path = tmp_path / "gate_hotpotqa.json"
    _write_selection(fixed_ids_path, name="gate_hotpotqa", parent="tune")
    fixed_selection = load_id_selection(fixed_ids_path)
    experiment = ExperimentConfig.from_files(CONFIG, MATRIX)
    initial = tmp_path / "initial_inconclusive.json"
    _write_gate_decision(
        initial,
        fixed_ids_path,
        experiment=experiment,
        status="inconclusive",
    )

    tune_ids = tmp_path / "gate_expanded.json"
    _write_expansion_selection(tune_ids)
    bad_binding = tmp_path / "expanded_bad_binding.json"
    _write_expanded_gate_decision(
        bad_binding,
        tune_ids,
        initial,
        experiment=experiment,
        initial_sha256="f" * 64,
    )
    with pytest.raises(ValueError, match="initial binding"):
        _validate_gate_trigger(
            bad_binding,
            selection=fixed_selection,
            selection_path=fixed_ids_path,
            experiment=experiment,
            config_path=CONFIG,
            matrix_path=MATRIX,
            initial_gate_decision_path=initial,
            expansion_selection_path=tune_ids,
        )

    wrong_tune_ids = tmp_path / "wrong_tune.json"
    wrong_prefix = _ids()
    wrong_prefix[0], wrong_prefix[1] = wrong_prefix[1], wrong_prefix[0]
    _write_expansion_selection(wrong_tune_ids, prefix=wrong_prefix)
    bad_prefix = tmp_path / "expanded_bad_prefix.json"
    _write_expanded_gate_decision(
        bad_prefix,
        wrong_tune_ids,
        initial,
        experiment=experiment,
    )
    with pytest.raises(ValueError, match="ordered prefix"):
        _validate_gate_trigger(
            bad_prefix,
            selection=fixed_selection,
            selection_path=fixed_ids_path,
            experiment=experiment,
            config_path=CONFIG,
            matrix_path=MATRIX,
            initial_gate_decision_path=initial,
            expansion_selection_path=wrong_tune_ids,
        )


def test_score_manifest_and_artifact_backed_graph_chain(tmp_path: Path) -> None:
    fixed_ids_path = tmp_path / "gate_hotpotqa.json"
    self_ids_path = tmp_path / "self_extraction_diagnostic.json"
    _write_selection(fixed_ids_path, name="gate_hotpotqa", parent="tune")
    _write_selection(
        self_ids_path,
        name="self_extraction_diagnostic",
        parent="gate_hotpotqa",
    )
    config = ExperimentConfig.from_files(CONFIG)
    fixed_selection, _ = _validate_selection_pair(
        fixed_ids_path,
        self_ids_path,
        experiment=config,
    )
    graph_path = tmp_path / "fixed_graph.jsonl"
    _write_graph(
        graph_path,
        fixed_ids_path,
        config=config,
        extractor="qwen2.5-7b-instruct",
    )
    graph_manifest = _validate_graph(
        graph_path,
        selection=fixed_selection,
        selection_path=fixed_ids_path,
        config=config,
        expected_extractor="qwen2.5-7b-instruct",
        expected_namespace=EXPECTED_FIXED_NAMESPACE,
    )[1]

    predictions_path = tmp_path / "baseline.jsonl"
    prediction_rows = [
        {
            "question_id": question_id,
            "method": "gcro",
            "metadata": {"artifact_backed": True},
        }
        for question_id in _ids()
    ]
    prediction_manifest = write_artifact(
        predictions_path,
        prediction_rows,
        stage="run_baselines",
        config={"fixture": True},
        input_hashes={
            "selection_ids": file_sha256(fixed_ids_path),
            "gcro_executor_graphs": graph_manifest.output_sha256,
            "gcro_executor_experiment_config": file_sha256(CONFIG),
        },
        metadata={
            "dataset": "hotpotqa",
            "selection": "gate_hotpotqa",
            "model_id": EXPECTED_MODEL,
            "retriever": "bm25",
            "question_ids_hash": stable_hash(_ids()),
        },
    )
    score_path = tmp_path / "scores.jsonl"
    score_rows = _scores(
        selection="gate_hotpotqa",
        method="gcro",
        exact_match=0.5,
        token_f1=0.6,
    )
    for row in score_rows:
        row["generation_source_sha256"] = prediction_manifest.output_sha256
    write_artifact(
        score_path,
        score_rows,
        stage="evaluate_predictions_question_scores",
        config={"fixture": True},
        input_hashes={
            "predictions": prediction_manifest.output_sha256,
            "selection_ids": file_sha256(fixed_ids_path),
        },
        metadata={
            "dataset": "hotpotqa",
            "selection": "gate_hotpotqa",
            "selection_ids_sha256": stable_hash(_ids()),
            "selection_id_set_sha256": stable_hash(sorted(_ids())),
            "source_prediction_stage": "run_baselines",
            "generation_source_sha256": prediction_manifest.output_sha256,
            "generation_source_stage": "run_baselines",
            "models": [EXPECTED_MODEL],
            "retrievers": ["bm25"],
            "methods": ["gcro"],
        },
    )
    source = _validate_score_source(
        score_path,
        predictions_path,
        selection=fixed_selection,
        selection_path=fixed_ids_path,
        method="gcro",
    )
    _bind_gcro_to_graph(
        source,
        graph_manifest,
        selection_path=fixed_ids_path,
        config_path=CONFIG,
        override_path=None,
    )

    wrong_graph = tmp_path / "wrong_graph.jsonl"
    _write_graph(
        wrong_graph,
        fixed_ids_path,
        config=config,
        extractor="qwen2.5-7b-instruct",
    )
    wrong_manifest = _validate_graph(
        wrong_graph,
        selection=fixed_selection,
        selection_path=fixed_ids_path,
        config=config,
        expected_extractor="qwen2.5-7b-instruct",
        expected_namespace=EXPECTED_FIXED_NAMESPACE,
    )[1]
    # Different bytes are required for this negative binding check.
    assert wrong_manifest.output_sha256 == graph_manifest.output_sha256
    wrong_manifest.output_sha256 = stable_hash("not-the-bound-graph")
    with pytest.raises(ValueError, match="graph chain"):
        _bind_gcro_to_graph(
            source,
            wrong_manifest,
            selection_path=fixed_ids_path,
            config_path=CONFIG,
            override_path=None,
        )


def test_direct_gcro_score_chain_binds_question_results_to_self_graph(tmp_path: Path) -> None:
    fixed_ids_path = tmp_path / "gate_hotpotqa.json"
    self_ids_path = tmp_path / "self_extraction_diagnostic.json"
    _write_selection(fixed_ids_path, name="gate_hotpotqa", parent="tune")
    _write_selection(
        self_ids_path,
        name="self_extraction_diagnostic",
        parent="gate_hotpotqa",
    )
    self_config = ExperimentConfig.from_files(CONFIG, OVERRIDE)
    _, self_selection = _validate_selection_pair(
        fixed_ids_path,
        self_ids_path,
        experiment=self_config,
    )
    graph_path = tmp_path / "self_graph.jsonl"
    _write_graph(
        graph_path,
        self_ids_path,
        config=self_config,
        extractor=EXPECTED_MODEL,
    )
    graph_manifest = _validate_graph(
        graph_path,
        selection=self_selection,
        selection_path=self_ids_path,
        config=self_config,
        expected_extractor=EXPECTED_MODEL,
        expected_namespace=EXPECTED_SELF_NAMESPACE,
    )[1]

    question_results_path = tmp_path / "question_results.jsonl"
    question_results_manifest = write_artifact(
        question_results_path,
        [{"question_id": question_id} for question_id in _ids()],
        stage="run_gcro",
        config={"fixture": True},
        input_hashes={
            "graphs": graph_manifest.output_sha256,
            "id_selection": file_sha256(self_ids_path),
        },
        metadata={
            "dataset": "hotpotqa",
            "selection": "self_extraction_diagnostic",
            "model_id": EXPECTED_MODEL,
            "retriever": "bm25",
            "question_ids_hash": stable_hash(_ids()),
        },
    )
    predictions_path = tmp_path / "predictions.jsonl"
    predictions_manifest = write_artifact(
        predictions_path,
        [
            {
                "question_id": question_id,
                "method": "gcro",
                "model_id": EXPECTED_MODEL,
            }
            for question_id in _ids()
        ],
        stage="gcro_predictions",
        config={"fixture": True},
        input_hashes={"question_results": question_results_manifest.output_sha256},
        metadata={
            "dataset": "hotpotqa",
            "selection": "self_extraction_diagnostic",
            "model_id": EXPECTED_MODEL,
            "retriever": "bm25",
            "question_ids_hash": stable_hash(_ids()),
        },
    )
    scores_path = tmp_path / "self_scores.jsonl"
    score_rows = _scores(
        selection="self_extraction_diagnostic",
        method="gcro",
        exact_match=0.5,
        token_f1=0.6,
    )
    for row in score_rows:
        row["generation_source_sha256"] = question_results_manifest.output_sha256
        row["generation_source_stage"] = "run_gcro"
    write_artifact(
        scores_path,
        score_rows,
        stage="evaluate_predictions_question_scores",
        config={"fixture": True},
        input_hashes={
            "predictions": predictions_manifest.output_sha256,
            "selection_ids": file_sha256(self_ids_path),
        },
        metadata={
            "dataset": "hotpotqa",
            "selection": "self_extraction_diagnostic",
            "selection_ids_sha256": stable_hash(_ids()),
            "selection_id_set_sha256": stable_hash(sorted(_ids())),
            "source_prediction_stage": "gcro_predictions",
            "generation_source_sha256": question_results_manifest.output_sha256,
            "generation_source_stage": "run_gcro",
            "models": [EXPECTED_MODEL],
            "retrievers": ["bm25"],
            "methods": ["gcro"],
        },
    )
    source = _validate_score_source(
        scores_path,
        predictions_path,
        selection=self_selection,
        selection_path=self_ids_path,
        method="gcro",
        question_results_path=question_results_path,
    )
    _bind_gcro_to_graph(
        source,
        graph_manifest,
        selection_path=self_ids_path,
        config_path=CONFIG,
        override_path=OVERRIDE,
    )
