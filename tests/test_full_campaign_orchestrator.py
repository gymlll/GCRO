from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

import scripts.run_full_campaign as campaign_module
from gcro.config import ExperimentConfig
from gcro.experiments.gates import frozen_gate_protocol
from gcro.io import (
    SCHEMA_VERSION,
    file_sha256,
    stable_hash,
    write_artifact,
    write_json,
    write_json_artifact,
)
from scripts.run_full_campaign import (
    CAMPAIGN_ROOT,
    DIAGNOSTIC_NAMESPACE,
    FIXED_NOISE_MODEL,
    PHASES,
    SMALL_REFERENCE_MODEL,
    build_campaign,
    campaign_snapshot,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = CAMPAIGN_ROOT / "environment" / "venv" / "bin" / "python"
MINICHECK_PYTHON = Path("/home/gaiyiming/miniconda3/envs/qwen3next/bin/python")
OFFICIAL_CONFIG = CAMPAIGN_ROOT / "environment" / "official-baselines" / "official_adapters.json"
DATASETS = {"hotpotqa", "2wikimultihopqa", "musique"}
SMALL_MODELS = {"llama3-8b-instruct", "qwen2.5-7b-instruct"}


def _campaign(
    *,
    workers: int = 4,
    resume: bool = False,
    router_annotations: Path | None = None,
    kg_annotations: Path | None = None,
    global_reliability_annotations: Path | None = None,
    gate1_expansion_decision: Path | None = None,
    gate2_expansion_decision: Path | None = None,
    gate3_expansion_decision: Path | None = None,
):
    return build_campaign(
        config_path=PROJECT_ROOT / "configs" / "base.yaml",
        matrix_path=PROJECT_ROOT / "configs" / "experiment_matrix.yaml",
        dag_path=PROJECT_ROOT / "configs" / "artifact_dag.yaml",
        python=PYTHON,
        minicheck_python=MINICHECK_PYTHON,
        minicheck_cache=Path("/data/huggingface/hub"),
        official_config=OFFICIAL_CONFIG,
        workers=workers,
        resume=resume,
        router_annotations=router_annotations,
        kg_annotations=kg_annotations,
        global_reliability_annotations=global_reliability_annotations,
        gate1_expansion_decision=gate1_expansion_decision,
        gate2_expansion_decision=gate2_expansion_decision,
        gate3_expansion_decision=gate3_expansion_decision,
    )


def _option_values(argv: list[str], option: str) -> list[str]:
    return [argv[index + 1] for index, value in enumerate(argv[:-1]) if value == option]


def _write_gate3_selection(path: Path, *, name: str, parent: str, size: int) -> list[str]:
    expanded = name == "gate_expanded"
    start = 500 if name == "test" else 0
    indices = [*range(500), *range(1500, 2000)] if expanded else range(start, start + size)
    question_ids = [f"q{index:03d}" for index in indices]
    root_selection = parent == "source"
    if expanded:
        _write_gate3_selection(path.parent / "tune.json", name="tune", parent="source", size=500)
        _write_gate3_selection(path.parent / "test.json", name="test", parent="source", size=1000)
    write_json(
        path,
        {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": "gcro_question_id_selection",
            "dataset": "hotpotqa",
            "name": name,
            "parent": parent,
            "root_split": "gate_dev" if expanded else "test" if name == "test" else "tune",
            "count": size,
            "seed": 42,
            "selection_rule": (
                "tune_plus_unused_source_permutation_slice"
                if expanded
                else "source_order_permutation_slice"
                if root_selection
                else "prefix_of_parent_selection"
            ),
            "source_permutation_slice": [start, start + size] if root_selection else None,
            **({"source_unused_permutation_slice": [1500, 2000]} if expanded else {}),
            "ids_sha256": stable_hash(question_ids),
            "question_ids": question_ids,
        },
    )
    return question_ids


@pytest.mark.parametrize("mutation", ["tune_tail_reordered", "test_overlap", "wrong_unused_slice"])
def test_gate_expansion_keeps_all_tune_ids_and_excludes_held_out_test(
    tmp_path: Path, mutation: str
) -> None:
    campaign, _, selection_path, question_ids, _ = _synthetic_gate3_campaign(
        tmp_path, initial_status="inconclusive"
    )
    payload = campaign_module.read_json(selection_path)
    if mutation == "tune_tail_reordered":
        question_ids[350], question_ids[351] = question_ids[351], question_ids[350]
    elif mutation == "test_overlap":
        question_ids[900] = "q800"
    else:
        payload["source_unused_permutation_slice"] = [500, 1000]
    payload["question_ids"] = question_ids
    payload["ids_sha256"] = stable_hash(question_ids)
    write_json(selection_path, payload)

    with pytest.raises(ValueError, match="Invalid isolated development Gate expansion"):
        campaign_module._validate_gate_selection_contract(campaign, expanded=True)


def _gate3_policy(campaign) -> dict[str, object]:
    return {
        "expansion": dict(campaign.matrix["gate3_large_backbone"]["inconclusive_expansion"]),
        "maximum_expansions": 1,
    }


def _gate3_contexts(*, selection: str, small_model: str = SMALL_REFERENCE_MODEL):
    shared = {
        "dataset": "hotpotqa",
        "selection": selection,
        "retriever": "bm25",
        "method_a": "gcro",
        "method_b": "lightrag_controlled",
    }
    return {
        "primary_controlled_lightrag": {"context": {**shared, "model_id": "qwen2.5-32b-instruct"}},
        "small_backbone_primary_reference": {"context": {**shared, "model_id": small_model}},
    }


def _decision_metadata(*, analysis_phase: str) -> dict[str, object]:
    return {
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
    }


def _synthetic_gate3_campaign(tmp_path: Path, *, initial_status: str):
    campaign = _campaign()
    paths = replace(
        campaign.paths,
        root=tmp_path.resolve(),
        artifacts=(tmp_path / "artifacts").resolve(),
        runs=(tmp_path / "runs").resolve(),
        results=(tmp_path / "results").resolve(),
        audits=(tmp_path / "audits").resolve(),
        evidence=(tmp_path / "evidence").resolve(),
        logs=(tmp_path / "logs").resolve(),
        ledger=(tmp_path / "evidence" / "ledger.jsonl").resolve(),
        environment=(tmp_path / "environment").resolve(),
        tables=(tmp_path / "tables").resolve(),
        figures=(tmp_path / "figures").resolve(),
    )
    campaign.paths = paths
    ids_root = paths.artifacts / "data" / "hotpotqa" / "ids"
    initial_ids_path = ids_root / "gate_hotpotqa.json"
    expanded_ids_path = ids_root / "gate_expanded.json"
    initial_ids = _write_gate3_selection(
        initial_ids_path,
        name="gate_hotpotqa",
        parent="tune",
        size=300,
    )
    expanded_ids = _write_gate3_selection(
        expanded_ids_path,
        name="gate_expanded",
        parent="source_unused_plus_tune",
        size=1000,
    )
    assert expanded_ids[:300] == initial_ids
    experiment = ExperimentConfig.from_files(paths.config, paths.matrix)
    protocol = frozen_gate_protocol(
        experiment,
        "gate3_large_backbone",
        dataset="hotpotqa",
    ).to_dict()
    initial_path = (
        paths.results
        / "gates"
        / "gate3"
        / "hotpotqa"
        / f"decision_small_reference_{SMALL_REFERENCE_MODEL}.json"
    )
    initial_input_hashes = {
        "config": file_sha256(paths.config),
        "matrix_config": file_sha256(paths.matrix),
        "selection_ids": file_sha256(initial_ids_path),
    }
    initial_payload = {
        "gate": "gate3_large_backbone",
        "config_hash": experiment.hash,
        "configuration": {
            "config_sha256": file_sha256(paths.config),
            "matrix_config_sha256": file_sha256(paths.matrix),
        },
        "frozen_protocol": protocol,
        "analysis_phase": "initial_300",
        "gate3_policy": _gate3_policy(campaign),
        "selection": {
            "path": str(initial_ids_path.resolve()),
            "dataset": "hotpotqa",
            "name": "gate_hotpotqa",
            "root_split": "tune",
            "question_count": 300,
            "ordered_question_ids_sha256": stable_hash(initial_ids),
            "question_id_set_sha256": stable_hash(sorted(initial_ids)),
        },
        "decision": {
            "status": initial_status,
            "metadata": _decision_metadata(analysis_phase="initial_300"),
        },
        "inputs": _gate3_contexts(selection="gate_hotpotqa"),
        "input_hashes": initial_input_hashes,
        "interpretation_policy": "frozen_configured_thresholds_v1",
    }
    manifest_config = {
        "config_hash": experiment.hash,
        "gate": "gate3_large_backbone",
        "frozen_protocol": protocol,
        "selection_ids_sha256": stable_hash(initial_ids),
        "selection_id_set_sha256": stable_hash(sorted(initial_ids)),
        "interpretation_policy": "frozen_configured_thresholds_v1",
        "analysis_phase": "initial_300",
    }
    write_json_artifact(
        initial_path,
        initial_payload,
        stage="evaluate_gate_decision",
        config=manifest_config,
        input_hashes=initial_input_hashes,
        metadata={
            "gate": "gate3_large_backbone",
            "dataset": "hotpotqa",
            "selection": "gate_hotpotqa",
            "model_id": "qwen2.5-32b-instruct",
            "retriever": "bm25",
            "methods": protocol["methods"],
            "question_count": 300,
            "question_ids_hash": stable_hash(initial_ids),
            "selection_id_set_sha256": stable_hash(sorted(initial_ids)),
            "analysis_phase": "initial_300",
        },
    )
    campaign.gate_inputs = [
        campaign_module.InputSpec(
            str(initial_path),
            "evaluate_gate_decision",
            bind_to_output=False,
        )
    ]
    return campaign, initial_path, expanded_ids_path, expanded_ids, protocol


def _write_expansion_decision(
    campaign,
    initial_path: Path,
    expanded_ids_path: Path,
    expanded_ids: list[str],
    protocol: dict[str, object],
    *,
    final_status: str = "continue",
    analysis_phase: str = "inconclusive_expansion_1000",
    small_model: str = SMALL_REFERENCE_MODEL,
    initial_sha256: str | None = None,
    required_action: str = "",
) -> Path:
    output = (
        campaign.paths.results
        / "gates"
        / "gate3"
        / "hotpotqa"
        / f"decision_dev1000_small_reference_{SMALL_REFERENCE_MODEL}.json"
    )
    initial_manifest = initial_path.with_suffix(initial_path.suffix + ".manifest.json")
    bound_initial_sha = initial_sha256 or file_sha256(initial_path)
    input_hashes = {
        "config": file_sha256(campaign.paths.config),
        "matrix_config": file_sha256(campaign.paths.matrix),
        "selection_ids": file_sha256(expanded_ids_path),
        "statistics": "a" * 64,
        "statistics_manifest": "b" * 64,
        "small_backbone_statistics": "c" * 64,
        "small_backbone_statistics_manifest": "d" * 64,
        "initial_gate3_decision": bound_initial_sha,
        "initial_gate3_decision_manifest": file_sha256(initial_manifest),
    }
    experiment = ExperimentConfig.from_files(campaign.paths.config, campaign.paths.matrix)
    payload = {
        "gate": "gate3_large_backbone",
        "config_hash": experiment.hash,
        "configuration": {
            "config_sha256": file_sha256(campaign.paths.config),
            "matrix_config_sha256": file_sha256(campaign.paths.matrix),
        },
        "frozen_protocol": protocol,
        "analysis_phase": analysis_phase,
        "gate3_policy": _gate3_policy(campaign),
        "selection": {
            "path": str(expanded_ids_path.resolve()),
            "dataset": "hotpotqa",
            "name": "gate_expanded",
            "root_split": "gate_dev",
            "question_count": 1000,
            "ordered_question_ids_sha256": stable_hash(expanded_ids),
            "question_id_set_sha256": stable_hash(sorted(expanded_ids)),
        },
        "decision": {
            "status": final_status,
            "required_action": required_action,
            "metadata": _decision_metadata(analysis_phase=analysis_phase),
        },
        "inputs": _gate3_contexts(selection="gate_expanded", small_model=small_model),
        "input_artifacts": {
            "initial_gate3_decision": {
                "path": str(initial_path.resolve()),
                "sha256": bound_initial_sha,
                "manifest_path": str(initial_manifest.resolve()),
                "manifest_sha256": file_sha256(initial_manifest),
                "stage": "evaluate_gate_decision",
                "record_count": 1,
            }
        },
        "input_hashes": input_hashes,
        "interpretation_policy": "frozen_configured_thresholds_v1",
    }
    manifest_config = {
        "config_hash": experiment.hash,
        "gate": "gate3_large_backbone",
        "frozen_protocol": protocol,
        "selection_ids_sha256": stable_hash(expanded_ids),
        "selection_id_set_sha256": stable_hash(sorted(expanded_ids)),
        "interpretation_policy": "frozen_configured_thresholds_v1",
        "analysis_phase": analysis_phase,
    }
    write_json_artifact(
        output,
        payload,
        stage="evaluate_gate_decision",
        config=manifest_config,
        input_hashes=input_hashes,
        metadata={
            "gate": "gate3_large_backbone",
            "dataset": "hotpotqa",
            "selection": "gate_expanded",
            "model_id": "qwen2.5-32b-instruct",
            "retriever": "bm25",
            "methods": protocol["methods"],
            "question_count": 1000,
            "question_ids_hash": stable_hash(expanded_ids),
            "selection_id_set_sha256": stable_hash(sorted(expanded_ids)),
            "analysis_phase": analysis_phase,
        },
    )
    campaign.gate3_expansion_decision = campaign_module.InputSpec(
        str(output),
        "evaluate_gate_decision",
        bind_to_output=False,
    )
    return output


def _fixture_artifact_summary(path: Path) -> dict[str, object]:
    manifest = campaign_module.validate_artifact(path)
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    return {
        "path": str(path.resolve()),
        "sha256": file_sha256(path),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": file_sha256(manifest_path),
        "stage": manifest.stage,
        "record_count": manifest.record_count,
        "config_hash": manifest.config_hash,
        "input_hashes": dict(manifest.input_hashes),
        "metadata": dict(manifest.metadata or {}),
    }


def _gate12_fixture_policy(campaign, gate: str) -> dict[str, object]:
    return {
        "initial_selection": "gate_hotpotqa",
        "initial_questions": 300,
        "expansion": dict(campaign.matrix[gate]["inconclusive_expansion"]),
        "maximum_expansions": 1,
    }


def _gate12_fixture_metadata(gate: str, analysis_phase: str) -> dict[str, object]:
    metadata: dict[str, object] = {
        "analysis_phase": analysis_phase,
        "inconclusive_expansion": {
            "selection": "gate_expanded",
            "root_split": "gate_dev",
            "total_questions": 1000,
            "maximum_expansions": 1,
            "allow_interim_method_changes": False,
            "allow_held_out_test_decision": False,
        },
    }
    if gate == "gate2_graph_contribution":
        metadata["primary_comparison"] = ["gcro", "multi_prompt_no_graph"]
    return metadata


def _gate12_fixture_inputs(
    gate: str,
    *,
    selection: str,
    question_ids: list[str],
    protocol: dict[str, object],
    context_model: str | None = None,
) -> dict[str, object]:
    if gate == "gate1_constraint_validity":
        return {}
    shared = {
        "dataset": "hotpotqa",
        "selection": selection,
        "selection_id_set_sha256": stable_hash(sorted(question_ids)),
        "observed_question_id_set_sha256": stable_hash(sorted(question_ids)),
        "model_id": context_model or protocol["model_id"],
        "retriever": protocol["retriever"],
        "n_questions": len(question_ids),
    }
    return {
        "primary_no_graph": {
            "context": {
                **shared,
                "method_a": "gcro",
                "method_b": "multi_prompt_no_graph",
            }
        },
        "secondary_self_consistency": {
            "context": {
                **shared,
                "method_a": "gcro",
                "method_b": "self_consistency",
            }
        },
    }


def _write_gate12_fixture_sources(
    campaign,
    *,
    gate: str,
    selection: str,
    selection_path: Path,
    expanded: bool,
) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    suffix = "expanded" if expanded else "initial"
    root = campaign.paths.artifacts / "gate_handoff_fixtures" / gate / suffix
    if gate == "gate1_constraint_validity":
        examples = root / "examples.jsonl"
        write_artifact(
            examples,
            [{"question_id": "fixture"}],
            stage="prepare_dataset" if expanded else "materialize_selection",
            config={"fixture": f"{gate}:{suffix}:examples"},
            input_hashes={"selection_ids": file_sha256(selection_path)},
        )
        results = root / "question_results.jsonl"
        write_artifact(
            results,
            [{"question_id": "fixture"}],
            stage="run_gcro",
            config={"fixture": f"{gate}:{suffix}:results"},
            input_hashes={"selection_ids": file_sha256(selection_path)},
            metadata={
                "dataset": "hotpotqa",
                "selection": selection,
                "retriever": "bm25",
                "model_id": "llama3-8b-instruct",
            },
        )
        paths = {"examples": examples, "question_results": results}
    else:
        statistics = root / "statistics.json"
        write_json_artifact(
            statistics,
            {"fixture": True},
            stage="run_statistics",
            config={"fixture": f"{gate}:{suffix}:statistics"},
            input_hashes={"selection_ids": file_sha256(selection_path)},
        )
        diversity = root / "diversity.json"
        write_json_artifact(
            diversity,
            {"fixture": True},
            stage="evaluate_candidate_diversity",
            config={"fixture": f"{gate}:{suffix}:diversity"},
            input_hashes={"selection_ids": file_sha256(selection_path)},
        )
        paths = {"statistics": statistics, "diversity": diversity}
    input_hashes: dict[str, str] = {}
    summaries: dict[str, dict[str, object]] = {}
    for name, path in paths.items():
        summary = _fixture_artifact_summary(path)
        input_hashes[name] = str(summary["sha256"])
        input_hashes[f"{name}_manifest"] = str(summary["manifest_sha256"])
        summaries[name] = summary
    return input_hashes, summaries


def _synthetic_gate12_campaign(tmp_path: Path, *, gate: str, initial_status: str):
    campaign = _campaign()
    campaign.paths = replace(
        campaign.paths,
        root=tmp_path.resolve(),
        artifacts=(tmp_path / "artifacts").resolve(),
        runs=(tmp_path / "runs").resolve(),
        results=(tmp_path / "results").resolve(),
        audits=(tmp_path / "audits").resolve(),
        evidence=(tmp_path / "evidence").resolve(),
        logs=(tmp_path / "logs").resolve(),
        ledger=(tmp_path / "evidence" / "ledger.jsonl").resolve(),
        environment=(tmp_path / "environment").resolve(),
        tables=(tmp_path / "tables").resolve(),
        figures=(tmp_path / "figures").resolve(),
    )
    ids_root = campaign.paths.artifacts / "data" / "hotpotqa" / "ids"
    initial_ids_path = ids_root / "gate_hotpotqa.json"
    expanded_ids_path = ids_root / "gate_expanded.json"
    initial_ids = _write_gate3_selection(
        initial_ids_path,
        name="gate_hotpotqa",
        parent="tune",
        size=300,
    )
    expanded_ids = _write_gate3_selection(
        expanded_ids_path,
        name="gate_expanded",
        parent="source_unused_plus_tune",
        size=1000,
    )
    experiment = ExperimentConfig.from_files(campaign.paths.config, campaign.paths.matrix)
    protocol = frozen_gate_protocol(experiment, gate, dataset="hotpotqa").to_dict()
    output = campaign.paths.results / "gates" / {
        "gate1_constraint_validity": "gate1_hotpotqa.json",
        "gate2_graph_contribution": "gate2_hotpotqa.json",
    }[gate]
    source_hashes, source_summaries = _write_gate12_fixture_sources(
        campaign,
        gate=gate,
        selection="gate_hotpotqa",
        selection_path=initial_ids_path,
        expanded=False,
    )
    input_hashes = {
        "config": file_sha256(campaign.paths.config),
        "matrix_config": file_sha256(campaign.paths.matrix),
        "selection_ids": file_sha256(initial_ids_path),
        **source_hashes,
    }
    payload = {
        "gate": gate,
        "config_hash": experiment.hash,
        "configuration": {
            "config_sha256": file_sha256(campaign.paths.config),
            "matrix_config_sha256": file_sha256(campaign.paths.matrix),
        },
        "frozen_protocol": protocol,
        "analysis_phase": "initial_300",
        "inconclusive_expansion_policy": _gate12_fixture_policy(campaign, gate),
        "selection": {
            "path": str(initial_ids_path.resolve()),
            "dataset": "hotpotqa",
            "name": "gate_hotpotqa",
            "root_split": "tune",
            "question_count": 300,
            "ordered_question_ids_sha256": stable_hash(initial_ids),
            "question_id_set_sha256": stable_hash(sorted(initial_ids)),
        },
        "decision": {
            "status": initial_status,
            "metadata": _gate12_fixture_metadata(gate, "initial_300"),
        },
        "inputs": _gate12_fixture_inputs(
            gate,
            selection="gate_hotpotqa",
            question_ids=initial_ids,
            protocol=protocol,
        ),
        "input_artifacts": source_summaries,
        "input_hashes": input_hashes,
        "interpretation_policy": "frozen_configured_thresholds_v1",
    }
    write_json_artifact(
        output,
        payload,
        stage="evaluate_gate_decision",
        config={
            "config_hash": experiment.hash,
            "gate": gate,
            "frozen_protocol": protocol,
            "selection_ids_sha256": stable_hash(initial_ids),
            "selection_id_set_sha256": stable_hash(sorted(initial_ids)),
            "interpretation_policy": "frozen_configured_thresholds_v1",
            "analysis_phase": "initial_300",
        },
        input_hashes=input_hashes,
        metadata={
            "gate": gate,
            "dataset": "hotpotqa",
            "selection": "gate_hotpotqa",
            "model_id": protocol["model_id"],
            "retriever": "bm25",
            "methods": protocol["methods"],
            "question_count": 300,
            "question_ids_hash": stable_hash(initial_ids),
            "selection_id_set_sha256": stable_hash(sorted(initial_ids)),
            "analysis_phase": "initial_300",
        },
    )
    campaign.gate_inputs = [
        campaign_module.InputSpec(
            str(output),
            "evaluate_gate_decision",
            bind_to_output=False,
        )
    ]
    return campaign, output, expanded_ids_path, expanded_ids, protocol


def _write_gate12_expansion_decision(
    campaign,
    initial_path: Path,
    expanded_ids_path: Path,
    expanded_ids: list[str],
    protocol: dict[str, object],
    *,
    gate: str,
    final_status: str = "continue",
    required_action: str = "",
    initial_sha256: str | None = None,
    context_model: str | None = None,
) -> Path:
    cli_name = {
        "gate1_constraint_validity": "gate1",
        "gate2_graph_contribution": "gate2",
    }[gate]
    output = campaign.paths.results / "gates" / f"{cli_name}_hotpotqa_dev1000.json"
    source_hashes, source_summaries = _write_gate12_fixture_sources(
        campaign,
        gate=gate,
        selection="gate_expanded",
        selection_path=expanded_ids_path,
        expanded=True,
    )
    initial_summary = _fixture_artifact_summary(initial_path)
    initial_key = f"initial_{cli_name}_decision"
    input_hashes = {
        "config": file_sha256(campaign.paths.config),
        "matrix_config": file_sha256(campaign.paths.matrix),
        "selection_ids": file_sha256(expanded_ids_path),
        **source_hashes,
        initial_key: initial_sha256 or file_sha256(initial_path),
        f"{initial_key}_manifest": str(initial_summary["manifest_sha256"]),
    }
    experiment = ExperimentConfig.from_files(campaign.paths.config, campaign.paths.matrix)
    payload = {
        "gate": gate,
        "config_hash": experiment.hash,
        "configuration": {
            "config_sha256": file_sha256(campaign.paths.config),
            "matrix_config_sha256": file_sha256(campaign.paths.matrix),
        },
        "frozen_protocol": protocol,
        "analysis_phase": "inconclusive_expansion_1000",
        "inconclusive_expansion_policy": _gate12_fixture_policy(campaign, gate),
        "selection": {
            "path": str(expanded_ids_path.resolve()),
            "dataset": "hotpotqa",
            "name": "gate_expanded",
            "root_split": "gate_dev",
            "question_count": 1000,
            "ordered_question_ids_sha256": stable_hash(expanded_ids),
            "question_id_set_sha256": stable_hash(sorted(expanded_ids)),
        },
        "decision": {
            "status": final_status,
            "required_action": required_action,
            "metadata": _gate12_fixture_metadata(gate, "inconclusive_expansion_1000"),
        },
        "inputs": _gate12_fixture_inputs(
            gate,
            selection="gate_expanded",
            question_ids=expanded_ids,
            protocol=protocol,
            context_model=context_model,
        ),
        "input_artifacts": {**source_summaries, initial_key: initial_summary},
        "input_hashes": input_hashes,
        "interpretation_policy": "frozen_configured_thresholds_v1",
    }
    write_json_artifact(
        output,
        payload,
        stage="evaluate_gate_decision",
        config={
            "config_hash": experiment.hash,
            "gate": gate,
            "frozen_protocol": protocol,
            "selection_ids_sha256": stable_hash(expanded_ids),
            "selection_id_set_sha256": stable_hash(sorted(expanded_ids)),
            "interpretation_policy": "frozen_configured_thresholds_v1",
            "analysis_phase": "inconclusive_expansion_1000",
        },
        input_hashes=input_hashes,
        metadata={
            "gate": gate,
            "dataset": "hotpotqa",
            "selection": "gate_expanded",
            "model_id": protocol["model_id"],
            "retriever": "bm25",
            "methods": protocol["methods"],
            "question_count": 1000,
            "question_ids_hash": stable_hash(expanded_ids),
            "selection_id_set_sha256": stable_hash(sorted(expanded_ids)),
            "analysis_phase": "inconclusive_expansion_1000",
        },
    )
    spec = campaign_module.InputSpec(
        str(output),
        "evaluate_gate_decision",
        bind_to_output=False,
    )
    if gate == "gate1_constraint_validity":
        campaign.gate1_expansion_decision = spec
    else:
        campaign.gate2_expansion_decision = spec
    return output


def test_full_plan_covers_every_p0_p1_matrix_block() -> None:
    campaign = _campaign()
    expected = {
        name
        for name, block in campaign.matrix.items()
        if isinstance(block, dict) and block.get("priority") in {"P0", "P1"}
    }

    assert set(campaign.coverage["matrix_blocks"]) == expected
    assert all(campaign.coverage["matrix_blocks"][name] for name in expected)
    assert campaign.coverage["fixed_main_noise_backbone"] == FIXED_NOISE_MODEL
    assert campaign.coverage["gate3_small_reference"] == SMALL_REFERENCE_MODEL
    assert campaign.coverage["optional_full_32b"]["included"] is True
    assert campaign.coverage["gate3_conditional_diagnostic"] == {
        "selection": "self_extraction_diagnostic",
        "extractor": "qwen2.5-32b-instruct",
        "trigger": "effective-final gate3 decision.status == diagnose",
        "effective_decision": "initial_300",
        "diagnostic_question_scope": "frozen_gate_hotpotqa_300",
        "config_override": str(PROJECT_ROOT / "configs" / "self_extraction_32b.override.yaml"),
        "methods": ["lightrag_controlled", "multi_prompt_no_graph", "gcro"],
        "no_untriggered_model_calls": True,
    }
    assert campaign.coverage["paired_statistics_metrics"] == {
        family: ["exact_match", "token_f1"]
        for family in (
            "primary_qa",
            "prompt_baselines",
            "retrieval_robustness",
            "stronger_backbone",
            "stronger_backbone_full_optional",
        )
    }
    assert len({task.task_id for task in campaign.tasks}) == len(campaign.tasks)


def test_plan_shape_is_frozen_and_all_outputs_have_one_owner() -> None:
    campaign = _campaign()
    snapshot = campaign_snapshot(campaign, phase="all", dry_run=True, inspect_state=False)

    assert snapshot["task_counts"] == {
        "total": 561,
        "automatic": 556,
        "human_blocked": 5,
        "conditional": 14,
        "by_phase": {"D": 89, "E": 240, "F": 232},
    }
    assert Counter(task.phase for task in campaign.tasks) == {
        "D": 89,
        "E": 240,
        "F": 232,
    }
    outputs = [output.resolved for task in campaign.tasks for output in task.outputs]
    assert len(outputs) == len(set(outputs))
    assert all(path.is_relative_to(CAMPAIGN_ROOT) for path in outputs)
    assert all(task.outputs for task in campaign.tasks)
    assert tuple(PHASES) == ("D", "E", "F")


def test_every_formal_family_has_paired_em_f1_holm_statistics_and_tables() -> None:
    campaign = _campaign()
    statistics = [task for task in campaign.tasks if task.category == "statistics"]
    expected_families = {
        "primary_qa",
        "prompt_baselines",
        "stronger_backbone",
        "stronger_backbone_full_optional",
        "retrieval_robustness",
    }

    assert len(statistics) == 2 * len(expected_families)
    assert Counter(
        (task.context["matrix_family"], task.context["metric"]) for task in statistics
    ) == Counter(
        (family, metric) for family in expected_families for metric in ("exact_match", "token_f1")
    )
    for task in statistics:
        assert _option_values(task.argv, "--metric") == [task.context["metric"]]
        assert task.context["paired_unit"] == "question_id"
        assert task.context["multiple_testing_correction"] == "holm_bonferroni"
        assert task.outputs[0].path.endswith(f".{task.context['metric']}.json")

    stronger = [task for task in statistics if task.context["matrix_family"] == "stronger_backbone"]
    assert all(
        _option_values(task.argv, "--comparison-family") == ["stronger_backbone"]
        for task in stronger
    )
    formal_costs = [task for task in campaign.tasks if task.category == "formal_cost_evaluation"]
    assert "stronger_backbone" in {task.context["comparison_family"] for task in formal_costs}
    assert "gate3_large_backbone" not in {
        task.context["comparison_family"] for task in formal_costs
    }
    statistics_tables = [
        task
        for task in campaign.tasks
        if task.category == "table_export" and task.context.get("kind") == "statistics"
    ]
    assert len(statistics_tables) == 2 * len(expected_families)
    assert all(
        task.context["source"].endswith((".exact_match.json", ".token_f1.json"))
        for task in statistics_tables
    )


def test_task_dag_rejects_each_output_stage_not_declared_by_its_dag_node() -> None:
    campaign = _campaign()
    target_index = next(
        index
        for index, task in enumerate(campaign.tasks)
        if len(task.outputs) > 1 and task.dag_stage
    )
    target = campaign.tasks[target_index]
    poisoned_outputs = [*target.outputs]
    poisoned_outputs[-1] = replace(poisoned_outputs[-1], stage="undeclared_fixture_stage")
    poisoned_tasks = [*campaign.tasks]
    poisoned_tasks[target_index] = replace(target, outputs=poisoned_outputs)

    with pytest.raises(ValueError, match="outputs stages not declared"):
        campaign_module._validate_task_dag(poisoned_tasks, campaign.dag)

    assert "merge_qa_question_scores" in campaign.dag["stages"]["qa_evaluation"]["artifact_stages"]
    assert (
        "build_weight_sensitivity_analysis"
        in campaign.dag["stages"]["scorer_analysis"]["artifact_stages"]
    )


def test_every_automatic_command_uses_argv_evidence_wrapper() -> None:
    campaign = _campaign(workers=9)
    snapshot = campaign_snapshot(campaign, phase="all", dry_run=True, inspect_state=False)

    assert snapshot["subprocess_protocol"] == "argv_list_shell_false_via_run_with_evidence"
    for command in snapshot["commands"]:
        assert "--limit" not in command["argv"]
        if command["execution_policy"] != "automatic":
            continue
        wrapped = command["wrapped_argv"]
        assert wrapped[0] == str(PYTHON)
        assert wrapped[1] == str(PROJECT_ROOT / "scripts" / "run_with_evidence.py")
        assert wrapped[wrapped.index("--") + 1 :] == command["argv"]
        assert "--ledger" in wrapped
        assert "--log-dir" in wrapped
        assert command["argv"]
        assert not any(
            marker in argument
            for argument in command["argv"]
            for marker in ("&&", ";", "|", "`", "$(")
        )

    worker_categories = {
        "retrieval_bm25",
        "retrieval_bge_rerank",
        "graph_extraction",
        "candidates_graph",
        "candidates_no_graph",
        "candidates_graph_no_path",
        "regeneration_standard_graph",
        "regeneration_no_path_information_graph_no_path",
        "gcro",
        "baselines_formal_ordinary",
        "baselines_fresh_graph_score",
        "baselines_formal_diversity_all_methods",
        "baselines_conditional",
        "graph_noise_deletion",
        "graph_noise_injection",
    }
    for command in snapshot["commands"]:
        if command["category"] in worker_categories:
            expected = "1" if command["category"] == "retrieval_bm25" else "9"
            assert command["argv"][command["argv"].index("--workers") + 1] == expected


def test_artifact_dependencies_are_topological_and_complete() -> None:
    campaign = _campaign()
    owners = {output.resolved: task.task_id for task in campaign.tasks for output in task.outputs}
    indices = {task.task_id: index for index, task in enumerate(campaign.tasks)}
    ancestors: dict[str, set[str]] = {}
    for task in campaign.tasks:
        assert all(indices[dependency] < indices[task.task_id] for dependency in task.dependencies)
        inherited = set(task.dependencies)
        for dependency in task.dependencies:
            inherited.update(ancestors[dependency])
        ancestors[task.task_id] = inherited
        for required in task.required_inputs:
            owner = owners.get(required.resolved)
            if owner is not None:
                assert owner in inherited, (task.task_id, owner, required.path)


def test_primary_costs_split_ordinary_gcro_and_fresh_graph_score() -> None:
    campaign = _campaign()
    primary = [task for task in campaign.tasks if task.context.get("family") == "primary_qa"]
    ordinary = [task for task in primary if task.category == "baselines_formal_ordinary"]
    fresh = [task for task in primary if task.category == "baselines_fresh_graph_score"]

    assert len(ordinary) == 6
    assert len(fresh) == 6
    for task in ordinary:
        methods = _option_values(task.argv, "--method")
        assert "gcro" not in methods
        assert "graph_score_no_filter" not in methods
        assert set(methods) == {
            "base_llm",
            "naive_rag",
            "cot_rag",
            "self_consistency",
            "graphrag_adapted",
            "graphrag_controlled",
            "lightrag_adapted",
            "lightrag_controlled",
            "multi_prompt_no_graph",
        }
        assert _option_values(task.argv, "--official-adapter-config") == [str(OFFICIAL_CONFIG)]
    for task in fresh:
        assert _option_values(task.argv, "--method") == ["graph_score_no_filter"]
        assert _option_values(task.argv, "--gcro-executor-factory") == [
            "gcro.baselines.artifact_executor:artifact_executor_from_env"
        ]

    composed = [task for task in campaign.tasks if task.category == "cost_composition"]
    assert len(composed) == 30
    assert {task.context["method"] for task in composed} == {
        "gcro",
        "graph_score_no_filter",
    }
    assert all("selection=" in " ".join(task.argv) for task in composed)
    assert all(
        ("regeneration=" in " ".join(task.argv)) == (task.context["method"] == "gcro")
        for task in composed
    )


def test_prompt_diversity_reuses_disjoint_candidates_without_expensive_reruns() -> None:
    campaign = _campaign()
    duplicate_runs = [
        task for task in campaign.tasks if task.category == "baselines_formal_diversity_all_methods"
    ]
    expected_methods = campaign.matrix["prompt_baselines"]["methods"]

    assert duplicate_runs == []
    ordinary = [
        task
        for task in campaign.tasks
        if task.category == "baselines_formal_ordinary"
        and task.context.get("family") == "prompt_baselines"
    ]
    assert len(ordinary) == 3
    assert all(
        _option_values(task.argv, "--method")
        == [
            method for method in expected_methods if method not in {"gcro", "graph_score_no_filter"}
        ]
        for task in ordinary
    )
    evaluations = [task for task in campaign.tasks if task.category == "candidate_diversity"]
    assert len(evaluations) == 3
    assert all(
        _option_values(task.argv, "--comparison-family") == ["prompt_baselines"]
        for task in evaluations
    )
    assert all(len(_option_values(task.argv, "--candidates")) == 3 for task in evaluations)
    assert all(task.context["duplicate_model_calls"] is False for task in evaluations)
    assert all(
        {spec.stage for spec in task.required_inputs}
        >= {
            "run_baselines_candidates",
            "generate_candidates",
        }
        for task in evaluations
    )
    assert all(
        _option_values(task.argv, "--candidates")[2].endswith(
            "/graph/llama3-8b-instruct/bm25/"
            + task.context["dataset"]
            + "/prompt_baselines_shared/candidates.jsonl"
        )
        for task in evaluations
    )


def test_reliability_has_all_methods_four_points_and_batched_minicheck() -> None:
    campaign = _campaign()
    prepared = [task for task in campaign.tasks if task.category == "prepare_reliability_inputs"]
    standard = [task for task in campaign.tasks if task.category == "minicheck_standard"]
    merges = [task for task in campaign.tasks if task.category == "reliability_merge"]
    automatic_evaluations = [
        task for task in campaign.tasks if task.category == "reliability_evaluation"
    ]

    assert len(prepared) == 18
    assert Counter(task.context["source_kind"] for task in prepared) == {
        "baseline_results": 12,
        "gcro_question_results": 6,
    }
    assert len(standard) == 36
    assert Counter(task.context["report_point"] for task in standard) == {
        "baseline_final": 12,
        "gcro_pre_filter": 6,
        "gcro_final_non_fallback": 6,
        "gcro_final_all": 6,
        "gcro_fallback": 6,
    }
    for task in standard:
        assert _option_values(task.argv, "--batch-size") == ["16"]
        assert _option_values(task.argv, "--observation-batch-size") == ["128"]
        assert task.environment["CUDA_VISIBLE_DEVICES"] == "4"
        assert task.environment["HF_HUB_OFFLINE"] == "1"
        assert str(PROJECT_ROOT / "src") in task.environment["PYTHONPATH"]
        assert str(CAMPAIGN_ROOT / "environment" / "venv" / "lib") in task.environment["PYTHONPATH"]
    assert len(merges) == 6
    assert len(automatic_evaluations) == 6
    assert all(len(_option_values(task.argv, "--input")) == 5 for task in merges)
    assert all(len(task.conditional_args) == 1 for task in merges)
    for task in merges:
        fallback_source = Path(task.conditional_args[0].source).resolve()
        assert any(
            value.resolved == fallback_source
            and value.stage == "prepare_reliability_inputs"
            and value.bind_to_output is False
            for value in task.required_inputs
        )

    global_packets = [
        task for task in campaign.tasks if task.category == "global_reliability_blind_packet"
    ]
    assert len(global_packets) == 1
    assert not [task for task in campaign.tasks if task.category == "reliability_blind_packet"]
    global_packet = global_packets[0]
    assert global_packet.dag_stage == "global_reliability_audit"
    assert len(_option_values(global_packet.argv, "--external-scores")) == 6
    assert len(_option_values(global_packet.argv, "--audit-selection-ids")) == 3
    assert len(global_packet.dependencies) == 6
    assert set(global_packet.dependencies) == {task.task_id for task in merges}
    assert {output.stage for output in global_packet.outputs} == {
        "export_global_reliability_audit_packet",
        "export_global_reliability_audit_key",
    }
    assert global_packet.context["sample_size_total"] == 100
    assert global_packet.context["audit_report_points"] == [
        "baseline_final",
        "gcro_pre_filter",
    ]

    graph_score_preparations = [task for task in prepared if "baseline_graph_score" in task.task_id]
    assert len(graph_score_preparations) == 6
    assert all(
        "fresh_graph_score" in _option_values(task.argv, "--input")[0]
        for task in graph_score_preparations
    )


def test_conditional_reliability_source_rejects_partial_artifact_pair(tmp_path: Path) -> None:
    campaign = _campaign()
    merge = next(task for task in campaign.tasks if task.category == "reliability_merge")
    partial = tmp_path / "fallback.jsonl"
    write_json(partial, {"fixture": True})
    task = replace(
        merge,
        conditional_args=[
            campaign_module.ConditionalArg(
                source=str(partial),
                argv=("--input", str(tmp_path / "fallback.responses.jsonl")),
            )
        ],
    )

    with pytest.raises(ValueError, match="partial artifact pair"):
        campaign_module._effective_argv(task)
    with pytest.raises(ValueError, match="partial artifact pair"):
        campaign_module._effective_inputs(task)


@pytest.mark.parametrize("has_fallback", [False, True])
def test_reliability_merge_binds_only_materialized_response_inputs(
    tmp_path: Path,
    has_fallback: bool,
) -> None:
    primary_response = tmp_path / "primary.responses.jsonl"
    write_artifact(
        primary_response,
        [{"observation_id": "primary"}],
        stage="run_reliability_response_level",
        config={"fixture": "primary"},
        input_hashes={},
    )
    fallback_source = tmp_path / "fallback.jsonl"
    write_artifact(
        fallback_source,
        ([{"question_id": "q1"}] if has_fallback else []),
        stage="prepare_reliability_inputs",
        config={"fixture": "condition"},
        input_hashes={},
    )
    fallback_response = tmp_path / "fallback.responses.jsonl"
    if has_fallback:
        write_artifact(
            fallback_response,
            [{"observation_id": "fallback"}],
            stage="run_reliability_response_level",
            config={"fixture": "fallback"},
            input_hashes={},
        )
    combined = tmp_path / "combined.responses.jsonl"
    bound_hashes = {"primary": file_sha256(primary_response)}
    if has_fallback:
        bound_hashes["fallback"] = file_sha256(fallback_response)
    write_artifact(
        combined,
        [{"observation_id": "combined"}],
        stage="merge_reliability_response_points",
        config={"fixture": "combined"},
        input_hashes=bound_hashes,
    )
    task = campaign_module.CampaignTask(
        task_id="fixture_reliability_merge",
        phase="F",
        dag_stage=None,
        category="fixture",
        argv=["python", "merge.py", "--input", str(primary_response)],
        outputs=[campaign_module.OutputSpec(str(combined), "merge_reliability_response_points")],
        required_inputs=[
            campaign_module.InputSpec(str(primary_response), "run_reliability_response_level"),
            campaign_module.InputSpec(
                str(fallback_source),
                "prepare_reliability_inputs",
                bind_to_output=False,
            ),
        ],
        conditional_args=[
            campaign_module.ConditionalArg(
                source=str(fallback_source),
                argv=("--input", str(fallback_response)),
            )
        ],
    )

    effective_inputs = campaign_module._effective_inputs(task)
    assert [value.resolved for value in effective_inputs] == [
        primary_response.resolve(),
        fallback_source.resolve(),
        *([fallback_response.resolve()] if has_fallback else []),
    ]
    assert file_sha256(fallback_source) not in bound_hashes.values()
    campaign_module._validate_completed_task(task)


def test_completed_output_cannot_be_reused_after_required_upstream_disappears(
    tmp_path: Path,
) -> None:
    upstream = tmp_path / "upstream.json"
    upstream_manifest_path = upstream.with_suffix(".json.manifest.json")
    write_json_artifact(
        upstream,
        {"value": 1},
        stage="fixture_upstream",
        config={"fixture": "upstream"},
        input_hashes={},
    )
    downstream = tmp_path / "downstream.json"
    write_json_artifact(
        downstream,
        {"value": 2},
        stage="fixture_downstream",
        config={"fixture": "downstream"},
        input_hashes={"upstream": file_sha256(upstream)},
    )
    task = campaign_module.CampaignTask(
        task_id="fixture_completed_reuse",
        phase="F",
        dag_stage=None,
        category="fixture",
        argv=["python", "fixture.py"],
        outputs=[campaign_module.OutputSpec(str(downstream), "fixture_downstream")],
        required_inputs=[campaign_module.InputSpec(str(upstream), "fixture_upstream")],
    )
    campaign_module._validate_completed_task(task)
    upstream.unlink()
    upstream_manifest_path.unlink()

    with pytest.raises(FileNotFoundError):
        campaign_module._validate_completed_task(task)


def test_human_blocked_tasks_never_reuse_stale_outputs_without_current_annotations(
    tmp_path: Path,
) -> None:
    campaign = _campaign()
    categories = {
        "router_human_evaluation",
        "kg_quality_human_evaluation",
        "global_reliability_human_evaluation",
    }
    blocked = [task for task in campaign.tasks if task.category in categories]
    assert {task.category for task in blocked} == categories
    for task in blocked:
        stale = tmp_path / f"{task.category}.json"
        write_json(stale, {"stale_human_output": True})
        fixture = replace(
            task,
            outputs=[campaign_module.OutputSpec(str(stale))],
            required_inputs=[],
        )
        assert campaign_module.observe_task(campaign, fixture) == "human_labels_required"


def test_noise_is_fixed_llama_bidirectional_complete_grid() -> None:
    campaign = _campaign()
    noise = [
        task
        for task in campaign.tasks
        if task.category in {"graph_noise_deletion", "graph_noise_injection"}
    ]

    assert len(noise) == 6
    assert {task.context["dataset"] for task in noise} == DATASETS
    assert {task.context["model"] for task in noise} == {FIXED_NOISE_MODEL}
    assert {task.context["kind"] for task in noise} == {"deletion", "injection"}
    assert all(task.context["rates"] == [0.0, 0.1, 0.2, 0.3] for task in noise)
    assert all(len(task.outputs) == 16 for task in noise)
    assert all(len(task.checkpoint_roots) == 8 for task in noise)
    assert len([task for task in campaign.tasks if task.category == "minicheck_graph_noise"]) == 24


def test_optional_32b_and_bge_e2_are_explicit_all_or_nothing() -> None:
    campaign = _campaign()
    optional = [
        task
        for task in campaign.tasks
        if "stronger_backbone_full_optional" in task.experiment_blocks and task.category == "gcro"
    ]
    assert len(optional) == 3
    assert {task.context["dataset"] for task in optional} == DATASETS
    assert {task.context["model"] for task in optional} == {"qwen2.5-32b-instruct"}
    assert {task.context["selection"] for task in optional} == {"test"}

    bge = [task for task in campaign.tasks if task.category == "retrieval_bge_rerank"]
    assert len(bge) == 3
    assert {task.context["dataset"] for task in bge} == DATASETS
    assert all(len(task.outputs) == 2 for task in bge)
    e2 = [task for task in campaign.tasks if task.category == "e2_evaluation"]
    assert len(e2) == 6
    assert {(task.context["dataset"], task.context["model"]) for task in e2} == {
        (dataset, model) for dataset in DATASETS for model in SMALL_MODELS
    }
    e2_merges = [task for task in campaign.tasks if task.category == "e2_feature_merge"]
    assert len(e2_merges) == 6
    assert all(task.context["retrievers"] == ["bm25", "bge_rerank"] for task in e2_merges)
    assert all(task.context["all_or_nothing"] is True for task in e2_merges)


def test_bge_formal_cost_charges_retrieval_to_every_ordinary_method() -> None:
    campaign = _campaign()
    composed = [
        task for task in campaign.tasks if task.category == "cost_composition_baseline_retrieval"
    ]
    assert len(composed) == 6
    assert {(task.context["dataset"], task.context["model"]) for task in composed} == {
        (dataset, model) for dataset in DATASETS for model in SMALL_MODELS
    }
    for task in composed:
        assert task.context["retriever"] == "bge_rerank"
        assert task.context["retrieval_cost_policy"] == "charge_once_per_method_replicate"
        assert _option_values(task.argv, "--method") == [
            "naive_rag",
            "lightrag_controlled",
        ]
        assert len(_option_values(task.argv, "--retrieval-usage")) == 1
        assert {value.stage for value in task.required_inputs} >= {
            "run_baselines",
            "run_baselines_usage_ledger",
            "retrieval_bge_rerank_usage",
        }

    formal = next(
        task
        for task in campaign.tasks
        if task.category == "formal_cost_evaluation"
        and task.context["comparison_family"] == "retrieval_robustness"
    )
    ledgers = _option_values(formal.argv, "--usage")
    assert len(ledgers) == 12
    assert len([path for path in ledgers if "/ordinary_baselines/" in path]) == 6
    assert not any("/runs/formal/retrieval_robustness/formal_ordinary/" in path for path in ledgers)
    assert formal.context["expected_contexts"] == 18


def test_weight_sensitivity_index_is_manifest_backed_to_weights_and_config() -> None:
    campaign = _campaign()
    task = next(task for task in campaign.tasks if task.category == "generate_weight_sensitivity")
    index = next(output for output in task.outputs if output.path.endswith("/index.json"))

    assert index.stage == "generate_weight_sensitivity_index"
    assert {value.stage for value in task.required_inputs} >= {"scorer_weights", None}
    assert (
        "generate_weight_sensitivity_index"
        in campaign.dag["stages"]["scorer_tuning"]["artifact_stages"]
    )


def test_gate3_diagnostic_is_qwen_reference_conditioned_and_isolated() -> None:
    campaign = _campaign()
    gate_paths = [Path(spec.path) for spec in campaign.gate_inputs]
    gate3_paths = [path for path in gate_paths if path.parent.parent.name == "gate3"]

    expected_gate3 = len(campaign.matrix["gate3_large_backbone"]["datasets"])
    assert len(gate_paths) == 2 + expected_gate3
    assert len(gate3_paths) == expected_gate3
    assert all(SMALL_REFERENCE_MODEL in path.name for path in gate3_paths)
    diagnostic = [
        task
        for task in campaign.tasks
        if task.condition and task.context.get("selection") == "self_extraction_diagnostic"
    ]
    assert diagnostic
    assert {task.context["dataset"] for task in diagnostic} == {"hotpotqa"}
    assert all(task.condition["kind"] == "gate_status" for task in diagnostic)
    assert all(task.condition["status"] == "diagnose" for task in diagnostic)
    assert all(task.context["model"] == "qwen2.5-32b-instruct" for task in diagnostic)
    graph_tasks = [task for task in diagnostic if task.category == "graph_extraction"]
    assert len(graph_tasks) == 1
    assert all(task.context["kg_cache_namespace"] == DIAGNOSTIC_NAMESPACE for task in graph_tasks)
    assert all("--config-override" in task.argv for task in graph_tasks)
    effect_tasks = [
        task for task in diagnostic if task.category == "gate3_self_extraction_effect_evaluation"
    ]
    assert len(effect_tasks) == 1
    effect = effect_tasks[0]
    assert effect.phase == "F"
    assert effect.dag_stage == "self_extraction_diagnostic_evaluation"
    assert [output.stage for output in effect.outputs] == [
        "evaluate_self_extraction_diagnostic",
        "evaluate_self_extraction_diagnostic_question_effects",
    ]
    assert len(_option_values(effect.argv, "--fixed-scores")) == 1
    assert len(_option_values(effect.argv, "--self-scores")) == 1
    assert len(_option_values(effect.argv, "--fixed-control-scores")) == 1
    assert len(_option_values(effect.argv, "--self-control-scores")) == 1
    assert {value.stage for value in effect.required_inputs} >= {
        "evaluate_gate_decision",
        "evaluate_predictions_question_scores",
        "run_baselines",
        "extract_kg",
        "gcro_predictions",
        "run_gcro",
    }


def test_gate_handoff_paths_expand_from_the_matrix_gate3_scope() -> None:
    campaign = _campaign()
    matrix = {
        **campaign.matrix,
        "gate3_large_backbone": {
            **campaign.matrix["gate3_large_backbone"],
            "datasets": ["hotpotqa", "musique"],
        },
    }

    inputs = campaign_module._gate_inputs(campaign.paths, matrix)
    gate3 = [spec for spec in inputs if Path(spec.path).parent.parent.name == "gate3"]
    assert len(inputs) == 4
    assert {Path(spec.path).parent.name for spec in gate3} == {"hotpotqa", "musique"}


@pytest.mark.parametrize(
    ("gate", "cli_name"),
    [
        ("gate1_constraint_validity", "gate1"),
        ("gate2_graph_contribution", "gate2"),
    ],
)
def test_gate12_non_inconclusive_is_final_and_rejects_unsolicited_expansion(
    tmp_path: Path,
    gate: str,
    cli_name: str,
) -> None:
    campaign, initial, expanded_ids_path, expanded_ids, protocol = _synthetic_gate12_campaign(
        tmp_path / cli_name,
        gate=gate,
        initial_status="continue",
    )
    statuses = {f"{gate}:hotpotqa": "continue"}
    handoff = campaign_module._validate_gate12_handoff(campaign, statuses, gate=gate)
    assert handoff["initial_status"] == "continue"
    assert handoff["final_status"] == "continue"
    assert handoff["expansion_count"] == 0
    assert handoff["second_expansion_allowed"] is False

    _write_gate12_expansion_decision(
        campaign,
        initial,
        expanded_ids_path,
        expanded_ids,
        protocol,
        gate=gate,
    )
    with pytest.raises(ValueError, match="forbidden unless initial"):
        campaign_module._validate_gate12_handoff(campaign, statuses, gate=gate)


@pytest.mark.parametrize(
    ("gate", "cli_name", "final_status"),
    [
        ("gate1_constraint_validity", "gate1", "pivot"),
        ("gate2_graph_contribution", "gate2", "continue"),
    ],
)
def test_gate12_inconclusive_requires_one_sha_bound_dev1000_final_decision(
    tmp_path: Path,
    gate: str,
    cli_name: str,
    final_status: str,
) -> None:
    campaign, initial, expanded_ids_path, expanded_ids, protocol = _synthetic_gate12_campaign(
        tmp_path / cli_name,
        gate=gate,
        initial_status="inconclusive",
    )
    statuses = {f"{gate}:hotpotqa": "inconclusive"}
    with pytest.raises(ValueError, match=rf"--{cli_name}-expansion-decision"):
        campaign_module._validate_gate12_handoff(campaign, statuses, gate=gate)

    expansion = _write_gate12_expansion_decision(
        campaign,
        initial,
        expanded_ids_path,
        expanded_ids,
        protocol,
        gate=gate,
        final_status=final_status,
    )
    handoff = campaign_module._validate_gate12_handoff(campaign, statuses, gate=gate)
    assert handoff["initial_status"] == "inconclusive"
    assert handoff["final_status"] == final_status
    assert handoff["expansion_count"] == 1
    assert handoff["maximum_expansions"] == 1
    assert handoff["expansion_decision"]["path"] == str(expansion.resolve())
    assert handoff["expansion_decision"][
        f"initial_{cli_name}_decision_sha256"
    ] == file_sha256(initial)


@pytest.mark.parametrize(
    ("gate", "cli_name"),
    [
        ("gate1_constraint_validity", "gate1"),
        ("gate2_graph_contribution", "gate2"),
    ],
)
def test_gate12_expansion_rejects_tampered_initial_binding_and_stops_second_inconclusive(
    tmp_path: Path,
    gate: str,
    cli_name: str,
) -> None:
    statuses = {f"{gate}:hotpotqa": "inconclusive"}
    campaign, initial, expanded_ids_path, expanded_ids, protocol = _synthetic_gate12_campaign(
        tmp_path / f"{cli_name}_tampered",
        gate=gate,
        initial_status="inconclusive",
    )
    _write_gate12_expansion_decision(
        campaign,
        initial,
        expanded_ids_path,
        expanded_ids,
        protocol,
        gate=gate,
        initial_sha256="f" * 64,
    )
    with pytest.raises(ValueError, match="SHA-bound"):
        campaign_module._validate_gate12_handoff(campaign, statuses, gate=gate)

    campaign, initial, expanded_ids_path, expanded_ids, protocol = _synthetic_gate12_campaign(
        tmp_path / f"{cli_name}_stopped",
        gate=gate,
        initial_status="inconclusive",
    )
    _write_gate12_expansion_decision(
        campaign,
        initial,
        expanded_ids_path,
        expanded_ids,
        protocol,
        gate=gate,
        final_status="inconclusive",
        required_action="Stop the Gate analysis and do not expand again.",
    )
    handoff = campaign_module._validate_gate12_handoff(campaign, statuses, gate=gate)
    assert handoff["final_status"] == "inconclusive"
    assert handoff["expansion_count"] == 1
    assert handoff["second_expansion_allowed"] is False


def test_gate12_expansion_rejects_bad_prefix_context_and_diagnose_status(tmp_path: Path) -> None:
    gate = "gate1_constraint_validity"
    campaign, initial, expanded_ids_path, expanded_ids, protocol = _synthetic_gate12_campaign(
        tmp_path / "bad_prefix",
        gate=gate,
        initial_status="inconclusive",
    )
    expanded_ids[0] = "not-the-initial-prefix"
    write_json(
        expanded_ids_path,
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
            "ids_sha256": stable_hash(expanded_ids),
            "question_ids": expanded_ids,
        },
    )
    _write_gate12_expansion_decision(
        campaign,
        initial,
        expanded_ids_path,
        expanded_ids,
        protocol,
        gate=gate,
    )
    with pytest.raises(ValueError, match="Invalid isolated development Gate expansion"):
        campaign_module._validate_gate12_handoff(
            campaign,
            {f"{gate}:hotpotqa": "inconclusive"},
            gate=gate,
        )

    gate = "gate2_graph_contribution"
    campaign, initial, expanded_ids_path, expanded_ids, protocol = _synthetic_gate12_campaign(
        tmp_path / "bad_context",
        gate=gate,
        initial_status="inconclusive",
    )
    _write_gate12_expansion_decision(
        campaign,
        initial,
        expanded_ids_path,
        expanded_ids,
        protocol,
        gate=gate,
        context_model="qwen2.5-7b-instruct",
    )
    with pytest.raises(ValueError, match="comparison context is invalid"):
        campaign_module._validate_gate12_handoff(
            campaign,
            {f"{gate}:hotpotqa": "inconclusive"},
            gate=gate,
        )

    campaign, initial, expanded_ids_path, expanded_ids, protocol = _synthetic_gate12_campaign(
        tmp_path / "diagnose_forbidden",
        gate=gate,
        initial_status="inconclusive",
    )
    _write_gate12_expansion_decision(
        campaign,
        initial,
        expanded_ids_path,
        expanded_ids,
        protocol,
        gate=gate,
        final_status="diagnose",
    )
    with pytest.raises(ValueError, match="Unknown final Gate2 status"):
        campaign_module._validate_gate12_handoff(
            campaign,
            {f"{gate}:hotpotqa": "inconclusive"},
            gate=gate,
        )


def test_gate12_expansion_cli_paths_are_canonical_and_enter_plan_fingerprint(monkeypatch) -> None:
    with pytest.raises(ValueError, match="canonical"):
        _campaign(
            gate1_expansion_decision=CAMPAIGN_ROOT / "results" / "gates" / "wrong.json"
        )
    with pytest.raises(ValueError, match="canonical"):
        _campaign(
            gate2_expansion_decision=CAMPAIGN_ROOT / "results" / "gates" / "wrong.json"
        )

    gate1 = CAMPAIGN_ROOT / "results" / "gates" / "gate1_hotpotqa_dev1000.json"
    gate2 = CAMPAIGN_ROOT / "results" / "gates" / "gate2_hotpotqa_dev1000.json"
    # This case models absent expansion outputs even after the real campaign finishes them.
    absent = {gate1, gate2, *(path.with_suffix(path.suffix + ".manifest.json")
                             for path in (gate1, gate2))}
    fingerprint = campaign_module._file_fingerprint
    monkeypatch.setattr(
        campaign_module, "_file_fingerprint",
        lambda path: None if path in absent else fingerprint(path),
    )
    campaign = _campaign(
        gate1_expansion_decision=gate1,
        gate2_expansion_decision=gate2,
    )
    snapshot = campaign_snapshot(campaign, phase="all", dry_run=True, inspect_state=False)
    plain = campaign_snapshot(_campaign(), phase="all", dry_run=True, inspect_state=False)
    assert campaign.gate1_expansion_decision.resolved == gate1
    assert campaign.gate2_expansion_decision.resolved == gate2
    assert snapshot["gate1_expansion_decision"]["path"] == str(gate1)
    assert snapshot["gate2_expansion_decision"]["path"] == str(gate2)
    assert set(snapshot["gate_handoffs"]) == {"gate1", "gate2", "gate3"}
    assert snapshot["configuration"]["gate_expansion_decision_hashes"] == {
        "gate1": {
            "path": str(gate1),
            "artifact_sha256": None,
            "manifest_sha256": None,
        },
        "gate2": {
            "path": str(gate2),
            "artifact_sha256": None,
            "manifest_sha256": None,
        },
        "gate3": None,
    }
    assert snapshot["plan_fingerprint"] != plain["plan_fingerprint"]


def test_gate3_initial_status_is_final_and_rejects_unsolicited_expansion(
    tmp_path: Path,
) -> None:
    campaign, initial, expanded_ids_path, expanded_ids, protocol = _synthetic_gate3_campaign(
        tmp_path / "continue",
        initial_status="continue",
    )
    handoff = campaign_module._validate_gate3_handoff(
        campaign,
        {"gate3_large_backbone:hotpotqa": "continue"},
    )
    assert handoff["initial_status"] == "continue"
    assert handoff["final_status"] == "continue"
    assert handoff["expansion_count"] == 0
    assert handoff["second_expansion_allowed"] is False

    _write_expansion_decision(
        campaign,
        initial,
        expanded_ids_path,
        expanded_ids,
        protocol,
    )
    with pytest.raises(ValueError, match="forbidden unless initial Gate 3 is inconclusive"):
        campaign_module._validate_gate3_handoff(
            campaign,
            {"gate3_large_backbone:hotpotqa": "continue"},
        )


def test_gate3_inconclusive_requires_one_sha_bound_dev1000_final_decision(
    tmp_path: Path,
) -> None:
    campaign, initial, expanded_ids_path, expanded_ids, protocol = _synthetic_gate3_campaign(
        tmp_path / "expanded",
        initial_status="inconclusive",
    )
    statuses = {"gate3_large_backbone:hotpotqa": "inconclusive"}
    with pytest.raises(ValueError, match="--gate3-expansion-decision"):
        campaign_module._validate_gate3_handoff(campaign, statuses)

    expansion = _write_expansion_decision(
        campaign,
        initial,
        expanded_ids_path,
        expanded_ids,
        protocol,
        final_status="diagnose",
    )
    handoff = campaign_module._validate_gate3_handoff(campaign, statuses)
    assert handoff["initial_status"] == "inconclusive"
    assert handoff["final_status"] == "diagnose"
    assert handoff["expansion_count"] == 1
    assert handoff["maximum_expansions"] == 1
    assert handoff["expansion_decision"]["path"] == str(expansion.resolve())
    assert handoff["expansion_decision"]["initial_gate3_decision_sha256"] == file_sha256(initial)


def test_gate3_expansion_rejects_tampered_initial_binding_and_second_expansion(
    tmp_path: Path,
) -> None:
    campaign, initial, expanded_ids_path, expanded_ids, protocol = _synthetic_gate3_campaign(
        tmp_path / "tampered",
        initial_status="inconclusive",
    )
    statuses = {"gate3_large_backbone:hotpotqa": "inconclusive"}
    _write_expansion_decision(
        campaign,
        initial,
        expanded_ids_path,
        expanded_ids,
        protocol,
        initial_sha256="f" * 64,
    )
    with pytest.raises(ValueError, match="SHA-bound"):
        campaign_module._validate_gate3_handoff(campaign, statuses)

    campaign, initial, expanded_ids_path, expanded_ids, protocol = _synthetic_gate3_campaign(
        tmp_path / "stopped",
        initial_status="inconclusive",
    )
    _write_expansion_decision(
        campaign,
        initial,
        expanded_ids_path,
        expanded_ids,
        protocol,
        final_status="inconclusive",
        required_action="Stop the Gate analysis and do not expand again.",
    )
    handoff = campaign_module._validate_gate3_handoff(campaign, statuses)
    assert handoff["final_status"] == "inconclusive"
    assert handoff["expansion_count"] == 1
    assert handoff["second_expansion_allowed"] is False


def test_expansion_diagnose_conditions_on_effective_decision_but_keeps_gate300_scope() -> None:
    expansion = (
        CAMPAIGN_ROOT
        / "results"
        / "gates"
        / "gate3"
        / "hotpotqa"
        / "decision_dev1000_small_reference_qwen2.5-7b-instruct.json"
    )
    campaign = _campaign(gate3_expansion_decision=expansion)
    evaluator = next(
        task
        for task in campaign.tasks
        if task.category == "gate3_self_extraction_effect_evaluation"
    )

    assert evaluator.condition == {
        "kind": "gate_status",
        "path": str(expansion),
        "status": "diagnose",
    }
    assert _option_values(evaluator.argv, "--gate-decision") == [str(expansion)]
    assert _option_values(evaluator.argv, "--initial-gate-decision") == [
        str(
            CAMPAIGN_ROOT
            / "results"
            / "gates"
            / "gate3"
            / "hotpotqa"
            / "decision_small_reference_qwen2.5-7b-instruct.json"
        )
    ]
    assert _option_values(evaluator.argv, "--expansion-selection-ids") == [
        str(CAMPAIGN_ROOT / "artifacts" / "data" / "hotpotqa" / "ids" / "tune.json")
    ]
    assert _option_values(evaluator.argv, "--fixed-selection-ids") == [
        str(CAMPAIGN_ROOT / "artifacts" / "data" / "hotpotqa" / "ids" / "gate_hotpotqa.json")
    ]
    assert evaluator.context["diagnostic_question_scope"] == "frozen_gate_hotpotqa_300"


def test_human_labels_are_blocked_but_blind_packets_and_keys_are_automatic() -> None:
    campaign = _campaign()
    blocked = [task for task in campaign.tasks if task.execution_policy == "human_blocked"]
    packets = [
        task
        for task in campaign.tasks
        if task.category
        in {"router_blind_packet", "kg_blind_packet", "global_reliability_blind_packet"}
    ]

    assert len(blocked) == 5
    assert all(not task.argv for task in blocked)
    assert all(task.blockers for task in blocked)
    assert len(packets) == 3
    assert all(task.execution_policy == "automatic" for task in packets)
    assert all(len(task.private_outputs) == 1 for task in packets)
    assert all(
        Path(path).is_relative_to(CAMPAIGN_ROOT / "audits" / "private")
        for task in packets
        for path in task.private_outputs
    )

    global_human = next(
        task for task in campaign.tasks if task.category == "global_reliability_human_evaluation"
    )
    assert global_human.execution_policy == "human_blocked"
    assert global_human.outputs[0].stage == "evaluate_global_reliability_alignment"
    assert any("--global-reliability-annotations" in blocker for blocker in global_human.blockers)


def test_human_evaluator_stages_and_sealed_inputs_match_the_artifact_contract() -> None:
    router_annotations = CAMPAIGN_ROOT / "audits" / "router" / "router.annotated.jsonl"
    kg_annotations = CAMPAIGN_ROOT / "audits" / "kg" / "triples.annotated.jsonl"
    campaign = _campaign(
        router_annotations=router_annotations,
        kg_annotations=kg_annotations,
    )
    router = next(task for task in campaign.tasks if task.category == "router_human_evaluation")
    kg_auto = next(task for task in campaign.tasks if task.category == "kg_quality_automatic")
    kg_human = next(
        task for task in campaign.tasks if task.category == "kg_quality_human_evaluation"
    )

    assert router.outputs[0].stage == "evaluate_router"
    assert {value.stage for value in router.required_inputs} >= {
        "export_router_audit_packet",
        "export_router_audit_key",
    }
    assert len(_option_values(router.argv, "--packet")) == 1
    assert len(_option_values(router.argv, "--key")) == 1
    assert _option_values(router.argv, "--annotations") == [str(router_annotations)]
    assert kg_auto.outputs[0].stage == "evaluate_kg_quality_automatic"
    assert kg_human.dag_stage == "kg_human_evaluation"
    assert kg_human.outputs[0].stage == "evaluate_kg_human_precision"
    assert kg_auto.task_id in kg_human.dependencies


def test_global_reliability_annotations_enable_only_one_evaluator_and_table() -> None:
    annotation = CAMPAIGN_ROOT / "audits" / "reliability" / "global_100.annotated.jsonl"
    campaign = _campaign(global_reliability_annotations=annotation)
    human = next(
        task for task in campaign.tasks if task.category == "global_reliability_human_evaluation"
    )
    human_tables = [
        task
        for task in campaign.tasks
        if task.category == "table_export" and task.context.get("kind") == "global_reliability"
    ]

    assert campaign.annotations == {"reliability_global": annotation.resolve()}
    assert human.execution_policy == "automatic"
    assert _option_values(human.argv, "--annotations") == [str(annotation)]
    assert len(human_tables) == 1
    assert human_tables[0].execution_policy == "automatic"
    assert (
        len(
            [
                task
                for task in campaign.tasks
                if task.category == "global_reliability_human_evaluation"
            ]
        )
        == 1
    )


def test_ablation_grid_has_one_cross_dataset_paired_validator() -> None:
    campaign = _campaign()
    merges = [task for task in campaign.tasks if task.category == "merge_ablation_scores"]
    validators = [task for task in campaign.tasks if task.category == "ablation_grid_validation"]

    assert len(merges) == 2
    assert len(validators) == 1
    validator = validators[0]
    assert validator.dag_stage == "ablation_grid_validation"
    assert validator.outputs[0].stage == "validate_ablation_grid"
    assert set(validator.dependencies) == {task.task_id for task in merges}
    assert len(_option_values(validator.argv, "--scores")) == 2
    assert len(_option_values(validator.argv, "--selection-ids")) == 2
    assert validator.context["datasets"] == ["hotpotqa", "musique"]


def test_virtual_environment_symlink_and_dry_snapshot_are_preserved(monkeypatch) -> None:
    campaign = _campaign()
    assert campaign.paths.python == PYTHON.absolute()
    assert campaign.paths.python != PYTHON.resolve()

    def forbidden_run(*_args, **_kwargs):
        raise AssertionError("dry plan construction must not start a child process")

    monkeypatch.setattr(campaign_module.subprocess, "run", forbidden_run)
    first = campaign_snapshot(campaign, phase="all", dry_run=True, inspect_state=False)
    second = campaign_snapshot(campaign, phase="all", dry_run=True, inspect_state=False)
    assert first == second
    assert first["mode"] == "dry_run_no_child_commands"
    assert first["configuration"]["diagnostic_override"]["sha256"]
    assert len(first["configuration"]["gate_input_hashes"]) == 2 + len(
        campaign.matrix["gate3_large_backbone"]["datasets"]
    )


def test_resume_changes_checkpoint_flags_but_not_targets() -> None:
    fresh = _campaign(resume=False)
    resumed = _campaign(resume=True)

    assert [task.task_id for task in fresh.tasks] == [task.task_id for task in resumed.tasks]
    assert [[output.path for output in task.outputs] for task in fresh.tasks] == [
        [output.path for output in task.outputs] for task in resumed.tasks
    ]
    for left, right in zip(fresh.tasks, resumed.tasks, strict=True):
        if left.category.startswith("baselines_"):
            assert "--resume-checkpoints" not in left.argv
            assert "--resume-checkpoints" in right.argv
        elif left.category.startswith("minicheck_"):
            assert "--resume" not in left.argv
            assert "--resume" in right.argv
    assert (
        campaign_snapshot(fresh, phase="all", dry_run=True, inspect_state=False)["plan_fingerprint"]
        != campaign_snapshot(resumed, phase="all", dry_run=True, inspect_state=False)[
            "plan_fingerprint"
        ]
    )


def test_command_snapshot_is_stable() -> None:
    campaign = _campaign()
    core = [
        {
            "task_id": task.task_id,
            "phase": task.phase,
            "dag_stage": task.dag_stage,
            "category": task.category,
            "argv": task.argv,
            "outputs": [(output.path, output.stage) for output in task.outputs],
            "dependencies": task.dependencies,
            "execution_policy": task.execution_policy,
            "condition": task.condition,
        }
        for task in campaign.tasks
    ]
    assert stable_hash(core) == "87c440153b12ec7277782b0d8d7c0d4273fe889f74ff42eabee23185e0d7fdc7"
    old_core = [{**item, "argv": list(item["argv"])} for item in core]
    for item in old_core:
        if item["category"] == "retrieval_bm25":
            item["argv"][item["argv"].index("--workers") + 1] = "4"
    assert stable_hash(old_core) == (
        "d51370816a7d584fdf30c3bc46d615aab3ac91708b041180f24b3c9b97082015"
    )


def test_official_config_must_remain_below_fixed_data_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="official-config"):
        build_campaign(
            config_path=PROJECT_ROOT / "configs" / "base.yaml",
            matrix_path=PROJECT_ROOT / "configs" / "experiment_matrix.yaml",
            dag_path=PROJECT_ROOT / "configs" / "artifact_dag.yaml",
            python=PYTHON,
            minicheck_python=MINICHECK_PYTHON,
            minicheck_cache=Path("/data/huggingface/hub"),
            official_config=tmp_path / "official.json",
            workers=1,
            resume=False,
        )
