from __future__ import annotations

import pytest

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import IDSelection
from gcro.evaluation.cost_grid import (
    FormalCostGrid,
    formal_cost_grid,
    validate_formal_cost_grid,
    validate_usage_ledger_provenance,
)


def _config() -> ExperimentConfig:
    return ExperimentConfig.from_files(
        default_config_path(),
        default_config_path().with_name("experiment_matrix.yaml"),
    )


def _selection(dataset: str, name: str, question_id: str) -> IDSelection:
    return IDSelection(
        dataset=dataset,
        name=name,
        parent="test",
        root_split="test",
        question_ids=[question_id],
    )


def _complete_rows(
    family: str,
) -> tuple[FormalCostGrid, dict[str, IDSelection], list[dict[str, object]]]:
    grid = formal_cost_grid(_config(), family)
    selections = {
        dataset: _selection(dataset, grid.selection, f"{dataset}-q1") for dataset in grid.datasets
    }
    rows: list[dict[str, object]] = []
    for method, dataset, model_id, retriever, replicate_id in sorted(grid.expected_contexts):
        rows.append(
            {
                "question_id": selections[dataset].question_ids[0],
                "method": method,
                "dataset": dataset,
                "split": "test",
                "selection": grid.selection,
                "model_id": model_id,
                "retriever": retriever,
                "replicate_id": replicate_id,
                "generation_seed": (
                    replicate_id.removeprefix("generation_seed_")
                    if replicate_id.startswith("generation_seed_")
                    else "deterministic"
                ),
            }
        )
    return grid, selections, rows


def test_prompt_cost_grid_expands_exact_frozen_stochastic_replicates() -> None:
    grid = formal_cost_grid(_config(), "prompt_baselines")
    assert grid.replicates_by_method["self_consistency"] == (
        "generation_seed_42",
        "generation_seed_43",
        "generation_seed_44",
    )
    assert grid.replicates_by_method["tot_5_request"] == (
        "generation_seed_42",
        "generation_seed_43",
        "generation_seed_44",
    )
    assert grid.replicates_by_method["gcro"] == ("deterministic",)
    assert len(grid.expected_contexts) == 30


def test_primary_cost_grid_covers_every_reported_method_and_backbone() -> None:
    grid = formal_cost_grid(_config(), "primary_qa")
    assert len(grid.methods) == 11
    assert len(grid.datasets) == 3
    assert len(grid.backbones) == 2
    assert len(grid.expected_contexts) == 78


def test_formal_cost_grid_rejects_a_missing_method_dataset_cell() -> None:
    grid, selections, rows = _complete_rows("stronger_backbone")
    report = validate_formal_cost_grid(
        rows,
        grid=grid,
        selections=selections,
        row_kind="qa",
    )
    assert report["expected_system_contexts"] == 9

    with pytest.raises(ValueError, match="incomplete"):
        validate_formal_cost_grid(
            rows[:-1],
            grid=grid,
            selections=selections,
            row_kind="qa",
        )


def test_shared_kg_rows_are_validated_without_becoming_system_methods() -> None:
    grid, selections, rows = _complete_rows("stronger_backbone")
    dataset = grid.datasets[0]
    rows.append(
        {
            "question_id": selections[dataset].question_ids[0],
            "method": "gcro__shared_kg",
            "dataset": dataset,
            "split": "test",
            "selection": grid.selection,
            "model_id": grid.kg_extractor_model,
            "source_model_id": grid.kg_extractor_model,
            "source_method": "gcro",
            "source_dataset": dataset,
            "source_retriever": grid.retriever,
            "source_selection": grid.selection,
            "source_replicate_id": "deterministic",
            "source_artifact_stage": "extract_kg_usage",
            "reasoning_model_id": grid.backbones[0],
            "retriever": grid.retriever,
            "replicate_id": "shared_fixed_extractor",
            "cost_allocation": "reported_as_shared_fixed_extractor",
            "kg_cost_policy": "shared_report_separately",
            "is_fixed_kg_cost": True,
            "component": "kg",
        }
    )
    report = validate_formal_cost_grid(
        rows,
        grid=grid,
        selections=selections,
        row_kind="usage",
    )
    assert report["observed_system_contexts"] == 9
    assert report["shared_kg_groups"] == 1


def test_graph_score_cost_requires_composed_fresh_replay_ledger() -> None:
    rows = [{"method": "graph_score_no_filter"}]
    with pytest.raises(ValueError, match="compose_usage_ledger"):
        validate_usage_ledger_provenance(
            rows,
            stage="run_baselines_usage_ledger",
            metadata={},
        )

    methods = validate_usage_ledger_provenance(
        rows,
        stage="compose_usage_ledger",
        metadata={
            "method": "graph_score_no_filter",
            "complete_system_cost_ledger": True,
            "result_artifact_stage": "run_baselines",
            "source_stages": {
                "kg": "extract_kg_usage",
                "candidates": "generate_candidates_usage",
                "selection": "run_baselines_usage_ledger",
            },
            "graph_score_selection_measurement": "fresh_artifact_replay",
        },
    )
    assert methods == {"graph_score_no_filter"}


def test_bge_ordinary_methods_require_fair_per_replicate_retrieval_composition() -> None:
    rows = [
        {
            "method": method,
            "component": "retrieval",
            "cost_allocation": "shared_retrieval_charged_per_method_replicate",
        }
        for method in ("naive_rag", "lightrag_controlled")
    ]
    metadata = {
        "composition_kind": "baseline_plus_shared_retrieval_v1",
        "methods": ["naive_rag", "lightrag_controlled"],
        "complete_system_cost_ledger": True,
        "result_artifact_stage": "run_baselines",
        "source_stages": {
            "baseline": "run_baselines_usage_ledger",
            "retrieval": "retrieval_bge_rerank_usage",
        },
        "retrieval_cost_policy": "charge_once_per_method_replicate",
    }

    assert validate_usage_ledger_provenance(
        rows,
        stage="compose_usage_ledger",
        metadata=metadata,
    ) == {"naive_rag", "lightrag_controlled"}
    with pytest.raises(ValueError, match="fair retrieval policy"):
        validate_usage_ledger_provenance(
            rows,
            stage="compose_usage_ledger",
            metadata={**metadata, "retrieval_cost_policy": "omit_for_baselines"},
        )

    grid, selections, complete = _complete_rows("retrieval_robustness")
    for row in complete:
        if row["method"] in {"naive_rag", "lightrag_controlled"}:
            row["component"] = "retrieval"
            row["cost_allocation"] = "shared_retrieval_charged_per_method_replicate"
    report = validate_formal_cost_grid(
        complete,
        grid=grid,
        selections=selections,
        row_kind="usage",
    )
    assert report["observed_system_contexts"] == len(grid.expected_contexts)
    complete[0].pop("split")
    with pytest.raises(ValueError, match="wrong selection/split"):
        validate_formal_cost_grid(
            complete,
            grid=grid,
            selections=selections,
            row_kind="usage",
        )
