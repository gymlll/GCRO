#!/usr/bin/env python3
"""Validate the experiment/artifact DAG and emit a non-executing readiness plan."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import yaml

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection, selection_path
from gcro.io import read_json, stable_hash, write_json


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"YAML root must be an object: {path}")
    return value


def _topological_order(
    stages: Mapping[str, Mapping[str, Any]], selected: set[str]
) -> list[str]:
    closure = set(selected)
    pending = list(selected)
    while pending:
        stage = pending.pop()
        if stage not in stages:
            raise ValueError(f"Artifact DAG references unknown stage: {stage}")
        for dependency in stages[stage].get("depends_on", []):
            dependency = str(dependency)
            if dependency not in closure:
                closure.add(dependency)
                pending.append(dependency)
    indegree = {stage: 0 for stage in closure}
    consumers: dict[str, set[str]] = defaultdict(set)
    for stage in closure:
        for dependency in stages[stage].get("depends_on", []):
            dependency = str(dependency)
            if dependency in closure:
                indegree[stage] += 1
                consumers[dependency].add(stage)
    ready = sorted(stage for stage, degree in indegree.items() if degree == 0)
    ordered: list[str] = []
    while ready:
        stage = ready.pop(0)
        ordered.append(stage)
        for consumer in sorted(consumers[stage]):
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                ready.append(consumer)
                ready.sort()
    if len(ordered) != len(closure):
        raise ValueError("Artifact DAG contains a dependency cycle")
    return ordered


def _manifest_index(artifact_root: Path) -> dict[str, list[str]]:
    output: dict[str, list[str]] = defaultdict(list)
    if not artifact_root.exists():
        return output
    for path in artifact_root.rglob("*.manifest.json"):
        try:
            raw = read_json(path)
        except Exception:
            continue
        if raw.get("complete") is True and isinstance(raw.get("stage"), str):
            output[str(raw["stage"])].append(str(path.resolve()))
    return output


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix",
        type=Path,
        default=project_root / "configs" / "experiment_matrix.yaml",
    )
    parser.add_argument(
        "--dag", type=Path, default=project_root / "configs" / "artifact_dag.yaml"
    )
    parser.add_argument(
        "--priority",
        action="append",
        choices=("P0", "P1", "P2"),
        default=None,
    )
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--require-selections", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = ExperimentConfig.from_files(args.config)
    matrix_root = _load_yaml(args.matrix)
    dag_root = _load_yaml(args.dag)
    if matrix_root.get("schema_version") != config.require("schema_version"):
        raise ValueError("Experiment matrix schema does not match the main configuration")
    if dag_root.get("schema_version") != config.require("schema_version"):
        raise ValueError("Artifact DAG schema does not match the main configuration")
    matrix = matrix_root.get("experiment_matrix")
    stages = dag_root.get("stages")
    pipelines = dag_root.get("experiment_pipelines")
    if not all(isinstance(value, dict) for value in (matrix, stages, pipelines)):
        raise ValueError("Matrix/DAG requires object-valued experiment_matrix, stages, pipelines")
    if set(matrix) != set(pipelines):
        raise ValueError(
            "Every matrix entry needs exactly one DAG pipeline mapping: "
            f"missing={sorted(set(matrix) - set(pipelines))}, "
            f"extra={sorted(set(pipelines) - set(matrix))}"
        )
    priorities = set(args.priority or ["P0", "P1"])
    selected_experiments = {
        name: value
        for name, value in matrix.items()
        if str(value.get("priority")) in priorities
    }
    selected_stages = {
        str(stage)
        for name in selected_experiments
        for stage in pipelines[name]
    }
    ordered_stages = _topological_order(stages, selected_stages)
    artifact_root = (
        args.artifact_root or Path(config.require("paths.artifact_root"))
    ).expanduser().resolve()
    completed_manifests = _manifest_index(artifact_root)

    stage_rows: list[dict[str, object]] = []
    missing_entrypoints: list[str] = []
    for stage_name in ordered_stages:
        stage = stages[stage_name]
        entrypoint = project_root / str(stage["entrypoint"])
        if not entrypoint.is_file():
            missing_entrypoints.append(str(entrypoint))
        artifact_stage_names = [str(value) for value in stage.get("artifact_stages", [])]
        manifests = sorted(
            {
                path
                for artifact_stage in artifact_stage_names
                for path in completed_manifests.get(artifact_stage, [])
            }
        )
        stage_rows.append(
            {
                "stage": stage_name,
                "entrypoint": str(entrypoint.resolve()),
                "command_template": f"python {entrypoint.resolve()} <stage-specific arguments>",
                "depends_on": [str(value) for value in stage.get("depends_on", [])],
                "model_dependent": stage.get("model_dependent", False),
                "resumable": bool(stage.get("resumable", False)),
                "artifact_stage_names": artifact_stage_names,
                "completed_manifest_count": len(manifests),
                "completed_manifests": manifests,
                "status": "has_completed_artifacts" if manifests else "not_observed",
                "used_by_experiments": sorted(
                    name
                    for name in selected_experiments
                    if stage_name in pipelines[name]
                ),
            }
        )
    if missing_entrypoints:
        raise FileNotFoundError(f"DAG entrypoints are missing: {missing_entrypoints}")

    selection_rows: list[dict[str, object]] = []
    missing_selections: list[str] = []
    for experiment_name, experiment in sorted(selected_experiments.items()):
        selection = experiment.get("selection")
        datasets = experiment.get("datasets", [])
        if not selection or not isinstance(datasets, list):
            continue
        for dataset in datasets:
            path = selection_path(artifact_root / "data", str(dataset), str(selection))
            if path.is_file():
                selected = load_id_selection(path)
                selection_rows.append(
                    {
                        "experiment": experiment_name,
                        "dataset": str(dataset),
                        "selection": str(selection),
                        "path": str(path.resolve()),
                        "count": len(selected.question_ids),
                        "root_split": selected.root_split,
                        "question_ids_sha256": stable_hash(selected.question_ids),
                    }
                )
            else:
                missing_selections.append(str(path.resolve()))
                selection_rows.append(
                    {
                        "experiment": experiment_name,
                        "dataset": str(dataset),
                        "selection": str(selection),
                        "path": str(path.resolve()),
                        "status": "not_prepared",
                    }
                )
    if args.require_selections and missing_selections:
        raise FileNotFoundError(
            f"Published ID selections are not ready: {missing_selections[:10]}"
        )

    write_json(
        args.output,
        {
            "mode": "dry_run_readiness_plan_only",
            "executes_experiments": False,
            "config_hash": config.hash,
            "priorities": sorted(priorities),
            "artifact_root": str(artifact_root),
            "selected_experiments": sorted(selected_experiments),
            "experiment_definitions": selected_experiments,
            "ordered_stages": stage_rows,
            "selection_checks": selection_rows,
            "missing_selection_count": len(missing_selections),
            "next_action": "Follow docs/RUN_ORDER.md; verify the local model-service smoke receipt before model-dependent stages.",
        },
    )


if __name__ == "__main__":
    main()
