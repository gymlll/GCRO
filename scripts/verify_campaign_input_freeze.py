#!/usr/bin/env python3
"""Fail closed if formal source/config inputs drift after the campaign freeze."""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path
from typing import Any

from snapshot_campaign_inputs import (
    _code_inventory,
    _endpoint_environment,
    _full_file_inventory,
    _git_identity,
    _minicheck_runtime_inventory,
    _model_transport_environment,
    _official_environment_inventory,
    _package_versions,
    _pip_freeze,
    _snapshot_inventory,
)

from gcro.config import ExperimentConfig
from gcro.io import file_sha256, read_json, stable_hash, validate_artifact, write_json_artifact


def _paper_inventory(root: Path) -> list[dict[str, object]]:
    return [
        {
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]


def _require_path(record: Any, *, label: str) -> Path:
    if not isinstance(record, str) or not record:
        raise ValueError(f"Frozen {label} path is missing")
    path = Path(record).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Frozen {label} input is missing: {path}")
    return path


def verify(snapshot_path: Path) -> dict[str, Any]:
    snapshot_path = snapshot_path.expanduser().resolve()
    manifest = validate_artifact(snapshot_path)
    if manifest.stage != "snapshot_campaign_inputs" or manifest.record_count != 1:
        raise ValueError("Input freeze must be a complete snapshot_campaign_inputs artifact")
    report = read_json(snapshot_path)
    if not isinstance(report, dict) or report.get("purpose") != "formal_campaign_input_freeze":
        raise ValueError("Input freeze payload has the wrong purpose")

    project_root = Path(str(report.get("project_root", ""))).expanduser().resolve()
    if project_root != Path(__file__).resolve().parents[1]:
        raise ValueError(f"Frozen project root differs from this checkout: {project_root}")
    current_code = _code_inventory(project_root)
    frozen_code = report.get("code_inventory")
    if current_code != frozen_code:
        current_by_path = {str(row["path"]): str(row["sha256"]) for row in current_code}
        frozen_by_path = (
            {
                str(row["path"]): str(row["sha256"])
                for row in frozen_code
                if isinstance(row, dict) and "path" in row and "sha256" in row
            }
            if isinstance(frozen_code, list)
            else {}
        )
        changed = sorted(
            path
            for path in set(current_by_path) | set(frozen_by_path)
            if current_by_path.get(path) != frozen_by_path.get(path)
        )
        raise ValueError(f"Formal code inventory drifted after freeze: {changed[:20]}")
    code_hash = stable_hash(current_code)
    if code_hash != report.get("code_inventory_sha256"):
        raise ValueError("Formal code inventory hash differs from the frozen digest")

    config = _require_path(report.get("config_path"), label="base config")
    matrix = _require_path(report.get("matrix_config_path"), label="matrix config")
    if file_sha256(config) != report.get("config_sha256"):
        raise ValueError("Base config changed after formal freeze")
    if file_sha256(matrix) != report.get("matrix_config_sha256"):
        raise ValueError("Experiment matrix changed after formal freeze")
    if ExperimentConfig.from_files(config, matrix).hash != report.get("config_hash"):
        raise ValueError("Combined experiment config hash changed after formal freeze")

    model_documentation = report.get("model_documentation")
    if not isinstance(model_documentation, dict):
        raise ValueError("Frozen model-documentation record is malformed")
    model_doc = _require_path(model_documentation.get("path"), label="model documentation")
    if file_sha256(model_doc) != model_documentation.get("sha256"):
        raise ValueError("Model calling documentation changed after formal freeze")

    datasets = report.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("Frozen dataset inventory is malformed")
    dataset_hashes: dict[str, str] = {}
    for name, raw in sorted(datasets.items()):
        if not isinstance(raw, dict):
            raise ValueError(f"Frozen dataset record is malformed: {name}")
        source = _require_path(raw.get("path"), label=f"dataset {name}")
        digest = file_sha256(source)
        if digest != raw.get("sha256") or source.stat().st_size != raw.get("size_bytes"):
            raise ValueError(f"Dataset source changed after formal freeze: {name}")
        dataset_hashes[str(name)] = digest

    plan_inventory = report.get("paper_plan_inventory")
    if not isinstance(plan_inventory, list) or not plan_inventory:
        raise ValueError("Frozen paper-plan inventory is malformed")
    plan_root_raw = report.get("paper_plan_root")
    if not isinstance(plan_root_raw, str) or not plan_root_raw:
        raise ValueError("Frozen paper-plan root is missing")
    plan_root = Path(plan_root_raw).expanduser().resolve()
    if not plan_root.is_dir():
        raise FileNotFoundError(f"Frozen paper-plan root is missing: {plan_root}")
    current_plan = _paper_inventory(plan_root)
    if current_plan != plan_inventory:
        raise ValueError("Paper experiment plan inventory changed after formal freeze")
    plan_hash = stable_hash(current_plan)
    if plan_hash != report.get("paper_plan_inventory_sha256"):
        raise ValueError("Paper experiment plan hash changed after formal freeze")

    official = report.get("official_baseline_runtime")
    if not isinstance(official, dict):
        raise ValueError("Frozen official-baseline runtime record is malformed")
    official_config = _require_path(
        official.get("adapter_config_path"), label="official adapter config"
    )
    official_hash = file_sha256(official_config)
    if official_hash != official.get("adapter_config_sha256"):
        raise ValueError("Official adapter config changed after formal freeze")

    model_snapshots = report.get("model_snapshots")
    if not isinstance(model_snapshots, dict) or not model_snapshots:
        raise ValueError("Frozen model-snapshot inventory is malformed")
    current_model_snapshots: dict[str, dict[str, object]] = {}
    for model_id, raw in sorted(model_snapshots.items()):
        if not isinstance(raw, dict):
            raise ValueError(f"Frozen model-snapshot record is malformed: {model_id}")
        snapshot_root = Path(str(raw.get("path", ""))).expanduser().resolve()
        current = _snapshot_inventory(snapshot_root)
        if current != raw:
            raise ValueError(f"Model snapshot changed after formal freeze: {model_id}")
        current_model_snapshots[str(model_id)] = current

    vendor_sources = report.get("vendor_sources")
    if not isinstance(vendor_sources, dict) or not vendor_sources:
        raise ValueError("Frozen vendor-source inventory is malformed")
    current_vendors: dict[str, dict[str, object]] = {}
    for name, raw in sorted(vendor_sources.items()):
        if not isinstance(raw, dict):
            raise ValueError(f"Frozen vendor-source record is malformed: {name}")
        vendor_root = Path(str(raw.get("path", ""))).expanduser().resolve()
        current = _git_identity(vendor_root)
        if current != raw:
            raise ValueError(f"Pinned vendor source changed after formal freeze: {name}")
        current_vendors[str(name)] = current

    frozen_official_environments = official.get("environments")
    if not isinstance(frozen_official_environments, dict) or not frozen_official_environments:
        raise ValueError("Frozen official-baseline environments are malformed")
    environment_parents = {
        Path(str(raw.get("path", ""))).expanduser().resolve().parent
        for raw in frozen_official_environments.values()
        if isinstance(raw, dict)
    }
    if len(environment_parents) != 1:
        raise ValueError("Official-baseline environments do not share one frozen root")
    current_official_environments = _official_environment_inventory(next(iter(environment_parents)))
    if current_official_environments != frozen_official_environments:
        raise ValueError("Official-baseline Python environments changed after formal freeze")

    frozen_minicheck = report.get("minicheck_runtime")
    if not isinstance(frozen_minicheck, dict):
        raise ValueError("Frozen MiniCheck runtime record is malformed")
    minicheck_python = Path(str(frozen_minicheck.get("executable", ""))).expanduser().resolve()
    current_minicheck = _minicheck_runtime_inventory(minicheck_python)
    if current_minicheck != frozen_minicheck:
        raise ValueError("MiniCheck interpreter/source environment changed after formal freeze")

    frozen_nltk = report.get("nltk_data")
    if not isinstance(frozen_nltk, dict):
        raise ValueError("Frozen NLTK data inventory is malformed")
    current_nltk = _full_file_inventory(Path(str(frozen_nltk.get("path", ""))), label="NLTK data")
    if current_nltk != frozen_nltk:
        raise ValueError("NLTK sentence-tokenizer resources changed after formal freeze")

    current_endpoints = _endpoint_environment()
    if current_endpoints != report.get("model_endpoint_environment"):
        raise ValueError("Effective model endpoint environment changed after formal freeze")
    current_transport = _model_transport_environment()
    if current_transport != report.get("model_transport_environment"):
        raise ValueError("Model retry/timeout/journal environment changed after formal freeze")

    frozen_environment = report.get("environment")
    core_freeze = _pip_freeze(Path(sys.executable))
    current_environment = {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": _package_versions(),
        "pip_freeze": core_freeze,
        "pip_freeze_sha256": stable_hash(core_freeze),
    }
    if current_environment != frozen_environment:
        raise ValueError("Core Python/package environment changed after formal freeze")

    compatible_import = report.get("compatible_artifact_import")
    if "compatible_artifact_import" in report:
        from gcro.artifact_imports import validate_artifact_import

        if not isinstance(compatible_import, dict) or not compatible_import.get("path"):
            raise ValueError("Frozen compatible artifact import is malformed")
        validate_artifact_import(Path(compatible_import["path"]), snapshot=report)

    return {
        "status": "passed",
        "snapshot_path": str(snapshot_path),
        "snapshot_sha256": file_sha256(snapshot_path),
        "snapshot_manifest_sha256": file_sha256(
            snapshot_path.with_suffix(snapshot_path.suffix + ".manifest.json")
        ),
        "project_root": str(project_root),
        "code_file_count": len(current_code),
        "code_inventory_sha256": code_hash,
        "config_sha256": file_sha256(config),
        "matrix_config_sha256": file_sha256(matrix),
        "combined_config_hash": report["config_hash"],
        "paper_plan_file_count": len(current_plan),
        "paper_plan_inventory_sha256": plan_hash,
        "dataset_sha256": dataset_hashes,
        "model_documentation_sha256": file_sha256(model_doc),
        "official_adapter_config_sha256": official_hash,
        "model_snapshots_sha256": stable_hash(current_model_snapshots),
        "vendor_sources_sha256": stable_hash(current_vendors),
        "official_environments_sha256": stable_hash(current_official_environments),
        "minicheck_runtime_sha256": stable_hash(current_minicheck),
        "nltk_data_sha256": stable_hash(current_nltk),
        "model_endpoint_environment_sha256": stable_hash(current_endpoints),
        "model_transport_environment_sha256": stable_hash(current_transport),
        "core_environment_sha256": stable_hash(current_environment),
        "compatible_artifact_import": compatible_import,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.snapshot)
    compatible_import = result.get("compatible_artifact_import")
    import_hashes = (
        {
            "compatible_artifact_import": compatible_import["sha256"],
            "compatible_artifact_import_manifest": compatible_import["manifest_sha256"],
        }
        if compatible_import is not None
        else {}
    )
    write_json_artifact(
        args.output,
        result,
        stage="verify_campaign_input_freeze",
        config={
            "snapshot_sha256": result["snapshot_sha256"],
            "code_inventory_sha256": result["code_inventory_sha256"],
        },
        input_hashes={
            **import_hashes,
            "input_freeze": result["snapshot_sha256"],
            "input_freeze_manifest": result["snapshot_manifest_sha256"],
            "code_inventory": result["code_inventory_sha256"],
            "base_config": result["config_sha256"],
            "matrix_config": result["matrix_config_sha256"],
            "paper_plan_inventory": result["paper_plan_inventory_sha256"],
            "datasets": stable_hash(result["dataset_sha256"]),
            "model_documentation": result["model_documentation_sha256"],
            "official_adapter_config": result["official_adapter_config_sha256"],
            "model_snapshots": result["model_snapshots_sha256"],
            "vendor_sources": result["vendor_sources_sha256"],
            "official_environments": result["official_environments_sha256"],
            "minicheck_runtime": result["minicheck_runtime_sha256"],
            "nltk_data": result["nltk_data_sha256"],
            "model_endpoint_environment": result["model_endpoint_environment_sha256"],
            "model_transport_environment": result["model_transport_environment_sha256"],
            "core_environment": result["core_environment_sha256"],
        },
        metadata={"formal_campaign": True, "status": "passed"},
    )


if __name__ == "__main__":
    main()
