"""Small read-only command line entry point for configuration diagnostics."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import yaml

from .config import ExperimentConfig, default_config_path
from .models.user_adapter import UserModelAdapter


def _config_report(config: ExperimentConfig) -> dict[str, object]:
    datasets = config.require("datasets")
    sources = {
        name: {
            "path": str(Path(value["source"]).expanduser().resolve()),
            "exists": Path(value["source"]).expanduser().exists(),
        }
        for name, value in datasets.items()
    }
    return {
        "valid": True,
        "config_hash": config.hash,
        "config_sources": [str(path) for path in config.sources],
        "datasets": sources,
        "artifact_root": str(Path(config.require("paths.artifact_root")).resolve()),
        "model_adapter": {
            "class": f"{UserModelAdapter.__module__}.{UserModelAdapter.__name__}",
            "configured": False,
            "status": "intentionally fail-closed until the deployment contract is supplied",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="gcro")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check-config", help="validate config and source paths")
    check.add_argument("--config", type=Path, default=default_config_path())

    matrix = subparsers.add_parser("show-matrix", help="print the frozen experiment inventory")
    matrix.add_argument(
        "--matrix",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )

    doctor = subparsers.add_parser("doctor", help="report optional local package availability")
    doctor.add_argument("--config", type=Path, default=default_config_path())
    args = parser.parse_args()

    if args.command == "show-matrix":
        with args.matrix.open("r", encoding="utf-8") as handle:
            value = yaml.safe_load(handle)
        print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        return

    config = ExperimentConfig.from_files(args.config)
    report = _config_report(config)
    if args.command == "doctor":
        report["packages"] = {
            name: importlib.util.find_spec(name) is not None
            for name in (
                "numpy",
                "pandas",
                "pyarrow",
                "networkx",
                "sklearn",
                "scipy",
                "matplotlib",
                "yaml",
            )
        }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
