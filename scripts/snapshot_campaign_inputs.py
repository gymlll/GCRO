#!/usr/bin/env python3
"""Seal code, data, model, vendor, and environment identities before formal runs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from gcro.config import ExperimentConfig, default_config_path
from gcro.io import file_sha256, stable_hash, write_json_artifact

DEFAULT_MODEL_SNAPSHOTS = {
    "llama3-8b-instruct": Path(
        "/data/huggingface/hub/models--NousResearch--Meta-Llama-3-8B-Instruct/"
        "snapshots/53346005fb0ef11d3b6a83b12c895cca40156b6c"
    ),
    "qwen2.5-7b-instruct": Path(
        "/data/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/"
        "snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    ),
    "qwen2.5-32b-instruct": Path(
        "/data/huggingface/hub/models--Qwen--Qwen2.5-32B-Instruct/"
        "snapshots/5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"
    ),
    "bge-base-en-v1.5": Path(
        "/data/huggingface/hub/models--BAAI--bge-base-en-v1.5/"
        "snapshots/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
    ),
    "bge-reranker-base": Path(
        "/data/huggingface/hub/models--BAAI--bge-reranker-base/"
        "snapshots/2cfc18c9415c912f9d8155881c133215df768a70"
    ),
    "minicheck-flan-t5-large": Path(
        "/data/huggingface/hub/models--lytang--MiniCheck-Flan-T5-Large/"
        "snapshots/96eafd01cee2d16cf81aaa2fb226b14f422a37b3"
    ),
}
CODE_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".md", ".toml", ".sh", ".ebnf"}
PACKAGE_NAMES = (
    "gcro-revision",
    "numpy",
    "pandas",
    "pyarrow",
    "scipy",
    "scikit-learn",
    "networkx",
    "rapidfuzz",
    "rank-bm25",
    "requests",
    "PyYAML",
    "transformers",
    "torch",
    "nltk",
    "minicheck",
)
ENDPOINT_ENVIRONMENT_DEFAULTS = {
    "GCRO_LLAMA3_8B_BASE_URL": "http://localhost:28100/v1",
    "GCRO_QWEN25_7B_BASE_URL": "http://localhost:28101/v1",
    "GCRO_QWEN25_32B_BASE_URL": "http://localhost:28102/v1",
    "GCRO_BGE_BASE_URL": "http://localhost:28103/v1",
    "GCRO_BGE_RERANKER_BASE_URL": "http://localhost:28104",
}
MODEL_TRANSPORT_ENVIRONMENT_DEFAULTS = {
    "GCRO_MODEL_TIMEOUT_SECONDS": "600",
    "GCRO_MODEL_MAX_ATTEMPTS": "4",
    "GCRO_MODEL_JOURNAL_ROOT": "",
}
DEFAULT_MINICHECK_PYTHON = Path("/home/gaiyiming/miniconda3/envs/qwen3next/bin/python")
DEFAULT_NLTK_DATA_ROOT = Path("/data/gaiyiming/nltk_data")


def _code_inventory(root: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in CODE_SUFFIXES:
            continue
        relative = path.relative_to(root)
        if any(part in {"__pycache__", ".venv", "official"} for part in relative.parts):
            continue
        records.append(
            {
                "path": relative.as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    if not records:
        raise ValueError(f"No code files found under {root}")
    return records


def _snapshot_inventory(path: Path) -> dict[str, object]:
    if not path.is_dir():
        raise FileNotFoundError(f"Model snapshot is missing: {path}")
    files: list[dict[str, Any]] = []
    for entry in sorted(path.rglob("*")):
        if not entry.is_file():
            continue
        stat = entry.stat()
        resolved = entry.resolve()
        record: dict[str, Any] = {
            "path": entry.relative_to(path).as_posix(),
            "size_bytes": stat.st_size,
            "symlink_target": os.readlink(entry) if entry.is_symlink() else None,
            "resolved_blob_name": resolved.name,
        }
        if stat.st_size <= 10 * 1024 * 1024:
            record["sha256"] = file_sha256(entry)
        files.append(record)
    if not files:
        raise ValueError(f"Model snapshot contains no files: {path}")
    return {
        "path": str(path.resolve()),
        "revision": path.name,
        "file_count": len(files),
        "total_size_bytes": sum(int(record["size_bytes"]) for record in files),
        "inventory_sha256": stable_hash(files),
        "files": files,
        "large_file_identity": (
            "resolved Hugging Face content-addressed blob name and size; files <=10 MiB "
            "also have independently computed SHA-256"
        ),
    }


def _full_file_inventory(path: Path, *, label: str) -> dict[str, object]:
    """Hash every file in a small, evaluation-critical resource directory."""

    root = path.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"{label} directory is missing: {root}")
    files = [
        {
            "path": entry.relative_to(root).as_posix(),
            "size_bytes": entry.stat().st_size,
            "sha256": file_sha256(entry),
        }
        for entry in sorted(root.rglob("*"))
        if entry.is_file()
    ]
    if not files:
        raise ValueError(f"{label} directory contains no files: {root}")
    return {
        "path": str(root),
        "file_count": len(files),
        "inventory_sha256": stable_hash(files),
        "files": files,
    }


def _git_identity(path: Path) -> dict[str, object]:
    if not (path / ".git").exists():
        raise FileNotFoundError(f"Pinned vendor checkout is missing: {path}")
    commit = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if status:
        raise ValueError(f"Pinned vendor checkout is dirty: {path}: {status[:5]}")
    return {"path": str(path.resolve()), "commit": commit, "clean": True}


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _pip_freeze(python: Path) -> list[str]:
    return subprocess.run(
        [str(python), "-m", "pip", "freeze", "--all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()


def _endpoint_environment() -> dict[str, dict[str, object]]:
    """Record the exact effective localhost endpoint map without probing services."""

    return {
        name: {
            "default": default,
            "environment_override_present": name in os.environ,
            "effective_value": os.environ.get(name, default),
        }
        for name, default in ENDPOINT_ENVIRONMENT_DEFAULTS.items()
    }


def _model_transport_environment() -> dict[str, dict[str, object]]:
    """Record retry, timeout and journal settings affecting evidence and runtime."""

    return {
        name: {
            "default": default,
            "environment_override_present": name in os.environ,
            "effective_value": os.environ.get(name, default),
        }
        for name, default in MODEL_TRANSPORT_ENVIRONMENT_DEFAULTS.items()
    }


def _official_environment_inventory(root: Path) -> dict[str, object]:
    """Seal the isolated official-baseline runtimes used by worker subprocesses."""

    records: dict[str, object] = {}
    for name in ("graphrag-3.1.2", "lightrag-1.5.7"):
        environment = (root / name).resolve()
        python = environment / "bin" / "python"
        freeze = environment / "environment.freeze.txt"
        pyvenv = environment / "pyvenv.cfg"
        for required in (python, freeze, pyvenv):
            if not required.exists():
                raise FileNotFoundError(
                    f"Official-baseline environment input is missing: {required}"
                )
        version = subprocess.run(
            [str(python), "--version"],
            check=True,
            capture_output=True,
            text=True,
        )
        records[name] = {
            "path": str(environment),
            "python_executable": str(python),
            "python_version": (version.stdout or version.stderr).strip(),
            "environment_freeze_path": str(freeze),
            "environment_freeze_sha256": file_sha256(freeze),
            "pyvenv_config_sha256": file_sha256(pyvenv),
        }
    return records


def _minicheck_runtime_inventory(python: Path) -> dict[str, object]:
    """Seal the interpreter and source tree actually used for MiniCheck scoring."""

    executable = python.expanduser().resolve()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise FileNotFoundError(f"MiniCheck interpreter is unavailable: {executable}")
    probe = subprocess.run(
        [
            str(executable),
            "-c",
            (
                "import importlib.metadata,json,minicheck,platform,sys;"
                "\ntry:\n version=importlib.metadata.version('minicheck')"
                "\nexcept importlib.metadata.PackageNotFoundError:\n version=None"
                "\nprint(json.dumps({'executable':sys.executable,'python_version':"
                "platform.python_version(),'module_file':minicheck.__file__,'version':version}))"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    identity = json.loads(probe.stdout)
    if not isinstance(identity, dict) or not identity.get("module_file"):
        raise ValueError("MiniCheck runtime probe returned malformed identity data")
    module_file = Path(str(identity["module_file"])).resolve()
    package_root = module_file.parent
    if not module_file.is_file() or package_root.name != "minicheck":
        raise ValueError(f"Unexpected MiniCheck import location: {module_file}")
    source_files = [
        {
            "path": path.relative_to(package_root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sorted(package_root.rglob("*.py"))
        if path.is_file() and "__pycache__" not in path.parts
    ]
    if not source_files:
        raise ValueError(f"MiniCheck import tree contains no Python sources: {package_root}")
    repository = subprocess.run(
        ["git", "-C", str(package_root), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    repository_root = Path(repository).resolve()
    commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    repository_status = subprocess.run(
        ["git", "-C", str(repository_root), "status", "--porcelain", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    package_status = subprocess.run(
        [
            "git",
            "-C",
            str(repository_root),
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            str(package_root.relative_to(repository_root)),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    freeze = subprocess.run(
        [str(executable), "-m", "pip", "freeze", "--all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {
        **identity,
        "executable": str(executable),
        "module_file": str(module_file),
        "package_root": str(package_root),
        "package_source_files": source_files,
        "package_source_inventory_sha256": stable_hash(source_files),
        "repository_root": str(repository_root),
        "repository_commit": commit,
        "repository_status": repository_status,
        "package_status": package_status,
        "package_sources_clean": not package_status,
        "environment_freeze": freeze,
        "environment_freeze_sha256": stable_hash(freeze),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--compatible-artifact-import",
        type=Path,
        help="Explicit audited import proof for existing artifacts from a previous freeze",
    )
    parser.add_argument(
        "--vendor-root",
        type=Path,
        default=Path("/data/gaiyiming/gcro_tcss_revision_20260905/vendor/official"),
    )
    parser.add_argument(
        "--paper-plan-root",
        type=Path,
        default=Path("/home/gaiyiming/Paper/论文20260905内容"),
    )
    parser.add_argument(
        "--model-doc",
        type=Path,
        default=Path("/home/gaiyiming/Paper/模型调用文档.md"),
    )
    parser.add_argument(
        "--official-adapter-config",
        type=Path,
        default=Path(
            "/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/"
            "official_adapters.phase_budgets.json"
        ),
    )
    parser.add_argument(
        "--official-environment-root",
        type=Path,
        default=Path("/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines"),
    )
    parser.add_argument("--minicheck-python", type=Path, default=DEFAULT_MINICHECK_PYTHON)
    parser.add_argument("--nltk-data-root", type=Path, default=DEFAULT_NLTK_DATA_ROOT)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    config = ExperimentConfig.from_files(args.config, args.matrix_config)
    code_files = _code_inventory(project_root)
    plan_files = [
        {
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sorted(args.paper_plan_root.rglob("*"))
        if path.is_file()
    ]
    datasets: dict[str, dict[str, object]] = {}
    for dataset, values in config.require("datasets").items():
        source = Path(values["source"]).expanduser().resolve()
        datasets[str(dataset)] = {
            "path": str(source),
            "size_bytes": source.stat().st_size,
            "sha256": file_sha256(source),
            "loader": values["loader"],
        }
    model_snapshots = {
        model_id: _snapshot_inventory(path) for model_id, path in DEFAULT_MODEL_SNAPSHOTS.items()
    }
    vendors = {
        name: _git_identity(args.vendor_root / name)
        for name in ("graphrag", "lightrag", "tree-of-thought-llm", "minicheck")
    }
    official_adapter_config = args.official_adapter_config.expanduser().resolve()
    if not official_adapter_config.is_file():
        raise FileNotFoundError(
            f"Validated official adapter config is missing: {official_adapter_config}"
        )
    official_environments = _official_environment_inventory(
        args.official_environment_root.expanduser().resolve()
    )
    official_runtime = {
        "adapter_config_path": str(official_adapter_config),
        "adapter_config_sha256": file_sha256(official_adapter_config),
        "environments": official_environments,
    }
    minicheck_runtime = _minicheck_runtime_inventory(args.minicheck_python)
    nltk_data = _full_file_inventory(args.nltk_data_root, label="NLTK data")
    endpoint_environment = _endpoint_environment()
    model_transport_environment = _model_transport_environment()
    core_freeze = _pip_freeze(Path(sys.executable))
    report: dict[str, Any] = {
        "purpose": "formal_campaign_input_freeze",
        "project_root": str(project_root),
        "config_path": str(args.config.resolve()),
        "config_sha256": file_sha256(args.config),
        "matrix_config_path": str(args.matrix_config.resolve()),
        "matrix_config_sha256": file_sha256(args.matrix_config),
        "config_hash": config.hash,
        "code_inventory": code_files,
        "code_inventory_sha256": stable_hash(code_files),
        "paper_plan_root": str(args.paper_plan_root.expanduser().resolve()),
        "paper_plan_inventory": plan_files,
        "paper_plan_inventory_sha256": stable_hash(plan_files),
        "model_documentation": {
            "path": str(args.model_doc.resolve()),
            "sha256": file_sha256(args.model_doc),
        },
        "datasets": datasets,
        "model_snapshots": model_snapshots,
        "vendor_sources": vendors,
        "official_baseline_runtime": official_runtime,
        "minicheck_runtime": minicheck_runtime,
        "nltk_data": nltk_data,
        "model_endpoint_environment": endpoint_environment,
        "model_transport_environment": model_transport_environment,
        "environment": {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "packages": _package_versions(),
            "pip_freeze": core_freeze,
            "pip_freeze_sha256": stable_hash(core_freeze),
        },
    }
    import_hashes: dict[str, str] = {}
    if args.compatible_artifact_import is not None:
        from gcro.artifact_imports import validate_artifact_import

        proof_path = args.compatible_artifact_import.expanduser().resolve()
        proof_manifest = proof_path.with_suffix(proof_path.suffix + ".manifest.json")
        report["compatible_artifact_import"] = {
            "path": str(proof_path),
            "sha256": file_sha256(proof_path),
            "manifest_sha256": file_sha256(proof_manifest),
        }
        validate_artifact_import(proof_path, snapshot=report)
        import_hashes = {
            "compatible_artifact_import": file_sha256(proof_path),
            "compatible_artifact_import_manifest": file_sha256(proof_manifest),
        }
    write_json_artifact(
        args.output,
        report,
        stage="snapshot_campaign_inputs",
        config={"config_hash": config.hash, "large_file_hash_cutoff_mib": 10},
        input_hashes={
            **import_hashes,
            "code_inventory": report["code_inventory_sha256"],
            "paper_plan_inventory": report["paper_plan_inventory_sha256"],
            "model_documentation": file_sha256(args.model_doc),
            "datasets": stable_hash(datasets),
            "model_snapshots": stable_hash(model_snapshots),
            "vendor_sources": stable_hash(vendors),
            "official_baseline_runtime": stable_hash(official_runtime),
            "minicheck_runtime": stable_hash(minicheck_runtime),
            "nltk_data": stable_hash(nltk_data),
            "matrix_config": file_sha256(args.matrix_config),
            "model_endpoint_environment": stable_hash(endpoint_environment),
            "model_transport_environment": stable_hash(model_transport_environment),
        },
        metadata={
            "formal_campaign": True,
            "code_file_count": len(code_files),
            "dataset_count": len(datasets),
            "model_snapshot_count": len(model_snapshots),
            "endpoint_count": len(endpoint_environment),
            "model_transport_setting_count": len(model_transport_environment),
        },
    )


if __name__ == "__main__":
    main()
