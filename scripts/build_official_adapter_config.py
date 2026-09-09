#!/usr/bin/env python3
"""Build the untracked worker-command JSON for pinned graph baselines.

This script performs no model or baseline call.  It resolves every executable/source/runtime path,
refuses to overwrite an existing file, and writes the four method commands consumed by
``scripts/run_baselines.py --official-adapter-config``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_EXPERIMENT_ROOT = Path("/data/gaiyiming/gcro_tcss_revision_20260905")
DEFAULT_PROJECT_ROOT = Path("/home/gaiyiming/Paper/code")


def _required_path(path: Path, *, executable: bool = False) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Required path does not exist: {resolved}")
    if executable and not resolved.is_file():
        raise ValueError(f"Expected executable file, got: {resolved}")
    return resolved


def build_config(
    *,
    project_root: Path,
    experiment_root: Path,
    workspace_root: Path,
    timeout_seconds: float,
    model_timeout_seconds: float,
    concurrency: int,
    context_tokens: int,
    validate_paths: bool = True,
) -> dict[str, Any]:
    if timeout_seconds <= 0 or model_timeout_seconds <= 0:
        raise ValueError("Timeouts must be positive")
    if concurrency < 1 or context_tokens < 512:
        raise ValueError("Concurrency must be positive and context_tokens must be >=512")
    project = project_root.expanduser().resolve()
    experiment = experiment_root.expanduser().resolve()
    workspaces = workspace_root.expanduser().resolve()
    environment_root = experiment / "environment" / "official-baselines"
    source_root = experiment / "vendor" / "official"
    runtime_dir = project / "deployments" / "official_baselines"
    worker_dir = project / "src" / "gcro" / "baselines" / "workers"
    runtime_cache_root = experiment / "environment" / "official-baseline-runtime-cache"
    runtime_tmp_root = experiment / "tmp" / "official-baseline-runtime"
    family_specs = {
        "graphrag": {
            "python": environment_root / "graphrag-3.1.2" / "bin" / "python",
            "worker": worker_dir / "graphrag_worker.py",
            "factory": "gcro_official_runtime:create_graphrag_runtime",
            "source": source_root / "graphrag",
        },
        "lightrag": {
            "python": environment_root / "lightrag-1.5.7" / "bin" / "python",
            "worker": worker_dir / "lightrag_worker.py",
            "factory": "gcro_official_runtime:create_lightrag_runtime",
            "source": source_root / "lightrag",
        },
    }
    if validate_paths:
        _required_path(runtime_dir / "gcro_official_runtime.py")
        for spec in family_specs.values():
            _required_path(spec["python"], executable=True)
            _required_path(spec["worker"])
            _required_path(spec["source"])
    environment = {
        "PYTHONHASHSEED": "0",
        "TOKENIZERS_PARALLELISM": "false",
        "TMPDIR": str(runtime_tmp_root),
        "XDG_CACHE_HOME": str(runtime_cache_root / "xdg"),
        "TIKTOKEN_CACHE_DIR": str(runtime_cache_root / "tiktoken"),
        "GCRO_LLAMA3_8B_BASE_URL": "http://localhost:28100/v1",
        "GCRO_QWEN25_7B_BASE_URL": "http://localhost:28101/v1",
        "GCRO_QWEN25_32B_BASE_URL": "http://localhost:28102/v1",
        "GCRO_BGE_BASE_URL": "http://localhost:28103/v1",
        "GCRO_OFFICIAL_TIMEOUT_SECONDS": str(model_timeout_seconds),
        "GCRO_OFFICIAL_CONCURRENCY": str(concurrency),
        "GCRO_OFFICIAL_CONTEXT_TOKENS": str(context_tokens),
        "GCRO_OFFICIAL_CHUNK_TOKENS": "384",
        "GCRO_OFFICIAL_CHUNK_OVERLAP_TOKENS": "64",
        "GCRO_GRAPHRAG_QUERY_METHOD": "global",
        "GCRO_OFFICIAL_INTERMEDIATE_MAX_OUTPUT_TOKENS": "4096",
        "GCRO_LIGHTRAG_QUERY_MODE": "mix",
        "GCRO_LIGHTRAG_TOP_K": "5",
    }
    output: dict[str, Any] = {}
    for family, spec in family_specs.items():
        command = [
            str(spec["python"]),
            str(spec["worker"]),
            "--runtime-factory",
            str(spec["factory"]),
            "--factory-path",
            str(runtime_dir),
            "--workspace-root",
            str(workspaces / family),
            "--source-dir",
            str(spec["source"]),
        ]
        for setting in ("adapted", "controlled"):
            output[f"{family}_{setting}"] = {
                "command": command,
                "timeout_seconds": float(timeout_seconds),
                "environment": environment,
            }
    return output


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build pinned GraphRAG/LightRAG adapter command JSON"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=DEFAULT_EXPERIMENT_ROOT / "runs" / "official-baseline-workspaces",
    )
    parser.add_argument("--timeout-seconds", type=float, default=14400.0)
    parser.add_argument("--model-timeout-seconds", type=float, default=600.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--context-tokens", type=int, default=6000)
    parser.add_argument(
        "--skip-path-validation",
        action="store_true",
        help="Only for rendering a template before isolated environments exist",
    )
    args = parser.parse_args()
    config = build_config(
        project_root=args.project_root,
        experiment_root=args.experiment_root,
        workspace_root=args.workspace_root,
        timeout_seconds=args.timeout_seconds,
        model_timeout_seconds=args.model_timeout_seconds,
        concurrency=args.concurrency,
        context_tokens=args.context_tokens,
        validate_paths=not args.skip_path_validation,
    )
    if not args.skip_path_validation:
        environment = config["graphrag_controlled"]["environment"]
        for name in ("TMPDIR", "XDG_CACHE_HOME", "TIKTOKEN_CACHE_DIR"):
            Path(environment[name]).mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(config, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode(
        "utf-8"
    )
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        handle.write(encoded)
    print(
        json.dumps(
            {
                "output": str(output),
                "sha256": _sha256(encoded),
                "methods": sorted(config),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
