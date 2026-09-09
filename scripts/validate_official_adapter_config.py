#!/usr/bin/env python3
"""Validate an existing official-adapter JSON against the deterministic builder."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from build_official_adapter_config import (
    DEFAULT_EXPERIMENT_ROOT,
    DEFAULT_PROJECT_ROOT,
    build_config,
)


def _load_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise RuntimeError("Adapter config must be a JSON object")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
    parser.add_argument("--timeout-seconds", type=float, default=14400.0)
    parser.add_argument("--model-timeout-seconds", type=float, default=600.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--context-tokens", type=int, default=6000)
    args = parser.parse_args()

    path = args.config.expanduser().resolve()
    actual = _load_object(path)
    expected = build_config(
        project_root=args.project_root,
        experiment_root=args.experiment_root,
        workspace_root=args.workspace_root,
        timeout_seconds=args.timeout_seconds,
        model_timeout_seconds=args.model_timeout_seconds,
        concurrency=args.concurrency,
        context_tokens=args.context_tokens,
        validate_paths=True,
    )
    if actual != expected:
        raise RuntimeError("Existing adapter config differs from the deterministic builder output")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "status": "passed",
                "config": str(path),
                "sha256": digest,
                "methods": sorted(actual),
                "workspace_root": str(args.workspace_root.expanduser().resolve()),
                "model_calls": 0,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
