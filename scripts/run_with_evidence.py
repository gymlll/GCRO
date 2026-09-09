#!/usr/bin/env python3
"""Run one command while preserving its combined log and append-only execution receipt."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ENVIRONMENT_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "GCRO_EXPERIMENT_ROOT",
    "GCRO_VENDOR_DIR",
    "GCRO_BASELINE_ENV_DIR",
    "GCRO_OFFICIAL_RUN_NAMESPACE",
    "GCRO_LLAMA3_8B_BASE_URL",
    "GCRO_QWEN25_7B_BASE_URL",
    "GCRO_QWEN25_32B_BASE_URL",
    "GCRO_BGE_BASE_URL",
    "GCRO_BGE_RERANKER_BASE_URL",
    "HF_HUB_OFFLINE",
    "HF_HOME",
    "TRANSFORMERS_OFFLINE",
    "TRANSFORMERS_CACHE",
    "NLTK_DATA",
    "PYTHONPATH",
    "PYTHONDONTWRITEBYTECODE",
    "TOKENIZERS_PARALLELISM",
    "TMPDIR",
    "XDG_CACHE_HOME",
    "MPLCONFIGDIR",
    "GCRO_MODEL_TIMEOUT_SECONDS",
    "GCRO_MODEL_MAX_ATTEMPTS",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _append_receipt(path: Path, receipt: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("A command is required after --")
    if not args.name.strip() or any(character in args.name for character in "/\\"):
        raise ValueError("--name must be a non-empty filename-safe label")

    args.log_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc)
    stamp = started_at.strftime("%Y%m%dT%H%M%S.%fZ")
    log_path = args.log_dir / f"{stamp}.{args.name}.{os.getpid()}.log"
    started = time.perf_counter()
    return_code = 127
    error: str | None = None
    try:
        with log_path.open("x", encoding="utf-8") as log:
            log.write(f"command={json.dumps(command, ensure_ascii=False)}\n")
            log.write(f"cwd={Path.cwd().resolve()}\n")
            log.flush()
            process = subprocess.Popen(
                command,
                cwd=Path.cwd(),
                env=os.environ.copy(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
            return_code = process.wait()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        finished_at = datetime.now(timezone.utc)
        receipt = {
            "schema_version": "gcro-execution-receipt-v1",
            "name": args.name,
            "command": command,
            "cwd": str(Path.cwd().resolve()),
            "started_at_utc": started_at.isoformat(),
            "finished_at_utc": finished_at.isoformat(),
            "wall_clock_seconds": time.perf_counter() - started,
            "return_code": return_code,
            "error": error,
            "environment": {key: os.environ[key] for key in ENVIRONMENT_KEYS if key in os.environ},
            "log_path": str(log_path.resolve()),
            "log_sha256": _sha256(log_path) if log_path.is_file() else None,
        }
        _append_receipt(args.ledger, receipt)
    raise SystemExit(return_code)


if __name__ == "__main__":
    main()
