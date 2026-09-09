"""Deterministic JSON/JSONL helpers and artifact manifests."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .exceptions import ArtifactError

SCHEMA_VERSION = "gcro-revision-v1"


def ensure_distinct_output_paths(
    outputs: Iterable[str | Path],
    inputs: Iterable[str | Path],
) -> None:
    """Reject output/output and output/input aliases before any source is read."""

    resolved_outputs = [Path(path).expanduser().resolve() for path in outputs]
    if len(resolved_outputs) != len(set(resolved_outputs)):
        raise ValueError(f"Output paths must be distinct: {resolved_outputs}")
    resolved_inputs = {Path(path).expanduser().resolve() for path in inputs}
    collisions = sorted(str(path) for path in set(resolved_outputs) & resolved_inputs)
    if collisions:
        raise ValueError(f"Output paths cannot overwrite input artifacts: {collisions}")


def canonical_json(value: Any) -> str:
    if is_dataclass(value):
        value = asdict(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ArtifactError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc


def _atomic_text_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_json(path: str | Path, value: Any) -> None:
    content = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    _atomic_text_write(Path(path), content)


def write_jsonl(path: str | Path, records: Iterable[Any]) -> int:
    rows: list[str] = []
    for record in records:
        if is_dataclass(record):
            record = asdict(record)
        rows.append(json.dumps(record, ensure_ascii=False, sort_keys=True))
    _atomic_text_write(Path(path), "\n".join(rows) + ("\n" if rows else ""))
    return len(rows)


@dataclass(slots=True)
class ArtifactManifest:
    stage: str
    config_hash: str
    input_hashes: dict[str, str]
    record_count: int
    output_sha256: str
    created_at_utc: str
    schema_version: str = SCHEMA_VERSION
    complete: bool = True
    metadata: dict[str, Any] | None = None


def write_artifact(
    output_path: str | Path,
    records: Iterable[Any],
    *,
    stage: str,
    config: Any,
    input_hashes: dict[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> ArtifactManifest:
    output = Path(output_path)
    count = write_jsonl(output, records)
    manifest = ArtifactManifest(
        stage=stage,
        config_hash=stable_hash(config),
        input_hashes=input_hashes or {},
        record_count=count,
        output_sha256=file_sha256(output),
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        metadata=metadata,
    )
    write_json(output.with_suffix(output.suffix + ".manifest.json"), asdict(manifest))
    return manifest


def write_json_artifact(
    output_path: str | Path,
    value: Any,
    *,
    stage: str,
    config: Any,
    input_hashes: dict[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
    record_count: int = 1,
) -> ArtifactManifest:
    """Atomically write a JSON report and the same audited sidecar used by JSONL artifacts."""

    if record_count < 0:
        raise ValueError("record_count must be non-negative")
    output = Path(output_path)
    write_json(output, value)
    manifest = ArtifactManifest(
        stage=stage,
        config_hash=stable_hash(config),
        input_hashes=input_hashes or {},
        record_count=record_count,
        output_sha256=file_sha256(output),
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        metadata=metadata,
    )
    write_json(output.with_suffix(output.suffix + ".manifest.json"), asdict(manifest))
    return manifest


def validate_artifact(path: str | Path, expected_config: Any | None = None) -> ArtifactManifest:
    output = Path(path)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if not output.exists() or not manifest_path.exists():
        raise ArtifactError(f"Artifact or manifest is missing: {output}")
    raw = read_json(manifest_path)
    manifest = ArtifactManifest(**raw)
    if not manifest.complete:
        raise ArtifactError(f"Artifact is marked incomplete: {output}")
    if manifest.schema_version != SCHEMA_VERSION:
        raise ArtifactError(
            f"Schema mismatch for {output}: {manifest.schema_version} != {SCHEMA_VERSION}"
        )
    observed = file_sha256(output)
    if observed != manifest.output_sha256:
        raise ArtifactError(f"Checksum mismatch for {output}")
    if expected_config is not None and stable_hash(expected_config) != manifest.config_hash:
        raise ArtifactError(f"Configuration mismatch for cached artifact: {output}")
    return manifest
