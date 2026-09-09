"""Dependency-light helpers for one-shot official-baseline worker processes.

This module intentionally imports no GCRO package code.  The workers are executed directly by
their isolated Python environments, where only the official package and a user runtime factory
need to be importable.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import tempfile
import urllib.parse
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = "gcro-official-baseline-v1"

SOURCE_SPECS: dict[str, dict[str, str]] = {
    "graphrag": {
        "repository": "https://github.com/microsoft/graphrag.git",
        "ref": "v3.1.2",
        "commit": "243637c4eb94e34c3a5e5c7d871a725e8d6b77fc",
        "distribution": "graphrag",
        "version": "3.1.2",
    },
    "lightrag": {
        "repository": "https://github.com/HKUDS/LightRAG.git",
        "ref": "v1.5.7",
        "commit": "28ff1b05f2ac3f3e6fa14dd2cd33656579bd0c9c",
        "distribution": "lightrag-hku",
        "version": "1.5.7",
    },
}

_TOP_LEVEL_FIELDS = {
    "protocol_version",
    "request_id",
    "method",
    "family",
    "setting",
    "question_id",
    "question",
    "documents",
    "corpus_hash",
    "question_pool_hash",
    "workspace_key",
    "source",
    "generation",
    "contract",
    "metadata",
}
_DOCUMENT_FIELDS = {"document_id", "title", "text", "rank"}
_GENERATION_FIELDS = {
    "model_id",
    "temperature",
    "max_output_tokens",
    "seed",
    "maximum_evidence_documents",
}
_CONTRACT_FIELDS = {
    "per_question_workspace_required",
    "gold_fields_present",
    "response_must_echo_indexed_document_ids",
    "native_graph_construction_required",
    "native_author_query_required",
    "common_backbone_and_budget_required",
}
_METADATA_FIELDS = {"document_scope", "ranked_evidence_hash"}


class WorkerContractError(RuntimeError):
    """The request, runtime factory, or official package violated the adapter contract."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_hash(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _exact_fields(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    observed = set(value)
    if observed != expected:
        raise WorkerContractError(
            f"{label} fields differ from the allowlist; "
            f"missing={sorted(expected - observed)}, extra={sorted(observed - expected)}"
        )


def _required_string(value: Mapping[str, Any], field: str, label: str) -> str:
    observed = value.get(field)
    if not isinstance(observed, str) or not observed.strip():
        raise WorkerContractError(f"{label}.{field} must be a non-empty string")
    return observed


def _hash_string(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise WorkerContractError(f"{label} must be a lowercase SHA-256 hex digest")
    return value


def read_one_request() -> dict[str, Any]:
    lines = [line for line in sys.stdin.read().splitlines() if line.strip()]
    if len(lines) != 1:
        raise WorkerContractError(
            f"Worker stdin must contain exactly one JSON object, observed {len(lines)} lines"
        )
    try:
        value = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise WorkerContractError(f"Worker stdin is invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise WorkerContractError("Worker request must be a JSON object")
    return value


def validate_request(request: Mapping[str, Any], *, family: str) -> list[dict[str, Any]]:
    """Validate the gold-free allowlist and independently recompute identity hashes."""

    if family not in SOURCE_SPECS:
        raise WorkerContractError(f"Unknown official family: {family!r}")
    _exact_fields(request, _TOP_LEVEL_FIELDS, "request")
    if request.get("protocol_version") != PROTOCOL_VERSION:
        raise WorkerContractError("Unsupported official-baseline protocol version")
    if request.get("family") != family:
        raise WorkerContractError("Worker family does not match the request")
    setting = request.get("setting")
    if setting not in {"adapted", "controlled"}:
        raise WorkerContractError("setting must be 'adapted' or 'controlled'")
    method = _required_string(request, "method", "request")
    if method != f"{family}_{setting}":
        raise WorkerContractError(f"Unexpected method/family/setting combination: {method}")
    question_id = _required_string(request, "question_id", "request")
    _required_string(request, "question", "request")

    raw_documents = request.get("documents")
    if not isinstance(raw_documents, list) or not raw_documents:
        raise WorkerContractError("documents must be a non-empty JSON list")
    documents: list[dict[str, Any]] = []
    observed_ids: set[str] = set()
    for index, raw in enumerate(raw_documents):
        if not isinstance(raw, dict):
            raise WorkerContractError(f"documents[{index}] must be an object")
        _exact_fields(raw, _DOCUMENT_FIELDS, f"documents[{index}]")
        document_id = _required_string(raw, "document_id", f"documents[{index}]")
        if document_id in observed_ids:
            raise WorkerContractError(f"Duplicate document_id: {document_id!r}")
        observed_ids.add(document_id)
        title = raw.get("title")
        text = raw.get("text")
        rank = raw.get("rank")
        if not isinstance(title, str) or not isinstance(text, str) or not text.strip():
            raise WorkerContractError(f"documents[{index}] needs string title and non-empty text")
        if rank is not None and (isinstance(rank, bool) or not isinstance(rank, int) or rank < 1):
            raise WorkerContractError(f"documents[{index}].rank must be null or positive integer")
        documents.append(dict(raw))

    expected_corpus_hash = stable_hash(
        sorted(
            (
                {
                    "document_id": document["document_id"],
                    "title": document["title"],
                    "text": document["text"],
                }
                for document in documents
            ),
            key=lambda row: (row["document_id"], row["title"], row["text"]),
        )
    )
    corpus_hash = _hash_string(request.get("corpus_hash"), "request.corpus_hash")
    if corpus_hash != expected_corpus_hash:
        raise WorkerContractError("corpus_hash does not match the exact requested documents")
    question_pool_hash = _hash_string(
        request.get("question_pool_hash"), "request.question_pool_hash"
    )
    workspace_key = _hash_string(request.get("workspace_key"), "request.workspace_key")
    expected_workspace_key = stable_hash(
        {
            "namespace": method,
            "question_pool_hash": question_pool_hash,
            "indexed_corpus_hash": corpus_hash,
            "indexed_document_order_hash": stable_hash(documents),
        }
    )
    if workspace_key != expected_workspace_key:
        raise WorkerContractError(
            "workspace_key is not bound to method/question-pool/ordered corpus"
        )
    expected_request_id = f"{question_id}:{method}:{workspace_key[:16]}"
    if request.get("request_id") != expected_request_id:
        raise WorkerContractError("request_id does not match the isolated request identity")

    source = request.get("source")
    if not isinstance(source, dict):
        raise WorkerContractError("source must be an object")
    _exact_fields(source, {"repository", "ref", "commit"}, "source")
    source_spec = SOURCE_SPECS[family]
    for field in ("repository", "ref", "commit"):
        if source.get(field) != source_spec[field]:
            raise WorkerContractError(f"Pinned source mismatch for {field}")

    generation = request.get("generation")
    if not isinstance(generation, dict):
        raise WorkerContractError("generation must be an object")
    _exact_fields(generation, _GENERATION_FIELDS, "generation")
    _required_string(generation, "model_id", "generation")
    temperature = generation.get("temperature")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise WorkerContractError("generation.temperature must be numeric")
    max_output_tokens = generation.get("max_output_tokens")
    if (
        isinstance(max_output_tokens, bool)
        or not isinstance(max_output_tokens, int)
        or max_output_tokens < 1
    ):
        raise WorkerContractError("generation.max_output_tokens must be a positive integer")
    seed = generation.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise WorkerContractError("generation.seed must be an integer")
    maximum_documents = generation.get("maximum_evidence_documents")
    if (
        isinstance(maximum_documents, bool)
        or not isinstance(maximum_documents, int)
        or maximum_documents < 0
    ):
        raise WorkerContractError(
            "generation.maximum_evidence_documents must be a non-negative integer"
        )
    if maximum_documents != len(documents):
        raise WorkerContractError(
            "Request must index exactly its declared source-document evidence budget"
        )

    contract = request.get("contract")
    if not isinstance(contract, dict):
        raise WorkerContractError("contract must be an object")
    _exact_fields(contract, _CONTRACT_FIELDS, "contract")
    required_true = (
        "per_question_workspace_required",
        "response_must_echo_indexed_document_ids",
        "native_graph_construction_required",
    )
    if any(contract.get(field) is not True for field in required_true):
        raise WorkerContractError("Required isolation/method-integrity contract flag is false")
    if contract.get("gold_fields_present") is not False:
        raise WorkerContractError("Request says gold-only fields are present")
    if contract.get("native_author_query_required") is not (setting == "adapted"):
        raise WorkerContractError("native_author_query_required disagrees with setting")
    if contract.get("common_backbone_and_budget_required") is not (setting == "controlled"):
        raise WorkerContractError("common_backbone_and_budget_required disagrees with setting")

    metadata = request.get("metadata")
    if not isinstance(metadata, dict):
        raise WorkerContractError("metadata must be an object")
    _exact_fields(metadata, _METADATA_FIELDS, "metadata")
    _hash_string(metadata.get("ranked_evidence_hash"), "metadata.ranked_evidence_hash")
    return documents


def verify_source_and_package(*, family: str, source_dir: Path) -> None:
    spec = SOURCE_SPECS[family]
    source = source_dir.resolve()
    if not (source / ".git").exists():
        raise WorkerContractError(f"Pinned source checkout is missing at {source}")
    inside = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "--is-inside-work-tree"],
        check=False,
        capture_output=True,
        text=True,
    )
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        raise WorkerContractError(f"Pinned source is not a valid Git worktree: {source}")
    completed = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise WorkerContractError(f"Cannot inspect source checkout: {completed.stderr[-1000:]}")
    if completed.stdout.strip() != spec["commit"]:
        raise WorkerContractError(
            f"Source commit mismatch: {completed.stdout.strip()} != {spec['commit']}"
        )
    dirty = subprocess.run(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all"],
        check=False,
        capture_output=True,
        text=True,
    )
    if dirty.returncode != 0 or dirty.stdout.strip():
        raise WorkerContractError(
            "Pinned official source checkout is dirty; experiments require byte-identical source"
        )
    try:
        distribution = importlib.metadata.distribution(spec["distribution"])
        version = distribution.version
    except importlib.metadata.PackageNotFoundError as exc:
        raise WorkerContractError(
            f"Official distribution {spec['distribution']!r} is not installed"
        ) from exc
    if version != spec["version"]:
        raise WorkerContractError(
            f"Official package version mismatch: {version!r} != {spec['version']!r}"
        )
    direct_url_text = distribution.read_text("direct_url.json")
    if direct_url_text is None:
        raise WorkerContractError(
            "Official package lacks direct_url.json; install it from the pinned local checkout"
        )
    try:
        direct_url = json.loads(direct_url_text)
        parsed_url = urllib.parse.urlparse(str(direct_url["url"]))
        installed_from = Path(urllib.parse.unquote(parsed_url.path)).resolve()
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise WorkerContractError("Official package has invalid direct_url.json") from exc
    if parsed_url.scheme != "file" or not installed_from.is_relative_to(source):
        raise WorkerContractError(
            f"Official package was not installed from pinned checkout {source}: {direct_url}"
        )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _path_identity_component(value: str, *, label: str) -> str:
    """Return a readable, traversal-safe component that remains hash-bound to ``value``."""

    if not value.strip():
        raise WorkerContractError(f"{label} must be a non-empty string")
    readable = "".join(
        character if character.isalnum() or character in {"-", "_", "."} else "-"
        for character in value.strip()
    )
    readable = readable.strip(".-_")[:48] or label
    return f"{readable}.{stable_hash(value)[:12]}"


def _write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def create_fresh_workspace(request: Mapping[str, Any], root: Path) -> Path:
    """Allocate a concurrency-safe, evidence-preserving workspace attempt.

    A logical official-baseline request may be retried after a worker crash.  Each physical
    attempt therefore gets a new directory instead of reusing (or deleting) an incomplete
    directory.  The stable parent binds the campaign/task namespace, method, model, and logical
    workspace key; ``tempfile.mkdtemp`` atomically allocates the final attempt component.
    """

    root.mkdir(parents=True, exist_ok=True)
    resolved_root = root.resolve()
    method = str(request["method"])
    generation = request.get("generation")
    if not isinstance(generation, Mapping):
        raise WorkerContractError("request.generation must be an object")
    model_id = generation.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise WorkerContractError("request.generation.model_id must be a non-empty string")
    run_namespace = os.environ.get("GCRO_OFFICIAL_RUN_NAMESPACE", "standalone")
    namespace_component = _path_identity_component(
        run_namespace, label="GCRO_OFFICIAL_RUN_NAMESPACE"
    )
    method_component = _path_identity_component(method, label="method")
    model_component = _path_identity_component(model_id, label="model_id")
    logical_parent = (
        resolved_root
        / namespace_component
        / method_component
        / model_component
        / str(request["workspace_key"])
        / "attempts"
    )
    resolved_parent = logical_parent.resolve(strict=False)
    if not resolved_parent.is_relative_to(resolved_root):
        raise WorkerContractError("Resolved workspace escaped --workspace-root")
    resolved_parent.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=resolved_parent)).resolve()
    if not attempt.is_relative_to(resolved_root):
        raise WorkerContractError("Allocated workspace escaped --workspace-root")
    manifest = {
        "protocol_version": request["protocol_version"],
        "request_id": request["request_id"],
        "method": method,
        "model_id": model_id,
        "question_id": request["question_id"],
        "question_pool_hash": request["question_pool_hash"],
        "corpus_hash": request["corpus_hash"],
        "workspace_key": request["workspace_key"],
        "run_namespace": run_namespace,
        "namespace_component": namespace_component,
        "attempt_id": attempt.name,
        "started_at_utc": _utc_now(),
        "worker_pid": os.getpid(),
        "state": "started",
    }
    _write_json_exclusive(attempt / "gcro_request_manifest.json", manifest)
    _write_json_exclusive(attempt / "gcro_attempt_started.json", manifest)
    return attempt


def mark_workspace_complete(workspace: Path, response: Mapping[str, Any]) -> Path:
    """Atomically publish the success marker for one unique workspace attempt."""

    resolved = workspace.resolve()
    started = resolved / "gcro_attempt_started.json"
    if not started.is_file():
        raise WorkerContractError(f"Workspace has no started marker: {resolved}")
    complete = resolved / "gcro_attempt_complete.json"
    if complete.exists():
        raise WorkerContractError(f"Workspace already has a complete marker: {resolved}")
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "request_id": response.get("request_id"),
        "method": response.get("method"),
        "model_id": response.get("model_id"),
        "workspace_key": response.get("workspace_key"),
        "response_sha256": stable_hash(response),
        "completed_at_utc": _utc_now(),
        "worker_pid": os.getpid(),
        "state": "complete",
    }
    temporary = resolved / f".gcro_attempt_complete.{uuid.uuid4().hex}.tmp"
    _write_json_exclusive(temporary, payload)
    try:
        # Same-directory hard-link publication is atomic and, unlike replace(), can never
        # overwrite an already-published completion marker.
        os.link(temporary, complete)
    except FileExistsError as exc:
        raise WorkerContractError(f"Workspace already has a complete marker: {resolved}") from exc
    else:
        temporary.unlink()
    directory_fd = os.open(resolved, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return complete


def load_runtime_factory(spec: str, factory_paths: Sequence[Path]) -> Any:
    for path in reversed(factory_paths):
        resolved = str(path.resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
    module_name, separator, attribute_name = spec.partition(":")
    if not separator or not module_name or not attribute_name:
        raise WorkerContractError(
            f"Runtime factory must have form module.path:callable, got {spec!r}"
        )
    factory = getattr(importlib.import_module(module_name), attribute_name, None)
    if not callable(factory):
        raise WorkerContractError(f"Runtime factory is not callable: {spec}")
    return factory


def build_runtime(factory: Any, request: Mapping[str, Any], workspace: Path) -> Any:
    runtime = factory(request=dict(request), workspace_dir=workspace)
    if runtime is None:
        raise WorkerContractError("Runtime factory returned None")
    return runtime


def verify_runtime_generation(runtime: Any, request: Mapping[str, Any]) -> None:
    generation = request["generation"]
    if getattr(runtime, "model_id", None) != generation["model_id"]:
        raise WorkerContractError("Runtime model_id does not match the common model backbone")
    runtime_temperature = getattr(runtime, "temperature", None)
    if (
        isinstance(runtime_temperature, bool)
        or not isinstance(runtime_temperature, (int, float))
        or float(runtime_temperature) != float(generation["temperature"])
    ):
        raise WorkerContractError("Runtime temperature does not match the requested temperature")
    if getattr(runtime, "max_output_tokens", None) != generation["max_output_tokens"]:
        raise WorkerContractError(
            "Runtime max_output_tokens does not match the common generation budget"
        )
    if getattr(runtime, "seed", None) != generation["seed"]:
        raise WorkerContractError("Runtime seed does not match the common generation budget")
    if getattr(runtime, "enforces_generation_budget", None) is not True:
        raise WorkerContractError(
            "Runtime must attest enforces_generation_budget=True after applying model, "
            "temperature, max_output_tokens, and seed to every completion call"
        )


def reset_usage_meter(runtime: Any) -> Any:
    meter = getattr(runtime, "usage_meter", None)
    reset = getattr(meter, "reset", None)
    summary = getattr(meter, "summary", None)
    if meter is None or not callable(reset) or not callable(summary):
        raise WorkerContractError(
            "Runtime must provide usage_meter.reset() and usage_meter.summary(); estimates are "
            "not accepted"
        )
    reset()
    return meter


def usage_snapshot(meter: Any) -> dict[str, int | float | None]:
    raw = meter.summary()
    if not isinstance(raw, Mapping):
        raise WorkerContractError("usage_meter.summary() must return a mapping")
    output: dict[str, int | float | None] = {}
    for field in ("requests", "completions"):
        value = raw.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise WorkerContractError(f"Measured usage.{field} must be non-negative integer")
        output[field] = value
    for field in ("input_tokens", "output_tokens"):
        value = raw.get(field)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise WorkerContractError(
                f"Measured usage.{field} must be null or a non-negative integer"
            )
        output[field] = value
    provider_latency = raw.get("provider_latency_seconds")
    if (
        isinstance(provider_latency, bool)
        or not isinstance(provider_latency, (int, float))
        or not math.isfinite(float(provider_latency))
        or float(provider_latency) < 0
    ):
        raise WorkerContractError(
            "Measured usage.provider_latency_seconds must be a finite non-negative number"
        )
    output["provider_latency_seconds"] = float(provider_latency)
    return output


def usage_with_breakdown(
    *,
    indexing_snapshot: Mapping[str, int | float | None],
    total_snapshot: Mapping[str, int | float | None],
    indexing_latency_seconds: float,
    online_query_latency_seconds: float,
    native_query_skipped: bool = False,
) -> dict[str, Any]:
    """Derive non-overlapping phase usage from a cumulative meter."""

    indexing: dict[str, Any] = dict(indexing_snapshot)
    online: dict[str, Any] = {}
    for field in ("requests", "completions"):
        before = indexing_snapshot[field]
        after = total_snapshot[field]
        assert isinstance(before, int) and isinstance(after, int)
        difference = after - before
        if difference < 0:
            raise WorkerContractError(f"Cumulative usage.{field} decreased between phases")
        online[field] = difference
    for field in ("input_tokens", "output_tokens"):
        before = indexing_snapshot[field]
        after = total_snapshot[field]
        if before is None or after is None:
            online[field] = None
        else:
            difference = after - before
            if difference < 0:
                raise WorkerContractError(f"Cumulative usage.{field} decreased between phases")
            online[field] = difference
    indexing_provider_latency = float(indexing_snapshot["provider_latency_seconds"])
    total_provider_latency = float(total_snapshot["provider_latency_seconds"])
    online_provider_latency = total_provider_latency - indexing_provider_latency
    if online_provider_latency < -1e-12:
        raise WorkerContractError(
            "Cumulative usage.provider_latency_seconds decreased between phases"
        )
    online_provider_latency = max(0.0, online_provider_latency)
    indexing.pop("provider_latency_seconds")
    online.pop("provider_latency_seconds", None)
    indexing["latency_seconds"] = indexing_provider_latency
    online["latency_seconds"] = online_provider_latency
    indexing["official_phase_wall_clock_seconds"] = float(indexing_latency_seconds)
    online["official_phase_wall_clock_seconds"] = float(online_query_latency_seconds)
    indexing["latency_semantics"] = "summed_provider_response_elapsed_seconds"
    online["latency_semantics"] = "summed_provider_response_elapsed_seconds"
    for label, phase in (("indexing", indexing), ("online_query", online)):
        if label == "online_query" and native_query_skipped:
            if any(
                phase[field] != 0
                for field in (
                    "requests",
                    "completions",
                    "input_tokens",
                    "output_tokens",
                    "latency_seconds",
                    "official_phase_wall_clock_seconds",
                )
            ):
                raise WorkerContractError("Skipped native query must have exactly zero usage")
            continue
        # A fully cached native query legitimately performs no online provider
        # request; preserve the zero usage breakdown instead of fabricating one.
        if label == "online_query":
            continue
        if phase["requests"] < 1 or phase["completions"] < 1:
            raise WorkerContractError(
                f"Measured {label} usage must contain at least one request and completion"
            )
    total: dict[str, Any] = dict(total_snapshot)
    total.pop("provider_latency_seconds")
    total["latency_seconds"] = total_provider_latency
    total["official_phase_wall_clock_seconds"] = float(
        indexing_latency_seconds + online_query_latency_seconds
    )
    total["latency_semantics"] = "summed_provider_response_elapsed_seconds"
    total["breakdown"] = {"indexing": indexing, "online_query": online}
    return total


def require_within(path_value: Any, workspace: Path, label: str) -> Path:
    if not isinstance(path_value, (str, Path)) or not str(path_value).strip():
        raise WorkerContractError(f"{label} must be a local path inside the workspace")
    if "://" in str(path_value):
        raise WorkerContractError(f"{label} cannot use a remote/shared URI")
    resolved = Path(path_value).resolve()
    if not resolved.is_relative_to(workspace.resolve()):
        raise WorkerContractError(f"{label} escapes the per-question workspace: {resolved}")
    return resolved


def common_response(
    request: Mapping[str, Any],
    *,
    answer: str,
    usage: Mapping[str, Any],
    indexed_document_ids: Sequence[str],
    used_document_ids: Sequence[str],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(answer, str) or not answer.strip():
        raise WorkerContractError("Official query returned an empty/non-string answer")
    expected_ids = [str(document["document_id"]) for document in request["documents"]]
    if list(indexed_document_ids) != expected_ids:
        raise WorkerContractError(
            "Worker did not preserve the exact requested document IDs and order"
        )
    used_ids = list(used_document_ids)
    used_id_set = set(used_ids)
    canonical_used_ids = [document_id for document_id in expected_ids if document_id in used_id_set]
    if used_ids != canonical_used_ids:
        raise WorkerContractError(
            "Worker used_document_ids must be a unique request-ordered subset"
        )
    setting = str(request["setting"])
    return {
        "protocol_version": PROTOCOL_VERSION,
        "request_id": request["request_id"],
        "method": request["method"],
        "setting": setting,
        "question_id": request["question_id"],
        "corpus_hash": request["corpus_hash"],
        "question_pool_hash": request["question_pool_hash"],
        "workspace_key": request["workspace_key"],
        "source_commit": request["source"]["commit"],
        "indexed_document_ids": list(indexed_document_ids),
        "used_document_ids": used_ids,
        "per_question_workspace": True,
        "gold_fields_received": False,
        "native_graph_construction_used": True,
        "native_author_query_used": metadata.get("native_query_skipped") is not True,
        "method_failure": metadata.get("method_failure") is True,
        "common_budget_applied": setting == "controlled",
        "generation_budget": dict(request["generation"]),
        "generation_budget_verified": True,
        "answer": answer.strip(),
        "model_id": request["generation"]["model_id"],
        "selected_candidate_ids": ["c0"],
        "candidates": [
            {
                "candidate_id": "c0",
                "candidate_index": 0,
                "generation_round": 0,
                "answer": answer.strip(),
                "raw_text": metadata.get("native_raw_response", answer),
                "strategy": (
                    "native_method_failure_abstention"
                    if metadata.get("method_failure") is True
                    else "author_released_query"
                ),
            }
        ],
        "usage": dict(usage),
        "metadata": dict(metadata),
    }


def emit_response(response: Mapping[str, Any]) -> None:
    """Write the protocol's sole stdout line."""

    sys.stdout.write(json.dumps(response, ensure_ascii=False, sort_keys=True) + "\n")
    sys.stdout.flush()
