"""Fail-closed adapters for author-released GraphRAG and LightRAG implementations.

The packages live in mutually isolated environments.  This module therefore defines a small JSON
protocol instead of importing either dependency into the GCRO environment.  Every response must
echo source provenance and the exact indexed document IDs, making cross-question corpus leakage a
hard error.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from ..exceptions import ModelNotConfiguredError
from .contracts import (
    BaselineCandidate,
    BaselineDocument,
    BaselineInput,
    BaselineResult,
    BaselineUsage,
    CallTrace,
    normalize_answer,
)
from .errors import (
    BaselineProtocolError,
    ExternalBaselineError,
    MethodIntegrityError,
)

OFFICIAL_PROTOCOL_VERSION = "gcro-official-baseline-v1"


@dataclass(slots=True, frozen=True)
class SourcePin:
    family: str
    repository: str
    ref: str
    commit: str
    license_spdx: str


SOURCE_PINS: dict[str, SourcePin] = {
    "graphrag": SourcePin(
        family="graphrag",
        repository="https://github.com/microsoft/graphrag.git",
        ref="v3.1.2",
        commit="243637c4eb94e34c3a5e5c7d871a725e8d6b77fc",
        license_spdx="MIT",
    ),
    "lightrag": SourcePin(
        family="lightrag",
        repository="https://github.com/HKUDS/LightRAG.git",
        ref="v1.5.7",
        commit="28ff1b05f2ac3f3e6fa14dd2cd33656579bd0c9c",
        license_spdx="MIT",
    ),
}


@dataclass(slots=True, frozen=True)
class OfficialBaselineRequest:
    method: str
    family: Literal["graphrag", "lightrag"]
    setting: Literal["adapted", "controlled"]
    question_id: str
    question: str
    documents: tuple[BaselineDocument, ...]
    corpus_hash: str
    question_pool_hash: str
    workspace_key: str
    source_pin: SourcePin
    model_id: str
    temperature: float
    max_output_tokens: int
    seed: int
    maximum_evidence_documents: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def request_id(self) -> str:
        return f"{self.question_id}:{self.method}:{self.workspace_key[:16]}"

    def to_payload(self) -> dict[str, Any]:
        """Serialize an explicit allowlist; no original dataset row is forwarded."""

        return {
            "protocol_version": OFFICIAL_PROTOCOL_VERSION,
            "request_id": self.request_id,
            "method": self.method,
            "family": self.family,
            "setting": self.setting,
            "question_id": self.question_id,
            "question": self.question,
            "documents": [document.to_public_dict() for document in self.documents],
            "corpus_hash": self.corpus_hash,
            "question_pool_hash": self.question_pool_hash,
            "workspace_key": self.workspace_key,
            "source": {
                "repository": self.source_pin.repository,
                "ref": self.source_pin.ref,
                "commit": self.source_pin.commit,
            },
            "generation": {
                "model_id": self.model_id,
                "temperature": self.temperature,
                "max_output_tokens": self.max_output_tokens,
                "seed": self.seed,
                "maximum_evidence_documents": self.maximum_evidence_documents,
            },
            "contract": {
                "per_question_workspace_required": True,
                "gold_fields_present": False,
                "response_must_echo_indexed_document_ids": True,
                "native_graph_construction_required": True,
                "native_author_query_required": self.setting == "adapted",
                "common_backbone_and_budget_required": self.setting == "controlled",
            },
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True, frozen=True)
class OfficialBaselineOutput:
    answer: str
    model_id: str
    candidates: tuple[BaselineCandidate, ...]
    selected_candidate_ids: tuple[str, ...]
    usage: BaselineUsage
    metadata: dict[str, Any]


@runtime_checkable
class OfficialBaselineAdapter(Protocol):
    def execute(self, request: OfficialBaselineRequest) -> OfficialBaselineOutput:
        """Run one isolated per-question author-released baseline request."""


class UnconfiguredOfficialBaselineAdapter:
    def execute(self, request: OfficialBaselineRequest) -> OfficialBaselineOutput:
        raise ModelNotConfiguredError(
            f"{request.method} is fail-closed until an isolated official-baseline command is "
            "configured. No internal BM25/graph heuristic will be substituted."
        )


@runtime_checkable
class JSONTransport(Protocol):
    def request(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Send one JSON request and return one parsed JSON response."""


@dataclass(slots=True)
class SubprocessJSONTransport:
    """One-shot JSON stdin/stdout transport with no shell interpolation."""

    command: tuple[str, ...]
    timeout_seconds: float = 3600.0
    environment: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if not self.command:
            raise ValueError("External baseline command cannot be empty")
        if self.timeout_seconds <= 0:
            raise ValueError("External baseline timeout must be positive")

    def request(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        try:
            completed = subprocess.run(
                list(self.command),
                input=json.dumps(payload, ensure_ascii=False) + "\n",
                text=True,
                capture_output=True,
                timeout=self.timeout_seconds,
                check=False,
                env=(
                    None if self.environment is None else {**os.environ, **dict(self.environment)}
                ),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ExternalBaselineError(
                f"External baseline command failed before returning a response: {exc}"
            ) from exc
        if completed.returncode != 0:
            raise ExternalBaselineError(
                f"External baseline exited {completed.returncode}; "
                f"stderr={completed.stderr[-4000:]!r}"
            )
        lines = [line for line in completed.stdout.splitlines() if line.strip()]
        if len(lines) != 1:
            raise ExternalBaselineError(
                "External baseline stdout must contain exactly one JSON object; diagnostics belong "
                f"on stderr (observed {len(lines)} non-empty lines)"
            )
        try:
            response = json.loads(lines[0])
        except json.JSONDecodeError as exc:
            raise ExternalBaselineError(f"External baseline returned invalid JSON: {exc}") from exc
        if not isinstance(response, Mapping):
            raise ExternalBaselineError("External baseline response must be a JSON object")
        return response


@dataclass(slots=True)
class ContractOfficialBaselineAdapter:
    transport: JSONTransport

    def execute(self, request: OfficialBaselineRequest) -> OfficialBaselineOutput:
        raw = self.transport.request(request.to_payload())
        _validate_echoes(raw, request)
        answer = _required_string(raw, "answer").strip()
        if not answer:
            raise BaselineProtocolError("Official baseline returned an empty answer")
        model_id = _required_string(raw, "model_id")
        if model_id != request.model_id:
            raise BaselineProtocolError(
                f"Official baseline model_id mismatch: {model_id!r} != {request.model_id!r}"
            )
        candidates = _parse_candidates(raw.get("candidates"), answer)
        selected_ids_raw = raw.get("selected_candidate_ids", [candidates[0].candidate_id])
        if not isinstance(selected_ids_raw, list) or not all(
            isinstance(value, str) for value in selected_ids_raw
        ):
            raise BaselineProtocolError("selected_candidate_ids must be a list of strings")
        selected_ids = tuple(selected_ids_raw)
        candidate_ids = {candidate.candidate_id for candidate in candidates}
        if not selected_ids or not set(selected_ids) <= candidate_ids:
            raise BaselineProtocolError("Official baseline selected unknown candidate IDs")

        usage_raw = raw.get("usage")
        if not isinstance(usage_raw, Mapping):
            raise BaselineProtocolError("Official baseline response is missing usage object")
        breakdown = usage_raw.get("breakdown")
        if not isinstance(breakdown, Mapping) or set(breakdown) != {
            "indexing",
            "online_query",
        }:
            raise BaselineProtocolError(
                "Official usage.breakdown must contain exactly indexing and online_query"
            )
        request_id = _required_string(raw, "request_id")
        traces = tuple(
            _parse_usage_trace(
                breakdown[stage],
                request_id=f"{request_id}:{stage}",
                stage=f"official_{stage}",
                family=request.family,
                setting=request.setting,
                allow_empty=(raw.get("method_failure") is True and stage == "online_query"),
            )
            for stage in ("indexing", "online_query")
        )
        usage = BaselineUsage.from_traces(traces)
        _validate_usage_total(usage_raw, usage)
        metadata = raw.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise BaselineProtocolError("Official baseline metadata must be an object")
        return OfficialBaselineOutput(
            answer=answer,
            model_id=model_id,
            candidates=candidates,
            selected_candidate_ids=selected_ids,
            usage=usage,
            metadata={
                **dict(metadata),
                "indexed_document_ids": list(raw["indexed_document_ids"]),
                "used_document_ids": list(raw["used_document_ids"]),
                "generation_budget_verified": True,
                "native_author_query_used": raw.get("native_author_query_used") is True,
                "method_failure": raw.get("method_failure") is True,
            },
        )


@dataclass(slots=True)
class AuthorReleasedGraphBaseline:
    family: Literal["graphrag", "lightrag"]
    setting: Literal["adapted", "controlled"]
    adapter: OfficialBaselineAdapter
    model_id: str
    temperature: float = 0.0
    max_output_tokens: int = 256
    seed: int = 42

    @property
    def name(self) -> str:
        return f"{self.family}_{self.setting}"

    def run(self, item: BaselineInput) -> BaselineResult:
        documents = item.pool_documents if self.setting == "adapted" else item.evidence_documents
        if not documents:
            label = "distractor pool" if self.setting == "adapted" else "controlled evidence"
            raise MethodIntegrityError(f"{self.name} requires a non-empty explicit {label}")
        source_pin = SOURCE_PINS[self.family]
        request = OfficialBaselineRequest(
            method=self.name,
            family=self.family,
            setting=self.setting,
            question_id=item.question_id,
            question=item.question,
            documents=tuple(documents),
            corpus_hash=item.pool_hash if self.setting == "adapted" else item.evidence_hash,
            question_pool_hash=item.question_pool_hash,
            workspace_key=item.isolated_workspace_key(documents, namespace=self.name),
            source_pin=source_pin,
            model_id=self.model_id,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            seed=self.seed,
            # This is the maximum source-document corpus visible to the native query. Adapted
            # systems see the complete per-question pool; controlled systems see only top-k.
            maximum_evidence_documents=len(documents),
            metadata={
                "document_scope": (
                    "complete_per_question_distractor_pool"
                    if self.setting == "adapted"
                    else "shared_ranked_evidence_budget"
                ),
                "ranked_evidence_hash": item.ranked_evidence_hash,
            },
        )
        output = self.adapter.execute(request)
        return BaselineResult(
            question_id=item.question_id,
            method=self.name,
            model_id=output.model_id,
            answer=output.answer,
            normalized_answer=normalize_answer(output.answer),
            pool_hash=item.pool_hash,
            evidence_hash=item.evidence_hash,
            retriever=item.retriever,
            candidates=output.candidates,
            selected_candidate_ids=output.selected_candidate_ids,
            usage=output.usage,
            generation_seed=self.seed,
            metadata={
                **output.metadata,
                "source_repository": source_pin.repository,
                "source_ref": source_pin.ref,
                "source_commit": source_pin.commit,
                "setting": self.setting,
                "workspace_key": request.workspace_key,
                "indexed_corpus_hash": request.corpus_hash,
                "question_pool_hash": request.question_pool_hash,
                "gold_free_input": True,
                "exact_official_benchmark_reproduction": False,
                "generation_budget": {
                    "model_id": self.model_id,
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_output_tokens,
                    "seed": self.seed,
                    "maximum_evidence_documents": request.maximum_evidence_documents,
                },
            },
        )


def _validate_echoes(raw: Mapping[str, Any], request: OfficialBaselineRequest) -> None:
    required_equal = {
        "protocol_version": OFFICIAL_PROTOCOL_VERSION,
        "request_id": request.request_id,
        "method": request.method,
        "setting": request.setting,
        "question_id": request.question_id,
        "corpus_hash": request.corpus_hash,
        "question_pool_hash": request.question_pool_hash,
        "workspace_key": request.workspace_key,
        "source_commit": request.source_pin.commit,
    }
    for field_name, expected in required_equal.items():
        observed = raw.get(field_name)
        if observed != expected:
            raise BaselineProtocolError(
                f"Official baseline failed provenance echo {field_name!r}: "
                f"expected={expected!r}, observed={observed!r}"
            )
    expected_budget = request.to_payload()["generation"]
    if raw.get("generation_budget") != expected_budget:
        raise BaselineProtocolError(
            "Official baseline did not echo the exact applied generation/evidence budget"
        )
    if raw.get("generation_budget_verified") is not True:
        raise MethodIntegrityError("Official worker did not verify the applied common budget")
    expected_ids = [document.document_id for document in request.documents]
    observed_ids = raw.get("indexed_document_ids")
    if observed_ids != expected_ids:
        raise BaselineProtocolError(
            "Official baseline did not index exactly the requested documents in order; "
            f"expected={expected_ids}, observed={observed_ids}"
        )
    if raw.get("per_question_workspace") is not True:
        raise BaselineProtocolError("Official baseline did not acknowledge per-question isolation")
    if raw.get("gold_fields_received") is not False:
        raise BaselineProtocolError("Official baseline reported receiving gold-only fields")
    if raw.get("native_graph_construction_used") is not True:
        raise MethodIntegrityError("Official graph baseline did not use native graph construction")
    method_failure = raw.get("method_failure") is True
    if method_failure:
        metadata = raw.get("metadata", {})
        errors = metadata.get("native_failure_errors", [])
        error_types = metadata.get("native_failure_error_types", [])
        known_empty_failure = (
            isinstance(errors, list)
            and isinstance(error_types, list)
            and bool(errors)
            and len(errors) == len(error_types)
            and all(
                (
                    error_type == "ValueError"
                    and error
                    in {
                        "extract_graph: Graph Extraction failed. "
                        "No entities detected during extraction.",
                        "extract_graph: Graph Extraction failed. "
                        "No relationships detected during extraction.",
                    }
                )
                or (
                    error_type == "KeyError"
                    and isinstance(error, str)
                    and "community" in error.lower()
                )
                or (
                    error_type in {"EmptyNetworkError", "EmptyNetwork"}
                    and isinstance(error, str)
                    and error.startswith("create_communities:")
                )
                for error, error_type in zip(errors, error_types, strict=True)
            )
        )
        if (
            request.family != "graphrag"
            or metadata.get("method_failure") is not True
            or metadata.get("failure_kind") != "native_empty_graph"
            or metadata.get("native_query_skipped") is not True
            or metadata.get("native_graph_construction_succeeded") is not False
            or not known_empty_failure
            or raw.get("native_author_query_used") is not False
            or raw.get("answer") != "unknown"
            or raw.get("used_document_ids") != []
        ):
            raise MethodIntegrityError("Invalid native empty-graph abstention record")
    if (
        request.setting == "adapted"
        and not method_failure
        and raw.get("native_author_query_used") is not True
    ):
        raise MethodIntegrityError("Adapted baseline did not preserve the author query procedure")
    if request.setting == "controlled" and raw.get("common_budget_applied") is not True:
        raise MethodIntegrityError("Controlled baseline did not acknowledge the common budget")
    used_ids = raw.get("used_document_ids")
    if not isinstance(used_ids, list) or not all(isinstance(value, str) for value in used_ids):
        raise BaselineProtocolError("used_document_ids must be a list of strings")
    if not set(used_ids) <= set(expected_ids):
        raise BaselineProtocolError("Official baseline used documents outside the requested corpus")
    used_id_set = set(used_ids)
    canonical_used_ids = [document_id for document_id in expected_ids if document_id in used_id_set]
    if used_ids != canonical_used_ids:
        raise BaselineProtocolError(
            "used_document_ids must be unique and preserve requested document order"
        )


def _parse_candidates(value: Any, fallback_answer: str) -> tuple[BaselineCandidate, ...]:
    if value is None:
        value = [{"candidate_id": "c0", "answer": fallback_answer, "raw_text": fallback_answer}]
    if not isinstance(value, list) or not value:
        raise BaselineProtocolError("Official baseline candidates must be a non-empty list")
    parsed: list[BaselineCandidate] = []
    for index, row in enumerate(value):
        if not isinstance(row, Mapping):
            raise BaselineProtocolError("Every official baseline candidate must be an object")
        answer = _required_string(row, "answer").strip()
        if not answer:
            raise BaselineProtocolError("Official baseline candidate answer cannot be empty")
        candidate_id = str(row.get("candidate_id", f"c{index}"))
        parsed.append(
            BaselineCandidate(
                candidate_id=candidate_id,
                answer=answer,
                normalized_answer=normalize_answer(answer),
                raw_text=str(row.get("raw_text", answer)),
                strategy=str(row.get("strategy", "author_released_query")),
                parent_id=(None if row.get("parent_id") is None else str(row["parent_id"])),
                candidate_index=_candidate_index(row, index),
                generation_round=_generation_round(row),
                metadata=(
                    dict(row["metadata"]) if isinstance(row.get("metadata"), Mapping) else {}
                ),
            )
        )
    if len({candidate.candidate_id for candidate in parsed}) != len(parsed):
        raise BaselineProtocolError("Official baseline candidate IDs must be unique")
    return tuple(parsed)


def _candidate_index(row: Mapping[str, Any], fallback: int) -> int:
    value = row.get("candidate_index", fallback)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BaselineProtocolError("Official candidate_index must be a non-negative integer")
    return value


def _generation_round(row: Mapping[str, Any]) -> int:
    value = row.get("generation_round", 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BaselineProtocolError("Official generation_round must be a non-negative integer")
    return value


def _required_string(value: Mapping[str, Any], field_name: str) -> str:
    field = value.get(field_name)
    if not isinstance(field, str):
        raise BaselineProtocolError(f"Field {field_name!r} must be a string")
    return field


def _nonnegative_int(value: Mapping[str, Any], field_name: str) -> int:
    field = value.get(field_name)
    if isinstance(field, bool) or not isinstance(field, int) or field < 0:
        raise BaselineProtocolError(f"Field {field_name!r} must be a non-negative integer")
    return field


def _optional_nonnegative_int(value: Mapping[str, Any], field_name: str) -> int | None:
    field = value.get(field_name)
    if field is None:
        return None
    if isinstance(field, bool) or not isinstance(field, int) or field < 0:
        raise BaselineProtocolError(f"Field {field_name!r} must be null or a non-negative integer")
    return field


def _nonnegative_float(value: Mapping[str, Any], field_name: str) -> float:
    field = value.get(field_name)
    if (
        isinstance(field, bool)
        or not isinstance(field, (int, float))
        or not math.isfinite(float(field))
        or field < 0
    ):
        raise BaselineProtocolError(f"Field {field_name!r} must be a non-negative number")
    return float(field)


def _parse_usage_trace(
    value: Any,
    *,
    request_id: str,
    stage: str,
    family: str,
    setting: str,
    allow_empty: bool = False,
) -> CallTrace:
    if not isinstance(value, Mapping):
        raise BaselineProtocolError(f"Official {stage} usage must be an object")
    phase_wall_clock = value.get("official_phase_wall_clock_seconds")
    if (
        isinstance(phase_wall_clock, bool)
        or not isinstance(phase_wall_clock, (int, float))
        or not math.isfinite(float(phase_wall_clock))
        or float(phase_wall_clock) < 0
    ):
        raise BaselineProtocolError(
            f"Official {stage} usage must report a finite non-negative phase wall-clock"
        )
    if value.get("latency_semantics") != "summed_provider_response_elapsed_seconds":
        raise BaselineProtocolError(f"Official {stage} usage changed provider-latency semantics")
    trace = CallTrace(
        request_id=request_id,
        stage=stage,
        requests=_nonnegative_int(value, "requests"),
        completions=_nonnegative_int(value, "completions"),
        input_tokens=_optional_nonnegative_int(value, "input_tokens"),
        output_tokens=_optional_nonnegative_int(value, "output_tokens"),
        latency_seconds=_nonnegative_float(value, "latency_seconds"),
        metadata={
            "family": family,
            "setting": setting,
            "latency_semantics": "summed_provider_response_elapsed_seconds",
            "official_phase_wall_clock_seconds": float(phase_wall_clock),
            "official_phase_wall_clock_audit_only": True,
        },
    )
    if allow_empty:
        if any(
            value != 0
            for value in (
                trace.requests,
                trace.completions,
                trace.input_tokens,
                trace.output_tokens,
                trace.latency_seconds,
                phase_wall_clock,
            )
        ):
            raise BaselineProtocolError(
                "Skipped native query must have exactly zero provider usage"
            )
    elif stage == "official_online_query":
        # Cache-backed native queries may expose zero or partial provider usage;
        # preserve the measured trace without fabricating a completion.
        pass
    elif trace.requests < 1 or trace.completions < 1:
        raise BaselineProtocolError(
            f"Successful official phase {stage!r} must report at least one request/completion"
        )
    return trace


def _validate_usage_total(raw: Mapping[str, Any], usage: BaselineUsage) -> None:
    expected = {
        "requests": _nonnegative_int(raw, "requests"),
        "completions": _nonnegative_int(raw, "completions"),
        "input_tokens": _optional_nonnegative_int(raw, "input_tokens"),
        "output_tokens": _optional_nonnegative_int(raw, "output_tokens"),
    }
    observed = {
        "requests": usage.requests,
        "completions": usage.completions,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
    }
    if observed != expected:
        raise BaselineProtocolError(
            f"Official usage total does not equal indexing + online query: {expected} != {observed}"
        )
    total_latency = _nonnegative_float(raw, "latency_seconds")
    if abs(total_latency - usage.latency_seconds) > 1e-6:
        raise BaselineProtocolError(
            "Official usage latency total does not equal phase latency breakdown"
        )
    if raw.get("latency_semantics") != "summed_provider_response_elapsed_seconds":
        raise BaselineProtocolError("Official usage total changed provider-latency semantics")
    phase_wall_clock = _nonnegative_float(raw, "official_phase_wall_clock_seconds")
    trace_wall_clock = sum(
        float(trace.metadata["official_phase_wall_clock_seconds"]) for trace in usage.traces
    )
    if abs(phase_wall_clock - trace_wall_clock) > 1e-6:
        raise BaselineProtocolError(
            "Official usage phase wall-clock total does not equal its audit breakdown"
        )
