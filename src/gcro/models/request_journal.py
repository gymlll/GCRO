"""Optional durable evidence for physical HTTP attempts, before domain parsing."""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from ..io import write_json

# Transport objects, environment dictionaries and arbitrary request metadata
# can contain credentials. Only experiment context is copied into the journal.
CONTEXT_FIELDS = frozenset({
    "question_id", "document_id", "method", "stage", "prompt_version",
    "strategy", "candidate_id", "candidate_index", "generation_round",
    "generation_seed", "sample_index", "repair_index", "replicate_id",
    "dataset", "retriever", "setting", "gold_free_input",
    "batch_size", "document_count", "native_n",
})


class ModelRequestJournal:
    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().absolute()

    @classmethod
    def from_environment(cls) -> ModelRequestJournal | None:
        root = os.environ.get("GCRO_MODEL_JOURNAL_ROOT", "").strip()
        return cls(Path(root)) if root else None

    @staticmethod
    def _write(path: Path, value: dict[str, Any]) -> None:
        try:
            write_json(path, value)
        except (OSError, TypeError, ValueError) as exc:
            # A journal error must never be mistaken for a retryable model
            # error, which could send another unrecorded physical request.
            raise RuntimeError("Cannot persist model HTTP request evidence") from exc

    def start(
        self, *, call_id: str, attempt: int, request_id: str | None,
        operation: str, url: str, payload: Mapping[str, Any],
        metadata: Mapping[str, Any], timeout_seconds: float, maximum_attempts: int,
    ) -> dict[str, Any]:
        attempt_id = uuid.uuid4().hex
        relative = Path(attempt_id[:2]) / f"{attempt_id}.request.json"
        endpoint = urlsplit(url)
        # Userinfo, URL query tokens, fragments, headers and .env never enter
        # the record. The known request body is the actual inference payload.
        safe_endpoint = urlunsplit((
            endpoint.scheme, endpoint.netloc.rsplit("@", 1)[-1], endpoint.path, "", "",
        ))
        reference = {
            "schema_version": "gcro-model-http-journal-v1",
            "call_id": call_id,
            "attempt_id": attempt_id,
            "attempt": attempt,
            "request_id": request_id,
            "request_record": str(relative),
        }
        context = {
            key: value for key, value in metadata.items()
            if key in CONTEXT_FIELDS and (
                value is None or isinstance(value, (str, int, float, bool))
            )
        }
        self._write(self.root / relative, {
            **reference,
            "record_type": "request_started",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "pid": os.getpid(),
            "thread_id": threading.get_ident(),
            "operation": operation,
            "model_id": payload.get("model"),
            "question_id": context.get("question_id"),
            "metadata": context,
            "endpoint": safe_endpoint,
            "request_body": dict(payload),
            "timeout_seconds": timeout_seconds,
            "maximum_attempts": maximum_attempts,
        })
        return reference

    def finish(
        self, reference: dict[str, Any], *, latency_seconds: float,
        response_body: str | None = None, status_code: int | None = None,
        error: BaseException | None = None,
    ) -> None:
        # Best-effort copies make usage convenient to inspect. The original
        # response body is retained even when it is invalid JSON or a schema
        # check in generate(), the KG parser, etc. subsequently fails.
        raw: Any = None
        if response_body is not None:
            try:
                raw = json.loads(response_body)
            except (ValueError, RecursionError):
                pass
        raw = raw if isinstance(raw, dict) else {}
        usage = raw.get("usage")
        choices = raw.get("choices")
        finish_reasons = (
            [choice.get("finish_reason") if isinstance(choice, dict) else None
             for choice in choices]
            if isinstance(choices, list) else None
        )
        relative = Path(str(reference["request_record"]))
        completion = relative.with_name(relative.name.replace(".request.json", ".completion.json"))
        self._write(self.root / completion, {
            **reference,
            "record_type": "transport_exception" if error is not None else "http_response",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "latency_seconds": latency_seconds,
            "http_status": status_code,
            "response_body": response_body,
            "usage": usage if isinstance(usage, dict) else None,
            "finish_reasons": finish_reasons,
            "service_response_id": raw.get("id"),
            # Exception messages/objects can contain URLs, request headers or
            # environment values. Keep only the non-secret exception class.
            "error_type": type(error).__name__ if error is not None else None,
        })
