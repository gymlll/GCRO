"""Structured, serializable diagnostics produced while reading benchmark data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(slots=True, frozen=True)
class DataIssue:
    """A recoverable source-data issue that must remain visible in artifacts."""

    code: str
    dataset: str
    question_id: str
    source_path: str
    field: str
    message: str
    severity: Literal["warning", "error"] = "warning"
    details: dict[str, Any] = field(default_factory=dict)

