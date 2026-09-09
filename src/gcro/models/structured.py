"""Strict JSON extraction and explicit model-assisted repair orchestration."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from ..exceptions import StructuredOutputError

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.IGNORECASE | re.DOTALL)


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a single JSON object without silently accepting arbitrary prose."""

    stripped = text.strip()
    fence = _FENCE_RE.match(stripped)
    if fence:
        stripped = fence.group(1).strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError as exc:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start < 0 or end <= start:
            raise StructuredOutputError("No JSON object found in model response") from exc
        try:
            value = json.loads(stripped[start : end + 1])
        except json.JSONDecodeError as exc:
            raise StructuredOutputError(f"Malformed JSON model response: {exc}") from exc
    if not isinstance(value, dict):
        raise StructuredOutputError("Structured model response must be a JSON object")
    return value


def require_fields(
    value: Mapping[str, Any],
    required: Mapping[str, type | tuple[type, ...]],
) -> dict[str, Any]:
    validated = dict(value)
    for field, expected_type in required.items():
        if field not in value:
            raise StructuredOutputError(f"Structured response is missing field {field!r}")
        if not isinstance(value[field], expected_type):
            raise StructuredOutputError(
                f"Structured field {field!r} has type {type(value[field]).__name__}, "
                f"expected {expected_type}"
            )
    return validated


def parse_with_repairs(
    initial_text: str,
    parser: Callable[[str], dict[str, Any]],
    repair: Callable[[str, str, int], str],
    maximum_repairs: int,
) -> tuple[dict[str, Any], int]:
    """Parse, exposing exactly how many repair model calls were required."""

    text = initial_text
    last_error = ""
    for attempt in range(maximum_repairs + 1):
        try:
            return parser(text), attempt
        except StructuredOutputError as exc:
            last_error = str(exc)
            if attempt >= maximum_repairs:
                break
            text = repair(text, last_error, attempt + 1)
    raise StructuredOutputError(
        f"Structured output remained invalid after {maximum_repairs} repairs: {last_error}"
    )
