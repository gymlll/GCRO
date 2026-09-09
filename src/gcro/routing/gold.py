"""Analysis-only surface labels derived from released gold answers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime

_NUMBER_RE = re.compile(
    r"^[+-]?(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d+)?(?:\s*(?:%|percent|million|billion))?$",
    re.I,
)
_YEAR_RE = re.compile(r"^(?:1[0-9]{3}|20[0-9]{2}|2100)$")
_DATE_PATTERNS = (
    re.compile(r"^(?:1[0-9]{3}|20[0-9]{2})[-/]\d{1,2}(?:[-/]\d{1,2})?$"),
    re.compile(
        r"^(?:january|february|march|april|may|june|july|august|september|october|"
        r"november|december)\s+\d{1,2}(?:,\s*\d{4})?$",
        re.I,
    ),
)


def _looks_like_date(answer: str) -> bool:
    value = answer.strip()
    if _YEAR_RE.fullmatch(value):
        return True
    if any(pattern.fullmatch(value) for pattern in _DATE_PATTERNS):
        return True
    for fmt in ("%d %B %Y", "%B %Y", "%d %b %Y", "%b %Y"):
        try:
            datetime.strptime(value, fmt)
            return True
        except ValueError:
            pass
    return False


def infer_gold_surface_type(answers: Sequence[str]) -> str:
    """Infer a reporting stratum; this function must never be called by the router."""

    cleaned = [answer.strip() for answer in answers if answer and answer.strip()]
    if not cleaned:
        return "unknown"
    lowered = {answer.casefold() for answer in cleaned}
    if lowered <= {"yes", "no"}:
        return "yes_no"
    if all(_NUMBER_RE.fullmatch(answer) for answer in cleaned):
        return "number"
    if all(_looks_like_date(answer) for answer in cleaned):
        return "date"
    return "entity"

