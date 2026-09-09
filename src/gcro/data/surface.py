"""Gold-answer surface labels used only for stratified analysis."""

from __future__ import annotations

import re
from collections.abc import Sequence

_NUMBER_QUESTION = re.compile(r"^\s*how\s+(?:many|much)\b", re.IGNORECASE)
_DATE_QUESTION = re.compile(
    r"^\s*(?:when\b|what\s+(?:date|year)\b|which\s+year\b)", re.IGNORECASE
)
_PLAIN_NUMBER = re.compile(r"^[+-]?(?:\d+(?:[.,]\d+)*|\.\d+)(?:\s*%|\s+[A-Za-z]+)?$")
_YEAR = re.compile(r"^(?:1[0-9]{3}|20[0-9]{2}|2100)$")
_DATE_TEXT = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\b",
    re.IGNORECASE,
)


def derive_gold_surface_type(question: str, answers: Sequence[str]) -> str:
    """Derive an analysis-only surface label from gold information.

    This function must never be called by the inference-time constraint router.  The
    released benchmarks do not provide a common explicit surface-type field, so the
    derivation and its version are recorded in every prepared example's metadata.
    """

    nonempty = [answer.strip() for answer in answers if answer and answer.strip()]
    if not nonempty:
        return "unknown"
    lowered = {answer.casefold() for answer in nonempty}
    if lowered <= {"yes", "no"}:
        return "yes_no"
    primary = nonempty[0]
    if _NUMBER_QUESTION.search(question):
        return "number"
    if _DATE_QUESTION.search(question) or _YEAR.fullmatch(primary) or _DATE_TEXT.search(primary):
        return "date"
    if _PLAIN_NUMBER.fullmatch(primary):
        return "number"
    return "entity"
