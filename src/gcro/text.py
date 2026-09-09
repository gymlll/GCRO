"""Text normalization used by graph construction and structural matching."""

from __future__ import annotations

import math
import re
import unicodedata
from datetime import datetime
from typing import Iterable

from rapidfuzz.fuzz import ratio

_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?|\d+(?:\.\d+)?", re.UNICODE)
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def normalize_unicode(value: str) -> str:
    return unicodedata.normalize("NFKC", value or "")


def normalize_entity(value: str) -> str:
    text = normalize_unicode(value).casefold().replace("_", " ")
    text = _PUNCT_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def normalize_relation(value: str) -> str:
    text = normalize_entity(value)
    return "_".join(text.split())


def word_tokens(value: str) -> list[str]:
    return [match.group(0).casefold() for match in _WORD_RE.finditer(normalize_unicode(value))]


def token_set(value: str) -> set[str]:
    return set(word_tokens(value))


def token_recall(needle: str, haystack: str) -> float:
    wanted = word_tokens(needle)
    if not wanted:
        return 0.0
    available = token_set(haystack)
    return sum(token in available for token in wanted) / len(wanted)


def token_jaccard(left: str, right: str) -> float:
    a, b = token_set(left), token_set(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def fuzzy_match(left: str, right: str) -> float:
    return float(ratio(normalize_entity(left), normalize_entity(right)))


def best_fuzzy_match(value: str, choices: Iterable[str]) -> tuple[str | None, float]:
    best_choice: str | None = None
    best_score = -math.inf
    for choice in choices:
        score = fuzzy_match(value, choice)
        if score > best_score:
            best_choice, best_score = choice, score
    return best_choice, max(0.0, best_score)


def parse_number(value: str) -> float | None:
    match = _NUMBER_RE.search(normalize_unicode(value))
    if not match:
        return None
    try:
        number = float(match.group(0).replace(",", ""))
    except ValueError:
        return None
    lowered = value.casefold()
    if "billion" in lowered:
        number *= 1_000_000_000
    elif "million" in lowered:
        number *= 1_000_000
    elif "thousand" in lowered:
        number *= 1_000
    return number


def parse_date_ordinal(value: str) -> float | None:
    text = normalize_unicode(value).strip()
    for fmt in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d %B %Y",
        "%B %d, %Y",
        "%B %d %Y",
        "%Y-%m",
        "%B %Y",
        "%Y",
    ):
        try:
            return float(datetime.strptime(text, fmt).date().toordinal())
        except ValueError:
            pass
    year_match = re.search(r"\b(?:1[0-9]{3}|20[0-9]{2}|2100)\b", text)
    if year_match:
        return float(datetime(int(year_match.group(0)), 1, 1).date().toordinal())
    return None

