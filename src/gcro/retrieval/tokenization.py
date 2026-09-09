"""Frozen lexical tokenization used by the primary BM25 setting."""

from __future__ import annotations

import re

_UNICODE_WORD = re.compile(r"\w+", flags=re.UNICODE)


def unicode_word_lower(text: str) -> list[str]:
    """Return lowercase Unicode word tokens with no model-dependent processing."""

    return [match.group(0).casefold() for match in _UNICODE_WORD.finditer(text)]

