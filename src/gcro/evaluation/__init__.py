"""Evaluation and statistical analysis for the GCRO revision experiments.

The package deliberately keeps evaluation independent from generation and from
GCRO's surrogate scorer.  Public functions consume plain mappings as well as
the canonical dataclasses in :mod:`gcro.types`, which keeps cached JSONL
artifacts easy to audit.
"""

from __future__ import annotations

from .qa import (
    AnswerScore,
    exact_match_score,
    f1_score,
    normalize_answer,
    score_answer,
)

__all__ = [
    "AnswerScore",
    "exact_match_score",
    "f1_score",
    "normalize_answer",
    "score_answer",
]

