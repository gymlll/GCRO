"""Deterministic question-text-only policy router.

Only comparisons whose requested answer can be checked by the hard comparison
predicate (an entity choice or a yes/no conclusion) enter that branch.  Numeric
or date-valued comparative questions are deliberately routed to ``soft_only``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..types import ConstraintPolicy

_SPACE_RE = re.compile(r"\s+")

# High-precision comparison signals are evaluated after the two unsupported
# comparison answer surfaces (number/date) have been excluded.
_COMPARISON_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Anchor alternative-choice detection at the question start. An unanchored
    # ``or`` often belongs to a descriptive relative clause (for example,
    # "a word or short phrase") and is not the requested answer choice.
    ("choice_or", re.compile(r"^(?:which|who)\b.+\bor\b", re.I)),
    (
        "which_ordered_comparison",
        re.compile(
            r"^which\b.*\b(?:first|earlier|later)\b"
            r"(?=\s*(?:[,?:]|(?:between|among|of)\b))",
            re.I,
        ),
    ),
    (
        "who_age_comparison",
        re.compile(r"^who\b.*\b(?:older|younger)\b", re.I),
    ),
    (
        "between_ordered_comparison",
        re.compile(
            r"^between\b.+\b(?:which|who)\b.*\b(?:first|earlier|later|older|younger|"
            r"higher|lower|longer|shorter|larger|smaller|more|less|greater|fewer|newer)\b",
            re.I,
        ),
    ),
    (
        "same_attribute",
        re.compile(
            r"^(?:are|were|is|was|do|does|did|have|has|had|can|could|will|would)\b"
            r".*\b(?:same|both|equal|equally|in common)\b",
            re.I,
        ),
    ),
    (
        "comparative_than",
        re.compile(
            r"\b(?:older|younger|earlier|later|higher|lower|longer|shorter|larger|"
            r"smaller|more|less|greater|fewer|newer)\b.*\bthan\b",
            re.I,
        ),
    ),
)

_DIFFERENCE_BETWEEN = re.compile(r"\b(?:difference|differ)\b.*\bbetween\b", re.I)
_QUANTITATIVE_DIFFERENCE = re.compile(
    r"\b(?:age|year|date|day|month|time|duration|length|height|distance|population|"
    r"number|count|amount|quantity|size|score|rate|percentage|percent|temperature|"
    r"weight|price|cost)\b",
    re.I,
)

_YES_NO_PREFIX = re.compile(
    r"^(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would|should)\b",
    re.I,
)
_NUMBER = re.compile(
    r"^(?:how\s+(?:many|much|old|long|far|high|tall|wide|fast|often)\b|"
    r"(?:at\s+)?what\s+(?:age|number|count|amount|percentage|percent|population|"
    r"distance|height|length|score|temperature|weight|price|cost)\b|"
    r"what\s+(?:is|was|were|are)\s+(?:the\s+)?(?:age|number|count|amount|percentage|"
    r"percent|population|distance|height|length|score|temperature|weight|price|cost)\b)",
    re.I,
)
_DATE = re.compile(
    r"^(?:when\b|what\s+(?:year|date|month|day)\b|"
    r"(?:in|during)\s+(?:what|which)\s+year\b|on\s+what\s+date\b)",
    re.I,
)
_NON_ENTITY_WH = re.compile(r"^(?:why|how)\b", re.I)


@dataclass(slots=True, frozen=True)
class RouteDecision:
    policy: ConstraintPolicy
    predicted_surface_type: str
    matched_rule: str


def _clean(question: str) -> str:
    return _SPACE_RE.sub(" ", question.strip())


def route_question(question: str) -> RouteDecision:
    """Route using the question string and nothing else.

    The signature intentionally makes passing gold answers or benchmark types impossible.
    """

    text = _clean(question)
    if not text:
        return RouteDecision("soft_only", "unknown", "empty_question")

    # The hard comparison schema can conclude only an entity choice or yes/no.
    # Surface checks therefore precede comparison matching for questions such
    # as "How many years older ...?" and "What year ...?".  Sending those to
    # comparison would make every candidate fail closed by construction.
    if _DIFFERENCE_BETWEEN.search(text):
        surface = "number" if _QUANTITATIVE_DIFFERENCE.search(text) else "unknown"
        return RouteDecision("soft_only", surface, "unsupported_difference_answer")
    if _NUMBER.search(text):
        return RouteDecision("soft_only", "number", "numeric_answer_surface")
    if _DATE.search(text):
        return RouteDecision("soft_only", "date", "when_or_date")

    for name, pattern in _COMPARISON_RULES:
        if pattern.search(text):
            return RouteDecision("comparison", "comparison", name)

    if _YES_NO_PREFIX.search(text):
        return RouteDecision("soft_only", "yes_no", "auxiliary_prefix")

    if _NON_ENTITY_WH.search(text):
        return RouteDecision("soft_only", "unknown", "non_entity_wh_surface")

    # Entity is the only hard default. Ambiguous/empty inputs above fail to soft-only.
    return RouteDecision("entity_path", "entity", "entity_default")


def route_constraint_policy(question: str) -> ConstraintPolicy:
    return route_question(question).policy
