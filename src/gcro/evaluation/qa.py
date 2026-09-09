"""Official SQuAD/HotpotQA-style short-answer evaluation.

Normalization follows the public SQuAD evaluation order: lowercase, remove
ASCII punctuation, remove the articles ``a/an/the``, and collapse whitespace.
F1 uses ``Counter`` intersection (not set overlap).  The HotpotQA categorical
boundary is retained: a mismatched ``yes``, ``no``, or ``noanswer`` prediction
receives zero token overlap even if another token happens to overlap.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

_ARTICLES = re.compile(r"\b(a|an|the)\b", flags=re.UNICODE)
_SPECIAL_ANSWERS = frozenset({"yes", "no", "noanswer"})


def normalize_answer(text: str | None) -> str:
    """Return the canonical answer form used by EM, F1, voting, and diversity."""

    value = "" if text is None else str(text)
    value = value.lower()
    value = "".join(character for character in value if character not in string.punctuation)
    value = _ARTICLES.sub(" ", value)
    return " ".join(value.split())


def exact_match_score(prediction: str | None, ground_truth: str | None) -> float:
    """Compute normalized exact match for one prediction/reference pair."""

    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score(prediction: str | None, ground_truth: str | None) -> float:
    """Compute official token F1 with HotpotQA yes/no/noanswer handling."""

    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    if (
        normalized_prediction in _SPECIAL_ANSWERS or normalized_ground_truth in _SPECIAL_ANSWERS
    ) and normalized_prediction != normalized_ground_truth:
        return 0.0

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    if not prediction_tokens or not ground_truth_tokens:
        return float(prediction_tokens == ground_truth_tokens)

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    number_same = sum(common.values())
    if number_same == 0:
        return 0.0

    precision = number_same / len(prediction_tokens)
    recall = number_same / len(ground_truth_tokens)
    return 2.0 * precision * recall / (precision + recall)


@dataclass(slots=True, frozen=True)
class AnswerScore:
    """Per-question short-answer metrics against one or more accepted aliases."""

    exact_match: float
    token_f1: float
    matched_reference_for_em: str
    matched_reference_for_f1: str


def score_answer(prediction: str | None, references: Sequence[str]) -> AnswerScore:
    """Score against aliases using the standard maximum-over-ground-truth rule."""

    if not references:
        raise ValueError("At least one reference answer is required")
    refs = [str(reference) for reference in references]
    em_values = [exact_match_score(prediction, reference) for reference in refs]
    f1_values = [f1_score(prediction, reference) for reference in refs]
    best_em = max(range(len(refs)), key=lambda index: em_values[index])
    best_f1 = max(range(len(refs)), key=lambda index: f1_values[index])
    return AnswerScore(
        exact_match=em_values[best_em],
        token_f1=f1_values[best_f1],
        matched_reference_for_em=refs[best_em],
        matched_reference_for_f1=refs[best_f1],
    )


def is_correct_answer(prediction: str | None, references: Sequence[str]) -> bool:
    """Return whether ``prediction`` exactly matches any accepted answer alias."""

    return bool(score_answer(prediction, references).exact_match)


def evaluate_answer_rows(
    rows: Iterable[Mapping[str, object]],
    *,
    prediction_key: str = "answer",
    references_key: str = "answers",
) -> dict[str, object]:
    """Evaluate already joined question-level rows and retain auditable scores.

    Each row must contain ``question_id``, a prediction, and a non-empty list of
    references.  Duplicate question IDs are rejected because deterministic
    paired analyses require one observation per method/question. Explicit native
    method failures/no-answer outcomes remain in the denominator with EM/F1 zero;
    the ordinary answer string ``unknown`` is not itself an abstention flag.
    """

    seen: set[str] = set()
    scored_rows: list[dict[str, object]] = []
    for row in rows:
        question_id = str(row["question_id"])
        if question_id in seen:
            raise ValueError(f"Duplicate question_id in answer rows: {question_id}")
        seen.add(question_id)
        raw_references = row.get(references_key)
        if isinstance(raw_references, str):
            references = [raw_references]
        elif isinstance(raw_references, Sequence):
            references = [str(value) for value in raw_references]
        else:
            raise ValueError(f"{references_key!r} must be a string or sequence for {question_id}")
        score = score_answer(str(row.get(prediction_key, "")), references)
        metadata = row.get("metadata", {})
        outcome_metadata = (
            {
                key: metadata[key]
                for key in (
                    "method_failure",
                    "failure_kind",
                    "native_no_answer",
                    "abstained",
                    "native_query_skipped",
                    "native_graph_construction_succeeded",
                )
                if key in metadata
            }
            if isinstance(metadata, Mapping)
            else {}
        )
        abstention_reason = (
            "method_failure"
            if outcome_metadata.get("method_failure") is True
            else "native_no_answer"
            if outcome_metadata.get("native_no_answer") is True
            else None
        )
        if abstention_reason is not None:
            score = AnswerScore(0.0, 0.0, "", "")
        scored_rows.append(
            {
                "question_id": question_id,
                "prediction": str(row.get(prediction_key, "")),
                "references": references,
                "explicit_abstention_reason": abstention_reason,
                "prediction_outcome_metadata": outcome_metadata,
                **asdict(score),
            }
        )

    count = len(scored_rows)
    return {
        "n_questions": count,
        "exact_match": (
            sum(float(row["exact_match"]) for row in scored_rows) / count if count else None
        ),
        "token_f1": (sum(float(row["token_f1"]) for row in scored_rows) / count if count else None),
        "scores": scored_rows,
    }
