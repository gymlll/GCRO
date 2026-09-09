"""Round-trip helpers for prepared canonical QA examples."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from ..io import iter_jsonl
from ..types import (
    ConstraintPolicy,
    Document,
    GoldTriple,
    QAExample,
    SplitName,
    SupportingFact,
)


def qa_example_from_dict(raw: dict[str, Any]) -> QAExample:
    """Reconstruct a :class:`QAExample` written by ``prepare_data.py``."""

    split = str(raw["split"])
    if split not in {"tune", "test", "gate_dev"}:
        raise ValueError(f"Invalid prepared split: {split!r}")
    policy = str(raw["pred_constraint_policy"])
    if policy not in {"entity_path", "comparison", "soft_only"}:
        raise ValueError(f"Invalid prepared constraint policy: {policy!r}")
    return QAExample(
        question_id=str(raw["question_id"]),
        dataset=str(raw["dataset"]),
        split=cast(SplitName, split),
        question=str(raw["question"]),
        answers=[str(answer) for answer in raw.get("answers", [])],
        documents=[Document(**document) for document in raw.get("documents", [])],
        gold_surface_type=str(raw.get("gold_surface_type", "unknown")),
        gold_reasoning_type=str(raw.get("gold_reasoning_type", "unknown")),
        pred_constraint_policy=cast(ConstraintPolicy, policy),
        supporting_facts=[
            SupportingFact(**supporting_fact)
            for supporting_fact in raw.get("supporting_facts", [])
        ],
        gold_triples=[GoldTriple(**triple) for triple in raw.get("gold_triples", [])],
        decomposition=[dict(step) for step in raw.get("decomposition", [])],
        metadata=dict(raw.get("metadata", {})),
    )


def load_prepared_examples(
    path: str | Path,
    question_ids: Sequence[str] | None = None,
) -> list[QAExample]:
    """Load prepared examples, optionally returning IDs in a requested order."""

    examples = [qa_example_from_dict(raw) for raw in iter_jsonl(path)]
    observed_ids = [example.question_id for example in examples]
    if len(observed_ids) != len(set(observed_ids)):
        raise ValueError(f"Prepared dataset contains duplicate question IDs: {path}")
    if question_ids is None:
        return examples

    requested = [str(question_id) for question_id in question_ids]
    if len(requested) != len(set(requested)):
        raise ValueError("Requested question IDs contain duplicates")
    by_id = {example.question_id: example for example in examples}
    missing = [question_id for question_id in requested if question_id not in by_id]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"{len(missing)} requested IDs are absent from {path}: {preview}")
    return [by_id[question_id] for question_id in requested]
