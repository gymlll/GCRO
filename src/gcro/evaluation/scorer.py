"""Held-out validity checks for GCRO's candidate surrogate score."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence

from .statistics import question_cluster_bootstrap


def _mapping(record: object) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    if is_dataclass(record):
        return asdict(record)
    raise TypeError(f"Expected a mapping or dataclass, got {type(record).__name__}")


def _roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Tie-aware Mann-Whitney ROC-AUC implementation."""

    if len(labels) != len(scores) or not labels:
        raise ValueError("AUC labels/scores must have equal non-zero length")
    positives = sum(label == 1 for label in labels)
    negatives = sum(label == 0 for label in labels)
    if positives == 0 or negatives == 0:
        raise ValueError("ROC-AUC requires both positive and negative candidates")
    indexed = sorted(enumerate(scores), key=lambda item: item[1])
    ranks = [0.0] * len(scores)
    cursor = 0
    while cursor < len(indexed):
        end = cursor + 1
        while end < len(indexed) and indexed[end][1] == indexed[cursor][1]:
            end += 1
        average_rank = ((cursor + 1) + end) / 2.0
        for position in range(cursor, end):
            ranks[indexed[position][0]] = average_rank
        cursor = end
    positive_rank_sum = sum(
        rank for rank, label in zip(ranks, labels, strict=True) if label == 1
    )
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _point_biserial(labels: Sequence[int], scores: Sequence[float]) -> float:
    if len(labels) != len(scores) or len(labels) < 2:
        raise ValueError("Point-biserial correlation needs at least two aligned values")
    if not any(label == 1 for label in labels) or not any(label == 0 for label in labels):
        raise ValueError("Point-biserial correlation requires both classes")
    label_mean = mean(labels)
    score_mean = mean(scores)
    centered_labels = [label - label_mean for label in labels]
    centered_scores = [score - score_mean for score in scores]
    denominator = math.sqrt(
        sum(value * value for value in centered_labels)
        * sum(value * value for value in centered_scores)
    )
    if denominator == 0.0:
        raise ValueError("Point-biserial correlation is undefined for constant scores")
    return sum(
        label_value * score_value
        for label_value, score_value in zip(
            centered_labels, centered_scores, strict=True
        )
    ) / denominator


def _labels_scores(rows: Sequence[Mapping[str, Any]]) -> tuple[list[int], list[float]]:
    labels = [int(bool(row["correct"])) for row in rows]
    scores = [float(row["score"]) for row in rows]
    return labels, scores


def _oracle_selection(rows: Sequence[Mapping[str, Any]]) -> tuple[float, float, float]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        question_id = str(row.get("__bootstrap_question_id", row["question_id"]))
        groups[question_id].append(row)
    oracle_values: list[float] = []
    selected_values: list[float] = []
    for question_rows in groups.values():
        oracle_values.append(float(any(bool(row["correct"]) for row in question_rows)))
        selected = max(
            question_rows,
            key=lambda row: (
                float(row["score"]),
                -int(row.get("candidate_index", 0)),
            ),
        )
        selected_values.append(float(bool(selected["correct"])))
    oracle_accuracy = mean(oracle_values)
    selected_accuracy = mean(selected_values)
    return oracle_accuracy, selected_accuracy, oracle_accuracy - selected_accuracy


def evaluate_scorer_validity(
    records: Iterable[object],
    *,
    n_resamples: int = 1_000,
    confidence_level: float = 0.95,
    seed: int = 42,
    require_held_out_test: bool = True,
    expected_candidates_per_question: int | None = 5,
) -> dict[str, object]:
    """Evaluate AUC/correlation/oracle gap on held-out candidate instances.

    ``split`` must be ``test`` on every row unless explicitly disabled for a
    diagnostic.  AUC and correlation confidence intervals resample whole
    questions, retaining all candidates in each sampled block.
    """

    rows = [dict(_mapping(record)) for record in records]
    for row in rows:
        if "score" not in row and "total" in row:
            row["score"] = row["total"]
    if not rows:
        raise ValueError("Scorer validity requires candidate records")
    if expected_candidates_per_question is not None and expected_candidates_per_question <= 0:
        raise ValueError("expected_candidates_per_question must be positive when supplied")
    contexts = {
        (
            str(row.get("dataset", "")),
            str(row.get("model_id", "")),
            str(row.get("retriever", "")),
        )
        for row in rows
    }
    if len(contexts) != 1:
        raise ValueError(
            "Run scorer validity separately for each dataset/model/retriever context; "
            f"found {sorted(contexts)}"
        )
    if require_held_out_test:
        invalid = sorted({str(row.get("split", "")) for row in rows if row.get("split") != "test"})
        if invalid:
            raise ValueError(
                "Surrogate validity is a held-out test analysis; non-test split values found: "
                f"{invalid}"
            )
    identities = [
        (str(row["question_id"]), int(row["candidate_index"]))
        for row in rows
    ]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate candidate identities in scorer-validity records")
    counts: dict[str, int] = defaultdict(int)
    indices_by_question: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        question_id = str(row["question_id"])
        if int(row.get("generation_round", 0)) != 0:
            raise ValueError("Scorer validity must exclude regeneration candidates")
        counts[question_id] += 1
        indices_by_question[question_id].add(int(row["candidate_index"]))
    if expected_candidates_per_question is not None:
        invalid_counts = {
            question_id: count
            for question_id, count in counts.items()
            if count != expected_candidates_per_question
            or indices_by_question[question_id]
            != set(range(expected_candidates_per_question))
        }
        if invalid_counts:
            raise ValueError(
                "Scorer validity must use the complete round-zero candidate multiset; "
                f"unexpected counts={dict(list(sorted(invalid_counts.items()))[:5])}"
            )
    labels, scores = _labels_scores(rows)
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Candidate scores must be finite")

    auc_bootstrap = question_cluster_bootstrap(
        rows,
        lambda sample: _roc_auc(*_labels_scores(sample)),
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )
    correlation_bootstrap = question_cluster_bootstrap(
        rows,
        lambda sample: _point_biserial(*_labels_scores(sample)),
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed + 1,
    )
    gap_bootstrap = question_cluster_bootstrap(
        rows,
        lambda sample: _oracle_selection(sample)[2],
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed + 2,
    )
    oracle_accuracy, selected_accuracy, oracle_gap = _oracle_selection(rows)
    dataset, model_id, retriever = next(iter(contexts))
    return {
        "dataset": dataset,
        "model_id": model_id,
        "retriever": retriever,
        "analysis_split": "test" if require_held_out_test else "diagnostic_unrestricted",
        "unit": "candidate instance",
        "cluster_unit": "question_id",
        "n_candidates": len(rows),
        "n_questions": len({str(row["question_id"]) for row in rows}),
        "roc_auc": asdict(auc_bootstrap),
        "point_biserial": asdict(correlation_bootstrap),
        "oracle_accuracy": oracle_accuracy,
        "top_score_accuracy": selected_accuracy,
        "oracle_gap": {**asdict(gap_bootstrap), "estimate": oracle_gap},
        "oracle_gap_definition": (
            "per-question availability of any correct candidate minus correctness of the "
            "maximum-surrogate-score candidate"
        ),
    }


def summarize_weight_sensitivity(records: Iterable[object]) -> dict[str, object]:
    """Summarize top-score selection accuracy for labeled weight settings.

    This is a reporting helper, not a tuner.  The caller must supply candidates
    scored under each complete ``weight_setting`` on the same held-out IDs.
    """

    by_setting: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for raw in records:
        row = dict(_mapping(raw))
        if "score" not in row and "total" in row:
            row["score"] = row["total"]
        if "weight_setting" not in row:
            raise ValueError("Weight-sensitivity rows require weight_setting")
        if row.get("split") != "test":
            raise ValueError("Weight sensitivity must be evaluated on the held-out test split")
        if "candidate_index" not in row:
            raise ValueError("Weight-sensitivity rows require indexed candidate instances")
        if int(row.get("generation_round", 0)) != 0:
            raise ValueError("Weight sensitivity must exclude regeneration candidates")
        if not math.isfinite(float(row["score"])):
            raise ValueError("Weight-sensitivity scores must be finite")
        by_setting[str(row["weight_setting"])].append(row)
    if not by_setting:
        return {"settings": {}}
    identity_sets: dict[str, set[tuple[str, int]]] = {}
    labels_by_setting: dict[str, dict[tuple[str, int], bool]] = {}
    for setting, rows in by_setting.items():
        identities = [
            (str(row["question_id"]), int(row["candidate_index"])) for row in rows
        ]
        if len(identities) != len(set(identities)):
            raise ValueError(f"Weight setting {setting} contains duplicate candidate identities")
        identity_sets[setting] = set(identities)
        labels_by_setting[setting] = {
            identity: bool(row["correct"])
            for identity, row in zip(identities, rows, strict=True)
        }
        indices_by_question: dict[str, set[int]] = defaultdict(set)
        for question_id, candidate_index in identities:
            indices_by_question[question_id].add(candidate_index)
        invalid = {
            question_id: sorted(indices)
            for question_id, indices in indices_by_question.items()
            if indices != set(range(5))
        }
        if invalid:
            raise ValueError(
                f"Weight setting {setting} lacks complete candidate blocks 0..4: "
                f"{dict(list(sorted(invalid.items()))[:5])}"
            )
    reference_setting = sorted(identity_sets)[0]
    reference_identities = identity_sets[reference_setting]
    reference_labels = labels_by_setting[reference_setting]
    for setting, identities in identity_sets.items():
        if identities != reference_identities:
            raise ValueError(f"Weight setting {setting} does not use shared candidate instances")
        if labels_by_setting[setting] != reference_labels:
            raise ValueError(f"Correctness labels change across weight setting {setting}")
    reference_ids = {question_id for question_id, _index in reference_identities}
    output: dict[str, object] = {}
    for setting, rows in sorted(by_setting.items()):
        oracle, selected, gap = _oracle_selection(rows)
        output[setting] = {
            "n_questions": len(reference_ids),
            "oracle_accuracy": oracle,
            "top_score_accuracy": selected,
            "oracle_gap": gap,
        }
    return {"settings": output}
