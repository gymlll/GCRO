"""Candidate-instance accounting and normalized-answer diversity."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from statistics import mean, stdev
from typing import Any, cast

from .qa import normalize_answer


def _mapping(record: object) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    if is_dataclass(record):
        return asdict(cast(Any, record))
    raise TypeError(f"Expected a mapping or dataclass, got {type(record).__name__}")


def _field(record: Mapping[str, Any], name: str, default: object = None) -> object:
    if name in record:
        return record[name]
    metadata = record.get("metadata", {})
    if isinstance(metadata, Mapping) and name in metadata:
        return metadata[name]
    return default


def _replicate_id(record: Mapping[str, Any]) -> str:
    explicit = _field(record, "replicate_id")
    if explicit is not None and str(explicit).strip():
        return str(explicit)
    generation_seed = _field(record, "generation_seed")
    if generation_seed is not None and str(generation_seed) != "deterministic":
        return f"generation_seed_{generation_seed}"
    return "deterministic"


def group_candidate_instances(
    records: Iterable[object],
    *,
    include_regeneration: bool = False,
) -> dict[tuple[str, str, str], list[Mapping[str, Any]]]:
    """Group candidates without collapsing equal normalized answers.

    The key is ``(method, replicate_id, question_id)``. Candidate identity is
    ``(method, replicate_id, question_id, generation_round, candidate_index)``.
    Replicates are never pooled: in particular, Self-Consistency's three
    five-sample runs remain three independent diversity observations.

    By default, nonzero generation rounds are excluded only for GCRO, where
    they denote restricted regeneration after an empty hard filter. ToT uses
    ``generation_round`` for tree depth, so all of its terminal candidates are
    retained and no five-candidate requirement is imposed here.
    """

    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    identities: set[tuple[str, str, str, int, int]] = set()
    for raw in records:
        record = _mapping(raw)
        question_id = str(record["question_id"])
        metadata = record.get("metadata", {})
        metadata_method = metadata.get("method") if isinstance(metadata, Mapping) else None
        method = str(record.get("method", metadata_method or "gcro"))
        replicate_id = _replicate_id(record)
        generation_round = int(record.get("generation_round", 0))
        candidate_index = int(record["candidate_index"])
        identity = (method, replicate_id, question_id, generation_round, candidate_index)
        if identity in identities:
            raise ValueError(f"Duplicate candidate instance: {identity}")
        identities.add(identity)
        strategy = str(record.get("strategy", ""))
        restricted_regeneration = generation_round > 0 and (
            method.startswith("gcro")
            or method == "full_gcro"
            or strategy == "restricted_regeneration"
        )
        if include_regeneration or not restricted_regeneration:
            groups[(method, replicate_id, question_id)].append(record)
    for candidates in groups.values():
        candidates.sort(
            key=lambda row: (
                int(row.get("generation_round", 0)),
                int(row["candidate_index"]),
            )
        )
    return dict(groups)


def distinct_normalized_answers(candidates: Sequence[object]) -> int:
    """Return ``D(q)`` while preserving instances elsewhere in the pipeline."""

    return len(
        {normalize_answer(str(_mapping(candidate).get("answer", ""))) for candidate in candidates}
    )


def five_candidate_rarefied_diversity(
    candidates: Sequence[object],
) -> tuple[float | None, str]:
    """Return exact five-candidate diversity for the frozen 5/6-candidate designs.

    Five-candidate methods need no adjustment.  Strict ToT exposes six terminal
    answers, so its value is the exact mean over the six leave-one-out subsets.
    Other candidate counts have no preregistered rarefaction estimand and are
    reported as not estimable rather than silently subsampled.
    """

    normalized = [
        normalize_answer(str(_mapping(candidate).get("answer", ""))) for candidate in candidates
    ]
    if len(normalized) == 5:
        return float(len(set(normalized))), "observed_n_equals_target_5"
    if len(normalized) == 6:
        leave_one_out = [
            len(set(normalized[:omitted] + normalized[omitted + 1 :])) for omitted in range(6)
        ]
        return mean(leave_one_out), "exact_leave_one_out_5_of_6"
    return None, "not_estimable_requires_5_or_6_candidates"


def summarize_candidate_diversity(
    records: Iterable[object],
    *,
    include_regeneration: bool = False,
) -> dict[str, object]:
    """Summarize candidate count and distinct normalized answers per question/method."""

    groups = group_candidate_instances(records, include_regeneration=include_regeneration)
    per_question: list[dict[str, Any]] = []
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (method, replicate_id, question_id), candidates in sorted(groups.items()):
        generation_seeds = {
            str(value)
            for candidate in candidates
            if (value := _field(candidate, "generation_seed")) is not None
        }
        if len(generation_seeds) > 1:
            raise ValueError(
                f"Candidate replicate {method}/{replicate_id}/{question_id} mixes generation seeds"
            )
        candidate_count = len(candidates)
        distinct_count = distinct_normalized_answers(candidates)
        rarefied_diversity, rarefaction_scheme = five_candidate_rarefied_diversity(candidates)
        row: dict[str, Any] = {
            "method": method,
            "replicate_id": replicate_id,
            "question_id": question_id,
            "generation_seed": next(iter(generation_seeds), None),
            "candidate_instances": candidate_count,
            "distinct_normalized_answers": distinct_count,
            "distinct_normalized_answers_per_candidate": (distinct_count / candidate_count),
            "five_candidate_rarefied_distinct_normalized_answers": rarefied_diversity,
            "five_candidate_rarefaction_scheme": rarefaction_scheme,
        }
        per_question.append(row)
        by_method[method].append(row)

    summaries: dict[str, dict[str, Any]] = {}
    for method, rows in sorted(by_method.items()):
        rows_by_replicate: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            rows_by_replicate[str(row["replicate_id"])].append(row)
        question_sets = [
            {str(row["question_id"]) for row in replicate_rows}
            for replicate_rows in rows_by_replicate.values()
        ]
        reference_questions = question_sets[0]
        if any(question_ids != reference_questions for question_ids in question_sets[1:]):
            raise ValueError(f"Candidate replicates for {method} do not use identical question IDs")
        replicate_rows: list[dict[str, Any]] = []
        for replicate_id, question_rows in sorted(rows_by_replicate.items()):
            generation_seeds = {row["generation_seed"] for row in question_rows}
            if len(generation_seeds) > 1:
                raise ValueError(
                    f"Candidate replicate {method}/{replicate_id} mixes generation seeds"
                )
            rarefied_values = [
                float(value)
                for row in question_rows
                if (value := row["five_candidate_rarefied_distinct_normalized_answers"]) is not None
            ]
            replicate_rows.append(
                {
                    "replicate_id": replicate_id,
                    "generation_seed": next(iter(generation_seeds)),
                    "n_questions": len(question_rows),
                    "mean_candidate_instances": mean(
                        int(row["candidate_instances"]) for row in question_rows
                    ),
                    "mean_distinct_normalized_answers": mean(
                        int(row["distinct_normalized_answers"]) for row in question_rows
                    ),
                    "mean_distinct_normalized_answers_per_candidate": mean(
                        float(row["distinct_normalized_answers_per_candidate"])
                        for row in question_rows
                    ),
                    "mean_five_candidate_rarefied_distinct_normalized_answers": (
                        mean(rarefied_values) if rarefied_values else None
                    ),
                    "n_five_candidate_rarefaction_questions": len(rarefied_values),
                    "five_candidate_rarefaction_schemes": sorted(
                        {str(row["five_candidate_rarefaction_scheme"]) for row in question_rows}
                    ),
                }
            )
        candidate_means = [float(row["mean_candidate_instances"]) for row in replicate_rows]
        diversity_means = [float(row["mean_distinct_normalized_answers"]) for row in replicate_rows]
        diversity_ratio_means = [
            float(row["mean_distinct_normalized_answers_per_candidate"]) for row in replicate_rows
        ]
        rarefied_means = [
            float(value)
            for row in replicate_rows
            if (value := row["mean_five_candidate_rarefied_distinct_normalized_answers"])
            is not None
        ]
        summaries[method] = {
            "n_questions": len(reference_questions),
            "n_question_replicates": len(rows),
            "n_replicates": len(replicate_rows),
            "replicates": replicate_rows,
            "mean_candidate_instances": mean(candidate_means),
            "std_candidate_instances_across_replicates": (
                stdev(candidate_means) if len(candidate_means) > 1 else 0.0
            ),
            "mean_distinct_normalized_answers": mean(diversity_means),
            "std_distinct_normalized_answers_across_replicates": (
                stdev(diversity_means) if len(diversity_means) > 1 else 0.0
            ),
            "mean_distinct_normalized_answers_per_candidate": mean(diversity_ratio_means),
            "std_distinct_normalized_answers_per_candidate_across_replicates": (
                stdev(diversity_ratio_means) if len(diversity_ratio_means) > 1 else 0.0
            ),
            "mean_five_candidate_rarefied_distinct_normalized_answers": (
                mean(rarefied_means) if rarefied_means else None
            ),
            "std_five_candidate_rarefied_distinct_normalized_answers_across_replicates": (
                stdev(rarefied_means) if len(rarefied_means) > 1 else 0.0
            )
            if rarefied_means
            else None,
            "n_five_candidate_rarefaction_question_replicates": sum(
                int(row["n_five_candidate_rarefaction_questions"]) for row in replicate_rows
            ),
            "five_candidate_rarefaction_schemes": sorted(
                {
                    scheme
                    for row in replicate_rows
                    for scheme in row["five_candidate_rarefaction_schemes"]
                }
            ),
            "total_candidate_instances": sum(int(row["candidate_instances"]) for row in rows),
            "total_distinct_normalized_answers": sum(
                int(row["distinct_normalized_answers"]) for row in rows
            ),
        }
    return {
        "by_method": summaries,
        "per_question": per_question,
        "diversity_estimands": {
            "raw": "D = distinct normalized terminal answers",
            "size_normalized": "D/n = D divided by candidate instances",
            "five_candidate_rarefaction": (
                "n=5 uses observed D; n=6 uses the exact mean D over all six "
                "leave-one-out five-answer subsets; other n is not estimable"
            ),
        },
    }
