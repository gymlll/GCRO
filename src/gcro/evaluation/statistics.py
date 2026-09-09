"""Question-level bootstrap inference and multiplicity correction."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, is_dataclass
from statistics import mean, stdev
from typing import Any, Callable, Iterable, Mapping, Sequence


def _mapping(record: object) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    if is_dataclass(record):
        return asdict(record)
    raise TypeError(f"Expected a mapping or dataclass, got {type(record).__name__}")


def percentile(values: Sequence[float], probability: float) -> float:
    """Linearly interpolated percentile without a heavyweight dependency."""

    if not values:
        raise ValueError("Cannot take a percentile of an empty sequence")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


@dataclass(slots=True, frozen=True)
class BootstrapResult:
    estimate: float
    ci_lower: float
    ci_upper: float
    p_value_two_sided: float | None
    n_questions: int
    requested_resamples: int
    effective_resamples: int
    seed: int
    confidence_level: float


def paired_question_bootstrap(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    *,
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> BootstrapResult:
    """Bootstrap a paired mean difference ``A - B`` over question IDs.

    The two ID sets must match exactly.  The reported two-sided p-value is the
    sign-tail bootstrap probability with a plus-one finite-sample correction;
    Holm correction is applied separately across preregistered comparisons.
    """

    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")
    ids_a = set(scores_a)
    ids_b = set(scores_b)
    if ids_a != ids_b:
        missing_a = sorted(ids_b - ids_a)[:5]
        missing_b = sorted(ids_a - ids_b)[:5]
        raise ValueError(
            "Paired bootstrap requires identical question IDs; "
            f"missing_from_a={missing_a}, missing_from_b={missing_b}"
        )
    question_ids = sorted(ids_a)
    if not question_ids:
        raise ValueError("Paired bootstrap requires at least one question")
    differences = [float(scores_a[qid]) - float(scores_b[qid]) for qid in question_ids]
    if not all(math.isfinite(value) for value in differences):
        raise ValueError("Paired scores must be finite")

    observed = mean(differences)
    rng = random.Random(seed)
    n = len(differences)
    samples = [
        sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples)
    ]
    alpha = 1.0 - confidence_level
    lower = percentile(samples, alpha / 2.0)
    upper = percentile(samples, 1.0 - alpha / 2.0)
    lower_tail = (sum(value <= 0.0 for value in samples) + 1) / (n_resamples + 1)
    upper_tail = (sum(value >= 0.0 for value in samples) + 1) / (n_resamples + 1)
    p_value = min(1.0, 2.0 * min(lower_tail, upper_tail))
    return BootstrapResult(
        estimate=observed,
        ci_lower=lower,
        ci_upper=upper,
        p_value_two_sided=p_value,
        n_questions=n,
        requested_resamples=n_resamples,
        effective_resamples=n_resamples,
        seed=seed,
        confidence_level=confidence_level,
    )


def question_cluster_bootstrap(
    records: Iterable[object],
    statistic: Callable[[Sequence[Mapping[str, Any]]], float],
    *,
    question_key: str = "question_id",
    n_resamples: int = 1_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> BootstrapResult:
    """Bootstrap arbitrary candidate-level statistics by whole-question blocks.

    Replicated rows receive ``__bootstrap_question_id`` so statistics that group
    by question do not accidentally collapse repeated draws of the same source
    question.  Invalid replicates (for example an AUC sample with one class) are
    skipped and their count is made explicit.
    """

    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")
    rows = [dict(_mapping(record)) for record in records]
    if not rows:
        raise ValueError("Cluster bootstrap requires at least one record")
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if question_key not in row:
            raise ValueError(f"Missing cluster key {question_key!r}")
        clusters[str(row[question_key])].append(row)
    question_ids = sorted(clusters)
    observed = float(statistic(rows))
    if not math.isfinite(observed):
        raise ValueError("Observed statistic is not finite")

    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(n_resamples):
        sample: list[dict[str, Any]] = []
        for draw_index in range(len(question_ids)):
            source_id = question_ids[rng.randrange(len(question_ids))]
            synthetic_id = f"{draw_index}:{source_id}"
            for source_row in clusters[source_id]:
                copied = dict(source_row)
                copied["__bootstrap_question_id"] = synthetic_id
                sample.append(copied)
        try:
            estimate = float(statistic(sample))
        except (ValueError, ZeroDivisionError):
            continue
        if math.isfinite(estimate):
            estimates.append(estimate)
    if not estimates:
        raise ValueError("No valid clustered-bootstrap replicates were produced")

    alpha = 1.0 - confidence_level
    return BootstrapResult(
        estimate=observed,
        ci_lower=percentile(estimates, alpha / 2.0),
        ci_upper=percentile(estimates, 1.0 - alpha / 2.0),
        p_value_two_sided=None,
        n_questions=len(question_ids),
        requested_resamples=n_resamples,
        effective_resamples=len(estimates),
        seed=seed,
        confidence_level=confidence_level,
    )


def holm_bonferroni(
    p_values: Mapping[str, float],
    *,
    alpha: float = 0.05,
) -> dict[str, dict[str, float | int | bool]]:
    """Return step-down Holm decisions and monotone adjusted p-values."""

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    checked: list[tuple[str, float]] = []
    for name, raw_p in p_values.items():
        p_value = float(raw_p)
        if not math.isfinite(p_value) or not 0.0 <= p_value <= 1.0:
            raise ValueError(f"Invalid p-value for {name}: {raw_p}")
        checked.append((str(name), p_value))
    checked.sort(key=lambda item: (item[1], item[0]))
    m = len(checked)
    results: dict[str, dict[str, float | int | bool]] = {}
    running_adjusted = 0.0
    continue_rejecting = True
    for zero_rank, (name, p_value) in enumerate(checked):
        multiplier = m - zero_rank
        threshold = alpha / multiplier
        running_adjusted = max(running_adjusted, multiplier * p_value)
        rejected = continue_rejecting and p_value <= threshold
        if not rejected:
            continue_rejecting = False
        results[name] = {
            "rank": zero_rank + 1,
            "raw_p_value": p_value,
            "holm_threshold": threshold,
            "adjusted_p_value": min(1.0, running_adjusted),
            "rejected": rejected,
        }
    return results


def summarize_stochastic_seeds(
    records: Iterable[object],
    *,
    metric_key: str = "score",
) -> dict[str, object]:
    """Report method means and sample standard deviations across generation seeds."""

    by_method_seed_question: dict[tuple[str, str, str], float] = {}
    for raw in records:
        row = _mapping(raw)
        method = str(row["method"])
        seed_value = str(row.get("generation_seed", "deterministic"))
        question_id = str(row["question_id"])
        key = (method, seed_value, question_id)
        if key in by_method_seed_question:
            raise ValueError(f"Duplicate method/seed/question score: {key}")
        value = float(row[metric_key])
        if not math.isfinite(value):
            raise ValueError(f"Non-finite seed score for {key}")
        by_method_seed_question[key] = value

    by_method_seed: dict[tuple[str, str], list[tuple[str, float]]] = defaultdict(list)
    for (method, seed_value, question_id), value in by_method_seed_question.items():
        by_method_seed[(method, seed_value)].append((question_id, value))
    per_method: dict[str, list[dict[str, object]]] = defaultdict(list)
    id_sets: dict[str, list[set[str]]] = defaultdict(list)
    for (method, seed_value), question_values in sorted(by_method_seed.items()):
        ids = {question_id for question_id, _value in question_values}
        id_sets[method].append(ids)
        per_method[method].append(
            {
                "generation_seed": seed_value,
                "n_questions": len(question_values),
                "mean": mean(value for _question_id, value in question_values),
            }
        )
    output: dict[str, object] = {}
    for method, seed_rows in sorted(per_method.items()):
        reference_ids = id_sets[method][0]
        if any(ids != reference_ids for ids in id_sets[method][1:]):
            raise ValueError(f"Generation seeds for {method} do not use identical question IDs")
        means = [float(row["mean"]) for row in seed_rows]
        output[method] = {
            "seeds": seed_rows,
            "mean_across_seeds": mean(means),
            "std_across_seeds": stdev(means) if len(means) > 1 else 0.0,
        }
    return output
