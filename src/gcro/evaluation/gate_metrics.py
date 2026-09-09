"""Cluster-bootstrap inputs used by the preregistered Gate 1 decision."""

from __future__ import annotations

from dataclasses import asdict
from typing import Mapping, Sequence

from .constraints import ConstraintQuestion
from .statistics import BootstrapResult, question_cluster_bootstrap


def _hard_oracle_rows(rows: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    return [
        row
        for row in rows
        if str(row["policy"]) in {"entity_path", "comparison"}
        and any(bool(value) for value in row["unconstrained_correct"])
    ]


def constraint_enrichment_statistic(rows: Sequence[Mapping[str, object]]) -> float:
    """Return ``rho_H+ / gamma_H+`` on indexed candidate instances."""

    selected = _hard_oracle_rows(rows)
    if not selected:
        raise ValueError("No hard-policy oracle-positive questions in bootstrap sample")
    pre = sum(len(row["unconstrained_answers"]) for row in selected)
    post = sum(len(row["constrained_answers"]) for row in selected)
    correct_pre = sum(sum(bool(value) for value in row["unconstrained_correct"]) for row in selected)
    correct_post = sum(sum(bool(value) for value in row["constrained_correct"]) for row in selected)
    if pre == 0 or post == 0 or correct_pre == 0:
        raise ValueError("Enrichment is undefined for an empty candidate/correct denominator")
    gamma = post / pre
    rho = correct_post / correct_pre
    return rho / gamma


def oracle_retention_statistic(rows: Sequence[Mapping[str, object]]) -> float:
    """Fraction of hard-policy oracle-positive sets retaining any correct answer."""

    selected = _hard_oracle_rows(rows)
    if not selected:
        raise ValueError("No hard-policy oracle-positive questions in bootstrap sample")
    return sum(any(bool(value) for value in row["constrained_correct"]) for row in selected) / len(selected)


def bootstrap_gate1_metrics(
    questions: Sequence[ConstraintQuestion],
    *,
    n_resamples: int,
    confidence_level: float,
    seed: int,
) -> tuple[BootstrapResult, BootstrapResult]:
    """Question-cluster bootstrap enrichment and oracle retention."""

    rows = [asdict(question) for question in questions]
    enrichment = question_cluster_bootstrap(
        rows,
        constraint_enrichment_statistic,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )
    retention = question_cluster_bootstrap(
        rows,
        oracle_retention_statistic,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed + 1,
    )
    return enrichment, retention
