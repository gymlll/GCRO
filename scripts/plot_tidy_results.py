#!/usr/bin/env python3
"""Create the two preregistered figure families from explicit tidy table input."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from gcro.io import validate_artifact


NOISE_PANEL_METRICS = {
    "deletion": (
        "exact_match",
        "token_f1",
        "oracle_retention",
        "empty_rate_hard",
        "fallback_rate_hard",
    ),
    "injection": (
        "exact_match",
        "token_f1",
        "incorrect_candidate_pass_rate",
        "structural_violation_rate_hard_applicable",
        "unsupported_answer_rate",
    ),
}
FROZEN_NOISE_RATES = {0.0, 0.1, 0.2, 0.3}


def _require(frame: pd.DataFrame, columns: set[str]) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"Input table is missing columns: {missing}")


def _save(figure: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, bbox_inches="tight", dpi=300)
    if output.suffix.lower() != ".pdf":
        figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")


def _read_tidy(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        validate_artifact(path)
        return pd.read_json(path, lines=True)
    return pd.read_csv(path)


def plot_noise(frame: pd.DataFrame, output: Path) -> None:
    _require(
        frame,
        {
            "noise_kind",
            "noise_rate",
            "aggregate_actual_perturbation_rate",
            "metric",
            "estimate",
        },
    )
    kinds = list(dict.fromkeys(frame["noise_kind"].astype(str)))
    if set(kinds) != {"deletion", "injection"}:
        raise ValueError("Noise figure requires deletion and injection rows in separate panels")
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for axis, kind in zip(axes, ("deletion", "injection"), strict=True):
        subset = frame[frame["noise_kind"] == kind]
        expected_metrics = NOISE_PANEL_METRICS[kind]
        formal = subset[subset["metric"].isin(expected_metrics)].copy()
        observed_metrics = set(formal["metric"].astype(str))
        if observed_metrics != set(expected_metrics):
            raise ValueError(
                f"Noise {kind} panel lacks preregistered metrics: "
                f"expected={list(expected_metrics)}, observed={sorted(observed_metrics)}"
            )
        observed_rates = {float(value) for value in formal["noise_rate"]}
        if observed_rates != FROZEN_NOISE_RATES:
            raise ValueError(
                f"Noise {kind} panel requires the frozen 0/10/20/30% grid; "
                f"observed={sorted(observed_rates)}"
            )
        if formal.duplicated(subset=["metric", "noise_rate"]).any():
            raise ValueError(
                "Plot one dataset/model/retriever context at a time; duplicate "
                f"{kind} metric/rate rows were supplied"
            )
        for metric in expected_metrics:
            rows = subset[subset["metric"] == metric].sort_values("noise_rate")
            x_values = rows["aggregate_actual_perturbation_rate"] * 100
            axis.plot(x_values, rows["estimate"], marker="o", label=metric)
            if {"ci_lower", "ci_upper"} <= set(rows.columns):
                axis.fill_between(
                    x_values,
                    rows["ci_lower"],
                    rows["ci_upper"],
                    alpha=0.15,
                )
        axis.set_title("Edge deletion" if kind == "deletion" else "Spurious-edge injection")
        axis.set_xlabel("Achieved perturbed edges (%)")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Metric value")
    axes[-1].legend(frameon=False)
    _save(figure, output)
    plt.close(figure)


def plot_accuracy_cost(frame: pd.DataFrame, output: Path) -> None:
    _require(frame, {"method", "exact_match", "cost_value", "cost_label"})
    labels = set(frame["cost_label"].astype(str))
    if len(labels) != 1:
        raise ValueError("Accuracy-cost plot must use exactly one explicit cost definition")
    figure, axis = plt.subplots(figsize=(6.2, 4.4))
    for _, row in frame.iterrows():
        axis.scatter(float(row["cost_value"]), float(row["exact_match"]), s=42)
        axis.annotate(
            str(row["method"]),
            (float(row["cost_value"]), float(row["exact_match"])),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    axis.set_xlabel(next(iter(labels)))
    axis.set_ylabel("Exact Match")
    axis.grid(alpha=0.25)
    _save(figure, output)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("noise", "accuracy_cost"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = _read_tidy(args.input)
    if args.kind == "noise":
        plot_noise(frame, args.output)
    else:
        plot_accuracy_cost(frame, args.output)


if __name__ == "__main__":
    main()
