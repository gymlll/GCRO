#!/usr/bin/env python3
"""Freeze one-at-a-time scorer-weight sensitivity settings from tune weights."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from gcro.config import ExperimentConfig, default_config_path
from gcro.experiments.core import load_scorer_weights
from gcro.io import file_sha256, write_json, write_json_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = ExperimentConfig.from_files(args.config)
    base = load_scorer_weights(args.weights, require_test_free=True)
    sensitivity = config.require("scoring.sensitivity")
    if sensitivity["mode"] != "one_weight_at_a_time_no_renormalization":
        raise ValueError(f"Unsupported sensitivity mode: {sensitivity['mode']}")
    factors = [float(value) for value in sensitivity["multipliers"]]
    if not factors or any(value <= 0 or value == 1 for value in factors):
        raise ValueError("Sensitivity multipliers must be positive, non-unit values")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings: list[dict[str, object]] = []

    def emit(
        label: str, rewards: dict[str, float], penalties: dict[str, float], change: object
    ) -> None:
        path = args.output_dir / f"{label}.json"
        write_json(
            path,
            {
                "weights": {
                    "rewards": rewards,
                    "penalties": penalties,
                    "tuning_scope": base.tuning_scope,
                    "source_artifact": str(args.weights.resolve()),
                },
                "sensitivity": {
                    "mode": sensitivity["mode"],
                    "change": change,
                    "base_weights_sha256": file_sha256(args.weights),
                    "test_data_used": False,
                },
            },
        )
        settings.append({"label": label, "path": str(path), "change": change})

    emit("tuned", dict(base.rewards), dict(base.penalties), "none")
    for family, source in (("reward", base.rewards), ("penalty", base.penalties)):
        for name in sorted(source):
            for factor in factors:
                rewards, penalties = dict(base.rewards), dict(base.penalties)
                target = rewards if family == "reward" else penalties
                target[name] *= factor
                factor_slug = str(factor).replace(".", "p")
                label = f"{family}_{name}_x{factor_slug}"
                emit(label, rewards, penalties, {"family": family, "name": name, "factor": factor})
    index_path = args.output_dir / "index.json"
    index_payload = {
        "config_hash": config.hash,
        "base_weights": asdict(base),
        "base_weights_sha256": file_sha256(args.weights),
        "mode": sensitivity["mode"],
        "settings": settings,
    }
    write_json_artifact(
        index_path,
        index_payload,
        stage="generate_weight_sensitivity_index",
        config={
            "config_hash": config.hash,
            "mode": sensitivity["mode"],
            "multipliers": factors,
            "base_weights_sha256": file_sha256(args.weights),
            "setting_labels": [str(setting["label"]) for setting in settings],
        },
        input_hashes={
            "config": file_sha256(args.config),
            "base_scorer_weights": file_sha256(args.weights),
        },
        metadata={
            "setting_count": len(settings),
            "test_data_used": False,
            "tuning_scope": base.tuning_scope,
        },
    )


if __name__ == "__main__":
    main()
