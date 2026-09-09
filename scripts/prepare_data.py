"""Prepare canonical tune/test records and publish every frozen question-ID selection."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import build_split_bundle, make_loader, selection_path, write_split_bundle
from gcro.io import file_sha256, stable_hash, write_artifact, write_json, write_jsonl
from gcro.types import SplitName


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Defaults to <artifact_root>/data from the merged configuration.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Dataset slug to prepare; repeat to select multiple (default: all configured).",
    )
    return parser.parse_args()


def _deduplicate_issues(issues: list[Any]) -> list[Any]:
    unique: dict[str, Any] = {}
    for issue in issues:
        unique.setdefault(stable_hash(asdict(issue)), issue)
    return list(unique.values())


def prepare_dataset(
    config: ExperimentConfig,
    dataset: str,
    output_root: Path,
) -> dict[str, Any]:
    dataset_config = config.require(f"datasets.{dataset}")
    source_path = Path(dataset_config["source"]).expanduser().resolve()
    loader = make_loader(str(dataset_config["loader"]), source_path)
    source_ids = loader.source_ids()
    bundle = build_split_bundle(
        dataset=dataset,
        source_path=source_path,
        source_ids=source_ids,
        seed=int(config.require("seed")),
        tune_size=int(config.require("splits.tune_size")),
        test_size=int(config.require("splits.test_size")),
        subset_specs=config.require("splits.subsets"),
    )
    split_manifest_path = write_split_bundle(output_root, bundle)

    issues = loader.scan_issues()
    prepared: dict[str, Any] = {}
    prepared_selections = ["tune", "test"]
    if "gate_expanded" in bundle.selections:
        prepared_selections.append("gate_expanded")
    for selection_name in prepared_selections:
        selection = bundle.selections[selection_name]
        split = cast(SplitName, selection.root_split)
        result = loader.load(selection.question_ids, split)
        issues.extend(result.issues)
        output_path = output_root / dataset / "prepared" / f"{split}.jsonl"
        artifact_manifest = write_artifact(
            output_path,
            result.examples,
            stage="prepare_dataset",
            config={
                "config_hash": config.hash,
                "dataset": dataset,
                "split": split,
                "seed": bundle.seed,
                "selection_algorithm": "numpy.default_rng(seed).permutation(source_order_indices)",
                "router": "gcro.routing.policy.route_constraint_policy(question)",
                "gold_surface_type": "analysis_only_gold_answer_question_heuristic_v1",
            },
            input_hashes={
                "source": bundle.source_sha256,
                "id_selection": file_sha256(selection_path(output_root, dataset, selection_name)),
            },
            metadata={
                "dataset": dataset,
                "split": split,
                "source_count": bundle.source_count,
                "selected_count": len(selection.question_ids),
                "question_ids_sha256": stable_hash(selection.question_ids),
                "pred_constraint_policy_frozen": True,
                "gold_surface_type_analysis_only": True,
            },
        )
        prepared[split] = {
            "path": str(output_path.resolve()),
            "count": len(result.examples),
            "sha256": artifact_manifest.output_sha256,
            "artifact_manifest": str(
                output_path.with_suffix(output_path.suffix + ".manifest.json").resolve()
            ),
        }

    issues = _deduplicate_issues(issues)
    issues_path = output_root / dataset / "data_issues.jsonl"
    write_jsonl(issues_path, [asdict(issue) for issue in issues])
    summary = {
        "schema_version": config.require("schema_version"),
        "artifact_kind": "gcro_dataset_preparation_manifest",
        "config_hash": config.hash,
        "dataset": dataset,
        "source_path": str(source_path),
        "source_sha256": bundle.source_sha256,
        "source_count": bundle.source_count,
        "split_manifest": str(split_manifest_path.resolve()),
        "selection_counts": {
            name: len(selection.question_ids) for name, selection in bundle.selections.items()
        },
        "prepared": prepared,
        "issues": {
            "path": str(issues_path.resolve()),
            "count": len(issues),
            "sha256": file_sha256(issues_path),
            "codes": sorted({issue.code for issue in issues}),
        },
    }
    write_json(output_root / dataset / "preparation_manifest.json", summary)
    return summary


def main() -> None:
    args = _arguments()
    config = ExperimentConfig.from_files(args.config)
    output_root = (
        args.output_root
        if args.output_root is not None
        else Path(config.require("paths.artifact_root")) / "data"
    ).expanduser().resolve()
    configured = config.require("datasets")
    datasets = args.datasets or list(configured)
    unknown = sorted(set(datasets) - set(configured))
    if unknown:
        raise ValueError(f"Unknown configured datasets: {unknown}")

    summaries = [prepare_dataset(config, dataset, output_root) for dataset in datasets]
    root_manifest = {
        "schema_version": config.require("schema_version"),
        "artifact_kind": "gcro_prepared_data_index",
        "config_hash": config.hash,
        "selection_algorithm": "numpy.default_rng(seed).permutation(source_order_indices)",
        "datasets": summaries,
    }
    write_json(output_root / "preparation_manifest.json", root_manifest)
    print(json.dumps(root_manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
