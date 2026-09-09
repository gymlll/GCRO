#!/usr/bin/env python3
"""Aggregate cost ledgers in diagnostic or frozen comparison-family mode."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from gcro.config import ExperimentConfig, default_config_path
from gcro.evaluation.cost import summarize_usage_ledger
from gcro.evaluation.cost_grid import (
    FORMAL_COST_FAMILIES,
    formal_cost_grid,
    load_formal_cost_selections,
    validate_formal_cost_grid,
    validate_usage_ledger_provenance,
)
from gcro.io import (
    ensure_distinct_output_paths,
    file_sha256,
    iter_jsonl,
    validate_artifact,
    write_json_artifact,
)

FROZEN_GROUP_FIELDS = ("method", "dataset", "model_id", "retriever", "replicate_id")


def _field(row: dict[str, object], name: str) -> object | None:
    if name in row:
        return row[name]
    metadata = row.get("metadata")
    return metadata.get(name) if isinstance(metadata, dict) else None


def _context(row: dict[str, object]) -> tuple[str, str, str, str, str]:
    context = tuple(str(_field(row, field) or "").strip() for field in FROZEN_GROUP_FIELDS)
    if not all(context):
        raise ValueError(f"Usage row lacks the frozen full context: {context}")
    return context  # type: ignore[return-value]


def _validated_usage(
    path: Path,
    *,
    selection_file_hashes: dict[str, str] | None = None,
) -> tuple[list[dict[str, object]], Any, str]:
    manifest = validate_artifact(path)
    if manifest.stage not in {"compose_usage_ledger", "run_baselines_usage_ledger"}:
        raise ValueError(
            f"Cost evaluation requires a composed GCRO or baseline ledger, got "
            f"{manifest.stage!r}"
        )
    manifest_metadata = manifest.metadata or {}
    if (
        manifest.stage == "run_baselines_usage_ledger"
        and manifest_metadata.get("artifact_backed_methods_requiring_composition")
    ):
        raise ValueError(
            "Artifact-backed GCRO-family baseline usage is only a local selection component; "
            "compose it with its upstream ledgers using compose_usage_ledger.py first"
        )
    if manifest.stage == "run_baselines_usage_ledger":
        if manifest_metadata.get("complete_system_cost_ledger") is not True:
            raise ValueError("Baseline usage is not marked as a complete system-cost ledger")
        generation_source_sha256 = str(
            manifest.input_hashes.get("baseline_results", "")
        )
        if manifest.input_hashes.get("generation_source") != generation_source_sha256:
            raise ValueError("Baseline usage manifest has inconsistent generation provenance")
    else:
        generation_source_sha256 = str(
            manifest_metadata.get("result_artifact_sha256", "")
        )
        if (
            manifest_metadata.get("complete_system_cost_ledger") is not True
            or manifest.input_hashes.get("question_results")
            != generation_source_sha256
            or manifest.input_hashes.get("generation_source")
            != generation_source_sha256
        ):
            raise ValueError("Composed usage is not a complete provenance-bound system ledger")
    if len(generation_source_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in generation_source_sha256
    ):
        raise ValueError("Usage manifest lacks canonical generation-source provenance")
    rows = [dict(row) for row in iter_jsonl(path)]
    if not rows:
        raise ValueError(f"Usage artifact contains no rows: {path}")
    if manifest.record_count != len(rows):
        raise ValueError(f"Usage manifest record_count mismatch: {path}")
    if selection_file_hashes is not None:
        dataset = str(manifest_metadata.get("dataset", ""))
        expected_selection_hash = selection_file_hashes.get(dataset)
        if (
            expected_selection_hash is None
            or manifest.input_hashes.get("selection_ids") != expected_selection_hash
        ):
            raise ValueError(
                f"Usage artifact is not bound to the canonical formal selection: {path}"
            )
    if any(
        _field(row, "generation_source_sha256") != generation_source_sha256
        for row in rows
    ):
        raise ValueError("Usage rows disagree with their manifest generation source")
    validate_usage_ledger_provenance(
        rows,
        stage=manifest.stage,
        metadata=manifest_metadata,
    )
    return rows, manifest, generation_source_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--usage",
        type=Path,
        action="append",
        required=True,
        help="Repeat to supply every disjoint ledger in a formal family grid.",
    )
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    parser.add_argument(
        "--comparison-family",
        choices=("diagnostic", *FORMAL_COST_FAMILIES),
        default="diagnostic",
        help="diagnostic accepts one ledger; every other choice enforces its complete matrix.",
    )
    parser.add_argument(
        "--selection-ids",
        type=Path,
        action="append",
        default=[],
        help="Formal mode requires one canonical ID file per configured dataset.",
    )
    parser.add_argument(
        "--group-by",
        default="method,dataset,model_id,retriever,replicate_id",
        help="Assertion-only frozen aggregation context.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ensure_distinct_output_paths(
        (args.output,),
        (
            args.config,
            args.matrix_config,
            *args.usage,
            *args.selection_ids,
        ),
    )

    fields = tuple(field.strip() for field in args.group_by.split(",") if field.strip())
    if fields != FROZEN_GROUP_FIELDS:
        raise ValueError(
            "Formal cost reports must preserve the frozen full context: "
            f"{','.join(FROZEN_GROUP_FIELDS)}"
        )
    usage_paths = [path.expanduser().resolve() for path in args.usage]
    if len(usage_paths) != len(set(usage_paths)):
        raise ValueError("Duplicate --usage artifact path")
    if args.comparison_family == "diagnostic" and len(usage_paths) != 1:
        raise ValueError("Diagnostic cost mode accepts exactly one --usage artifact")

    config = ExperimentConfig.from_files(args.config, args.matrix_config)
    grid = None
    selections = None
    selection_file_hashes: dict[str, str] | None = None
    if args.comparison_family != "diagnostic":
        grid = formal_cost_grid(config, args.comparison_family)
        selections = load_formal_cost_selections(
            args.selection_ids,
            grid=grid,
            config=config,
        )
        selection_file_hashes = {
            path.expanduser().resolve().parent.parent.name: file_sha256(path)
            for path in args.selection_ids
        }
    elif args.selection_ids:
        raise ValueError("--selection-ids is reserved for formal comparison-family mode")

    all_rows: list[dict[str, object]] = []
    manifests: list[Any] = []
    generation_sources: list[str] = []
    context_owner: dict[tuple[str, str, str, str, str], Path] = {}
    for path in usage_paths:
        rows, manifest, generation_source = _validated_usage(
            path,
            selection_file_hashes=selection_file_hashes,
        )
        contexts = {_context(row) for row in rows}
        collisions = {
            context: context_owner[context]
            for context in contexts
            if context in context_owner
        }
        if collisions:
            raise ValueError(
                "Usage artifacts overlap full cost contexts and would be double counted: "
                f"path={path}, collisions={collisions}"
            )
        context_owner.update({context: path for context in contexts})
        all_rows.extend(rows)
        manifests.append(manifest)
        generation_sources.append(generation_source)

    grid_report: dict[str, object] | None = None
    if grid is not None and selections is not None:
        grid_report = validate_formal_cost_grid(
            all_rows,
            grid=grid,
            selections=selections,
            row_kind="usage",
        )

    report = summarize_usage_ledger(all_rows, group_fields=fields)
    report["comparison_family"] = args.comparison_family
    report["formal_grid"] = grid_report
    input_hashes = {
        "config": file_sha256(args.config),
        "matrix_config": file_sha256(args.matrix_config),
    }
    input_hashes.update(
        {f"usage:{index}": file_sha256(path) for index, path in enumerate(usage_paths)}
    )
    input_hashes.update(
        {
            f"usage_manifest:{index}": file_sha256(
                path.with_suffix(path.suffix + ".manifest.json")
            )
            for index, path in enumerate(usage_paths)
        }
    )
    input_hashes.update(
        {
            f"selection_ids:{index}": file_sha256(path)
            for index, path in enumerate(args.selection_ids)
        }
    )
    write_json_artifact(
        args.output,
        report,
        stage="evaluate_costs",
        config={
            "config_hash": config.hash,
            "group_by": fields,
            "comparison_family": args.comparison_family,
            "formal_grid": grid_report,
        },
        input_hashes=input_hashes,
        metadata={
            "comparison_family": args.comparison_family,
            "formal_grid_validated": grid_report is not None,
            "source_stages": [manifest.stage for manifest in manifests],
            "source_count": len(manifests),
            "generation_source_sha256": sorted(set(generation_sources)),
            "group_count": len(report["groups"]),
        },
    )


if __name__ == "__main__":
    main()
