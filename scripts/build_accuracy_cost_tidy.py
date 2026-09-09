#!/usr/bin/env python3
"""Strictly join question-level QA scores with raw usage into accuracy-cost rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection
from gcro.evaluation.cost_grid import (
    FORMAL_COST_FAMILIES,
    formal_cost_grid,
    is_shared_kg_row,
    load_formal_cost_selections,
    validate_formal_cost_grid,
    validate_usage_ledger_provenance,
)
from gcro.io import (
    ensure_distinct_output_paths,
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_artifact,
)
from gcro.reporting.tidy import (
    available_accuracy_cost_metrics,
    build_accuracy_cost_tidy_rows,
)


def _row_field(row: dict[str, object], name: str) -> object | None:
    if name in row:
        return row[name]
    metadata = row.get("metadata", {})
    return metadata.get(name) if isinstance(metadata, dict) else None


def _context_key(row: dict[str, object]) -> tuple[str, str, str, str, str]:
    replicate = _row_field(row, "replicate_id")
    if replicate is None:
        seed = _row_field(row, "generation_seed")
        replicate = (
            "deterministic"
            if seed in {None, "deterministic"}
            else f"generation_seed_{seed}"
        )
    values = (
        str(_row_field(row, "method") or "").strip(),
        str(_row_field(row, "dataset") or "").strip(),
        str(_row_field(row, "model_id") or "").strip(),
        str(_row_field(row, "retriever") or "").strip(),
        str(replicate).strip(),
    )
    if not all(values):
        raise ValueError("Accuracy-cost source row lacks full experimental context")
    return values


def _reject_context_overlap(
    paths: list[Path], *, label: str
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    owner: dict[tuple[str, str, str, str, str], Path] = {}
    for path in paths:
        path_rows = [dict(row) for row in iter_jsonl(path)]
        contexts = {_context_key(row) for row in path_rows}
        collisions = {context: owner[context] for context in contexts if context in owner}
        if collisions:
            raise ValueError(
                f"{label} artifacts overlap full experimental contexts and would be double "
                f"counted: path={path}, collisions={collisions}"
            )
        owner.update({context: path for context in contexts})
        rows.extend(path_rows)
    return rows


def _validate_generation_lineage(
    qa_rows: list[dict[str, object]], usage_rows: list[dict[str, object]]
) -> dict[tuple[str, str, str, str, str], str]:
    """Require every accuracy/cost context to derive from the same result bytes."""

    def sources_by_context(
        rows: list[dict[str, object]], *, label: str
    ) -> dict[tuple[str, str, str, str, str], set[str]]:
        output: dict[tuple[str, str, str, str, str], set[str]] = {}
        for row in rows:
            context = _context_key(row)
            digest = str(_row_field(row, "generation_source_sha256") or "")
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ValueError(
                    f"{label} row lacks canonical generation-source provenance: {context}"
                )
            output.setdefault(context, set()).add(digest)
        return output

    qa_sources = sources_by_context(qa_rows, label="QA-score")
    usage_sources = sources_by_context(usage_rows, label="usage")
    if set(qa_sources) != set(usage_sources):
        raise ValueError(
            "QA and cost generation-lineage contexts are not exactly paired"
        )
    resolved: dict[tuple[str, str, str, str, str], str] = {}
    for context in sorted(qa_sources):
        if len(qa_sources[context]) != 1 or len(usage_sources[context]) != 1:
            raise ValueError(
                f"Accuracy-cost context mixes generation sources: {context}"
            )
        if qa_sources[context] != usage_sources[context]:
            raise ValueError(
                "QA and cost do not derive from the same result artifact: "
                f"{context}"
            )
        resolved[context] = next(iter(qa_sources[context]))
    return resolved


def _validated_paths(
    paths: list[Path],
    *,
    label: str,
    expected_stages: set[str],
    selection_file_hashes: dict[str, str] | None = None,
) -> list[Path]:
    resolved = [path.expanduser().resolve() for path in paths]
    if len(resolved) != len(set(resolved)):
        raise ValueError(f"Duplicate {label} artifact path")
    for path in resolved:
        source_digest: str | None = None
        manifest = validate_artifact(path)
        artifact_rows = [dict(row) for row in iter_jsonl(path)]
        if len(artifact_rows) != manifest.record_count:
            raise ValueError(f"{label} manifest record_count mismatch for {path}")
        if manifest.stage not in expected_stages:
            raise ValueError(
                f"Unexpected {label} artifact stage for {path}: {manifest.stage!r}; "
                f"expected one of {sorted(expected_stages)}"
            )
        if selection_file_hashes is not None:
            dataset = str((manifest.metadata or {}).get("dataset", ""))
            expected_selection_hash = selection_file_hashes.get(dataset)
            if (
                expected_selection_hash is None
                or manifest.input_hashes.get("selection_ids")
                != expected_selection_hash
            ):
                raise ValueError(
                    f"{label} artifact is not bound to the supplied canonical selection: "
                    f"{path}"
                )
        if label == "QA-score":
            source_digest = str(
                (manifest.metadata or {}).get("generation_source_sha256", "")
            )
            if (
                len(source_digest) != 64
                or manifest.input_hashes.get("generation_source") != source_digest
            ):
                raise ValueError(
                    "QA-score manifest lacks a self-consistent canonical generation-source "
                    "hash; rerun evaluate_predictions.py"
                )
        if (
            label == "usage"
            and manifest.stage == "run_baselines_usage_ledger"
            and (manifest.metadata or {}).get(
                "artifact_backed_methods_requiring_composition"
            )
        ):
            raise ValueError(
                "Artifact-backed GCRO-family replay usage is a partial selection component; "
                "pass its compose_usage_ledger output to accuracy-cost reporting"
            )
        if label == "usage" and manifest.stage == "run_baselines_usage_ledger":
            if (manifest.metadata or {}).get("complete_system_cost_ledger") is not True:
                raise ValueError(
                    "Baseline usage is not marked as a complete system-cost ledger"
                )
            source_digest = manifest.input_hashes.get("baseline_results", "")
            if (
                len(source_digest) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in source_digest
                )
                or manifest.input_hashes.get("generation_source") != source_digest
            ):
                raise ValueError(
                    "Baseline usage manifest lacks a direct baseline_results hash; rerun the "
                    "baseline before formal accuracy-cost reporting"
                )
        if label == "usage" and manifest.stage == "compose_usage_ledger":
            source_digest = str(
                (manifest.metadata or {}).get("result_artifact_sha256", "")
            )
            if (
                len(source_digest) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in source_digest
                )
                or manifest.input_hashes.get("question_results") != source_digest
                or manifest.input_hashes.get("generation_source") != source_digest
            ):
                raise ValueError(
                    "Composed usage manifest lacks a self-consistent result artifact hash"
                )
        if label == "usage":
            if source_digest is None:
                raise ValueError(f"Unsupported usage artifact stage: {manifest.stage}")
            if any(
                _row_field(row, "generation_source_sha256") != source_digest
                for row in artifact_rows
            ):
                raise ValueError(
                    "Usage rows disagree with their manifest generation-source hash"
                )
            validate_usage_ledger_provenance(
                artifact_rows,
                stage=manifest.stage,
                metadata=manifest.metadata or {},
            )
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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
        help="diagnostic uses one dataset; formal choices require their complete matrix grid.",
    )
    parser.add_argument("--selection-ids", type=Path, action="append", required=True)
    parser.add_argument("--qa-scores", type=Path, action="append", required=True)
    parser.add_argument("--usage", type=Path, action="append", required=True)
    parser.add_argument(
        "--cost-metric",
        action="append",
        choices=available_accuracy_cost_metrics(),
        dest="cost_metrics",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ensure_distinct_output_paths(
        (args.output,),
        (
            args.config,
            args.matrix_config,
            *args.selection_ids,
            *args.qa_scores,
            *args.usage,
        ),
    )

    config = ExperimentConfig.from_files(args.config, args.matrix_config)
    grid = None
    grid_report: dict[str, object] | None = None
    if args.comparison_family == "diagnostic":
        if len(args.selection_ids) != 1:
            raise ValueError("Diagnostic accuracy-cost mode requires one --selection-ids")
        diagnostic_selection = load_id_selection(args.selection_ids[0])
        if diagnostic_selection.root_split != "test":
            raise ValueError("Accuracy-cost reporting must use a published test selection")
        selections = {diagnostic_selection.dataset: diagnostic_selection}
    else:
        grid = formal_cost_grid(config, args.comparison_family)
        selections = load_formal_cost_selections(
            args.selection_ids,
            grid=grid,
            config=config,
        )
    selection_file_hashes = {
        load_id_selection(path).dataset: file_sha256(path)
        for path in args.selection_ids
    }
    qa_paths = _validated_paths(
        args.qa_scores,
        label="QA-score",
        expected_stages={"evaluate_predictions_question_scores"},
        selection_file_hashes=selection_file_hashes,
    )
    usage_paths = _validated_paths(
        args.usage,
        label="usage",
        expected_stages={"compose_usage_ledger", "run_baselines_usage_ledger"},
        selection_file_hashes=selection_file_hashes,
    )
    input_hashes = {
        "config": file_sha256(args.config),
        "matrix_config": file_sha256(args.matrix_config),
    }
    input_hashes.update(
        {
            f"published_test_selection:{index}": file_sha256(path)
            for index, path in enumerate(args.selection_ids)
        }
    )
    input_hashes.update(
        {
            f"qa_scores:{index}": validate_artifact(path).output_sha256
            for index, path in enumerate(qa_paths)
        }
    )
    input_hashes.update(
        {
            f"qa_scores_manifest:{index}": file_sha256(
                path.with_suffix(path.suffix + ".manifest.json")
            )
            for index, path in enumerate(qa_paths)
        }
    )
    input_hashes.update(
        {
            f"usage:{index}": validate_artifact(path).output_sha256
            for index, path in enumerate(usage_paths)
        }
    )
    input_hashes.update(
        {
            f"usage_manifest:{index}": file_sha256(
                path.with_suffix(path.suffix + ".manifest.json")
            )
            for index, path in enumerate(usage_paths)
        }
    )
    qa_rows = _reject_context_overlap(qa_paths, label="QA-score")
    usage_rows = _reject_context_overlap(usage_paths, label="usage")
    shared_usage_rows = [row for row in usage_rows if is_shared_kg_row(row)]
    system_usage_rows = [row for row in usage_rows if not is_shared_kg_row(row)]
    generation_source_by_context = _validate_generation_lineage(
        qa_rows,
        system_usage_rows,
    )
    if grid is not None:
        validate_formal_cost_grid(
            qa_rows,
            grid=grid,
            selections=selections,
            row_kind="qa",
        )
        grid_report = validate_formal_cost_grid(
            usage_rows,
            grid=grid,
            selections=selections,
            row_kind="usage",
        )
    else:
        only_selection = next(iter(selections.values()))
        if any(
            str(row.get("dataset", "")) != only_selection.dataset for row in qa_rows
        ):
            raise ValueError("QA-score artifacts do not all match the selection dataset")
        if any(
            str(row.get("dataset", "")) != only_selection.dataset
            for row in usage_rows
        ):
            raise ValueError("Usage artifacts do not all match the selection dataset")
    cost_metrics = args.cost_metrics or ["requests_per_question"]
    if len(cost_metrics) != len(set(cost_metrics)):
        raise ValueError("--cost-metric values must be unique")
    rows: list[dict[str, object]] = []
    for dataset, selection in sorted(selections.items()):
        dataset_qa_rows = [
            row for row in qa_rows if str(_row_field(row, "dataset") or "") == dataset
        ]
        dataset_usage_rows = [
            row
            for row in system_usage_rows
            if str(_row_field(row, "dataset") or "") == dataset
        ]
        rows.extend(
            build_accuracy_cost_tidy_rows(
                dataset_qa_rows,
                dataset_usage_rows,
                expected_question_ids=selection.question_ids,
                selection_name=selection.name,
                cost_metrics=cost_metrics,
                resamples=int(config.require("statistics.clustered_bootstrap_resamples")),
                confidence_level=float(config.require("statistics.confidence_level")),
                seed=int(config.require("seed")),
            )
        )
    for row in rows:
        context = (
            str(row["method"]),
            str(row["dataset"]),
            str(row["model_id"]),
            str(row["retriever"]),
            str(row["replicate_id"]),
        )
        row["generation_source_sha256"] = generation_source_by_context[context]
    current_input_hashes = {
        "config": file_sha256(args.config),
        "matrix_config": file_sha256(args.matrix_config),
    }
    current_input_hashes.update(
        {
            f"published_test_selection:{index}": file_sha256(path)
            for index, path in enumerate(args.selection_ids)
        }
    )
    current_input_hashes.update(
        {f"qa_scores:{index}": file_sha256(path) for index, path in enumerate(qa_paths)}
    )
    current_input_hashes.update(
        {f"usage:{index}": file_sha256(path) for index, path in enumerate(usage_paths)}
    )
    current_input_hashes.update(
        {
            f"qa_scores_manifest:{index}": file_sha256(
                path.with_suffix(path.suffix + ".manifest.json")
            )
            for index, path in enumerate(qa_paths)
        }
    )
    current_input_hashes.update(
        {
            f"usage_manifest:{index}": file_sha256(
                path.with_suffix(path.suffix + ".manifest.json")
            )
            for index, path in enumerate(usage_paths)
        }
    )
    if current_input_hashes != input_hashes:
        raise ValueError("Accuracy-cost source artifacts changed during aggregation")
    manifest = write_artifact(
        args.output,
        rows,
        stage="build_accuracy_cost_tidy",
        config={
            "config_hash": config.hash,
            "comparison_family": args.comparison_family,
            "formal_grid": grid_report,
            "datasets": sorted(selections),
            "selection": (
                grid.selection
                if grid is not None
                else next(iter(selections.values())).name
            ),
            "selection_ids_sha256": {
                dataset: stable_hash(selection.question_ids)
                for dataset, selection in sorted(selections.items())
            },
            "join_fields": [
                "method",
                "dataset",
                "model_id",
                "retriever",
                "replicate_id",
            ],
            "cost_metrics": cost_metrics,
        },
        input_hashes=input_hashes,
        metadata={
            "comparison_family": args.comparison_family,
            "formal_grid_validated": grid_report is not None,
            "formal_qa_grid_validated": grid is not None,
            "formal_grid": grid_report,
            "question_ids_exactly_aligned_within_every_join_group": True,
            "generation_source_sha256_exactly_aligned_within_every_join_group": True,
            "shared_kg_rows_validated_but_excluded_from_accuracy_join": len(
                shared_usage_rows
            ),
            "cost_source": "raw_question_attributed_usage_ledger",
            "accuracy_ci_unit": "question_id",
        },
    )
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "rows": len(rows),
                "output_sha256": manifest.output_sha256,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
