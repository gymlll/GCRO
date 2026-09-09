#!/usr/bin/env python3
"""Report indexed candidate counts and distinct normalized answers."""

from __future__ import annotations

import argparse
from pathlib import Path

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import IDSelection, load_id_selection
from gcro.evaluation.candidates import summarize_candidate_diversity
from gcro.io import (
    ArtifactManifest,
    ensure_distinct_output_paths,
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_json_artifact,
)

FORMAL_FAMILIES = {
    "gate2": "gate2_graph_contribution",
    "prompt_baselines": "prompt_baselines",
}
FORMAL_CANDIDATE_COUNTS = {
    "cot_rag": 1,
    "self_consistency": 5,
    "tot_5_request": 6,
    "multi_prompt_no_graph": 5,
    "gcro": 5,
}


def _flatten_candidate_rows(
    rows: list[dict[str, object]], method_override: str | None
) -> list[dict[str, object]]:
    flattened: list[dict[str, object]] = []
    for outer in rows:
        row = outer.get("result", outer)
        if not isinstance(row, dict):
            raise ValueError("Candidate container row must be a JSON object")
        prediction = row.get("prediction", {})
        if not isinstance(prediction, dict):
            prediction = {}
        prediction_metadata = prediction.get("metadata", {})
        if not isinstance(prediction_metadata, dict):
            prediction_metadata = {}
        source_method = prediction.get("method") or row.get("method")
        if method_override and source_method and str(source_method) != method_override:
            raise ValueError(
                "--method cannot relabel a candidate artifact that already declares its "
                f"method: source={source_method!r}, requested={method_override!r}"
            )
        nested = row.get("initial_candidates", row.get("candidates"))
        if isinstance(nested, list):
            parent_fields = {
                "question_id": row.get("question_id", outer.get("question_id", "")),
                "method": (method_override or source_method or "gcro"),
                "replicate_id": row.get(
                    "replicate_id", prediction_metadata.get("replicate_id", "deterministic")
                ),
                "generation_seed": row.get(
                    "generation_seed", prediction_metadata.get("generation_seed")
                ),
                "dataset": row.get("dataset", prediction_metadata.get("dataset", "")),
                "model_id": row.get("model_id", prediction.get("model_id", "")),
                "retriever": row.get("retriever", prediction_metadata.get("retriever", "")),
            }
            for candidate in nested:
                if not isinstance(candidate, dict):
                    raise ValueError("Nested candidates must be JSON objects")
                flattened.append({**candidate, **parent_fields})
        else:
            if method_override and outer.get("method") and str(outer["method"]) != method_override:
                raise ValueError(
                    "--method cannot relabel flat candidate rows with an existing method"
                )
            if not method_override and not outer.get("method"):
                raise ValueError(
                    "Flat candidate rows without method require a manifest-derived --method"
                )
            flattened.append({**outer, **({"method": method_override} if method_override else {})})
    return flattened


def _seed_label(value: object) -> str:
    return "deterministic" if value is None or not str(value).strip() else str(value)


def _validate_formal_family(
    *,
    family: str,
    config: ExperimentConfig,
    source_manifests: list[ArtifactManifest],
    selection_path: Path,
    selection: IDSelection,
    model_id: str,
    retriever: str,
    per_question: list[dict[str, object]],
    observed_methods: set[str],
    include_regeneration: bool,
    method_override: str | None,
    gate2_inconclusive_expansion: bool,
) -> None:
    matrix_key = FORMAL_FAMILIES[family]
    matrix = config.require(f"experiment_matrix.{matrix_key}")
    expected_methods = {str(value) for value in matrix["methods"]}
    if not source_manifests:
        raise ValueError("Formal diversity requires at least one candidate artifact")
    source_stages = [manifest.stage for manifest in source_manifests]
    if any(
        manifest.input_hashes.get(
            "id_selection" if manifest.stage == "generate_candidates" else "selection_ids"
        )
        != file_sha256(selection_path)
        for manifest in source_manifests
    ):
        raise ValueError("Every formal diversity source must bind the published ID artifact")
    if family == "gate2" and source_stages != ["run_baselines_candidates"]:
        raise ValueError(
            "Formal gate2 diversity requires one complete run_baselines_candidates artifact"
        )
    if family == "prompt_baselines":
        allowed = {"run_baselines_candidates", "generate_candidates"}
        if not set(source_stages) <= allowed:
            raise ValueError(
                "Formal prompt diversity accepts only baseline candidates and the cached "
                f"GCRO candidate artifact; observed={source_stages}"
            )
        generated = [
            manifest for manifest in source_manifests if manifest.stage == "generate_candidates"
        ]
        if len(source_manifests) > 1 and (
            len(generated) != 1 or (generated[0].metadata or {}).get("candidate_mode") != "graph"
        ):
            raise ValueError(
                "Multi-source prompt diversity requires exactly one cached graph-mode GCRO "
                "candidate artifact"
            )
    if include_regeneration or method_override is not None:
        raise ValueError("Formal diversity forbids regeneration pooling and method relabeling")
    expected_selection = (
        "gate_expanded"
        if family == "gate2" and gate2_inconclusive_expansion
        else str(matrix["selection"])
    )
    if (
        selection.dataset not in {str(value) for value in matrix["datasets"]}
        or selection.name != expected_selection
        or retriever != str(matrix["retriever"])
        or model_id not in {str(value) for value in matrix["backbones"]}
    ):
        raise ValueError(
            f"Diversity context is outside experiment_matrix.{matrix_key}: "
            f"dataset={selection.dataset}, selection={selection.name}, "
            f"model={model_id}, retriever={retriever}"
        )
    expected_root_split = (
        ("gate_dev" if gate2_inconclusive_expansion else "tune")
        if family == "gate2" else "test"
    )
    if selection.root_split != expected_root_split:
        raise ValueError(
            f"Formal {family} diversity requires a {expected_root_split}-rooted selection"
        )
    if gate2_inconclusive_expansion and len(selection.question_ids) != int(
        config.require("splits.subsets.gate_expanded.size")
    ):
        raise ValueError("Gate-2 expansion diversity requires the complete dev-1000 selection")
    if observed_methods != expected_methods:
        raise ValueError(
            f"Formal {family} diversity requires the complete method set; "
            f"expected={sorted(expected_methods)}, observed={sorted(observed_methods)}"
        )

    rows_by_method: dict[str, list[dict[str, object]]] = {}
    for row in per_question:
        rows_by_method.setdefault(str(row["method"]), []).append(row)
    deterministic_seed = str(config.require("seed"))
    stochastic_seed_keys = {
        "self_consistency": "baselines.self_consistency.generation_seeds",
        "tot_5_request": "baselines.tree_of_thoughts.generation_seeds",
    }
    for method in sorted(expected_methods):
        method_rows = rows_by_method[method]
        expected_candidate_count = FORMAL_CANDIDATE_COUNTS.get(method, 5)
        observed_counts = {int(row["candidate_instances"]) for row in method_rows}
        if observed_counts != {expected_candidate_count}:
            raise ValueError(
                f"Formal diversity candidate count drift for {method}: "
                f"expected={expected_candidate_count}, observed={sorted(observed_counts)}"
            )
        observed_replicates = {str(row["replicate_id"]) for row in method_rows}
        observed_seeds = {_seed_label(row.get("generation_seed")) for row in method_rows}
        seed_key = stochastic_seed_keys.get(method)
        if seed_key is None:
            if (
                observed_replicates != {"deterministic"}
                or len(observed_seeds) != 1
                or not observed_seeds <= {"deterministic", deterministic_seed}
            ):
                raise ValueError(
                    f"Deterministic diversity method {method} must have one frozen replicate; "
                    f"replicates={sorted(observed_replicates)}, seeds={sorted(observed_seeds)}"
                )
        else:
            expected_seeds = {str(value) for value in config.require(seed_key)}
            expected_replicates = {f"generation_seed_{seed}" for seed in expected_seeds}
            if observed_replicates != expected_replicates or observed_seeds != expected_seeds:
                raise ValueError(
                    f"Stochastic diversity method {method} must preserve all frozen seeds; "
                    f"replicates={sorted(observed_replicates)}, seeds={sorted(observed_seeds)}"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        action="append",
        required=True,
        help=(
            "Repeat to combine disjoint, already-generated candidate artifacts without "
            "rerunning model-dependent baselines."
        ),
    )
    parser.add_argument(
        "--selection-ids",
        type=Path,
        required=True,
        help="Published ID selection that every method/replicate must match exactly.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--method", default=None, help="method label when Candidate rows do not store one"
    )
    parser.add_argument("--include-regeneration", action="store_true")
    parser.add_argument(
        "--comparison-family",
        choices=("diagnostic", *FORMAL_FAMILIES),
        default="diagnostic",
        help="Lock a formal Gate-2 or prompt-baseline diversity table to the matrix.",
    )
    parser.add_argument(
        "--gate2-inconclusive-expansion",
        action="store_true",
        help="Admit Gate-2 diversity only on its one complete dev-1000 follow-up.",
    )
    args = parser.parse_args()
    if args.gate2_inconclusive_expansion and args.comparison_family != "gate2":
        raise ValueError(
            "--gate2-inconclusive-expansion is valid only with --comparison-family gate2"
        )
    candidate_paths = [path.expanduser().resolve() for path in args.candidates]
    if len(candidate_paths) != len(set(candidate_paths)):
        raise ValueError("The same candidate artifact was supplied more than once")
    ensure_distinct_output_paths(
        (args.output,),
        (*candidate_paths, args.selection_ids, args.config, args.matrix_config),
    )
    config = ExperimentConfig.from_files(args.config, args.matrix_config)
    selection = load_id_selection(args.selection_ids)
    selection_set = set(selection.question_ids)
    source_manifests: list[ArtifactManifest] = []
    resolved_methods: list[str | None] = []
    rows: list[dict[str, object]] = []
    for candidate_path in candidate_paths:
        source_manifest = validate_artifact(candidate_path)
        source_manifests.append(source_manifest)
        source_metadata = source_manifest.metadata or {}
        declared_dataset = source_metadata.get("dataset")
        declared_selection = source_metadata.get("selection")
        declared_question_hash = source_metadata.get("question_ids_hash")
        if declared_dataset is not None and str(declared_dataset) != selection.dataset:
            raise ValueError("Candidate manifest dataset does not match published selection")
        if declared_selection is not None and str(declared_selection) != selection.name:
            raise ValueError("Candidate manifest selection does not match published selection")
        if declared_question_hash is not None and str(declared_question_hash) != stable_hash(
            selection.question_ids
        ):
            raise ValueError("Candidate manifest ordered question-ID hash does not match selection")
        resolved_method = args.method
        if source_manifest.stage == "generate_candidates":
            mode_to_method = {
                "graph": "gcro",
                "graph_no_path": "gcro_no_path_information",
                "no_graph": "multi_prompt_no_graph",
            }
            declared_mode = str(source_metadata.get("candidate_mode", ""))
            expected_method = mode_to_method.get(declared_mode)
            if expected_method is None or (
                args.method is not None and args.method != expected_method
            ):
                raise ValueError(
                    "--method must agree with generate_candidates manifest candidate_mode; "
                    f"mode={declared_mode!r}, expected={expected_method!r}, "
                    f"requested={args.method!r}"
                )
            resolved_method = expected_method
        source_rows = _flatten_candidate_rows(
            list(iter_jsonl(candidate_path)),
            resolved_method,
        )
        for row in source_rows:
            if not row.get("dataset") and declared_dataset is not None:
                row["dataset"] = declared_dataset
            if not row.get("retriever") and source_metadata.get("retriever") is not None:
                row["retriever"] = source_metadata["retriever"]
            if not row.get("model_id") and source_metadata.get("model_id") is not None:
                row["model_id"] = source_metadata["model_id"]
        rows.extend(source_rows)
        resolved_methods.append(resolved_method)
    if not rows:
        raise ValueError("Candidate artifact contains no candidate rows")
    candidate_identities = [
        (
            str(row.get("question_id", "")),
            str(row.get("method", "")),
            str(row.get("replicate_id", "")),
            str(row.get("generation_round", "")),
            str(row.get("candidate_index", "")),
            str(row.get("candidate_id", "")),
        )
        for row in rows
    ]
    if len(candidate_identities) != len(set(candidate_identities)):
        raise ValueError("Candidate sources overlap method/replicate/question candidate identities")
    observed_datasets = {str(row.get("dataset", "")) for row in rows}
    if observed_datasets != {selection.dataset}:
        raise ValueError(
            "Candidate dataset does not match published selection: "
            f"observed={sorted(observed_datasets)}, expected={selection.dataset}"
        )
    result = summarize_candidate_diversity(rows, include_regeneration=args.include_regeneration)
    per_question = result.get("per_question", [])
    identities: dict[tuple[str, str], set[str]] = {}
    for row in per_question:
        key = (str(row["method"]), str(row["replicate_id"]))
        identities.setdefault(key, set()).add(str(row["question_id"]))
    for identity, question_ids in sorted(identities.items()):
        if question_ids != selection_set:
            raise ValueError(
                "Every candidate method/replicate must exactly match the published selection; "
                f"identity={identity}, missing={sorted(selection_set - question_ids)[:5]}, "
                f"extra={sorted(question_ids - selection_set)[:5]}"
            )
    model_ids = sorted({str(row.get("model_id", "")) for row in rows})
    retrievers = sorted({str(row.get("retriever", "")) for row in rows})
    if "" in model_ids or "" in retrievers:
        raise ValueError("Every candidate row requires explicit model_id and retriever provenance")
    if len(model_ids) != 1 or len(retrievers) != 1:
        raise ValueError(
            "One diversity artifact must contain a single model/retriever context; "
            f"models={model_ids}, retrievers={retrievers}"
        )
    by_method = result.get("by_method")
    if not isinstance(by_method, dict):
        raise ValueError("Candidate diversity summary lacks a by_method mapping")
    if args.comparison_family != "diagnostic":
        _validate_formal_family(
            family=args.comparison_family,
            config=config,
            source_manifests=source_manifests,
            selection_path=args.selection_ids,
            selection=selection,
            model_id=model_ids[0],
            retriever=retrievers[0],
            per_question=per_question,
            observed_methods=set(by_method),
            include_regeneration=args.include_regeneration,
            method_override=args.method,
            gate2_inconclusive_expansion=args.gate2_inconclusive_expansion,
        )
    source_stages = [manifest.stage for manifest in source_manifests]
    resolved_method = resolved_methods[0] if len(resolved_methods) == 1 else None
    source_stage = source_stages[0] if len(source_stages) == 1 else "multi_source"
    result.update(
        {
            "dataset": selection.dataset,
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "selection_id_set_sha256": stable_hash(sorted(selection_set)),
            "model_ids": model_ids,
            "retrievers": retrievers,
            "model_id": model_ids[0],
            "retriever": retrievers[0],
            "question_ids_hash": stable_hash(selection.question_ids),
            "source_stage": source_stage,
            "source_stages": source_stages,
            "include_regeneration": args.include_regeneration,
            "method_override": args.method,
            "resolved_method": resolved_method,
            "resolved_methods": resolved_methods,
            "comparison_family": args.comparison_family,
            "gate2_inconclusive_expansion": args.gate2_inconclusive_expansion,
        }
    )
    artifact_config = {
        "method_override": args.method,
        "resolved_method": resolved_method,
        "include_regeneration": args.include_regeneration,
        "selection": selection.name,
        "selection_ids_sha256": stable_hash(selection.question_ids),
        "comparison_family": args.comparison_family,
    }
    if args.gate2_inconclusive_expansion:
        artifact_config["gate2_inconclusive_expansion"] = True
    write_json_artifact(
        args.output,
        result,
        stage="evaluate_candidate_diversity",
        config=artifact_config,
        input_hashes={
            **(
                {"candidates": file_sha256(candidate_paths[0])}
                if len(candidate_paths) == 1
                else {
                    f"candidates:{index}": file_sha256(candidate_path)
                    for index, candidate_path in enumerate(candidate_paths)
                }
            ),
            **{
                f"candidates_manifest:{index}": file_sha256(
                    candidate_path.with_suffix(candidate_path.suffix + ".manifest.json")
                )
                for index, candidate_path in enumerate(candidate_paths)
            },
            "selection_ids": file_sha256(args.selection_ids),
            "config": file_sha256(args.config),
            "matrix_config": file_sha256(args.matrix_config),
        },
        metadata={
            "dataset": selection.dataset,
            "selection": selection.name,
            "selection_id_set_sha256": stable_hash(sorted(selection_set)),
            "model_ids": model_ids,
            "retrievers": retrievers,
            "model_id": model_ids[0],
            "retriever": retrievers[0],
            "question_ids_hash": stable_hash(selection.question_ids),
            "source_stage": source_stage,
            "source_stages": source_stages,
            "include_regeneration": args.include_regeneration,
            "method_override": args.method,
            "resolved_method": resolved_method,
            "resolved_methods": resolved_methods,
            "comparison_family": args.comparison_family,
            "gate2_inconclusive_expansion": args.gate2_inconclusive_expansion,
        },
    )


if __name__ == "__main__":
    main()
