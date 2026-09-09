"""Tune one shared GCRO weight vector on pooled tune candidates only."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

from gcro.config import ExperimentConfig, default_config_path
from gcro.constraints import ConstraintEngine, ConstraintPipeline
from gcro.data import (
    build_split_bundle,
    load_id_selection,
    load_prepared_examples,
    make_loader,
    selection_path,
)
from gcro.evaluation.qa import score_answer
from gcro.experiments.core import (
    ensure_question_alignment,
    load_candidates,
    load_graph_stage_records,
    load_regeneration_candidates,
    load_retrieval_hits,
)
from gcro.io import (
    ArtifactManifest,
    SCHEMA_VERSION,
    file_sha256,
    iter_jsonl,
    read_json,
    stable_hash,
    validate_artifact,
    write_artifact,
    write_json_artifact,
)
from gcro.scoring import FeatureExtractor
from gcro.scoring.tune import TuningCandidate, WeightTuner


FROZEN_DATASETS = ("hotpotqa", "2wikimultihopqa", "musique")
FROZEN_MODELS = ("llama3-8b-instruct", "qwen2.5-7b-instruct")
FROZEN_RETRIEVER = "bm25"
FROZEN_SELECTION = "tune"
FROZEN_TUNE_SIZE = 500
FROZEN_SEED = 42
SELECTION_ALGORITHM = "numpy.default_rng(seed).permutation(source_order_indices)"


def _manifest_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def _require_metadata(
    manifest: ArtifactManifest,
    expected: Mapping[str, object],
    *,
    label: str,
) -> None:
    metadata = manifest.metadata or {}
    mismatches = {
        key: {"observed": metadata.get(key), "expected": value}
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(f"{label} manifest metadata mismatch: {mismatches}")


def _validate_stage_artifact(
    path: Path,
    *,
    label: str,
    stage: str,
    stage_config: Mapping[str, object],
    input_hashes: Mapping[str, str],
    record_count: int,
    metadata: Mapping[str, object],
) -> ArtifactManifest:
    manifest = validate_artifact(path, expected_config=dict(stage_config))
    if manifest.stage != stage:
        raise ValueError(f"Unexpected {label} artifact stage: {manifest.stage!r} != {stage!r}")
    if manifest.input_hashes != dict(input_hashes):
        raise ValueError(
            f"{label} artifact is outside the frozen upstream hash chain: "
            f"{manifest.input_hashes} != {dict(input_hashes)}"
        )
    if manifest.record_count != record_count:
        raise ValueError(
            f"{label} manifest record count mismatch: {manifest.record_count} != {record_count}"
        )
    _require_metadata(manifest, metadata, label=label)
    return manifest


def _frozen_cli_values(
    supplied: list[str] | None,
    expected: tuple[str, ...],
    *,
    label: str,
) -> list[str]:
    if supplied is not None and (
        len(supplied) != len(set(supplied)) or set(supplied) != set(expected)
    ):
        raise ValueError(
            f"Formal scorer tuning requires each frozen {label} exactly once; "
            f"expected={list(expected)}, observed={supplied}"
        )
    # Canonicalize iteration order even if the complete CLI set was supplied in
    # another order.  Pool insertion order can otherwise change deterministic
    # tie-breaking in downstream serialized output.
    return list(expected)


def _validate_frozen_config(config: ExperimentConfig, retriever: str) -> None:
    configured_datasets = tuple(str(value) for value in config.require("datasets"))
    if configured_datasets != FROZEN_DATASETS:
        raise ValueError(
            "Formal scorer tuning requires the frozen ordered dataset family; "
            f"expected={FROZEN_DATASETS}, observed={configured_datasets}"
        )
    if retriever != FROZEN_RETRIEVER:
        raise ValueError(f"Formal scorer tuning requires retriever={FROZEN_RETRIEVER!r}")
    if int(config.require("seed")) != FROZEN_SEED:
        raise ValueError(f"Formal scorer tuning requires seed={FROZEN_SEED}")
    if int(config.require("splits.tune_size")) != FROZEN_TUNE_SIZE:
        raise ValueError(f"Formal scorer tuning requires tune_size={FROZEN_TUNE_SIZE}")
    primary_retrieval = config.require("retrieval.primary")
    if not isinstance(primary_retrieval, dict) or primary_retrieval.get("name") != retriever:
        raise ValueError("Formal scorer tuning requires the frozen primary BM25 configuration")
    if config.require("scoring.tuning_scope") != "global_pooled_tune":
        raise ValueError("Formal scorer tuning requires global_pooled_tune")


def _validate_selection(
    *,
    config: ExperimentConfig,
    artifact_root: Path,
    dataset: str,
) -> tuple[Path, list[str], dict[str, Path]]:
    data_root = artifact_root / "data"
    ids_path = selection_path(data_root, dataset, FROZEN_SELECTION)
    selection = load_id_selection(ids_path)
    if (
        selection.dataset != dataset
        or selection.name != FROZEN_SELECTION
        or selection.parent != "source"
        or selection.root_split != FROZEN_SELECTION
        or len(selection.question_ids) != FROZEN_TUNE_SIZE
    ):
        raise ValueError(
            f"Scorer tuning selection is not the frozen tune-500 root selection: {selection}"
        )

    dataset_config = config.require(f"datasets.{dataset}")
    if not isinstance(dataset_config, dict):
        raise ValueError(f"Dataset configuration is not an object: {dataset}")
    source_path = Path(str(dataset_config["source"])).expanduser().resolve()
    loader = make_loader(str(dataset_config["loader"]), source_path)
    expected_bundle = build_split_bundle(
        dataset=dataset,
        source_path=source_path,
        source_ids=loader.source_ids(),
        seed=FROZEN_SEED,
        tune_size=FROZEN_TUNE_SIZE,
        test_size=int(config.require("splits.test_size")),
        subset_specs=config.require("splits.subsets"),
    )
    expected_selection = expected_bundle.selections[FROZEN_SELECTION]
    if selection.question_ids != expected_selection.question_ids:
        raise ValueError(
            f"Published {dataset}/tune IDs or their order differ from the frozen source permutation"
        )

    raw = read_json(ids_path)
    expected_selection_fields: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "gcro_question_id_selection",
        "dataset": dataset,
        "name": FROZEN_SELECTION,
        "parent": "source",
        "root_split": FROZEN_SELECTION,
        "count": FROZEN_TUNE_SIZE,
        "seed": FROZEN_SEED,
        "selection_algorithm": SELECTION_ALGORITHM,
        "selection_rule": "source_order_permutation_slice",
        "source_permutation_slice": [0, FROZEN_TUNE_SIZE],
        "source_path": str(source_path),
        "source_sha256": expected_bundle.source_sha256,
        "source_count": expected_bundle.source_count,
        "source_ids_sha256": expected_bundle.source_ids_sha256,
        "ids_sha256": stable_hash(selection.question_ids),
        "question_ids": selection.question_ids,
    }
    selection_mismatches = {
        key: {"observed": raw.get(key), "expected": value}
        for key, value in expected_selection_fields.items()
        if raw.get(key) != value
    }
    if selection_mismatches:
        raise ValueError(
            f"Published {dataset}/tune selection metadata mismatch: {selection_mismatches}"
        )

    split_manifest_path = data_root / dataset / "split_manifest.json"
    split_manifest = read_json(split_manifest_path)
    if not isinstance(split_manifest, dict) or not isinstance(
        split_manifest.get("selections"), dict
    ):
        raise ValueError(f"Invalid dataset split manifest: {split_manifest_path}")
    tune_entry = split_manifest["selections"].get(FROZEN_SELECTION, {})
    expected_split_fields: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "gcro_dataset_split_manifest",
        "dataset": dataset,
        "source_path": str(source_path),
        "source_sha256": expected_bundle.source_sha256,
        "source_count": expected_bundle.source_count,
        "source_ids_sha256": expected_bundle.source_ids_sha256,
        "seed": FROZEN_SEED,
        "selection_algorithm": SELECTION_ALGORITHM,
    }
    split_mismatches = {
        key: {"observed": split_manifest.get(key), "expected": value}
        for key, value in expected_split_fields.items()
        if split_manifest.get(key) != value
    }
    expected_tune_entry = {
        "path": str(ids_path.resolve()),
        "count": FROZEN_TUNE_SIZE,
        "parent": "source",
        "root_split": FROZEN_SELECTION,
        "sha256": file_sha256(ids_path),
        "ids_sha256": stable_hash(selection.question_ids),
    }
    if split_mismatches or tune_entry != expected_tune_entry:
        raise ValueError(
            f"Dataset split manifest does not bind the frozen {dataset}/tune selection: "
            f"metadata={split_mismatches}, tune_entry={tune_entry}"
        )
    return (
        ids_path,
        selection.question_ids,
        {
            f"{dataset}:dataset_source": source_path,
            f"{dataset}:id_selection": ids_path,
            f"{dataset}:split_manifest": split_manifest_path,
        },
    )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--dataset", action="append", dest="datasets")
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--retriever", default="bm25")
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument(
        "--regeneration-root",
        type=Path,
        help="Defaults to <artifact_root>/candidates/restricted.",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    config = ExperimentConfig.from_files(args.config)
    artifact_root = (args.artifact_root or Path(config.require("paths.artifact_root"))).resolve()
    _validate_frozen_config(config, args.retriever)
    datasets = _frozen_cli_values(args.datasets, FROZEN_DATASETS, label="datasets")
    models = _frozen_cli_values(args.models, FROZEN_MODELS, label="models")
    selection = FROZEN_SELECTION
    constraint_cfg = config.require("constraints")
    entity_cfg = constraint_cfg["entity_path"]
    engine = ConstraintEngine(
        maximum_path_length=int(entity_cfg["maximum_path_length"]),
        entity_match_threshold=float(entity_cfg["answer_entity_match_threshold"]),
        fail_closed_comparison=bool(constraint_cfg["comparison"]["fail_closed_when_inconclusive"]),
    )
    fallback_cfg = constraint_cfg["fallback"]
    constraint_pipeline = ConstraintPipeline(
        engine,
        maximum_regeneration_rounds=int(fallback_cfg["maximum_regeneration_rounds"]),
        candidates_per_round=int(fallback_cfg["candidates_per_round"]),
    )
    feature_extractor = FeatureExtractor(
        entity_match_threshold=float(entity_cfg["answer_entity_match_threshold"]),
        maximum_path_length=int(entity_cfg["maximum_path_length"]),
    )
    pooled: dict[str, list[TuningCandidate]] = {}
    source_paths: dict[str, Path] = {
        "config": args.config.expanduser().resolve(),
    }
    inputs: dict[str, str] = {"config": file_sha256(source_paths["config"])}
    source_manifest_hashes: dict[str, str] = {}
    question_ids_sha256: dict[str, str] = {}
    selection_domain_counts = {
        "initial_survivor_questions": 0,
        "regeneration_survivor_questions": 0,
        "soft_fallback_questions": 0,
        "soft_only_questions": 0,
    }
    regeneration_root = (
        args.regeneration_root or artifact_root / "candidates" / "restricted"
    ).resolve()
    for dataset in datasets:
        ids_path, frozen_question_ids, selection_sources = _validate_selection(
            config=config,
            artifact_root=artifact_root,
            dataset=dataset,
        )
        ids = load_id_selection(ids_path)
        if ids.question_ids != frozen_question_ids:
            raise ValueError(f"Selection changed while validating {dataset}/tune")
        for label, path in selection_sources.items():
            source_paths[label] = path
            inputs[label] = file_sha256(path)
        question_ids_sha256[dataset] = stable_hash(ids.question_ids)
        prepared_path = artifact_root / "data" / dataset / "prepared" / "tune.jsonl"
        retrieval_path = artifact_root / "retrieval" / args.retriever / dataset / "tune.jsonl"
        graph_path = (
            artifact_root
            / "graphs"
            / str(config.require("kg.cache_namespace"))
            / args.retriever
            / dataset
            / "tune"
            / "records.jsonl"
        )
        selection_payload = read_json(ids_path)
        prepared_input_hashes = {
            "source": str(selection_payload["source_sha256"]),
            "id_selection": file_sha256(ids_path),
        }
        prepared_stage_config = {
            "config_hash": config.hash,
            "dataset": dataset,
            "split": FROZEN_SELECTION,
            "seed": FROZEN_SEED,
            "selection_algorithm": SELECTION_ALGORITHM,
            "router": "gcro.routing.policy.route_constraint_policy(question)",
            "gold_surface_type": "analysis_only_gold_answer_question_heuristic_v1",
        }
        prepared_manifest = _validate_stage_artifact(
            prepared_path,
            label=f"{dataset} prepared tune data",
            stage="prepare_dataset",
            stage_config=prepared_stage_config,
            input_hashes=prepared_input_hashes,
            record_count=FROZEN_TUNE_SIZE,
            metadata={
                "dataset": dataset,
                "split": FROZEN_SELECTION,
                "source_count": int(selection_payload["source_count"]),
                "selected_count": FROZEN_TUNE_SIZE,
                "question_ids_sha256": stable_hash(ids.question_ids),
                "pred_constraint_policy_frozen": True,
                "gold_surface_type_analysis_only": True,
            },
        )
        examples = load_prepared_examples(prepared_path)
        if [example.question_id for example in examples] != ids.question_ids:
            raise ValueError(
                f"Prepared {dataset}/tune rows do not exactly preserve the frozen ID order"
            )
        if any(
            example.dataset != dataset or example.split != FROZEN_SELECTION for example in examples
        ):
            raise ValueError(f"Prepared {dataset}/tune row context is inconsistent")

        hits = load_retrieval_hits(retrieval_path)
        if set(hits) != set(ids.question_ids):
            raise ValueError(f"Retrieval IDs do not exactly cover frozen {dataset}/tune IDs")
        retrieval_question_order: list[str] = []
        for row in iter_jsonl(retrieval_path):
            question_id = str(row.get("question_id", ""))
            if not retrieval_question_order or retrieval_question_order[-1] != question_id:
                retrieval_question_order.append(question_id)
        if retrieval_question_order != ids.question_ids:
            raise ValueError(f"Retrieval {dataset}/tune rows do not preserve frozen question order")
        retrieval_input_hashes = {
            "prepared_examples": file_sha256(prepared_path),
            "id_selection": file_sha256(ids_path),
        }
        retriever_config = config.require("retrieval.primary")
        retrieval_stage_config = {
            "config_hash": config.hash,
            "retriever": retriever_config,
            "dataset": dataset,
            "selection": FROZEN_SELECTION,
        }
        retrieval_record_count = sum(len(rows) for rows in hits.values())
        retrieval_manifest = _validate_stage_artifact(
            retrieval_path,
            label=f"{dataset} BM25 tune retrieval",
            stage="retrieval_bm25",
            stage_config=retrieval_stage_config,
            input_hashes=retrieval_input_hashes,
            record_count=retrieval_record_count,
            metadata={
                "retriever": FROZEN_RETRIEVER,
                "selection": FROZEN_SELECTION,
                "question_count": FROZEN_TUNE_SIZE,
                "question_ids_hash": stable_hash(ids.question_ids),
                "hit_count": retrieval_record_count,
                "scope": "per_question_distractor_pool",
            },
        )

        graph_records = load_graph_stage_records(graph_path)
        graph_question_order = [str(row.get("question_id", "")) for row in iter_jsonl(graph_path)]
        if graph_question_order != ids.question_ids:
            raise ValueError(f"Graph {dataset}/tune rows do not preserve frozen question order")
        graph_input_hashes = {
            "prepared": file_sha256(prepared_path),
            "id_selection": file_sha256(ids_path),
            "retrieval": file_sha256(retrieval_path),
        }
        graph_stage_config = {
            "config_hash": config.hash,
            "dataset": dataset,
            "selection": FROZEN_SELECTION,
            "retriever": FROZEN_RETRIEVER,
            "kg": config.require("kg"),
            "query_graph": config.require("query_graph"),
            "input_hashes": graph_input_hashes,
        }
        graph_manifest = _validate_stage_artifact(
            graph_path,
            label=f"{dataset} fixed-extractor tune graph",
            stage="extract_kg",
            stage_config=graph_stage_config,
            input_hashes=graph_input_hashes,
            record_count=FROZEN_TUNE_SIZE,
            metadata={
                "extractor_shared_across_backbones": True,
                "question_count": FROZEN_TUNE_SIZE,
                "question_ids_hash": stable_hash(ids.question_ids),
                "checkpointed": True,
            },
        )
        expected_ids = set(ids.question_ids)
        ensure_question_alignment(
            examples,
            hits,
            graph_records,
            expected_retriever=FROZEN_RETRIEVER,
        )
        extractor_model = str(config.require("kg.extractor_model"))
        if any(
            record.graph.extractor_id != extractor_model
            or record.analysis.model_id != extractor_model
            for record in graph_records.values()
        ):
            raise ValueError(f"Graph {dataset}/tune rows do not use the frozen fixed extractor")

        for label, path, manifest in (
            (f"{dataset}:prepared", prepared_path, prepared_manifest),
            (f"{dataset}:retrieval", retrieval_path, retrieval_manifest),
            (f"{dataset}:graphs", graph_path, graph_manifest),
        ):
            source_paths[label] = path
            inputs[label] = manifest.output_sha256
            manifest_path = _manifest_path(path)
            source_paths[f"{label}:manifest"] = manifest_path
            source_manifest_hashes[label] = file_sha256(manifest_path)

        for model in models:
            candidate_path = (
                artifact_root
                / "candidates"
                / "graph"
                / model
                / args.retriever
                / dataset
                / selection
                / "candidates.jsonl"
            )
            candidates = load_candidates(candidate_path)
            regeneration_path = (
                regeneration_root
                / "standard"
                / "graph"
                / model
                / args.retriever
                / dataset
                / selection
                / "records.jsonl"
            )
            regeneration_candidates = load_regeneration_candidates(regeneration_path)
            if set(candidates) != expected_ids or set(regeneration_candidates) != expected_ids:
                raise ValueError(
                    "Tune candidate artifacts do not exactly match prepared IDs for "
                    f"{dataset}/{model}"
                )
            ensure_question_alignment(
                examples,
                hits,
                graph_records,
                candidates,
                expected_retriever=FROZEN_RETRIEVER,
            )
            candidate_order = [
                (str(row.get("question_id", "")), int(row.get("candidate_index", -1)))
                for row in iter_jsonl(candidate_path)
            ]
            expected_candidate_order = [
                (question_id, candidate_index)
                for question_id in ids.question_ids
                for candidate_index in range(5)
            ]
            if candidate_order != expected_candidate_order:
                raise ValueError(
                    f"Graph-candidate {dataset}/{model}/tune rows do not preserve frozen identity order"
                )
            if any(
                candidate.model_id != model or candidate.generation_round != 0
                for question_candidates in candidates.values()
                for candidate in question_candidates
            ):
                raise ValueError(
                    f"Graph-candidate {dataset}/{model}/tune rows mix model or generation rounds"
                )
            candidate_input_hashes = {
                "prepared": file_sha256(prepared_path),
                "id_selection": file_sha256(ids_path),
                "retrieval": file_sha256(retrieval_path),
                "graphs": file_sha256(graph_path),
            }
            candidate_stage_config = {
                "config_hash": config.hash,
                "dataset": dataset,
                "selection": FROZEN_SELECTION,
                "retriever": FROZEN_RETRIEVER,
                "model": model,
                "mode": "graph",
                "generation": config.require("generation"),
                "input_hashes": candidate_input_hashes,
            }
            candidate_manifest = _validate_stage_artifact(
                candidate_path,
                label=f"{dataset}/{model} graph candidates",
                stage="generate_candidates",
                stage_config=candidate_stage_config,
                input_hashes=candidate_input_hashes,
                record_count=FROZEN_TUNE_SIZE * 5,
                metadata={
                    "instances_per_question": 5,
                    "indexed_multiset": True,
                    "dataset": dataset,
                    "selection": FROZEN_SELECTION,
                    "retriever": FROZEN_RETRIEVER,
                    "model_id": model,
                    "candidate_mode": "graph",
                    "question_ids_hash": stable_hash(ids.question_ids),
                },
            )

            regeneration_order = [
                str(row.get("question_id", "")) for row in iter_jsonl(regeneration_path)
            ]
            if regeneration_order != ids.question_ids:
                raise ValueError(
                    f"Regeneration {dataset}/{model}/tune rows do not preserve frozen question order"
                )
            if any(
                candidate.model_id != model
                for question_candidates in regeneration_candidates.values()
                for candidate in question_candidates
            ):
                raise ValueError(
                    f"Regeneration {dataset}/{model}/tune rows mix reasoning backbones"
                )
            regeneration_input_hashes = {
                "prepared": file_sha256(prepared_path),
                "id_selection": file_sha256(ids_path),
                "retrieval": file_sha256(retrieval_path),
                "graphs": file_sha256(graph_path),
                "initial_candidates": file_sha256(candidate_path),
            }
            regeneration_stage_config = {
                "config_hash": config.hash,
                "dataset": dataset,
                "selection": FROZEN_SELECTION,
                "retriever": FROZEN_RETRIEVER,
                "model": model,
                "candidate_mode": "graph",
                "policy_mode": "standard",
                "constraints": constraint_cfg,
                "input_hashes": regeneration_input_hashes,
            }
            regeneration_manifest = _validate_stage_artifact(
                regeneration_path,
                label=f"{dataset}/{model} restricted regeneration",
                stage="generate_restricted_regeneration_candidates",
                stage_config=regeneration_stage_config,
                input_hashes=regeneration_input_hashes,
                record_count=FROZEN_TUNE_SIZE,
                metadata={
                    "conditional_generation_only": True,
                    "scores_or_gold_used": False,
                    "empty_rows_preserved": True,
                    "question_count": FROZEN_TUNE_SIZE,
                    "question_ids_hash": stable_hash(ids.question_ids),
                    "checkpointed": True,
                },
            )
            for label, path, manifest in (
                (f"{dataset}:{model}:candidates", candidate_path, candidate_manifest),
                (
                    f"{dataset}:{model}:regeneration_candidates",
                    regeneration_path,
                    regeneration_manifest,
                ),
            ):
                source_paths[label] = path
                inputs[label] = manifest.output_sha256
                manifest_path = _manifest_path(path)
                source_paths[f"{label}:manifest"] = manifest_path
                source_manifest_hashes[label] = file_sha256(manifest_path)

            for example in examples:
                record = graph_records[example.question_id]
                cached = regeneration_candidates[example.question_id]
                cursor = 0

                def regenerate(
                    index: int,
                    round_number: int,
                    *,
                    cached_candidates=cached,
                    question_id: str = example.question_id,
                ):
                    nonlocal cursor
                    if cursor >= len(cached_candidates):
                        raise ValueError(
                            "Restricted-regeneration cache is incomplete for tune question "
                            f"{question_id}"
                        )
                    candidate = cached_candidates[cursor]
                    cursor += 1
                    if (
                        candidate.candidate_index != index
                        or candidate.generation_round != round_number
                    ):
                        raise ValueError(
                            f"Restricted-regeneration cache identity mismatch for {question_id}"
                        )
                    return candidate

                constraint_run = constraint_pipeline.apply(
                    candidates[example.question_id],
                    policy=example.pred_constraint_policy,
                    graph=record.graph,
                    query_graph=record.query_graph,
                    analysis=record.analysis,
                    regenerate=regenerate,
                )
                if cursor != len(cached):
                    raise ValueError(
                        "Restricted-regeneration cache contains unused candidates for "
                        f"{example.question_id}: consumed={cursor}, provided={len(cached)}"
                    )
                if example.pred_constraint_policy == "soft_only":
                    selection_domain_counts["soft_only_questions"] += 1
                elif constraint_run.fallback_used:
                    selection_domain_counts["soft_fallback_questions"] += 1
                elif constraint_run.regeneration_used:
                    selection_domain_counts["regeneration_survivor_questions"] += 1
                else:
                    selection_domain_counts["initial_survivor_questions"] += 1
                decisions = {
                    decision.candidate_index: decision for decision in constraint_run.all_decisions
                }
                rows: list[TuningCandidate] = []
                for candidate in constraint_run.selection_candidates:
                    decision = decisions[candidate.candidate_index]
                    features = feature_extractor.extract(
                        candidate,
                        decision,
                        hits[example.question_id],
                        record.graph,
                        record.query_graph,
                    )
                    answer_score = score_answer(candidate.answer, example.answers)
                    rows.append(
                        TuningCandidate(
                            candidate,
                            features,
                            bool(answer_score.exact_match),
                            answer_score.token_f1,
                        )
                    )
                pooled[f"{dataset}|{model}|{example.question_id}"] = rows

    expected_question_groups = len(FROZEN_DATASETS) * len(FROZEN_MODELS) * FROZEN_TUNE_SIZE
    if len(pooled) != expected_question_groups:
        raise ValueError(
            f"Formal scorer-tuning pool is incomplete: {len(pooled)} != {expected_question_groups}"
        )
    if sum(selection_domain_counts.values()) != expected_question_groups:
        raise ValueError("Scorer-tuning selection-domain accounting is incomplete")

    source_provenance_inputs = {
        **inputs,
        **{f"{label}:manifest": digest for label, digest in source_manifest_hashes.items()},
    }
    if set(source_provenance_inputs) != set(source_paths):
        raise RuntimeError(
            "Internal scorer-tuning provenance registry is incomplete: "
            f"hashes_only={sorted(set(source_provenance_inputs) - set(source_paths))}, "
            f"paths_only={sorted(set(source_paths) - set(source_provenance_inputs))}"
        )

    tuning_cfg = config.require("scoring.tuning")
    result = WeightTuner(
        grid_step=float(tuning_cfg["grid_step"]),
        aggregation_rule=str(config.require("scoring.aggregation.rule")),
        tuning_scope=str(config.require("scoring.tuning_scope")),
    ).tune(pooled)
    output = (
        args.output or artifact_root / "scoring" / "global_pooled_tune" / "weights.json"
    ).resolve()
    trials_path = output.with_name("weight_trials.jsonl")
    output_targets = {
        output,
        _manifest_path(output),
        trials_path,
        _manifest_path(trials_path),
    }
    if len(output_targets) != 4 or output_targets & {
        path.resolve() for path in source_paths.values()
    }:
        raise ValueError("Scorer-tuning outputs must be distinct from every source artifact")
    output.parent.mkdir(parents=True, exist_ok=True)
    current_source_hashes = {label: file_sha256(path) for label, path in source_paths.items()}
    if current_source_hashes != source_provenance_inputs:
        raise ValueError("A scorer-tuning source artifact changed during pooled tuning")

    frozen_context = {
        "provenance_protocol": "global_pooled_tune_manifest_chain_v2",
        "config_hash": config.hash,
        "datasets": list(FROZEN_DATASETS),
        "models": list(FROZEN_MODELS),
        "retriever": FROZEN_RETRIEVER,
        "retriever_config": config.require("retrieval.primary"),
        "selection": FROZEN_SELECTION,
        "root_split": FROZEN_SELECTION,
        "questions_per_dataset": FROZEN_TUNE_SIZE,
        "question_groups": expected_question_groups,
        "seed": FROZEN_SEED,
        "candidate_mode": "graph",
        "regeneration_policy_mode": "standard",
        "tuning_scope": "global_pooled_tune",
        "question_ids_sha256": question_ids_sha256,
        "test_data_used": False,
    }
    tuning_artifact_config = {
        "config_hash": config.hash,
        "tuning": tuning_cfg,
        "frozen_context": frozen_context,
    }
    trials_manifest = write_artifact(
        trials_path,
        result.trials,
        stage="scorer_weight_tuning",
        config={**tuning_artifact_config, "artifact": "weight_trials"},
        input_hashes=source_provenance_inputs,
        metadata={
            "held_out_test_used": False,
            "tuning_scope": result.weights.tuning_scope,
            "matches_formal_gcro_selection_domain": True,
            "frozen_context": frozen_context,
            "source_manifest_hashes": source_manifest_hashes,
            "source_manifest_hashes_recorded": True,
        },
    )
    if trials_manifest.record_count != result.evaluated_weight_vectors:
        raise RuntimeError("Weight-trial serialization count differs from evaluated_weight_vectors")
    trials_manifest_path = _manifest_path(trials_path)
    weights_input_hashes = {
        **source_provenance_inputs,
        "weight_trials": trials_manifest.output_sha256,
        "weight_trials_manifest": file_sha256(trials_manifest_path),
    }
    payload = {
        "weights": asdict(result.weights),
        "tune_exact_match": result.exact_match,
        "tune_token_f1": result.token_f1,
        "evaluated_weight_vectors": result.evaluated_weight_vectors,
        "datasets": datasets,
        "models": models,
        "retriever": args.retriever,
        "selection": "tune",
        "question_groups": len(pooled),
        "candidate_instances": sum(len(rows) for rows in pooled.values()),
        "selection_domain": (
            "post-hard-filter; restricted-regeneration survivors; or explicit soft fallback"
        ),
        "selection_domain_counts": selection_domain_counts,
        "test_data_used": False,
        "config_hash": config.hash,
        "input_hashes": inputs,
        "source_manifest_hashes": source_manifest_hashes,
        "frozen_context": frozen_context,
        "weight_trials_sha256": trials_manifest.output_sha256,
        "weight_trials_manifest_sha256": file_sha256(trials_manifest_path),
    }
    weights_manifest = write_json_artifact(
        output,
        payload,
        stage="scorer_weights",
        config={**tuning_artifact_config, "artifact": "scorer_weights"},
        input_hashes=weights_input_hashes,
        metadata={
            "held_out_test_used": False,
            "tuning_scope": result.weights.tuning_scope,
            "matches_formal_gcro_selection_domain": True,
            "frozen_context": frozen_context,
            "source_manifest_hashes": source_manifest_hashes,
            "source_manifest_hashes_recorded": True,
            "weight_trials_sha256": trials_manifest.output_sha256,
            "weight_trials_manifest_sha256": file_sha256(trials_manifest_path),
        },
    )
    print(
        json.dumps(
            {
                "weights_path": str(output),
                "weights_sha256": weights_manifest.output_sha256,
                "weights_manifest": str(_manifest_path(output)),
                "trials_path": str(trials_path),
                "trials_sha256": trials_manifest.output_sha256,
                **payload,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
