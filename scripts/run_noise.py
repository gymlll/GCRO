"""Run full-pipeline edge-deletion and spurious-edge GCRO stress tests."""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from gcro.concurrency import (
    ordered_parallel_map,
    positive_worker_count,
    question_parallelism_metadata,
)
from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection, load_prepared_examples, selection_path
from gcro.experiments.core import (
    ensure_question_alignment,
    generate_graph_candidates,
    load_graph_stage_records,
    load_retrieval_hits,
    load_scorer_weights,
    make_gcro_pipeline,
)
from gcro.io import (
    file_sha256,
    iter_jsonl,
    read_json,
    stable_hash,
    validate_artifact,
    write_artifact,
)
from gcro.kg.noise import delete_edges, inject_spurious_edges
from gcro.kg.query_graph import QueryGraphBuilder
from gcro.models.metering import (
    MeteredGateway,
    UsageCollector,
    contextualize_usage,
    wall_clock_usage_marker,
)
from gcro.models.user_adapter import UserModelAdapter
from gcro.store import QuestionArtifactStore

FROZEN_TUNING_DATASETS = ("hotpotqa", "2wikimultihopqa", "musique")
FROZEN_TUNING_MODELS = ("llama3-8b-instruct", "qwen2.5-7b-instruct")
FROZEN_TUNING_RETRIEVER = "bm25"
FROZEN_TUNING_SELECTION = "tune"
FROZEN_TUNING_SIZE = 500
FROZEN_TUNING_SEED = 42


def _manifest_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def _global_operation_allocations(
    clean_records: Mapping[str, object],
    rates: list[float],
    *,
    base_seed: int,
    kind: str,
) -> tuple[dict[float, dict[str, int]], int, dict[float, int], str]:
    """Allocate rounded noise totals globally, with nested question-level prefixes."""

    original_counts = {
        question_id: len(record.graph.triples)  # type: ignore[attr-defined]
        for question_id, record in clean_records.items()
    }
    total_original = sum(original_counts.values())
    targets = {rate: round(total_original * rate) for rate in rates}
    slots: list[tuple[str, int]] = []
    for question_id, count in sorted(original_counts.items()):
        record = clean_records[question_id]
        if kind == "injection":
            graph = record.graph  # type: ignore[attr-defined]
            entity_ids = {entity.entity_id for entity in graph.entities}
            relations = {triple.relation for triple in graph.triples}
            if len(entity_ids) < 2 or not relations:
                continue
            existing = {
                (triple.head_id, triple.relation, triple.tail_id)
                for triple in graph.triples
                if triple.tail_id in entity_ids
                and triple.head_id in entity_ids
                and triple.head_id != triple.tail_id
                and triple.relation in relations
            }
            capacity = len(entity_ids) * (len(entity_ids) - 1) * len(relations) - len(
                existing
            )
            count = min(count, capacity)
        slots.extend((question_id, index) for index in range(count))
    maximum_target = max(targets.values(), default=0)
    if maximum_target > len(slots):
        raise ValueError(
            f"The frozen {kind} grid requests {maximum_target} global operations but only "
            f"{len(slots)} eligible edge slots exist"
        )
    ordered_slots = sorted(
        slots,
        key=lambda item: stable_hash([base_seed, kind, item[0], item[1]]),
    )
    allocations: dict[float, dict[str, int]] = {}
    for rate in rates:
        selected = Counter(question_id for question_id, _ in ordered_slots[: targets[rate]])
        allocations[rate] = {
            question_id: int(selected.get(question_id, 0))
            for question_id in original_counts
        }
    return allocations, total_original, targets, stable_hash(ordered_slots)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--selection", default="test")
    parser.add_argument("--retriever", default="bm25")
    parser.add_argument("--model", required=True)
    parser.add_argument("--kind", choices=("deletion", "injection"), required=True)
    parser.add_argument("--rate", type=float, action="append", dest="rates")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--workers",
        type=positive_worker_count,
        default=1,
        help=(
            "Concurrent question workers within each frozen noise rate (default: 1). "
            "This scheduling-only option does not change scientific artifact identity."
        ),
    )
    return parser.parse_args()


def _require_metadata(
    metadata: Mapping[str, object] | None,
    expected: Mapping[str, object],
    *,
    label: str,
) -> None:
    observed = metadata or {}
    mismatches = {
        key: {"observed": observed.get(key), "expected": value}
        for key, value in expected.items()
        if observed.get(key) != value
    }
    if mismatches:
        raise ValueError(f"{label} manifest metadata mismatch: {mismatches}")


def _frozen_retriever_config(
    config: ExperimentConfig, retriever: str
) -> dict[str, object]:
    for key in ("retrieval.primary", "retrieval.robustness"):
        raw = config.require(key)
        if isinstance(raw, dict) and str(raw.get("name", "")) == retriever:
            return dict(raw)
    raise ValueError(f"Retriever {retriever!r} is not a frozen retrieval condition")


def _validate_tuned_weights(
    path: Path,
    *,
    artifact_root: Path,
    config: ExperimentConfig,
    retriever: str,
) -> dict[str, str]:
    raw = read_json(path)
    if not isinstance(raw, dict) or not isinstance(raw.get("weights"), dict):
        raise ValueError("Noise experiment requires a complete scorer-weight JSON artifact")
    datasets = list(FROZEN_TUNING_DATASETS)
    models = list(FROZEN_TUNING_MODELS)
    if tuple(str(value) for value in config.require("datasets")) != FROZEN_TUNING_DATASETS:
        raise ValueError("Noise experiment requires the frozen scorer-tuning dataset family")
    if retriever != FROZEN_TUNING_RETRIEVER:
        raise ValueError("Noise experiment requires BM25-pooled scorer weights")
    if (
        int(config.require("seed")) != FROZEN_TUNING_SEED
        or int(config.require("splits.tune_size")) != FROZEN_TUNING_SIZE
    ):
        raise ValueError("Noise experiment scorer weights require frozen seed-42 tune-500")
    if len(config.sources) != 1:
        raise ValueError("Noise scorer-weight validation requires one frozen config source")
    weights = raw["weights"]
    expected_context = {
        "datasets": datasets,
        "models": models,
        "retriever": retriever,
        "selection": FROZEN_TUNING_SELECTION,
        "test_data_used": False,
        "config_hash": config.hash,
        "question_groups": len(datasets)
        * len(models)
        * FROZEN_TUNING_SIZE,
    }
    mismatches = {
        key: {"observed": raw.get(key), "expected": value}
        for key, value in expected_context.items()
        if raw.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Scorer-weight frozen context mismatch: {mismatches}")
    if weights.get("tuning_scope") != config.require("scoring.tuning_scope"):
        raise ValueError("Scorer weights do not use the frozen global pooled tuning scope")

    expected_inputs: dict[str, str] = {
        "config": file_sha256(config.sources[0]),
    }
    expected_source_manifest_hashes: dict[str, str] = {}
    expected_question_ids_sha256: dict[str, str] = {}
    for dataset in datasets:
        data_root = artifact_root / "data"
        tune_ids = selection_path(data_root, dataset, "tune")
        split_manifest = data_root / dataset / "split_manifest.json"
        prepared = data_root / dataset / "prepared" / "tune.jsonl"
        retrieval = artifact_root / "retrieval" / retriever / dataset / "tune.jsonl"
        graphs = (
            artifact_root
            / "graphs"
            / str(config.require("kg.cache_namespace"))
            / retriever
            / dataset
            / "tune"
            / "records.jsonl"
        )
        selection = load_id_selection(tune_ids)
        if (
            selection.dataset != dataset
            or selection.name != FROZEN_TUNING_SELECTION
            or selection.parent != "source"
            or selection.root_split != FROZEN_TUNING_SELECTION
            or len(selection.question_ids) != FROZEN_TUNING_SIZE
        ):
            raise ValueError(
                f"Weight-tuning selection is not frozen {dataset}/tune-500"
            )
        expected_question_ids_sha256[dataset] = stable_hash(selection.question_ids)
        dataset_source = Path(
            str(config.require(f"datasets.{dataset}.source"))
        ).expanduser().resolve()
        for label, source in {
            f"{dataset}:dataset_source": dataset_source,
            f"{dataset}:split_manifest": split_manifest,
            f"{dataset}:prepared": prepared,
            f"{dataset}:id_selection": tune_ids,
            f"{dataset}:retrieval": retrieval,
            f"{dataset}:graphs": graphs,
        }.items():
            if not source.is_file():
                raise FileNotFoundError(
                    f"Missing weight-tuning source for provenance check: {source}"
                )
            expected_inputs[label] = file_sha256(source)
        for label, source in {
            f"{dataset}:prepared": prepared,
            f"{dataset}:retrieval": retrieval,
            f"{dataset}:graphs": graphs,
        }.items():
            manifest_path = _manifest_path(source)
            if not manifest_path.is_file():
                raise FileNotFoundError(
                    f"Missing weight-tuning source manifest: {manifest_path}"
                )
            expected_source_manifest_hashes[label] = file_sha256(manifest_path)
        for model in models:
            candidates = (
                artifact_root
                / "candidates"
                / "graph"
                / model
                / retriever
                / dataset
                / "tune"
                / "candidates.jsonl"
            )
            regeneration = (
                artifact_root
                / "candidates"
                / "restricted"
                / "standard"
                / "graph"
                / model
                / retriever
                / dataset
                / "tune"
                / "records.jsonl"
            )
            for label, source in {
                f"{dataset}:{model}:candidates": candidates,
                f"{dataset}:{model}:regeneration_candidates": regeneration,
            }.items():
                if not source.is_file():
                    raise FileNotFoundError(
                        f"Missing weight-tuning source for provenance check: {source}"
                    )
                expected_inputs[label] = file_sha256(source)
                manifest_path = _manifest_path(source)
                if not manifest_path.is_file():
                    raise FileNotFoundError(
                        f"Missing weight-tuning source manifest: {manifest_path}"
                    )
                expected_source_manifest_hashes[label] = file_sha256(manifest_path)
    if raw.get("input_hashes") != expected_inputs:
        raise ValueError("Scorer weights are not linked to the exact current tune artifacts")
    if raw.get("source_manifest_hashes") != expected_source_manifest_hashes:
        raise ValueError("Scorer weights are not linked to exact tune source manifests")

    expected_frozen_context = {
        "provenance_protocol": "global_pooled_tune_manifest_chain_v2",
        "config_hash": config.hash,
        "datasets": datasets,
        "models": models,
        "retriever": FROZEN_TUNING_RETRIEVER,
        "retriever_config": config.require("retrieval.primary"),
        "selection": FROZEN_TUNING_SELECTION,
        "root_split": FROZEN_TUNING_SELECTION,
        "questions_per_dataset": FROZEN_TUNING_SIZE,
        "question_groups": len(datasets) * len(models) * FROZEN_TUNING_SIZE,
        "seed": FROZEN_TUNING_SEED,
        "candidate_mode": "graph",
        "regeneration_policy_mode": "standard",
        "tuning_scope": "global_pooled_tune",
        "question_ids_sha256": expected_question_ids_sha256,
        "test_data_used": False,
    }
    if raw.get("frozen_context") != expected_frozen_context:
        raise ValueError("Scorer weights lack the complete frozen pooled-tune context")

    source_provenance_inputs = {
        **expected_inputs,
        **{
            f"{label}:manifest": digest
            for label, digest in expected_source_manifest_hashes.items()
        },
    }
    tuning_artifact_config = {
        "config_hash": config.hash,
        "tuning": config.require("scoring.tuning"),
        "frozen_context": expected_frozen_context,
    }
    trials_path = path.with_name("weight_trials.jsonl")
    trials_manifest = validate_artifact(
        trials_path,
        expected_config={**tuning_artifact_config, "artifact": "weight_trials"},
    )
    observed_trial_count = sum(1 for _ in iter_jsonl(trials_path))
    if (
        trials_manifest.stage != "scorer_weight_tuning"
        or trials_manifest.record_count <= 0
        or trials_manifest.record_count != observed_trial_count
        or raw.get("evaluated_weight_vectors") != observed_trial_count
        or trials_manifest.input_hashes != source_provenance_inputs
    ):
        raise ValueError("Weight trials do not match the frozen pooled-tune provenance")
    _require_metadata(
        trials_manifest.metadata,
        {
            "held_out_test_used": False,
            "tuning_scope": "global_pooled_tune",
            "matches_formal_gcro_selection_domain": True,
            "frozen_context": expected_frozen_context,
            "source_manifest_hashes": expected_source_manifest_hashes,
            "source_manifest_hashes_recorded": True,
        },
        label="weight trials",
    )
    trials_manifest_path = _manifest_path(trials_path)
    trials_sha256 = trials_manifest.output_sha256
    trials_manifest_sha256 = file_sha256(trials_manifest_path)
    if (
        raw.get("weight_trials_sha256") != trials_sha256
        or raw.get("weight_trials_manifest_sha256") != trials_manifest_sha256
    ):
        raise ValueError("Scorer weights are not bound to their exact weight trials")

    weights_manifest = validate_artifact(
        path,
        expected_config={**tuning_artifact_config, "artifact": "scorer_weights"},
    )
    expected_weights_inputs = {
        **source_provenance_inputs,
        "weight_trials": trials_sha256,
        "weight_trials_manifest": trials_manifest_sha256,
    }
    if (
        weights_manifest.stage != "scorer_weights"
        or weights_manifest.record_count != 1
        or weights_manifest.input_hashes != expected_weights_inputs
    ):
        raise ValueError("Scorer-weight artifact manifest violates the frozen contract")
    _require_metadata(
        weights_manifest.metadata,
        {
            "held_out_test_used": False,
            "tuning_scope": "global_pooled_tune",
            "matches_formal_gcro_selection_domain": True,
            "frozen_context": expected_frozen_context,
            "source_manifest_hashes": expected_source_manifest_hashes,
            "source_manifest_hashes_recorded": True,
            "weight_trials_sha256": trials_sha256,
            "weight_trials_manifest_sha256": trials_manifest_sha256,
        },
        label="scorer weights",
    )
    return {
        "weights": weights_manifest.output_sha256,
        "weights_manifest": file_sha256(_manifest_path(path)),
        "weight_trials": trials_sha256,
        "weight_trials_manifest": trials_manifest_sha256,
    }


def main() -> None:
    args = _arguments()
    config = ExperimentConfig.from_files(args.config)
    artifact_root = (args.artifact_root or Path(config.require("paths.artifact_root"))).resolve()
    output_root = (args.output_root or artifact_root / "noise").resolve()
    ids_path = selection_path(artifact_root / "data", args.dataset, args.selection)
    ids = load_id_selection(ids_path)
    if ids.dataset != args.dataset or ids.name != args.selection:
        raise ValueError("Noise selection identity does not match --dataset/--selection")
    if args.selection != "test" or ids.root_split != "test":
        raise ValueError("The preregistered graph-noise experiment requires the held-out test IDs")
    prepared_path = (
        artifact_root / "data" / args.dataset / "prepared" / f"{ids.root_split}.jsonl"
    )
    retrieval_path = (
        artifact_root
        / "retrieval"
        / args.retriever
        / args.dataset
        / f"{args.selection}.jsonl"
    )
    graph_path = (
        artifact_root / "graphs" / str(config.require("kg.cache_namespace")) / args.retriever
        / args.dataset / args.selection / "records.jsonl"
    )
    weights_path = (
        args.weights or artifact_root / "scoring" / "global_pooled_tune" / "weights.json"
    ).resolve()
    ids_sha256 = file_sha256(ids_path)
    prepared_sha256 = file_sha256(prepared_path)
    retrieval_sha256 = file_sha256(retrieval_path)
    expected_stages = {
        prepared_path: "prepare_dataset",
        retrieval_path: f"retrieval_{args.retriever}",
        graph_path: "extract_kg",
    }
    manifests = {}
    for path, expected_stage in expected_stages.items():
        manifest = validate_artifact(path)
        if manifest.stage != expected_stage:
            raise ValueError(
                f"Unexpected artifact stage for {path}: {manifest.stage} != {expected_stage}"
            )
        manifests[path] = manifest

    prepared_manifest = manifests[prepared_path]
    retrieval_manifest = manifests[retrieval_path]
    graph_manifest = manifests[graph_path]
    expected_prepared_config = {
        "config_hash": config.hash,
        "dataset": args.dataset,
        "split": ids.root_split,
        "seed": int(config.require("seed")),
        "selection_algorithm": "numpy.default_rng(seed).permutation(source_order_indices)",
        "router": "gcro.routing.policy.route_constraint_policy(question)",
        "gold_surface_type": "analysis_only_gold_answer_question_heuristic_v1",
    }
    if prepared_manifest.config_hash != stable_hash(expected_prepared_config):
        raise ValueError("Prepared data were not produced by the current frozen configuration")
    if prepared_manifest.input_hashes.get("id_selection") != ids_sha256:
        raise ValueError("Prepared test data are not bound to the current published test IDs")
    _require_metadata(
        prepared_manifest.metadata,
        {
            "dataset": args.dataset,
            "split": ids.root_split,
            "selected_count": len(ids.question_ids),
            "question_ids_sha256": stable_hash(ids.question_ids),
        },
        label="prepared data",
    )

    retriever_config = _frozen_retriever_config(config, args.retriever)
    expected_retrieval_config = {
        "config_hash": config.hash,
        "retriever": retriever_config,
        "dataset": args.dataset,
        "selection": args.selection,
    }
    if retrieval_manifest.config_hash != stable_hash(expected_retrieval_config):
        raise ValueError("Retrieval cache was not produced by the current frozen configuration")
    expected_retrieval_inputs = {
        "prepared_examples": prepared_sha256,
        "id_selection": ids_sha256,
    }
    if retrieval_manifest.input_hashes != expected_retrieval_inputs:
        raise ValueError(
            "Retrieval cache is outside the prepared-data/selection hash chain: "
            f"{retrieval_manifest.input_hashes} != {expected_retrieval_inputs}"
        )
    _require_metadata(
        retrieval_manifest.metadata,
        {
            "retriever": args.retriever,
            "selection": args.selection,
            "question_count": len(ids.question_ids),
            "question_ids_hash": stable_hash(ids.question_ids),
            "scope": "per_question_distractor_pool",
        },
        label="retrieval",
    )

    expected_graph_inputs = {
        "prepared": prepared_sha256,
        "id_selection": ids_sha256,
        "retrieval": retrieval_sha256,
    }
    expected_graph_config = {
        "config_hash": config.hash,
        "dataset": args.dataset,
        "selection": args.selection,
        "retriever": args.retriever,
        "kg": config.require("kg"),
        "query_graph": config.require("query_graph"),
        "input_hashes": expected_graph_inputs,
    }
    if graph_manifest.input_hashes != expected_graph_inputs:
        raise ValueError(
            "Clean graph artifact is outside the exact prepared/retrieval hash chain: "
            f"{graph_manifest.input_hashes} != {expected_graph_inputs}"
        )
    if graph_manifest.config_hash != stable_hash(expected_graph_config):
        raise ValueError(
            "Clean graph artifact does not match the frozen extractor/query-graph configuration"
        )
    _require_metadata(
        graph_manifest.metadata,
        {
            "extractor_shared_across_backbones": True,
            "question_count": len(ids.question_ids),
            "question_ids_hash": stable_hash(ids.question_ids),
            "checkpointed": True,
        },
        label="clean graph",
    )

    examples = load_prepared_examples(prepared_path, ids.question_ids)
    hits = load_retrieval_hits(retrieval_path)
    clean_records = load_graph_stage_records(graph_path)
    ensure_question_alignment(
        examples,
        hits,
        clean_records,
        expected_retriever=args.retriever,
    )
    weight_provenance = _validate_tuned_weights(
        weights_path,
        artifact_root=artifact_root,
        config=config,
        retriever=args.retriever,
    )
    weights = load_scorer_weights(weights_path, require_test_free=True)
    if (
        file_sha256(weights_path) != weight_provenance["weights"]
        or file_sha256(_manifest_path(weights_path))
        != weight_provenance["weights_manifest"]
    ):
        raise ValueError("Scorer-weight artifact changed while loading the noise pipeline")
    configured_rates = [float(rate) for rate in config.require("noise.rates")]
    rates = args.rates or configured_rates
    if any(rate < 0.0 or rate > 1.0 for rate in rates):
        raise ValueError("Every noise rate must be in [0,1]")
    if len(rates) != len(set(rates)):
        raise ValueError("Noise rates must be unique within one invocation")
    if any(rate not in configured_rates for rate in rates):
        raise ValueError(
            f"Noise rates must be drawn from the frozen grid {configured_rates}: {rates}"
        )
    base_seed = int(
        config.require(
            "noise.deletion_seed" if args.kind == "deletion" else "noise.injection_seed"
        )
    )
    allocations, total_original_triples, global_targets, allocation_order_hash = (
        _global_operation_allocations(
            clean_records,
            rates,
            base_seed=base_seed,
            kind=args.kind,
        )
    )
    upstream_hashes = {
        "prepared": prepared_sha256,
        "prepared_manifest": file_sha256(
            prepared_path.with_suffix(prepared_path.suffix + ".manifest.json")
        ),
        "id_selection": ids_sha256,
        "retrieval": retrieval_sha256,
        "retrieval_manifest": file_sha256(
            retrieval_path.with_suffix(retrieval_path.suffix + ".manifest.json")
        ),
        "clean_graphs": file_sha256(graph_path),
        "clean_graphs_manifest": file_sha256(
            graph_path.with_suffix(graph_path.suffix + ".manifest.json")
        ),
        **weight_provenance,
        "config": file_sha256(args.config),
    }
    query_cfg = config.require("query_graph")
    summaries = []
    for rate in rates:
        stage_config = {
            "config_hash": config.hash,
            "dataset": args.dataset,
            "selection": args.selection,
            "retriever": args.retriever,
            "model": args.model,
            "kind": args.kind,
            "rate": rate,
            "base_seed": base_seed,
            "mode": "full_pipeline",
            "allocation_protocol": "global_nested_edge_slots_v1",
            "global_original_triples": total_original_triples,
            "global_requested_operations": global_targets[rate],
            "allocation_order_hash": allocation_order_hash,
            "weights_sha256": weight_provenance["weights"],
            "weights_manifest_sha256": weight_provenance["weights_manifest"],
            "weight_trials_sha256": weight_provenance["weight_trials"],
            "weight_trials_manifest_sha256": weight_provenance[
                "weight_trials_manifest"
            ],
            "input_hashes": upstream_hashes,
        }
        rate_slug = f"{int(round(rate * 100)):02d}pct"
        stage_root = (
            output_root
            / args.kind
            / rate_slug
            / args.model
            / args.retriever
            / args.dataset
            / args.selection
        )
        store = QuestionArtifactStore(stage_root, stage="run_graph_noise", config=stage_config)
        usage_store = QuestionArtifactStore(
            stage_root / "usage",
            stage="run_graph_noise_usage",
            config=stage_config,
        )
        pending_examples = [
            example
            for example in examples
            if not (
                store.contains(example.question_id)
                and usage_store.contains(example.question_id)
            )
        ]
        if args.limit is not None:
            pending_examples = pending_examples[: max(0, args.limit)]

        def process_one(example, current_rate=rate, current_rate_slug=rate_slug):
            collector = UsageCollector()
            gateway = MeteredGateway(UserModelAdapter(), collector)
            pipeline = make_gcro_pipeline(gateway, config, args.model, weights)
            query_builder = QueryGraphBuilder(
                bfs_hops=int(query_cfg["bfs_hops"]),
                maximum_path_length=int(query_cfg["maximum_path_length"]),
                maximum_paths=int(query_cfg["maximum_paths"]),
                seed_match_threshold=float(query_cfg["seed_match_threshold"]),
            )
            started = time.perf_counter()
            clean = clean_records[example.question_id]
            allocated_count = allocations[current_rate][example.question_id]
            if args.kind == "deletion":
                perturbed = delete_edges(
                    clean.graph,
                    current_rate,
                    base_seed,
                    target_count=allocated_count,
                )
            else:
                perturbed = inject_spurious_edges(
                    clean.graph,
                    current_rate,
                    base_seed,
                    target_count=allocated_count,
                )
            perturbed.metadata.update(
                {
                    "allocation_protocol": "global_nested_edge_slots_v1",
                    "global_original_triples": total_original_triples,
                    "global_requested_operations": global_targets[current_rate],
                    "allocation_order_hash": allocation_order_hash,
                }
            )
            query_graph = query_builder.build(perturbed, clean.analysis)
            noisy_record = copy.deepcopy(clean)
            noisy_record.graph = perturbed
            noisy_record.query_graph = query_graph
            question_candidates = generate_graph_candidates(
                example, hits[example.question_id], noisy_record,
                pipeline.candidate_generator,
            )
            result = pipeline.run_question(
                example,
                hits[example.question_id],
                perturbed,
                clean.analysis,
                query_graph,
                candidates=question_candidates,
            )
            result.prediction.method = (
                f"gcro_noise_{args.kind}_{current_rate_slug}"
            )
            result.prediction.metadata.update(
                {
                    "dataset": args.dataset,
                    "split": example.split,
                    "retriever": args.retriever,
                    "replicate_id": "deterministic",
                    "generation_seed": "deterministic",
                    "noise_kind": args.kind,
                    "noise_rate": current_rate,
                    "selection": args.selection,
                    "clean_graph_artifact_sha256": upstream_hashes["clean_graphs"],
                    "allocation_order_hash": allocation_order_hash,
                }
            )
            result_payload = asdict(result)
            result_payload["prediction"]["replicate_id"] = "deterministic"
            payload = {
                "question_id": example.question_id,
                "noise_metadata": perturbed.metadata.get("noise"),
                "graph_metadata": perturbed.metadata,
                "graph_stage": asdict(noisy_record),
                "result": result_payload,
            }
            usage_rows = contextualize_usage(
                collector.drain(),
                dataset=args.dataset,
                retriever=args.retriever,
                replicate_id="deterministic",
                extra_metadata={
                    "selection": args.selection,
                    "noise_kind": args.kind,
                    "noise_rate": current_rate,
                },
            )
            usage_rows.append(
                wall_clock_usage_marker(
                    question_id=example.question_id,
                    method=f"gcro_noise_{args.kind}_{current_rate_slug}",
                    stage="noise_full_pipeline_component",
                    model_id=args.model,
                    wall_clock_seconds=time.perf_counter() - started,
                    dataset=args.dataset,
                    retriever=args.retriever,
                    replicate_id="deterministic",
                    extra_metadata={
                        "selection": args.selection,
                        "noise_kind": args.kind,
                        "noise_rate": current_rate,
                    },
                )
            )
            return example.question_id, payload, usage_rows

        processed = 0
        for question_id, payload, usage_rows in ordered_parallel_map(
            process_one,
            pending_examples,
            workers=args.workers,
            thread_name_prefix=f"gcro-noise-{args.kind}-{rate_slug}",
        ):
            store.put(question_id, payload)
            usage_store.put(
                question_id,
                usage_rows,
            )
            processed += 1
        missing = [
            qid
            for qid in ids.question_ids
            if not (store.contains(qid) and usage_store.contains(qid))
        ]
        summary = {
            "rate": rate,
            "stage_root": str(stage_root),
            "processed_this_invocation": processed,
            "workers": args.workers,
            "complete": not missing,
            "first_missing": missing[:5],
        }
        if not missing:
            actual_count_field = (
                "actual_deletions" if args.kind == "deletion" else "actual_injections"
            )
            realized_operations = sum(
                int(store.get(qid)["graph_metadata"].get(actual_count_field, -1))
                for qid in ids.question_ids
            )
            if realized_operations != global_targets[rate]:
                raise ValueError(
                    "Completed noise checkpoints do not realize the globally allocated level: "
                    f"kind={args.kind}, rate={rate}, expected={global_targets[rate]}, "
                    f"observed={realized_operations}"
                )
            records_path = store.finalize(
                ids.question_ids,
                output_name="question_results.jsonl",
                input_hashes=upstream_hashes,
                metadata={
                    "dataset": args.dataset,
                    "selection": args.selection,
                    "retriever": args.retriever,
                    "model_id": args.model,
                    "question_ids_hash": stable_hash(ids.question_ids),
                    "noise_kind": args.kind,
                    "noise_rate": rate,
                    "allocation_protocol": "global_nested_edge_slots_v1",
                    "global_original_triples": total_original_triples,
                    "global_requested_operations": global_targets[rate],
                    "actual_operations": realized_operations,
                    "allocation_order_hash": allocation_order_hash,
                    **question_parallelism_metadata(args.workers),
                },
            )
            predictions_path = stage_root / "predictions.jsonl"
            write_artifact(
                predictions_path,
                [store.get(qid)["result"]["prediction"] for qid in ids.question_ids],
                stage="noise_predictions",
                config=stage_config,
                input_hashes={"question_results": file_sha256(records_path)},
                metadata={
                    "dataset": args.dataset,
                    "selection": args.selection,
                    "retriever": args.retriever,
                    "model_id": args.model,
                    "question_ids_hash": stable_hash(ids.question_ids),
                    "noise_kind": args.kind,
                    "noise_rate": rate,
                    **question_parallelism_metadata(args.workers),
                },
            )
            noisy_graphs_path = stage_root / "graphs.jsonl"
            write_artifact(
                noisy_graphs_path,
                [store.get(qid)["graph_stage"] for qid in ids.question_ids],
                stage="noise_graphs",
                config=stage_config,
                input_hashes={"question_results": file_sha256(records_path)},
                metadata={
                    "noise_applied_before_query_graph_rebuild": True,
                    "dataset": args.dataset,
                    "selection": args.selection,
                    "retriever": args.retriever,
                    "model_id": args.model,
                    "question_ids_hash": stable_hash(ids.question_ids),
                    "noise_kind": args.kind,
                    "noise_rate": rate,
                    "allocation_protocol": "global_nested_edge_slots_v1",
                    "global_original_triples": total_original_triples,
                    "global_requested_operations": global_targets[rate],
                    "actual_operations": realized_operations,
                    "allocation_order_hash": allocation_order_hash,
                    "clean_graph_artifact_sha256": upstream_hashes["clean_graphs"],
                    **question_parallelism_metadata(args.workers),
                },
            )
            usage_path = stage_root / "usage.jsonl"
            write_artifact(
                usage_path,
                [row for qid in ids.question_ids for row in usage_store.get(qid)],
                stage="noise_usage",
                config=stage_config,
                input_hashes={"question_results": file_sha256(records_path)},
                metadata={
                    "dataset": args.dataset,
                    "selection": args.selection,
                    "retriever": args.retriever,
                    "model_id": args.model,
                    "question_ids_hash": stable_hash(ids.question_ids),
                    "noise_kind": args.kind,
                    "noise_rate": rate,
                    **question_parallelism_metadata(args.workers),
                },
            )
            summary |= {
                "question_results": str(records_path),
                "predictions": str(predictions_path),
                "graphs": str(noisy_graphs_path),
                "usage": str(usage_path),
            }
        summaries.append(summary)
    print(json.dumps(summaries, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
