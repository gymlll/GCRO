"""Run candidate-level GCRO filtering, regeneration, scoring, and aggregation."""

from __future__ import annotations

import argparse
import json
import time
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
    load_candidates,
    load_graph_stage_records,
    load_regeneration_candidates,
    load_retrieval_hits,
    load_scorer_weights,
    make_gcro_pipeline,
)
from gcro.io import file_sha256, stable_hash, validate_artifact, write_artifact
from gcro.models.metering import (
    MeteredGateway,
    UsageCollector,
    contextualize_usage,
    wall_clock_usage_marker,
)
from gcro.models.user_adapter import UserModelAdapter
from gcro.store import QuestionArtifactStore


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--config-override", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--selection", default="test")
    parser.add_argument("--retriever", default="bm25")
    parser.add_argument("--model", required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--regeneration-candidates",
        type=Path,
        help=(
            "Restricted-regeneration prepass artifact. Defaults to the standard "
            "candidate cache for this model/retriever/dataset/selection."
        ),
    )
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--workers",
        type=positive_worker_count,
        default=1,
        help=(
            "Concurrent question workers (default: 1). This scheduling-only option "
            "does not change checkpoint or artifact identity."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    config = ExperimentConfig.from_files(
        *([args.config, args.config_override] if args.config_override else [args.config])
    )
    artifact_root = (args.artifact_root or Path(config.require("paths.artifact_root"))).resolve()
    output_root = (args.output_root or artifact_root / "method_runs" / "gcro").resolve()
    ids_path = selection_path(artifact_root / "data", args.dataset, args.selection)
    ids = load_id_selection(ids_path)
    prepared_path = (
        artifact_root / "data" / args.dataset / "prepared" / f"{ids.root_split}.jsonl"
    )
    retrieval_path = (
        artifact_root / "retrieval" / args.retriever / args.dataset / f"{args.selection}.jsonl"
    )
    graph_path = (
        artifact_root
        / "graphs"
        / str(config.require("kg.cache_namespace"))
        / args.retriever
        / args.dataset
        / args.selection
        / "records.jsonl"
    )
    candidate_path = (
        artifact_root
        / "candidates"
        / "graph"
        / args.model
        / args.retriever
        / args.dataset
        / args.selection
        / "candidates.jsonl"
    )
    regeneration_path = (
        args.regeneration_candidates
        or artifact_root
        / "candidates"
        / "restricted"
        / "standard"
        / "graph"
        / args.model
        / args.retriever
        / args.dataset
        / args.selection
        / "records.jsonl"
    ).resolve()
    weights_path = (
        args.weights
        or artifact_root / "scoring" / "global_pooled_tune" / "weights.json"
    ).resolve()
    examples = load_prepared_examples(prepared_path, ids.question_ids)
    hits = load_retrieval_hits(retrieval_path)
    graph_records = load_graph_stage_records(graph_path)
    candidates = load_candidates(candidate_path)
    regeneration_candidates = load_regeneration_candidates(regeneration_path)
    expected_stages = {
        prepared_path: "prepare_dataset",
        retrieval_path: f"retrieval_{args.retriever}",
        graph_path: "extract_kg",
        candidate_path: "generate_candidates",
        regeneration_path: "generate_restricted_regeneration_candidates",
    }
    for path, expected_stage in expected_stages.items():
        manifest = validate_artifact(path)
        if manifest.stage != expected_stage:
            raise ValueError(
                f"Unexpected artifact stage for {path}: {manifest.stage} != {expected_stage}"
            )
    ensure_question_alignment(
        examples,
        hits,
        graph_records,
        candidates,
        expected_retriever=args.retriever,
    )
    expected_ids = {example.question_id for example in examples}
    if set(regeneration_candidates) != expected_ids:
        raise ValueError(
            "Restricted-regeneration cache does not match the selected questions: "
            f"missing={sorted(expected_ids - set(regeneration_candidates))[:5]}, "
            f"extra={sorted(set(regeneration_candidates) - expected_ids)[:5]}"
        )
    weights = load_scorer_weights(weights_path, require_test_free=True)
    upstream_hashes = {
        "prepared": file_sha256(prepared_path),
        "id_selection": file_sha256(ids_path),
        "retrieval": file_sha256(retrieval_path),
        "graphs": file_sha256(graph_path),
        "candidates": file_sha256(candidate_path),
        "regeneration_candidates": file_sha256(regeneration_path),
        "weights": file_sha256(weights_path),
    }
    stage_config = {
        "config_hash": config.hash,
        "dataset": args.dataset,
        "selection": args.selection,
        "retriever": args.retriever,
        "model": args.model,
        "weights_sha256": file_sha256(weights_path),
        "regeneration_candidates_sha256": file_sha256(regeneration_path),
        "constraints": config.require("constraints"),
        "scoring": config.require("scoring"),
        "input_hashes": upstream_hashes,
    }
    stage_root = output_root / args.model / args.retriever / args.dataset / args.selection
    store = QuestionArtifactStore(stage_root, stage="run_gcro", config=stage_config)
    usage_store = QuestionArtifactStore(
        stage_root / "usage", stage="run_gcro_usage", config=stage_config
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

    def process_one(example):
        collector = UsageCollector()
        gateway = MeteredGateway(UserModelAdapter(), collector)
        pipeline = make_gcro_pipeline(gateway, config, args.model, weights)
        started = time.perf_counter()
        graph_record = graph_records[example.question_id]
        result = pipeline.run_question(
            example,
            hits[example.question_id],
            graph_record.graph,
            graph_record.analysis,
            graph_record.query_graph,
            candidates=candidates[example.question_id],
            regeneration_candidates=regeneration_candidates[example.question_id],
        )
        result.prediction.metadata.update(
            {
                "dataset": args.dataset,
                "split": example.split,
                "retriever": args.retriever,
                "generation_seed": "deterministic",
                "replicate_id": "deterministic",
                "selection": args.selection,
            }
        )
        usage_rows = contextualize_usage(
            collector.drain(),
            dataset=args.dataset,
            retriever=args.retriever,
            extra_metadata={"selection": args.selection},
        )
        usage_rows.append(
            wall_clock_usage_marker(
                question_id=example.question_id,
                method="gcro",
                stage="constraint_scoring_aggregation_component",
                model_id=args.model,
                wall_clock_seconds=time.perf_counter() - started,
                dataset=args.dataset,
                retriever=args.retriever,
                extra_metadata={"selection": args.selection},
            )
        )
        return example.question_id, result, usage_rows

    processed = 0
    for question_id, result, usage_rows in ordered_parallel_map(
        process_one,
        pending_examples,
        workers=args.workers,
        thread_name_prefix="gcro-run",
    ):
        store.put(question_id, result)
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
        "stage_root": str(stage_root),
        "processed_this_invocation": processed,
        "workers": args.workers,
        "complete": not missing,
        "completed": len(ids.question_ids) - len(missing),
        "expected": len(ids.question_ids),
        "first_missing": missing[:5],
    }
    if not missing:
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
                **question_parallelism_metadata(args.workers),
            },
        )
        prediction_rows = [store.get(qid)["prediction"] for qid in ids.question_ids]
        predictions_path = stage_root / "predictions.jsonl"
        write_artifact(
            predictions_path,
            prediction_rows,
            stage="gcro_predictions",
            config=stage_config,
            input_hashes={"question_results": file_sha256(records_path)},
            metadata={
                "dataset": args.dataset,
                "selection": args.selection,
                "retriever": args.retriever,
                "model_id": args.model,
                "question_ids_hash": stable_hash(ids.question_ids),
                **question_parallelism_metadata(args.workers),
            },
        )
        usage_rows = [
            usage for question_id in ids.question_ids for usage in usage_store.get(question_id)
        ]
        usage_path = stage_root / "runtime_usage.jsonl"
        write_artifact(
            usage_path,
            usage_rows,
            stage="gcro_runtime_usage",
            config=stage_config,
            input_hashes={"question_results": file_sha256(records_path)},
            metadata={
                "candidate_generation_usage_stored_separately": True,
                "restricted_regeneration_usage_stored_in_prepass": True,
                **question_parallelism_metadata(args.workers),
            },
        )
        summary |= {
            "question_results": str(records_path),
            "predictions": str(predictions_path),
            "runtime_usage": str(usage_path),
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
