"""Generate cached five-strategy graph or paired no-graph candidate instances."""

from __future__ import annotations

import argparse
import json
import time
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
    generate_no_graph_candidates,
    load_graph_stage_records,
    load_retrieval_hits,
    make_candidate_generator,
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
    parser.add_argument(
        "--mode", choices=("graph", "graph_no_path", "no_graph"), default="graph"
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--retrieval-root", type=Path)
    parser.add_argument("--graph-root", type=Path)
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
    artifact_root = Path(config.require("paths.artifact_root"))
    data_root = (args.data_root or artifact_root / "data").resolve()
    retrieval_root = (args.retrieval_root or artifact_root / "retrieval").resolve()
    graph_root = (args.graph_root or artifact_root / "graphs").resolve()
    output_root = (args.output_root or artifact_root / "candidates").resolve()
    ids_path = selection_path(data_root, args.dataset, args.selection)
    ids = load_id_selection(ids_path)
    prepared_path = data_root / args.dataset / "prepared" / f"{ids.root_split}.jsonl"
    retrieval_path = retrieval_root / args.retriever / args.dataset / f"{args.selection}.jsonl"
    examples = load_prepared_examples(prepared_path, ids.question_ids)
    hits = load_retrieval_hits(retrieval_path)
    graph_path = (
        graph_root
        / str(config.require("kg.cache_namespace"))
        / args.retriever
        / args.dataset
        / args.selection
        / "records.jsonl"
    )
    graph_records = (
        load_graph_stage_records(graph_path)
        if args.mode in {"graph", "graph_no_path"}
        else {}
    )
    prepared_manifest = validate_artifact(prepared_path)
    retrieval_manifest = validate_artifact(retrieval_path)
    if prepared_manifest.stage != "prepare_dataset":
        raise ValueError(f"Unexpected prepared-data artifact stage: {prepared_manifest.stage}")
    if retrieval_manifest.stage != f"retrieval_{args.retriever}":
        raise ValueError(
            f"Unexpected retrieval artifact stage: {retrieval_manifest.stage}"
        )
    if args.mode in {"graph", "graph_no_path"}:
        graph_manifest = validate_artifact(graph_path)
        if graph_manifest.stage != "extract_kg":
            raise ValueError(f"Unexpected graph artifact stage: {graph_manifest.stage}")
    ensure_question_alignment(
        examples,
        hits,
        graph_records if args.mode in {"graph", "graph_no_path"} else None,
        expected_retriever=args.retriever,
    )
    upstream_hashes = {
        "prepared": file_sha256(prepared_path),
        "id_selection": file_sha256(ids_path),
        "retrieval": file_sha256(retrieval_path),
    }
    if args.mode in {"graph", "graph_no_path"}:
        upstream_hashes["graphs"] = file_sha256(graph_path)
    stage_config = {
        "config_hash": config.hash,
        "dataset": args.dataset,
        "selection": args.selection,
        "retriever": args.retriever,
        "model": args.model,
        "mode": args.mode,
        "generation": config.require("generation"),
        "input_hashes": upstream_hashes,
    }
    stage_root = (
        output_root
        / args.mode
        / args.model
        / args.retriever
        / args.dataset
        / args.selection
    )
    store = QuestionArtifactStore(stage_root, stage="generate_candidates", config=stage_config)
    usage_store = QuestionArtifactStore(
        stage_root / "usage", stage="generate_candidates_usage", config=stage_config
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
        generator = make_candidate_generator(gateway, config, args.model)
        started = time.perf_counter()
        question_hits = hits[example.question_id]
        if args.mode in {"graph", "graph_no_path"}:
            candidates = generate_graph_candidates(
                example,
                question_hits,
                graph_records[example.question_id],
                generator,
                include_paths=args.mode == "graph",
            )
        else:
            candidates = generate_no_graph_candidates(example, question_hits, generator)
        usage_rows = contextualize_usage(
            collector.drain(),
            dataset=args.dataset,
            retriever=args.retriever,
            extra_metadata={"selection": args.selection, "candidate_mode": args.mode},
        )
        usage_rows.append(
            wall_clock_usage_marker(
                question_id=example.question_id,
                method=("multi_prompt_no_graph" if args.mode == "no_graph" else "gcro"),
                stage=f"generate_candidates_{args.mode}_component",
                model_id=args.model,
                wall_clock_seconds=time.perf_counter() - started,
                dataset=args.dataset,
                retriever=args.retriever,
                extra_metadata={"selection": args.selection},
            )
        )
        return (
            example.question_id,
            [asdict(candidate) for candidate in candidates],
            usage_rows,
        )

    processed = 0
    for question_id, candidate_rows, usage_rows in ordered_parallel_map(
        process_one,
        pending_examples,
        workers=args.workers,
        thread_name_prefix="gcro-generate-candidates",
    ):
        store.put(question_id, candidate_rows)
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
        candidate_rows = [
            candidate
            for question_id in ids.question_ids
            for candidate in store.get(question_id)
        ]
        candidates_path = stage_root / "candidates.jsonl"
        write_artifact(
            candidates_path,
            candidate_rows,
            stage="generate_candidates",
            config=stage_config,
            input_hashes=upstream_hashes,
            metadata={
                "instances_per_question": 5,
                "indexed_multiset": True,
                "dataset": args.dataset,
                "selection": args.selection,
                "retriever": args.retriever,
                "model_id": args.model,
                "candidate_mode": args.mode,
                "question_ids_hash": stable_hash(ids.question_ids),
                **question_parallelism_metadata(args.workers),
            },
        )
        usage_rows = [
            usage for question_id in ids.question_ids for usage in usage_store.get(question_id)
        ]
        usage_path = stage_root / "usage.jsonl"
        write_artifact(
            usage_path,
            usage_rows,
            stage="generate_candidates_usage",
            config=stage_config,
            input_hashes={"candidates": file_sha256(candidates_path)},
            metadata=question_parallelism_metadata(args.workers),
        )
        summary |= {"candidates": str(candidates_path), "usage": str(usage_path)}
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
