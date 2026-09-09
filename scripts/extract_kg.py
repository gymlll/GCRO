"""Extract fixed Qwen2.5-7B graphs and query subgraphs with question-level checkpoints."""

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
    build_graph_stage_record,
    ensure_question_alignment,
    load_retrieval_hits,
)
from gcro.io import file_sha256, validate_artifact, write_artifact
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
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--retrieval-root", type=Path)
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
    output_root = (args.output_root or artifact_root / "graphs").resolve()
    ids_path = selection_path(data_root, args.dataset, args.selection)
    ids = load_id_selection(ids_path)
    prepared_path = data_root / args.dataset / "prepared" / f"{ids.root_split}.jsonl"
    retrieval_path = (
        retrieval_root / args.retriever / args.dataset / f"{args.selection}.jsonl"
    )
    prepared_manifest = validate_artifact(prepared_path)
    retrieval_manifest = validate_artifact(retrieval_path)
    if prepared_manifest.stage != "prepare_dataset":
        raise ValueError(f"Unexpected prepared-data artifact stage: {prepared_manifest.stage}")
    if retrieval_manifest.stage != f"retrieval_{args.retriever}":
        raise ValueError(
            f"Unexpected retrieval artifact stage: {retrieval_manifest.stage}"
        )
    examples = load_prepared_examples(prepared_path, ids.question_ids)
    hits = load_retrieval_hits(retrieval_path)
    ensure_question_alignment(examples, hits, expected_retriever=args.retriever)
    upstream_hashes = {
        "prepared": file_sha256(prepared_path),
        "id_selection": file_sha256(ids_path),
        "retrieval": file_sha256(retrieval_path),
    }
    stage_config = {
        "config_hash": config.hash,
        "dataset": args.dataset,
        "selection": args.selection,
        "retriever": args.retriever,
        "kg": config.require("kg"),
        "query_graph": config.require("query_graph"),
        # Checkpoint compatibility is tied to exact upstream bytes, not just
        # their logical dataset/selection names.
        "input_hashes": upstream_hashes,
    }
    stage_root = (
        output_root
        / str(config.require("kg.cache_namespace"))
        / args.retriever
        / args.dataset
        / args.selection
    )
    records_store = QuestionArtifactStore(stage_root, stage="extract_kg", config=stage_config)
    usage_store = QuestionArtifactStore(
        stage_root / "usage", stage="extract_kg_usage", config=stage_config
    )
    pending_examples = [
        example
        for example in examples
        if not (
            records_store.contains(example.question_id)
            and usage_store.contains(example.question_id)
        )
    ]
    if args.limit is not None:
        pending_examples = pending_examples[: max(0, args.limit)]

    def process_one(example):
        if example.question_id not in hits:
            raise ValueError(f"Missing retrieval hits for {example.question_id}")
        collector = UsageCollector()
        gateway = MeteredGateway(UserModelAdapter(), collector)
        started = time.perf_counter()
        record = build_graph_stage_record(example, hits[example.question_id], gateway, config)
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
                stage="extract_kg_component",
                model_id=str(config.require("kg.extractor_model")),
                wall_clock_seconds=time.perf_counter() - started,
                dataset=args.dataset,
                retriever=args.retriever,
                extra_metadata={"selection": args.selection},
            )
        )
        return example.question_id, record, usage_rows

    processed = 0
    for question_id, record, usage_rows in ordered_parallel_map(
        process_one,
        pending_examples,
        workers=args.workers,
        thread_name_prefix="gcro-extract-kg",
    ):
        # Only the coordinator writes checkpoint files.  Both payloads were
        # produced by one isolated question transaction above.
        records_store.put(question_id, record)
        usage_store.put(
            question_id,
            usage_rows,
        )
        processed += 1

    missing = [
        qid
        for qid in ids.question_ids
        if not (records_store.contains(qid) and usage_store.contains(qid))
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
        records_path = records_store.finalize(
            ids.question_ids,
            input_hashes=upstream_hashes,
            metadata={
                "extractor_shared_across_backbones": True,
                "dataset": args.dataset,
                "selection": args.selection,
                "retriever": args.retriever,
                **question_parallelism_metadata(args.workers),
            },
        )
        usage_records = [
            row
            for question_id in ids.question_ids
            for row in usage_store.get(question_id)
        ]
        usage_path = stage_root / "usage.jsonl"
        write_artifact(
            usage_path,
            usage_records,
            stage="extract_kg_usage",
            config=stage_config,
            input_hashes={"graphs": file_sha256(records_path)},
            metadata=question_parallelism_metadata(args.workers),
        )
        summary |= {"records": str(records_path), "usage": str(usage_path)}
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
