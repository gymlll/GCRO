#!/usr/bin/env python3
"""Cache only the restricted candidates required by GCRO's empty-set fallback chain."""

from __future__ import annotations

import argparse
import copy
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
from gcro.constraints import ConstraintEngine, ConstraintPipeline
from gcro.data import load_id_selection, load_prepared_examples, selection_path
from gcro.experiments.core import (
    ensure_question_alignment,
    load_candidates,
    load_graph_stage_records,
    load_retrieval_hits,
    make_candidate_generator,
)
from gcro.io import file_sha256, validate_artifact, write_artifact
from gcro.models.metering import (
    MeteredGateway,
    UsageCollector,
    contextualize_usage,
    wall_clock_usage_marker,
)
from gcro.models.user_adapter import UserModelAdapter
from gcro.prompting import PromptContext
from gcro.store import QuestionArtifactStore


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--config-override", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--selection", default="tune")
    parser.add_argument("--retriever", default="bm25")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--candidate-mode",
        choices=("graph", "graph_no_path"),
        default="graph",
    )
    parser.add_argument(
        "--policy-mode",
        choices=("standard", "no_path_information"),
        default="standard",
        help=(
            "The no-path ablation makes entity_path soft-only while retaining "
            "resolvable comparison filtering."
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


def _effective_policy(policy: str, policy_mode: str) -> str:
    if policy_mode == "no_path_information" and policy == "entity_path":
        return "soft_only"
    return policy


def main() -> None:
    args = _arguments()
    config = ExperimentConfig.from_files(
        *([args.config, args.config_override] if args.config_override else [args.config])
    )
    artifact_root = (args.artifact_root or Path(config.require("paths.artifact_root"))).resolve()
    output_root = (args.output_root or artifact_root / "candidates" / "restricted").resolve()
    ids_path = selection_path(artifact_root / "data", args.dataset, args.selection)
    ids = load_id_selection(ids_path)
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
        / args.candidate_mode
        / args.model
        / args.retriever
        / args.dataset
        / args.selection
        / "candidates.jsonl"
    )
    examples = load_prepared_examples(prepared_path, ids.question_ids)
    hits = load_retrieval_hits(retrieval_path)
    graphs = load_graph_stage_records(graph_path)
    initial_candidates = load_candidates(candidate_path)
    expected_stages = {
        prepared_path: "prepare_dataset",
        retrieval_path: f"retrieval_{args.retriever}",
        graph_path: "extract_kg",
        candidate_path: "generate_candidates",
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
        graphs,
        initial_candidates,
        expected_retriever=args.retriever,
    )
    upstream_hashes = {
        "prepared": file_sha256(prepared_path),
        "id_selection": file_sha256(ids_path),
        "retrieval": file_sha256(retrieval_path),
        "graphs": file_sha256(graph_path),
        "initial_candidates": file_sha256(candidate_path),
    }

    constraint_cfg = config.require("constraints")
    entity_cfg = constraint_cfg["entity_path"]
    fallback_cfg = constraint_cfg["fallback"]
    stage_config = {
        "config_hash": config.hash,
        "dataset": args.dataset,
        "selection": args.selection,
        "retriever": args.retriever,
        "model": args.model,
        "candidate_mode": args.candidate_mode,
        "policy_mode": args.policy_mode,
        "constraints": constraint_cfg,
        "input_hashes": upstream_hashes,
    }
    stage_root = (
        output_root
        / args.policy_mode
        / args.candidate_mode
        / args.model
        / args.retriever
        / args.dataset
        / args.selection
    )
    store = QuestionArtifactStore(
        stage_root,
        stage="generate_restricted_regeneration_candidates",
        config=stage_config,
    )
    usage_store = QuestionArtifactStore(
        stage_root / "usage",
        stage="generate_restricted_regeneration_candidates_usage",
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

    def process_one(example):
        engine = ConstraintEngine(
            maximum_path_length=int(entity_cfg["maximum_path_length"]),
            entity_match_threshold=float(entity_cfg["answer_entity_match_threshold"]),
            fail_closed_comparison=bool(
                constraint_cfg["comparison"]["fail_closed_when_inconclusive"]
            ),
        )
        constraint_pipeline = ConstraintPipeline(
            engine,
            maximum_regeneration_rounds=int(
                fallback_cfg["maximum_regeneration_rounds"]
            ),
            candidates_per_round=int(fallback_cfg["candidates_per_round"]),
        )
        collector = UsageCollector()
        gateway = MeteredGateway(UserModelAdapter(), collector)
        generator = make_candidate_generator(
            gateway,
            config,
            args.model,
            regeneration_include_paths=args.candidate_mode == "graph",
        )
        started = time.perf_counter()
        graph_record = graphs[example.question_id]
        context = PromptContext(
            question_id=example.question_id,
            question=example.question,
            retrieval_hits=hits[example.question_id],
            graph=graph_record.graph,
            query_graph=graph_record.query_graph,
        )
        effective_example = copy.copy(example)
        effective_example.pred_constraint_policy = _effective_policy(
            example.pred_constraint_policy,
            args.policy_mode,
        )
        run = constraint_pipeline.apply(
            initial_candidates[example.question_id],
            policy=effective_example.pred_constraint_policy,
            graph=graph_record.graph,
            query_graph=graph_record.query_graph,
            analysis=graph_record.analysis,
            regenerate=lambda index, round_number: generator.regenerate_restricted(
                context,
                candidate_index=index,
                generation_round=round_number,
                method="gcro",
            ),
        )
        record = {
            "question_id": example.question_id,
            "source_policy": example.pred_constraint_policy,
            "effective_policy": effective_example.pred_constraint_policy,
            "initial_survivor_indices": run.initial_survivor_indices,
            "empty_after_initial_filter": run.empty_after_initial_filter,
            "regeneration_candidates": [
                asdict(candidate) for candidate in run.regeneration_candidates
            ],
            "regeneration_decisions": [
                asdict(decision) for decision in run.regeneration_decisions
            ],
            "fallback_used": run.fallback_used,
            "selection_candidate_indices": [
                candidate.candidate_index for candidate in run.selection_candidates
            ],
        }
        usage_rows = contextualize_usage(
            collector.drain(),
            dataset=args.dataset,
            retriever=args.retriever,
            extra_metadata={
                "selection": args.selection,
                "candidate_mode": args.candidate_mode,
                "policy_mode": args.policy_mode,
            },
        )
        usage_rows.append(
            wall_clock_usage_marker(
                question_id=example.question_id,
                method="gcro",
                stage="restricted_regeneration_component",
                model_id=args.model,
                wall_clock_seconds=time.perf_counter() - started,
                dataset=args.dataset,
                retriever=args.retriever,
                extra_metadata={
                    "selection": args.selection,
                    "candidate_mode": args.candidate_mode,
                    "policy_mode": args.policy_mode,
                },
            )
        )
        return example.question_id, record, usage_rows

    processed = 0
    for question_id, record, usage_rows in ordered_parallel_map(
        process_one,
        pending_examples,
        workers=args.workers,
        thread_name_prefix="gcro-restricted-regeneration",
    ):
        store.put(question_id, record)
        usage_store.put(
            question_id,
            usage_rows,
        )
        processed += 1

    missing = [
        question_id
        for question_id in ids.question_ids
        if not (store.contains(question_id) and usage_store.contains(question_id))
    ]
    summary: dict[str, object] = {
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
            output_name="records.jsonl",
            input_hashes=upstream_hashes,
            metadata={
                "conditional_generation_only": True,
                "scores_or_gold_used": False,
                "empty_rows_preserved": True,
                **question_parallelism_metadata(args.workers),
            },
        )
        usage_path = stage_root / "usage.jsonl"
        write_artifact(
            usage_path,
            [
                usage
                for question_id in ids.question_ids
                for usage in usage_store.get(question_id)
            ],
            stage="generate_restricted_regeneration_candidates_usage",
            config=stage_config,
            input_hashes={"regeneration_records": file_sha256(records_path)},
            metadata={
                "flat_usage_rows": True,
                "zero_call_questions_retained_in_checkpoints": True,
                **question_parallelism_metadata(args.workers),
            },
        )
        summary |= {"records": str(records_path), "usage": str(usage_path)}
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
