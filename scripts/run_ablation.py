"""Run the preregistered HotpotQA/MuSiQue GCRO component ablations."""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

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
from gcro.scoring import IndividualAnswerSelector, ScorerWeights
from gcro.store import QuestionArtifactStore
from gcro.types import Candidate

VARIANTS = (
    "full",
    "no_hard_filter",
    "no_path_information",
    "no_graph_scoring",
    "no_candidate_aggregation",
    "no_hallucination_penalty",
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--dataset", choices=("hotpotqa", "musique"), required=True)
    parser.add_argument("--selection", default="test")
    parser.add_argument("--retriever", default="bm25")
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant", action="append", choices=VARIANTS, dest="variants")
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--regeneration-root",
        type=Path,
        help="Defaults to <artifact_root>/candidates/restricted.",
    )
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def _ablation_weights(source: ScorerWeights, variant: str) -> ScorerWeights:
    weights = copy.deepcopy(source)
    weights.source_artifact = f"{source.source_artifact}#{variant}"
    if variant == "no_path_information":
        weights.rewards["path_alignment"] = 0.0
    elif variant == "no_graph_scoring":
        weights.rewards["graph_coverage"] = 0.0
        weights.rewards["path_alignment"] = 0.0
        # This penalty accepts support from either the evidence text or graph;
        # keeping it would leave a graph-derived scoring channel in the ablation.
        weights.penalties["unsupported_entity"] = 0.0
        weights.penalties["structural_inconsistency"] = 0.0
    elif variant == "no_hallucination_penalty":
        weights.penalties["unsupported_entity"] = 0.0
    return weights


def main() -> None:
    args = _arguments()
    config = ExperimentConfig.from_files(args.config)
    artifact_root = (args.artifact_root or Path(config.require("paths.artifact_root"))).resolve()
    output_root = (args.output_root or artifact_root / "ablations").resolve()
    variants = args.variants or list(VARIANTS[:-1])
    ids_path = selection_path(artifact_root / "data", args.dataset, args.selection)
    ids = load_id_selection(ids_path)
    prepared_path = artifact_root / "data" / args.dataset / "prepared" / f"{ids.root_split}.jsonl"
    retrieval_path = artifact_root / "retrieval" / args.retriever / args.dataset / f"{args.selection}.jsonl"
    graph_path = (
        artifact_root / "graphs" / str(config.require("kg.cache_namespace")) / args.retriever
        / args.dataset / args.selection / "records.jsonl"
    )
    base_candidate_root = (
        artifact_root / "candidates" / "graph" / args.model / args.retriever
        / args.dataset / args.selection
    )
    no_path_candidate_root = (
        artifact_root / "candidates" / "graph_no_path" / args.model / args.retriever
        / args.dataset / args.selection
    )
    weights_path = (
        args.weights or artifact_root / "scoring" / "global_pooled_tune" / "weights.json"
    ).resolve()
    examples = load_prepared_examples(prepared_path, ids.question_ids)
    hits = load_retrieval_hits(retrieval_path)
    graphs = load_graph_stage_records(graph_path)
    base_candidates = load_candidates(base_candidate_root / "candidates.jsonl")
    no_path_candidates = (
        load_candidates(no_path_candidate_root / "candidates.jsonl")
        if "no_path_information" in variants
        else {}
    )
    expected_stages = {
        prepared_path: "prepare_dataset",
        retrieval_path: f"retrieval_{args.retriever}",
        graph_path: "extract_kg",
        base_candidate_root / "candidates.jsonl": "generate_candidates",
    }
    if "no_path_information" in variants:
        expected_stages[no_path_candidate_root / "candidates.jsonl"] = "generate_candidates"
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
        base_candidates,
        expected_retriever=args.retriever,
    )
    base_weights = load_scorer_weights(weights_path, require_test_free=True)
    base_weights.validate(require_nonzero=True)
    regeneration_root = (
        args.regeneration_root or artifact_root / "candidates" / "restricted"
    ).resolve()
    regeneration_caches: dict[str, dict[str, list[Candidate]]] = {}

    def regeneration_path(policy_mode: str, candidate_mode: str) -> Path:
        return (
            regeneration_root
            / policy_mode
            / candidate_mode
            / args.model
            / args.retriever
            / args.dataset
            / args.selection
            / "records.jsonl"
        )

    def regeneration_cache(policy_mode: str, candidate_mode: str):
        key = f"{policy_mode}/{candidate_mode}"
        if key not in regeneration_caches:
            path = regeneration_path(policy_mode, candidate_mode)
            manifest = validate_artifact(path)
            if manifest.stage != "generate_restricted_regeneration_candidates":
                raise ValueError(
                    f"Unexpected regeneration artifact stage for {path}: {manifest.stage}"
                )
            loaded = load_regeneration_candidates(path)
            expected = {example.question_id for example in examples}
            if set(loaded) != expected:
                raise ValueError(
                    f"Regeneration cache {path} does not match selected question IDs"
                )
            regeneration_caches[key] = loaded
        return regeneration_caches[key]
    summaries = []
    for variant in variants:
        output_method = {
            "full": "gcro",
            "no_hard_filter": "graph_score_no_filter",
        }.get(variant, f"gcro_{variant}")
        chosen_candidates = no_path_candidates if variant == "no_path_information" else base_candidates
        if variant == "no_path_information":
            ensure_question_alignment(
                examples,
                hits,
                graphs,
                chosen_candidates,
                expected_retriever=args.retriever,
            )
        chosen_candidate_path = (
            no_path_candidate_root if variant == "no_path_information" else base_candidate_root
        ) / "candidates.jsonl"
        upstream_hashes = {
            "prepared": file_sha256(prepared_path),
            "id_selection": file_sha256(ids_path),
            "retrieval": file_sha256(retrieval_path),
            "graphs": file_sha256(graph_path),
            "candidates": file_sha256(chosen_candidate_path),
            "weights": file_sha256(weights_path),
        }
        if variant != "no_hard_filter":
            policy_mode = (
                "no_path_information" if variant == "no_path_information" else "standard"
            )
            candidate_mode = (
                "graph_no_path" if variant == "no_path_information" else "graph"
            )
            upstream_hashes["regeneration_candidates"] = file_sha256(
                regeneration_path(policy_mode, candidate_mode)
            )
        stage_config = {
            "config_hash": config.hash,
            "dataset": args.dataset,
            "selection": args.selection,
            "retriever": args.retriever,
            "model": args.model,
            "variant": variant,
            "weights_sha256": file_sha256(weights_path),
            "ablation_weights_are_not_renormalized": True,
            "intervention": (
                "remove explicit path prompts, path score, and entity_path hard filtering"
                if variant == "no_path_information"
                else variant
            ),
            "input_hashes": upstream_hashes,
        }
        stage_root = output_root / variant / args.model / args.retriever / args.dataset / args.selection
        store = QuestionArtifactStore(stage_root, stage="run_ablation", config=stage_config)
        usage_store = QuestionArtifactStore(stage_root / "usage", stage="run_ablation_usage", config=stage_config)
        collector = UsageCollector()
        gateway = MeteredGateway(UserModelAdapter(), collector)
        pipeline = make_gcro_pipeline(
            gateway,
            config,
            args.model,
            _ablation_weights(base_weights, variant),
            regeneration_include_paths=variant != "no_path_information",
            require_nonzero_weights=variant == "full",
        )
        if variant == "no_candidate_aggregation":
            pipeline.aggregator = IndividualAnswerSelector()  # type: ignore[assignment]
        processed = 0
        for example in examples:
            if store.contains(example.question_id) and usage_store.contains(example.question_id):
                continue
            if args.limit is not None and processed >= args.limit:
                break
            started = time.perf_counter()
            record = graphs[example.question_id]
            effective_example = copy.copy(example)
            if (
                variant == "no_path_information"
                and effective_example.pred_constraint_policy == "entity_path"
            ):
                effective_example.pred_constraint_policy = "soft_only"
            if variant == "no_hard_filter":
                prediction = pipeline.score_without_hard_filter(
                    effective_example,
                    hits[example.question_id],
                    record.graph,
                    record.analysis,
                    record.query_graph,
                    chosen_candidates[example.question_id],
                )
                prediction.method = output_method
                prediction.metadata.update(
                    {
                        "dataset": args.dataset,
                        "split": example.split,
                        "retriever": args.retriever,
                        "generation_seed": "deterministic",
                        "replicate_id": "deterministic",
                        "selection": args.selection,
                        "ablation_variant": variant,
                    }
                )
                payload = {"question_id": example.question_id, "prediction": asdict(prediction)}
            else:
                result = pipeline.run_question(
                    effective_example,
                    hits[example.question_id],
                    record.graph,
                    record.analysis,
                    record.query_graph,
                    candidates=chosen_candidates[example.question_id],
                    regeneration_candidates=(
                        regeneration_cache(
                            "no_path_information", "graph_no_path"
                        )[example.question_id]
                        if variant == "no_path_information"
                        else regeneration_cache("standard", "graph")[example.question_id]
                    ),
                )
                result.prediction.method = output_method
                result.prediction.metadata.update(
                    {
                        "dataset": args.dataset,
                        "split": example.split,
                        "retriever": args.retriever,
                        "generation_seed": "deterministic",
                        "replicate_id": "deterministic",
                        "selection": args.selection,
                        "ablation_variant": variant,
                    }
                )
                payload = asdict(result)
            store.put(example.question_id, payload)
            usage_rows = contextualize_usage(
                collector.drain(),
                dataset=args.dataset,
                retriever=args.retriever,
                extra_metadata={
                    "selection": args.selection,
                    "ablation_variant": variant,
                },
            )
            usage_rows.append(
                wall_clock_usage_marker(
                    question_id=example.question_id,
                    method=output_method,
                    stage="ablation_constraint_scoring_aggregation_component",
                    model_id=args.model,
                    wall_clock_seconds=time.perf_counter() - started,
                    dataset=args.dataset,
                    retriever=args.retriever,
                    extra_metadata={
                        "selection": args.selection,
                        "ablation_variant": variant,
                    },
                )
            )
            usage_store.put(
                example.question_id,
                usage_rows,
            )
            processed += 1
        missing = [qid for qid in ids.question_ids if not store.contains(qid)]
        summary = {"variant": variant, "complete": not missing, "first_missing": missing[:5]}
        if not missing:
            records_path = store.finalize(
                ids.question_ids,
                output_name="question_results.jsonl",
                input_hashes=upstream_hashes,
            )
            predictions_path = stage_root / "predictions.jsonl"
            write_artifact(
                predictions_path,
                [store.get(qid)["prediction"] for qid in ids.question_ids],
                stage="ablation_predictions",
                config=stage_config,
                input_hashes={"question_results": file_sha256(records_path)},
                metadata={
                    "dataset": args.dataset,
                    "selection": args.selection,
                    "retriever": args.retriever,
                    "model_id": args.model,
                    "question_ids_hash": stable_hash(ids.question_ids),
                    "ablation_variant": variant,
                },
            )
            usage_path = stage_root / "usage.jsonl"
            write_artifact(
                usage_path,
                [row for qid in ids.question_ids for row in usage_store.get(qid)],
                stage="ablation_usage",
                config=stage_config,
                input_hashes={"question_results": file_sha256(records_path)},
            )
            summary |= {
                "question_results": str(records_path),
                "predictions": str(predictions_path),
                "usage": str(usage_path),
            }
        summaries.append(summary)
    print(json.dumps(summaries, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
