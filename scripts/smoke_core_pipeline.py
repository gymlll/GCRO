#!/usr/bin/env python3
"""Run a real diagnostic pipeline in an isolated smoke directory.

The diagnostic has its own small tune/test split and scorer weights. Its outputs
are never formal experiment inputs or estimates of paper performance.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import yaml

from gcro.concurrency import ordered_parallel_map, positive_worker_count
from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection, load_prepared_examples, selection_path
from gcro.evaluation.qa import score_answer
from gcro.experiments.core import (
    build_graph_stage_record,
    generate_graph_candidates,
    generate_no_graph_candidates,
    make_candidate_generator,
    make_gcro_pipeline,
)
from gcro.io import stable_hash, write_json, write_json_artifact
from gcro.models.metering import MeteredGateway, UsageCollector
from gcro.models.user_adapter import UserModelAdapter
from gcro.retrieval import BM25Retriever
from gcro.scoring.scorer import PENALTY_NAMES, REWARD_NAMES, ScorerWeights
from gcro.scoring.tune import TuningCandidate, WeightTuner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset", default="hotpotqa")
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--workers", type=positive_worker_count, default=32)
    parser.add_argument("--questions", type=positive_worker_count, default=2)
    args = parser.parse_args()
    root = args.output_root.expanduser().resolve()
    if "smoke" not in root.parts:
        raise ValueError("Diagnostic output must be nested inside a smoke directory")
    if root.exists():
        raise FileExistsError(f"Use a new diagnostic output root: {root}")
    root.mkdir(parents=True)
    raw = ExperimentConfig.from_files(args.config).data
    raw["paths"]["artifact_root"] = str(root / "artifacts")
    raw["paths"]["run_root"] = str(root / "runs")
    raw["splits"] = {"tune_size": args.questions, "test_size": 1, "subsets": {}}
    raw["scoring"]["tuning_scope"] = "diagnostic_split_only"
    config_path = root / "diagnostic_config.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    config = ExperimentConfig.from_files(config_path)
    data_root = root / "artifacts" / "data"
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("prepare_data.py")),
         "--config", str(config_path), "--dataset", args.dataset],
        check=True,
    )
    selection = load_id_selection(selection_path(data_root, args.dataset, "tune"))
    examples = load_prepared_examples(
        data_root / args.dataset / "prepared" / "tune.jsonl", selection.question_ids
    )
    models = args.models or [
        "llama3-8b-instruct", "qwen2.5-7b-instruct", "qwen2.5-32b-instruct"
    ]
    baseline_weights = ScorerWeights(
        rewards={name: 1 / 7 for name in REWARD_NAMES},
        penalties={name: 1 / 7 for name in PENALTY_NAMES},
        tuning_scope="diagnostic_initial_uniform_weights",
    )

    def process(example):
        collector = UsageCollector()
        gateway = MeteredGateway(UserModelAdapter(), collector)
        question_root = root / "questions" / stable_hash(example.question_id)[:24]
        started = time.perf_counter()
        report = {
            "question_id": example.question_id,
            "purpose": "real_input_diagnostic_only_not_a_paper_result",
            "models": {},
        }
        stage = "retrieval"

        def save_stage(name, value):
            write_json(question_root / f"{name}.json", value)
            print(json.dumps({"question_id": example.question_id, "completed": name}), flush=True)

        try:
            retrieval = config.require("retrieval.primary")
            hits = BM25Retriever(
                top_k=retrieval["top_k"], k1=retrieval["k1"], b=retrieval["b"],
                tokenizer_name=retrieval["tokenizer"],
            ).retrieve(example)
            save_stage("retrieval", [asdict(hit) for hit in hits])
            stage = "fixed_kg"
            graph = build_graph_stage_record(example, hits, gateway, config)
            save_stage("fixed_kg", asdict(graph))
            for model in models:
                model_report = {}
                report["models"][model] = model_report
                try:
                    generator = make_candidate_generator(gateway, config, model)
                    stage = f"{model}.graph_candidates"
                    candidates = generate_graph_candidates(example, hits, graph, generator)
                    save_stage(stage, [asdict(candidate) for candidate in candidates])
                    stage = f"{model}.no_graph_candidates"
                    no_graph = generate_no_graph_candidates(example, hits, generator)
                    save_stage(stage, [asdict(candidate) for candidate in no_graph])
                    stage = f"{model}.constraints_and_regeneration"
                    pipeline = make_gcro_pipeline(gateway, config, model, baseline_weights)
                    result = pipeline.run_question(
                        example, hits, graph.graph, graph.analysis, graph.query_graph,
                        candidates=candidates,
                    )
                    save_stage(stage, asdict(result))
                    stage = f"{model}.diagnostic_tuning_and_cached_replay"
                    decisions = {
                        value.candidate_index: value
                        for value in result.constraint_run.all_decisions
                    }
                    tuning_rows = []
                    for candidate in result.constraint_run.selection_candidates:
                        metrics = score_answer(candidate.answer, example.answers)
                        tuning_rows.append(TuningCandidate(
                            candidate,
                            pipeline.feature_extractor.extract(
                                candidate, decisions[candidate.candidate_index],
                                hits, graph.graph, graph.query_graph,
                            ),
                            bool(metrics.exact_match), metrics.token_f1,
                        ))
                    tuned = WeightTuner(
                        grid_step=float(config.require("scoring.tuning.grid_step")),
                        tuning_scope="diagnostic_single_question_only_not_formal",
                    ).tune({example.question_id: tuning_rows})
                    before_replay = len(collector.records)
                    replay = make_gcro_pipeline(gateway, config, model, tuned.weights).run_question(
                        example, hits, graph.graph, graph.analysis, graph.query_graph,
                        candidates=candidates,
                        regeneration_candidates=result.constraint_run.regeneration_candidates,
                    )
                    if len(collector.records) != before_replay:
                        raise RuntimeError("Cached replay unexpectedly made model calls")
                    save_stage(stage, {
                        "weights": asdict(tuned.weights),
                        "evaluated_weight_vectors": tuned.evaluated_weight_vectors,
                        "cached_replay": asdict(replay),
                    })
                    model_report.update(status="passed", graph_candidates=len(candidates),
                                        no_graph_candidates=len(no_graph),
                                        regeneration_used=result.constraint_run.regeneration_used)
                except Exception as exc:
                    model_report.update(status="failed", stage=stage, error=repr(exc),
                                        traceback=traceback.format_exc())
                finally:
                    save_stage(f"{model}.summary", model_report)
                    save_stage("usage", [asdict(value) for value in collector.records])
            report["status"] = (
                "passed" if all(value["status"] == "passed" for value in report["models"].values())
                else "failed"
            )
        except Exception as exc:
            report.update(status="failed", stage=stage, error=repr(exc),
                          traceback=traceback.format_exc())
        finally:
            report["wall_clock_seconds"] = time.perf_counter() - started
            report["length_finished_requests"] = sum(
                value.metadata.get("finish_reason") == "length" for value in collector.records
            )
            save_stage("usage", [asdict(value) for value in collector.records])
            save_stage("summary", report)
        return report

    reports = list(ordered_parallel_map(process, examples, workers=args.workers))
    passed = all(report["status"] == "passed" for report in reports)
    write_json_artifact(
        root / "summary.json",
        {"purpose": "diagnostic_only_not_formal_or_performance_estimate",
         "status": "passed" if passed else "failed", "questions": reports},
        stage="smoke_core_pipeline", config=config.data,
        metadata={"workers": args.workers, "formal_campaign": False},
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
