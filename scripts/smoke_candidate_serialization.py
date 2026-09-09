#!/usr/bin/env python3
"""Gold-free candidate/constraint diagnostics using existing smoke retrieval and KG.

No retrieval, KG extraction, QA evaluation, or weight tuning is performed. The
existing constraint/regeneration pipeline uses fixed uniform diagnostic weights.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gcro.concurrency import ordered_parallel_map, positive_worker_count
from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection, selection_path
from gcro.experiments.core import (
    GraphStageRecord,
    generate_graph_candidates,
    generate_no_graph_candidates,
    graph_stage_record_from_dict,
    make_candidate_generator,
    make_gcro_pipeline,
)
from gcro.io import file_sha256, stable_hash, write_json
from gcro.models.metering import MeteredGateway, UsageCollector
from gcro.models.request_journal import ModelRequestJournal
from gcro.models.user_adapter import UserModelAdapter
from gcro.routing.policy import route_question
from gcro.scoring.scorer import PENALTY_NAMES, REWARD_NAMES, ScorerWeights
from gcro.serde import retrieval_hit_from_dict
from gcro.types import Document, QAExample, RetrievalHit

PUBLIC_FIELDS = ("question_id", "question", "dataset", "split")


@dataclass
class SmokeInput:
    public: dict[str, str]
    hits: list[RetrievalHit]
    graph: GraphStageRecord
    hashes: dict[str, str]

    def example(self) -> QAExample:
        # Required annotation fields contain constants, never prepared annotations.
        return QAExample(
            **self.public,
            documents=[Document(hit.document_id, hit.title, hit.text) for hit in self.hits],
            answers=[],
            gold_surface_type="unknown",
            gold_reasoning_type="unknown",
            pred_constraint_policy=route_question(self.public["question"]).policy,
        )


def _smoke_path(value: Path) -> Path:
    path = value.expanduser().resolve()
    if "smoke" not in path.parts:
        raise ValueError(f"Both source and output must be in a smoke namespace: {path}")
    return path


def load_inputs(
    source_root: Path, dataset: str, question_ids: list[str] | None
) -> tuple[list[SmokeInput], dict[str, Any]]:
    source_root = _smoke_path(source_root)
    data_root = source_root / "artifacts" / "data"
    ids_path = selection_path(data_root, dataset, "tune")
    selection = load_id_selection(ids_path)
    expected = list(selection.question_ids) if question_ids is None else list(question_ids)
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("Selected question IDs must be nonempty and unique")
    if not set(expected) <= set(selection.question_ids):
        raise ValueError("Explicit question IDs must belong to the frozen source selection")
    prepared = data_root / dataset / "prepared" / f"{selection.root_split}.jsonl"
    public_rows: dict[str, dict[str, str]] = {}
    with prepared.open(encoding="utf-8") as handle:
        for line in handle:
            raw = json.loads(line)
            qid = raw["question_id"]
            if qid not in expected:
                continue
            if qid in public_rows:
                raise ValueError(f"Duplicate prepared question ID: {qid}")
            public = {key: raw[key] for key in PUBLIC_FIELDS}
            if any(not isinstance(value, str) or not value.strip() for value in public.values()):
                raise ValueError(f"Invalid public question fields: {qid}")
            if public["dataset"] != dataset or public["split"] != selection.root_split:
                raise ValueError(f"Prepared question dataset/split mismatch: {qid}")
            public_rows[qid] = public
    missing = [qid for qid in expected if qid not in public_rows]
    for qid in expected:
        directory = source_root / "questions" / stable_hash(qid)[:24]
        missing.extend(
            f"{qid}/{name}"
            for name in ("retrieval.json", "fixed_kg.json")
            if not (directory / name).is_file()
        )
    if missing:
        raise FileNotFoundError(
            f"Requested denominator is {len(expected)}; missing inputs: {missing}"
        )
    inputs = []
    for qid in expected:
        directory = source_root / "questions" / stable_hash(qid)[:24]
        retrieval_path, graph_path = directory / "retrieval.json", directory / "fixed_kg.json"
        hits = [retrieval_hit_from_dict(row) for row in json.loads(retrieval_path.read_text())]
        if not hits or [hit.rank for hit in hits] != list(range(1, len(hits) + 1)):
            raise ValueError(f"Invalid or missing ordered retrieval hits: {qid}")
        if len({hit.document_id for hit in hits}) != len(hits):
            raise ValueError(f"Duplicate retrieval documents: {qid}")
        if any(hit.question_id != qid or not math.isfinite(hit.score) for hit in hits):
            raise ValueError(f"Retrieval identity/score mismatch: {qid}")
        graph = graph_stage_record_from_dict(json.loads(graph_path.read_text()))
        if graph.question_id != qid:
            raise ValueError(f"Fixed graph identity mismatch: {qid}")
        if graph.analysis.metadata.get("question_sha256") != stable_hash(
            public_rows[qid]["question"]
        ):
            raise ValueError(f"Fixed graph was analyzed from a different question: {qid}")
        evidence_ids = {hit.document_id for hit in hits}
        graph_document_ids = {
            document_id
            for entity in graph.graph.entities
            for document_id in entity.source_document_ids
        } | {triple.source_document_id for triple in graph.graph.triples}
        if not graph_document_ids <= evidence_ids:
            raise ValueError(f"Fixed graph contains documents outside saved retrieval: {qid}")
        inputs.append(
            SmokeInput(
                public_rows[qid],
                hits,
                graph,
                {
                    "public_question": stable_hash(public_rows[qid]),
                    "retrieval": file_sha256(retrieval_path),
                    "fixed_kg": file_sha256(graph_path),
                },
            )
        )
    return inputs, {
        "source_root": str(source_root),
        "selection_ids_sha256": file_sha256(ids_path),
        "source_selection_count": len(selection.question_ids),
        "selected_question_ids": expected,
        "expected_questions": len(expected),
        "prepared_fields_used": list(PUBLIC_FIELDS),
        "gold_fields_used": [],
        "inputs": {item.public["question_id"]: item.hashes for item in inputs},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--dataset", default="2wikimultihopqa")
    parser.add_argument("--model", choices=sorted(UserModelAdapter.CHAT_ENDPOINTS), required=True)
    parser.add_argument("--question-id", action="append", dest="question_ids")
    parser.add_argument("--workers", type=positive_worker_count, default=32)
    parser.add_argument(
        "--validate-only", action="store_true", help="Validate all inputs; zero calls"
    )
    args = parser.parse_args()
    source, root = _smoke_path(args.source_root), _smoke_path(args.output_root)
    if root == source or root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError("Source and output smoke roots must be disjoint")
    if root.exists():
        raise FileExistsError(f"Use a new output root: {root}")
    inputs, source_manifest = load_inputs(source, args.dataset, args.question_ids)
    config = ExperimentConfig.from_files(args.config)
    if config.require("generation.max_output_tokens") != 256:
        raise ValueError("This serialization diagnostic requires the frozen 256-token budget")
    if config.require("generation.max_json_repair_attempts") != 1:
        raise ValueError("This serialization diagnostic requires the frozen one-repair budget")
    magnitude = 1 / (len(REWARD_NAMES) + len(PENALTY_NAMES))
    weights = ScorerWeights(
        rewards={name: magnitude for name in REWARD_NAMES},
        penalties={name: magnitude for name in PENALTY_NAMES},
        tuning_scope="diagnostic_fixed_uniform_no_tuning",
    )
    root.mkdir(parents=True)
    manifest = {
        **source_manifest,
        "purpose": "candidate_serialization_diagnostic_not_formal_or_qa",
        "model": args.model,
        "workers": args.workers,
        "config": config.data,
        "uniform_weights": asdict(weights),
        "kg_calls": 0,
        "qa_evaluation": False,
        "scorer_tuning": False,
        "source_script_sha256": file_sha256(__file__),
    }
    write_json(root / "input_manifest.json", manifest)
    if args.validate_only:
        write_json(
            root / "summary.json",
            {
                "status": "inputs_validated_only",
                "expected_questions": len(inputs),
                "model_service_calls": 0,
                "question_ids": source_manifest["selected_question_ids"],
            },
        )
        print(json.dumps({"status": "inputs_validated_only", "questions": len(inputs)}))
        return

    def process(item: SmokeInput) -> dict[str, Any]:
        example = item.example()
        question_root = root / "questions" / stable_hash(example.question_id)[:24]
        collector = UsageCollector()
        adapter = UserModelAdapter()
        adapter.request_journal = ModelRequestJournal(root / "model_requests")
        gateway = MeteredGateway(adapter, collector)
        started = time.perf_counter()
        report: dict[str, Any] = {
            "question_id": example.question_id,
            "model_id": args.model,
            "stages": {},
            "input_hashes": item.hashes,
            "gold_fields_used": [],
        }
        write_json(question_root / "public_question.json", item.public)
        generator = make_candidate_generator(gateway, config, args.model)
        candidates = None
        for stage in ("graph_candidates", "no_graph_candidates", "constraints_and_regeneration"):
            try:
                if stage == "graph_candidates":
                    candidates = generate_graph_candidates(
                        example, item.hits, item.graph, generator
                    )
                    value = [asdict(candidate) for candidate in candidates]
                elif stage == "no_graph_candidates":
                    no_graph = generate_no_graph_candidates(example, item.hits, generator)
                    value = [asdict(candidate) for candidate in no_graph]
                else:
                    if candidates is None:
                        report["stages"][stage] = {"status": "blocked_by_graph_candidate_failure"}
                        continue
                    pipeline = make_gcro_pipeline(gateway, config, args.model, weights)
                    result = pipeline.run_question(
                        example,
                        item.hits,
                        item.graph.graph,
                        item.graph.analysis,
                        item.graph.query_graph,
                        candidates=candidates,
                    )
                    value = asdict(result)
                    report["regeneration_used"] = result.constraint_run.regeneration_used
                if stage.endswith("candidates") and len(value) != 5:
                    raise ValueError(f"{stage} did not return exactly five candidates")
                write_json(question_root / f"{stage}.json", value)
                report["stages"][stage] = {"status": "passed"}
            except Exception as exc:
                report["stages"][stage] = {
                    "status": "failed",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
            finally:
                write_json(question_root / "usage.json", [asdict(row) for row in collector.records])
                write_json(question_root / "progress.json", report)
        report["status"] = (
            "passed"
            if all(stage["status"] == "passed" for stage in report["stages"].values())
            else "failed"
        )
        report["wall_clock_seconds"] = time.perf_counter() - started
        report["length_finished_requests"] = sum(
            row.metadata.get("finish_reason") == "length" for row in collector.records
        )
        report["completed_model_calls"] = sum(row.calls for row in collector.records)
        write_json(question_root / "summary.json", report)
        print(
            json.dumps({"question_id": example.question_id, "status": report["status"]}), flush=True
        )
        return report

    reports = list(ordered_parallel_map(process, inputs, workers=args.workers))
    assert len(reports) == len(inputs)
    passed = sum(report["status"] == "passed" for report in reports)
    summary = {
        "purpose": manifest["purpose"],
        "status": "passed" if passed == len(inputs) else "failed",
        "expected_questions": len(inputs),
        "processed_questions": len(reports),
        "passed_questions": passed,
        "failed_questions": len(inputs) - passed,
        "model_id": args.model,
        "workers": args.workers,
        "questions": reports,
        "kg_calls": 0,
        "qa_evaluation": False,
        "scorer_tuning": False,
    }
    write_json(root / "summary.json", summary)
    if passed != len(inputs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
