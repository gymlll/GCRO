#!/usr/bin/env python3
"""Attach graph-predicate outcomes to saved baseline or GCRO answers."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from gcro.config import ExperimentConfig, default_config_path
from gcro.constraints import ConstraintEngine
from gcro.data import load_id_selection
from gcro.data.serialization import load_prepared_examples
from gcro.evaluation.structural import candidate_from_saved, decision_payload, evaluate_saved_answer
from gcro.experiments.core import load_graph_stage_records
from gcro.io import (
    canonical_json,
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_artifact,
)


def _unwrap(row: Mapping[str, Any], kind: str) -> tuple[Mapping[str, Any], list[Mapping[str, Any]]]:
    if kind == "gcro_question_results":
        result = row.get("result", row)
        if not isinstance(result, Mapping):
            raise ValueError("GCRO question-result row has an invalid nested result")
        prediction = result.get("prediction")
        candidates = result.get("initial_candidates")
        if not isinstance(prediction, Mapping) or not isinstance(candidates, list):
            raise ValueError("GCRO question result requires prediction and initial_candidates")
        return prediction, candidates
    candidates = row.get("candidates", [])
    if not isinstance(candidates, list):
        raise ValueError("Baseline result candidates must be a list")
    return row, candidates


def _field(row: Mapping[str, Any], name: str) -> object | None:
    if name in row:
        return row[name]
    metadata = row.get("metadata")
    return metadata.get(name) if isinstance(metadata, Mapping) else None


def _require_upstream_hash(
    *,
    input_hashes: Mapping[str, str],
    keys: tuple[str, ...],
    expected: str,
    label: str,
) -> None:
    observed = {str(input_hashes[key]) for key in keys if key in input_hashes}
    if observed != {expected}:
        raise ValueError(
            f"{label} is not derived from the supplied artifact; "
            f"expected_sha256={expected}, observed={sorted(observed)}"
        )


def _validate_exact_group_coverage(
    rows: list[dict[str, object]], expected_ids: list[str]
) -> None:
    expected = set(expected_ids)
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["method"]), str(row["replicate_id"]))].append(
            str(row["question_id"])
        )
    if not grouped:
        raise ValueError("Reliability source contains no method/replicate groups")
    for identity, question_ids in sorted(grouped.items()):
        if len(question_ids) != len(set(question_ids)):
            raise ValueError(f"Reliability source group {identity} contains duplicate questions")
        observed = set(question_ids)
        if observed != expected:
            raise ValueError(
                "Every source method/replicate is an all-question report point and must exactly "
                f"match the published selection; group={identity}, "
                f"missing={sorted(expected - observed)[:5]}, "
                f"extra={sorted(observed - expected)[:5]}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--selection-ids", type=Path, required=True)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--retriever", required=True)
    parser.add_argument(
        "--input-kind",
        choices=("gcro_question_results", "baseline_results"),
        required=True,
    )
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    config = ExperimentConfig.from_files(args.config)
    selection = load_id_selection(args.selection_ids)
    examples_manifest = validate_artifact(args.examples)
    graphs_manifest = validate_artifact(args.graphs)
    input_manifest = validate_artifact(args.input)
    if examples_manifest.stage != "prepare_dataset":
        raise ValueError(
            "Reliability examples must come from the prepare_dataset artifact stage"
        )
    selection_sha256 = file_sha256(args.selection_ids)
    selection_ids_sha256 = stable_hash(selection.question_ids)
    selection_id_set_sha256 = stable_hash(sorted(selection.question_ids))
    examples_sha256 = examples_manifest.output_sha256
    graphs_sha256 = graphs_manifest.output_sha256
    input_sha256 = input_manifest.output_sha256

    entity = config.require("constraints.entity_path")
    comparison = config.require("constraints.comparison")
    engine = ConstraintEngine(
        maximum_path_length=int(entity["maximum_path_length"]),
        entity_match_threshold=float(entity["answer_entity_match_threshold"]),
        fail_closed_comparison=bool(comparison["fail_closed_when_inconclusive"]),
    )
    all_examples = load_prepared_examples(args.examples)
    example_ids = [example.question_id for example in all_examples]
    if example_ids != selection.question_ids:
        raise ValueError(
            "Reliability examples must be the ordered published selection exactly; "
            f"missing={sorted(set(selection.question_ids) - set(example_ids))[:5]}, "
            f"extra={sorted(set(example_ids) - set(selection.question_ids))[:5]}"
        )
    invalid_examples = [
        example.question_id
        for example in all_examples
        if example.dataset != selection.dataset or example.split != selection.root_split
    ]
    if invalid_examples:
        raise ValueError(
            "Reliability examples disagree with selection dataset/root split: "
            f"{invalid_examples[:5]}"
        )
    if examples_manifest.input_hashes.get("id_selection") != selection_sha256:
        raise ValueError(
            "Reliability examples manifest is not bound to the supplied published selection"
        )
    example_by_id = {example.question_id: example for example in all_examples}
    graph_by_id = load_graph_stage_records(args.graphs)
    if set(graph_by_id) != set(example_by_id):
        raise ValueError(
            "Reliability graph/example IDs must match exactly; "
            f"missing_graph={sorted(set(example_by_id) - set(graph_by_id))[:5]}, "
            f"extra_graph={sorted(set(graph_by_id) - set(example_by_id))[:5]}"
        )

    input_rows = list(iter_jsonl(args.input))
    if not input_rows:
        raise ValueError("Reliability source artifact contains no rows")
    input_metadata = input_manifest.metadata or {}
    expected_input_context = {
        "dataset": selection.dataset,
        "selection": selection.name,
        "retriever": args.retriever,
        "question_ids_hash": selection_ids_sha256,
    }
    for name, expected in expected_input_context.items():
        if input_metadata.get(name) != expected:
            raise ValueError(
                f"Reliability source manifest has incompatible {name}: "
                f"{input_metadata.get(name)!r} != {expected!r}"
            )
    declared_model_id = str(input_metadata.get("model_id", "")).strip()
    if not declared_model_id:
        raise ValueError("Reliability source manifest must declare one model_id")
    generation_retrieval_sha256 = input_manifest.input_hashes.get("retrieval")
    if not generation_retrieval_sha256 or len(generation_retrieval_sha256) != 64 or any(
        character not in "0123456789abcdef"
        for character in generation_retrieval_sha256
    ):
        raise ValueError(
            "Reliability source manifest lacks a valid retrieval artifact SHA-256"
        )
    if (
        args.input_kind == "baseline_results"
        and input_metadata.get("root_split") != selection.root_split
    ):
        raise ValueError("Baseline source manifest has an incompatible root_split")

    if args.input_kind == "gcro_question_results":
        _require_upstream_hash(
            input_hashes=input_manifest.input_hashes,
            keys=("prepared",),
            expected=examples_sha256,
            label="GCRO question-results artifact",
        )
        _require_upstream_hash(
            input_hashes=input_manifest.input_hashes,
            keys=("id_selection",),
            expected=selection_sha256,
            label="GCRO question-results selection",
        )
        if graphs_manifest.stage == "noise_graphs":
            if input_manifest.stage != "run_graph_noise":
                raise ValueError(
                    "A noise graph artifact requires run_graph_noise question results"
                )
            _require_upstream_hash(
                input_hashes=graphs_manifest.input_hashes,
                keys=("question_results",),
                expected=input_sha256,
                label="Noise graph artifact",
            )
            graph_rows = {
                str(row.get("question_id", "")): row for row in iter_jsonl(args.graphs)
            }
            for row in input_rows:
                question_id = str(row.get("question_id", ""))
                embedded = row.get("graph_stage")
                if not isinstance(embedded, Mapping):
                    raise ValueError(
                        f"Noise question result {question_id} lacks its embedded graph_stage"
                    )
                if question_id not in graph_rows or canonical_json(embedded) != canonical_json(
                    graph_rows[question_id]
                ):
                    raise ValueError(
                        "Noise graph artifact does not reproduce the graph embedded in its "
                        f"question result: {question_id}"
                    )
        else:
            if graphs_manifest.stage != "extract_kg":
                raise ValueError(
                    "Standard GCRO reliability requires an extract_kg graph artifact"
                )
            if input_manifest.stage != "run_gcro":
                raise ValueError(
                    "Standard GCRO reliability requires run_gcro question results"
                )
            _require_upstream_hash(
                input_hashes=input_manifest.input_hashes,
                keys=("graphs",),
                expected=graphs_sha256,
                label="GCRO question-results graph",
            )
            _require_upstream_hash(
                input_hashes=graphs_manifest.input_hashes,
                keys=("id_selection",),
                expected=selection_sha256,
                label="GCRO graph selection",
            )
            _require_upstream_hash(
                input_hashes=graphs_manifest.input_hashes,
                keys=("prepared",),
                expected=examples_sha256,
                label="GCRO graph examples",
            )
            graph_retrieval_sha256 = graphs_manifest.input_hashes.get("retrieval")
            if (
                not graph_retrieval_sha256
                or input_manifest.input_hashes.get("retrieval")
                != graph_retrieval_sha256
            ):
                raise ValueError(
                    "GCRO question results and graph must use the same retrieval artifact"
                )
    else:
        if input_manifest.stage != "run_baselines":
            raise ValueError(
                "Baseline reliability requires a run_baselines result artifact"
            )
        if graphs_manifest.stage != "extract_kg":
            raise ValueError(
                "Baseline structural evaluation requires an extract_kg graph artifact"
            )
        _require_upstream_hash(
            input_hashes=input_manifest.input_hashes,
            keys=("questions",),
            expected=examples_sha256,
            label="Baseline result questions",
        )
        _require_upstream_hash(
            input_hashes=input_manifest.input_hashes,
            keys=("selection_ids",),
            expected=selection_sha256,
            label="Baseline result selection",
        )
        _require_upstream_hash(
            input_hashes=graphs_manifest.input_hashes,
            keys=("prepared",),
            expected=examples_sha256,
            label="Structural-evaluation graph examples",
        )
        _require_upstream_hash(
            input_hashes=graphs_manifest.input_hashes,
            keys=("id_selection",),
            expected=selection_sha256,
            label="Structural-evaluation graph selection",
        )
        graph_retrieval_sha256 = graphs_manifest.input_hashes.get("retrieval")
        if (
            not graph_retrieval_sha256
            or input_manifest.input_hashes.get("retrieval") != graph_retrieval_sha256
        ):
            raise ValueError(
                "Baseline results and structural graph must use the same retrieval artifact"
            )

    output: list[dict[str, object]] = []
    identities: set[tuple[str, str, str]] = set()
    for row in input_rows:
        prediction, raw_candidates = _unwrap(row, args.input_kind)
        outer_question_id = str(row.get("question_id", "")).strip()
        nested_question_id = str(prediction.get("question_id", "")).strip()
        if not outer_question_id or not nested_question_id:
            raise ValueError("Saved reliability source rows require a non-empty question_id")
        if nested_question_id != outer_question_id:
            raise ValueError(
                "Saved reliability source contains mixed outer/prediction question IDs: "
                f"{outer_question_id!r} != {nested_question_id!r}"
            )
        question_id = nested_question_id
        if question_id not in example_by_id:
            raise ValueError(f"Saved answer has no selected example/graph: {question_id}")
        method = str(prediction.get("method", "")).strip()
        if not method:
            raise ValueError(f"Saved answer {question_id} has no method")
        raw_replicate_id = _field(prediction, "replicate_id")
        if raw_replicate_id is None:
            raw_replicate_id = _field(row, "replicate_id")
        replicate_id = str(raw_replicate_id or "").strip()
        if not replicate_id:
            raise ValueError(f"Saved answer {question_id}/{method} has no replicate_id")
        if args.input_kind == "gcro_question_results":
            if replicate_id != "deterministic":
                raise ValueError(
                    f"GCRO source has invalid replicate_id: {replicate_id}"
                )
            if graphs_manifest.stage == "extract_kg":
                if method != "gcro":
                    raise ValueError(
                        f"Standard GCRO reliability requires method='gcro', got {method!r}"
                    )
            else:
                noise_kind = str(_field(prediction, "noise_kind") or "")
                raw_noise_rate = _field(prediction, "noise_rate")
                if noise_kind not in {"deletion", "injection"} or isinstance(
                    raw_noise_rate, bool
                ):
                    raise ValueError(
                        f"Noise GCRO source {question_id} has invalid noise provenance"
                    )
                try:
                    noise_rate = float(raw_noise_rate)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Noise GCRO source {question_id} has invalid noise_rate"
                    ) from exc
                percent = round(noise_rate * 100)
                if (
                    not math.isfinite(noise_rate)
                    or not 0.0 <= noise_rate <= 1.0
                    or abs(noise_rate * 100 - percent) > 1e-9
                    or method != f"gcro_noise_{noise_kind}_{percent:02d}pct"
                ):
                    raise ValueError(
                        f"Noise GCRO method/provenance mismatch for {question_id}: {method!r}"
                    )
        elif (
            method == "gcro" or method.startswith("gcro_noise_")
        ) and replicate_id != "deterministic":
            raise ValueError(f"Deterministic GCRO source has invalid replicate_id: {replicate_id}")
        identity = (question_id, method, replicate_id)
        if identity in identities:
            raise ValueError(f"Duplicate saved reliability input identity: {identity}")
        identities.add(identity)
        raw_model_id = prediction.get("model_id")
        if not isinstance(raw_model_id, str) or not raw_model_id.strip():
            raise ValueError(f"Saved answer {question_id}/{method} has no model_id")
        model_id = raw_model_id.strip()
        if model_id != declared_model_id:
            raise ValueError(
                f"Saved answer model mismatch for {question_id}: "
                f"{model_id!r} != {declared_model_id!r}"
            )
        recorded_dataset = _field(prediction, "dataset")
        if (
            recorded_dataset is not None
            and str(recorded_dataset) != example_by_id[question_id].dataset
        ):
            raise ValueError(
                f"Saved prediction dataset mismatch for {question_id}: "
                f"{recorded_dataset!r} != {example_by_id[question_id].dataset!r}"
            )
        recorded_split = _field(prediction, "split")
        if recorded_split is not None and str(recorded_split) != selection.root_split:
            raise ValueError(
                f"Saved prediction split mismatch for {question_id}: "
                f"{recorded_split!r} != {selection.root_split!r}"
            )
        recorded_retriever = _field(prediction, "retriever")
        if recorded_retriever is not None and str(recorded_retriever) != args.retriever:
            raise ValueError(
                f"Saved prediction retriever mismatch for {question_id}: "
                f"{recorded_retriever!r} != {args.retriever!r}"
            )
        raw_fallback_used = _field(prediction, "fallback_used")
        if raw_fallback_used is None:
            if args.input_kind == "gcro_question_results":
                raise ValueError(
                    f"GCRO source {question_id} must explicitly record fallback_used"
                )
            fallback_used = False
        elif not isinstance(raw_fallback_used, bool):
            raise ValueError(
                f"Saved prediction {question_id}/{method} has non-Boolean fallback_used"
            )
        else:
            fallback_used = raw_fallback_used
        example, graph_record = example_by_id[question_id], graph_by_id[question_id]

        final_candidate = candidate_from_saved(
            prediction,
            question_id=question_id,
            candidate_index=10_000,
            model_id=model_id,
        )
        violation, applicable, unresolved, final_decision = evaluate_saved_answer(
            final_candidate, example, graph_record, engine
        )
        candidates: list[dict[str, object]] = []
        for index, raw_candidate in enumerate(raw_candidates):
            if not isinstance(raw_candidate, Mapping):
                raise ValueError(f"Invalid saved candidate for {question_id} at {index}")
            candidate_index = int(raw_candidate.get("candidate_index", index))
            candidate = candidate_from_saved(
                raw_candidate,
                question_id=question_id,
                candidate_index=candidate_index,
                model_id=model_id,
            )
            (
                candidate_violation,
                candidate_applicable,
                candidate_unresolved,
                decision,
            ) = evaluate_saved_answer(candidate, example, graph_record, engine)
            candidates.append(
                {
                    **dict(raw_candidate),
                    "answer": candidate.answer,
                    "candidate_id": str(
                        raw_candidate.get("candidate_id", f"c{candidate_index}")
                    ),
                    "candidate_index": candidate_index,
                    "structural_violation": candidate_violation,
                    "structural_applicable": candidate_applicable,
                    "structural_unresolved": candidate_unresolved,
                    "structural_decision": decision_payload(decision),
                }
            )
        output.append(
            {
                **dict(prediction),
                "question_id": question_id,
                "method": method,
                "model_id": model_id,
                "retriever": args.retriever,
                "replicate_id": replicate_id,
                "selection": selection.name,
                "selection_ids_sha256": selection_ids_sha256,
                "selection_id_set_sha256": selection_id_set_sha256,
                "generation_source_sha256": input_sha256,
                "structural_graph_sha256": graphs_sha256,
                "fallback_used": fallback_used,
                "structural_violation": violation,
                "structural_applicable": applicable,
                "structural_unresolved": unresolved,
                "structural_decision": decision_payload(final_decision),
                "candidates": candidates,
                "metadata": {
                    **(
                        dict(prediction.get("metadata", {}))
                        if isinstance(prediction.get("metadata"), Mapping)
                        else {}
                    ),
                    "dataset": example.dataset,
                    "split": example.split,
                    "pred_constraint_policy": example.pred_constraint_policy,
                    "selection": selection.name,
                    "selection_ids_sha256": selection_ids_sha256,
                    "selection_id_set_sha256": selection_id_set_sha256,
                    "generation_source_sha256": input_sha256,
                    "structural_graph_sha256": graphs_sha256,
                },
            }
        )

    _validate_exact_group_coverage(output, selection.question_ids)
    expected_ids = set(example_by_id)
    observed_ids = {str(row["question_id"]) for row in output}
    if not observed_ids <= expected_ids:
        raise AssertionError("Unexpected reliability IDs after validated join")
    if args.input_kind == "gcro_question_results" and observed_ids != expected_ids:
        raise ValueError(
            "GCRO reliability input must cover all selected examples; "
            f"missing={sorted(expected_ids - observed_ids)[:5]}"
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    common = {
        "all": output,
        "non_fallback": [row for row in output if not bool(row["fallback_used"])],
        "fallback": [row for row in output if bool(row["fallback_used"])],
    }
    hashes = {
        "published_selection": selection_sha256,
        "examples": examples_sha256,
        "graphs": graphs_sha256,
        "input": input_sha256,
    }
    current_hashes = {
        "published_selection": file_sha256(args.selection_ids),
        "examples": file_sha256(args.examples),
        "graphs": file_sha256(args.graphs),
        "input": file_sha256(args.input),
    }
    if current_hashes != hashes:
        raise ValueError(
            "Reliability preparation sources changed during structural evaluation"
        )
    for report_subset, rows in common.items():
        write_artifact(
            args.output_root / f"{report_subset}.jsonl",
            rows,
            stage="prepare_reliability_inputs",
            config={
                "config_hash": config.hash,
                "input_kind": args.input_kind,
                "retriever": args.retriever,
                "report_subset": report_subset,
                "selection": selection.name,
                "selection_name": selection.name,
                "selection_ids_sha256": selection_ids_sha256,
                "selection_id_set_sha256": selection_id_set_sha256,
                "constraint_definition": config.require("constraints"),
            },
            input_hashes=hashes,
            metadata={
                "structural_predicate_gold_free": True,
                "soft_only_structural_applicable": False,
                "inconclusive_hard_decisions_reported_as_unresolved": True,
                "source_kind": args.input_kind,
                "report_subset": report_subset,
                "run_mode": (
                    "graph_noise" if graphs_manifest.stage == "noise_graphs" else "standard"
                ),
                "dataset": selection.dataset,
                "root_split": selection.root_split,
                "model_id": declared_model_id,
                "retriever": args.retriever,
                "selection": selection.name,
                "selection_ids_sha256": selection_ids_sha256,
                "selection_id_set_sha256": selection_id_set_sha256,
                "generation_source_sha256": input_sha256,
                "structural_graph_sha256": graphs_sha256,
                "generation_retrieval_sha256": generation_retrieval_sha256,
            },
        )


if __name__ == "__main__":
    main()
