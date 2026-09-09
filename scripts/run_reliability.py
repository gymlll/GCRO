#!/usr/bin/env python3
"""Run MiniCheck (or another independent NLI verifier) over saved answers.

Response aggregates and sentence scores are written to separate artifacts.  This script performs
model inference only when explicitly invoked from the isolated reliability environment.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from gcro.baselines import (
    BaselineDocument,
    group_retrieval_hits,
    project_baseline_input,
)
from gcro.baselines.prompts import FIVE_REASONING_STRATEGIES
from gcro.data import load_id_selection
from gcro.io import (
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_artifact,
)
from gcro.models.user_adapter import UserModelAdapter
from gcro.reliability import (
    MiniCheckVerifier,
    NLIVerifier,
    ReliabilityEvaluator,
    ReliabilityRequest,
    nltk_sentence_splitter,
    regex_sentence_splitter,
)
from gcro.reliability.claims import QAClaimVerbalizer
from gcro.store import QuestionArtifactStore

REPORT_POINTS = (
    "baseline_final",
    "gcro_pre_filter",
    "gcro_final_non_fallback",
    "gcro_final_all",
    "gcro_fallback",
)


def _field(row: Mapping[str, Any], name: str) -> object | None:
    if name in row:
        return row[name]
    metadata = row.get("metadata")
    return metadata.get(name) if isinstance(metadata, Mapping) else None


def _validate_method_mode(
    prediction: Mapping[str, Any], *, report_point: str, run_mode: str
) -> tuple[str, str, float] | None:
    method = str(prediction.get("method", ""))
    if not report_point.startswith("gcro_"):
        return None
    if run_mode == "standard":
        if method != "gcro":
            raise ValueError(
                f"GCRO report point {report_point} requires method='gcro', got {method!r}"
            )
        if str(prediction.get("replicate_id", "")) != "deterministic":
            raise ValueError("Standard GCRO reliability requires replicate_id='deterministic'")
        return None
    kind = str(_field(prediction, "noise_kind") or "")
    raw_rate = _field(prediction, "noise_rate")
    if kind not in {"deletion", "injection"} or raw_rate is None:
        raise ValueError("Graph-noise reliability requires noise_kind and noise_rate provenance")
    if isinstance(raw_rate, bool):
        raise ValueError(f"Invalid graph-noise reliability rate: {raw_rate!r}")
    try:
        rate = float(raw_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid graph-noise reliability rate: {raw_rate!r}") from exc
    if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
        raise ValueError(f"Invalid graph-noise reliability rate: {raw_rate!r}")
    percent = round(rate * 100)
    if abs(rate * 100 - percent) > 1e-9:
        raise ValueError("Graph-noise rate must map exactly to the method's integer percent slug")
    expected_method = f"gcro_noise_{kind}_{percent:02d}pct"
    if method != expected_method:
        raise ValueError(
            "Graph-noise method/provenance mismatch; "
            f"expected={expected_method!r}, observed={method!r}"
        )
    if str(prediction.get("replicate_id", "")) != "deterministic":
        raise ValueError("Graph-noise reliability requires replicate_id='deterministic'")
    return method, kind, rate


def _load_verifier_factory(spec: str) -> NLIVerifier:
    module_name, separator, attribute_name = spec.partition(":")
    if not separator or not module_name or not attribute_name:
        raise ValueError(f"Verifier factory must be module.path:callable, got {spec!r}")
    factory = getattr(importlib.import_module(module_name), attribute_name)
    verifier = factory()
    if not isinstance(verifier, NLIVerifier):
        raise TypeError(f"Factory {spec} did not return an NLIVerifier")
    return verifier


def _read_examples(path: Path) -> dict[str, Mapping[str, Any]]:
    examples: dict[str, Mapping[str, Any]] = {}
    for row in iter_jsonl(path):
        question_id = str(row.get("question_id", ""))
        if not question_id:
            raise ValueError("Every examples row needs question_id")
        if question_id in examples:
            raise ValueError(f"Duplicate example question_id: {question_id}")
        examples[question_id] = row
    return examples


def _required_provenance(row: Mapping[str, Any], name: str) -> str:
    value = _field(row, name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Prediction {row.get('question_id', '<unknown>')} requires provenance field {name}"
        )
    return value.strip()


def _validate_prediction_coverage(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_question_ids: Sequence[str],
    report_point: str,
) -> None:
    expected = set(expected_question_ids)
    grouped: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        question_id = str(row.get("question_id", "")).strip()
        method = str(row.get("method", "")).strip()
        replicate_id = str(row.get("replicate_id", "")).strip()
        if not question_id or not method or not replicate_id:
            raise ValueError("Reliability predictions require question_id/method/replicate_id")
        grouped.setdefault((method, replicate_id), []).append(question_id)
    for identity, question_ids in sorted(grouped.items()):
        if len(question_ids) != len(set(question_ids)):
            raise ValueError(f"Reliability prediction group {identity} contains duplicate IDs")
        observed = set(question_ids)
        if not observed <= expected:
            raise ValueError(
                f"Reliability prediction group {identity} contains IDs outside the published "
                f"selection: {sorted(observed - expected)[:5]}"
            )
        if report_point in {"baseline_final", "gcro_pre_filter", "gcro_final_all"}:
            if observed != expected:
                raise ValueError(
                    f"Complete report point {report_point}/{identity} must exactly match the "
                    f"published selection; missing={sorted(expected - observed)[:5]}"
                )


def _render_document(document: BaselineDocument) -> str:
    return json.dumps(
        {
            "document_id": document.document_id,
            "title": document.title,
            "text": document.text,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _evidence(
    row: Mapping[str, Any],
    *,
    scope: str,
    retrieval_override: Sequence[BaselineDocument] | None,
) -> tuple[str, ...]:
    item = project_baseline_input(row, evidence_override=retrieval_override)
    if scope == "retrieved":
        documents: Sequence[BaselineDocument] = item.evidence_documents
    elif scope == "allowed_pool":
        documents = item.pool_documents
    else:
        raw = row.get("gold_evidence_documents")
        if not isinstance(raw, list) or not raw:
            raise ValueError(
                "gold_evidence scope requires explicit gold_evidence_documents; the runner never "
                "infers it from is_supporting flags"
            )
        projected = project_baseline_input(
            {
                "question_id": item.question_id,
                "question": item.question,
                "pool_documents": raw,
                "evidence_documents": raw,
            }
        )
        documents = projected.evidence_documents
    if not documents:
        raise ValueError(f"Question {item.question_id} has no documents for evidence scope {scope}")
    return tuple(_render_document(document) for document in documents)


def _observations(
    prediction: Mapping[str, Any],
    *,
    answer_source: str,
    report_point: str,
) -> list[tuple[str, str, Mapping[str, Any], str | None, int | None, int | None]]:
    question_id = str(prediction.get("question_id", ""))
    method = str(prediction.get("method", ""))
    if not question_id or not method:
        raise ValueError("Prediction rows require question_id and method")
    replicate_raw = prediction.get("replicate_id")
    if not isinstance(replicate_raw, str) or not replicate_raw.strip():
        raise ValueError(f"Prediction {question_id}/{method} requires non-empty replicate_id")
    replicate = replicate_raw
    if answer_source == "final":
        answer = prediction.get("answer")
        if not isinstance(answer, str):
            raise ValueError(f"Final prediction {question_id}/{method} has no string answer")
        return [
            (
                f"{question_id}:{method}:{replicate}:{report_point}",
                answer,
                prediction,
                None,
                None,
                None,
            )
        ]
    candidates = prediction.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(f"Prediction {question_id}/{method} has no candidate list")
    initial: list[tuple[int, Mapping[str, Any]]] = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping) or not isinstance(candidate.get("answer"), str):
            raise ValueError(f"Invalid candidate {index} for {question_id}/{method}")
        candidate_index = candidate.get("candidate_index")
        generation_round = candidate.get("generation_round")
        if (
            isinstance(candidate_index, bool)
            or not isinstance(candidate_index, int)
            or candidate_index < 0
        ):
            raise ValueError(
                f"Candidate {index} for {question_id}/{method} needs non-negative candidate_index"
            )
        if (
            isinstance(generation_round, bool)
            or not isinstance(generation_round, int)
            or generation_round < 0
        ):
            raise ValueError(f"Candidate {index} for {question_id}/{method} needs generation_round")
        if generation_round == 0:
            initial.append((candidate_index, candidate))
    initial.sort(key=lambda pair: pair[0])
    observed_indices = [index for index, _candidate in initial]
    if observed_indices != list(range(5)):
        raise ValueError(
            f"gcro_pre_filter requires exactly initial candidate indices 0..4; "
            f"{question_id}/{method} has {observed_indices}"
        )
    observed_strategies = tuple(str(candidate.get("strategy", "")) for _, candidate in initial)
    if observed_strategies != FIVE_REASONING_STRATEGIES:
        raise ValueError(
            "gcro_pre_filter candidates changed the preregistered strategy order: "
            f"{observed_strategies}"
        )

    output: list[tuple[str, str, Mapping[str, Any], str | None, int | None, int | None]] = []
    for candidate_index, candidate in initial:
        candidate_id = candidate.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError(
                f"Candidate {candidate_index} for {question_id}/{method} needs candidate_id"
            )
        output.append(
            (
                f"{question_id}:{method}:{replicate}:{report_point}:{candidate_id}",
                str(candidate["answer"]),
                candidate,
                candidate_id,
                candidate_index,
                0,
            )
        )
    return output


def _optional_boolean(row: Mapping[str, Any], field_name: str) -> bool | None:
    direct = row.get(field_name)
    if isinstance(direct, bool):
        return direct
    metadata = row.get("metadata")
    if isinstance(metadata, Mapping) and isinstance(metadata.get(field_name), bool):
        return bool(metadata[field_name])
    return None


def _checkpoint_identity(
    *,
    observation_id: str,
    question_id: str,
    method: str,
    report_point: str,
    answer_source: str,
    run_mode: str,
    evidence_scope: str,
    external_evaluator: str,
    answer: str,
    evidence: Sequence[str],
    dataset: str,
    model_id: str,
    retriever: str,
    replicate_id: str,
    candidate_id: str | None,
    candidate_index: int | None,
    generation_round: int | None,
    selection: str,
    selection_ids_sha256: str,
    selection_id_set_sha256: str,
    generation_source_sha256: str,
    structural_graph_sha256: str,
    noise_kind: str | None,
    noise_rate: float | None,
) -> dict[str, Any]:
    """Seal the observation and all context that must not be mixed on resume."""

    return {
        "observation_id": observation_id,
        "question_id": question_id,
        "method": method,
        "report_point": report_point,
        "answer_source": answer_source,
        "run_mode": run_mode,
        "evidence_scope": evidence_scope,
        "external_evaluator": external_evaluator,
        "answer_hash": stable_hash(answer),
        "evidence_hash": stable_hash(list(evidence)),
        "dataset": dataset,
        "model_id": model_id,
        "retriever": retriever,
        "replicate_id": replicate_id,
        "candidate_id": candidate_id,
        "candidate_index": candidate_index,
        "generation_round": generation_round,
        "selection": selection,
        "selection_ids_sha256": selection_ids_sha256,
        "selection_id_set_sha256": selection_id_set_sha256,
        "generation_source_sha256": generation_source_sha256,
        "structural_graph_sha256": structural_graph_sha256,
        "noise_kind": noise_kind,
        "noise_rate": noise_rate,
    }


def _validated_checkpoint_payload(
    store: QuestionArtifactStore,
    *,
    observation_id: str,
    expected_identity: Mapping[str, Any],
    entailment_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load one completed checkpoint and reject cross-context or malformed payloads."""

    payload = store.get(observation_id)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Checkpoint {observation_id} payload must be an object")
    identity = payload.get("identity")
    if not isinstance(identity, Mapping) or dict(identity) != dict(expected_identity):
        raise ValueError(
            f"Checkpoint {observation_id} identity does not match the current observation"
        )
    response = payload.get("response")
    raw_sentences = payload.get("sentences")
    if not isinstance(response, Mapping) or not isinstance(raw_sentences, list):
        raise ValueError(f"Checkpoint {observation_id} must contain response and sentence records")
    response_row = dict(response)
    sentence_rows: list[dict[str, Any]] = []
    for index, sentence in enumerate(raw_sentences):
        if not isinstance(sentence, Mapping):
            raise ValueError(f"Checkpoint {observation_id} sentence {index} must be an object")
        sentence_rows.append(dict(sentence))

    shared_fields = (
        "question_id",
        "method",
        "report_point",
        "run_mode",
        "dataset",
        "model_id",
        "retriever",
        "replicate_id",
        "candidate_id",
        "candidate_index",
        "generation_round",
        "selection",
        "selection_ids_sha256",
        "selection_id_set_sha256",
        "generation_source_sha256",
        "structural_graph_sha256",
        "noise_kind",
        "noise_rate",
        "evidence_scope",
        "external_evaluator",
        "fallback_used",
        "structural_violation",
        "structural_applicable",
        "structural_unresolved",
    )
    expected_response = {
        field: expected_identity[field] for field in shared_fields if field in expected_identity
    }
    expected_response["observation_id"] = observation_id
    for field, expected in expected_response.items():
        if response_row.get(field) != expected:
            raise ValueError(
                f"Checkpoint {observation_id} response has incompatible {field}: "
                f"{response_row.get(field)!r} != {expected!r}"
            )
    if stable_hash(response_row.get("answer")) != expected_identity["answer_hash"]:
        raise ValueError(f"Checkpoint {observation_id} contains a different answer")
    if stable_hash(response_row.get("evidence")) != expected_identity["evidence_hash"]:
        raise ValueError(f"Checkpoint {observation_id} contains different evidence")
    if response_row.get("entailment_threshold") != entailment_threshold:
        raise ValueError(f"Checkpoint {observation_id} has a different entailment threshold")
    sentence_count = response_row.get("sentence_count")
    if (
        isinstance(sentence_count, bool)
        or not isinstance(sentence_count, int)
        or sentence_count != len(sentence_rows)
    ):
        raise ValueError(f"Checkpoint {observation_id} has inconsistent sentence_count")

    expected_sentence_ids: list[str] = []
    for index, sentence_row in enumerate(sentence_rows):
        sentence_id = f"{observation_id}:sentence:{index}"
        expected_sentence_ids.append(sentence_id)
        if sentence_row.get("observation_id") != sentence_id:
            raise ValueError(
                f"Checkpoint {observation_id} has an out-of-order sentence observation"
            )
        if sentence_row.get("sentence_index") != index:
            raise ValueError(f"Checkpoint {observation_id} has an invalid sentence index")
        for field, expected in expected_response.items():
            if field == "observation_id":
                continue
            if sentence_row.get(field) != expected:
                raise ValueError(f"Checkpoint {observation_id} sentence has incompatible {field}")
        if sentence_row.get("entailment_threshold") != entailment_threshold:
            raise ValueError(f"Checkpoint {observation_id} sentence has a different threshold")
        for field in (
            "structural_violation",
            "structural_applicable",
            "structural_unresolved",
        ):
            if sentence_row.get(field) != response_row.get(field):
                raise ValueError(f"Checkpoint {observation_id} sentence has incompatible {field}")
    if response_row.get("sentence_observation_ids") != expected_sentence_ids:
        raise ValueError(
            f"Checkpoint {observation_id} response has inconsistent sentence references"
        )
    if "question_sha256" in expected_identity:
        if stable_hash(response_row.get("question")) != expected_identity["question_sha256"]:
            raise ValueError(f"Checkpoint {observation_id} contains a different public question")
    if "claim_protocol_sha256" in expected_identity:
        conversion = response_row.get("metadata", {}).get("claim_conversion")
        if not isinstance(conversion, Mapping):
            raise ValueError(f"Checkpoint {observation_id} omitted QA claim conversion")
        conversion_identity = conversion.get("identity")
        if not isinstance(conversion_identity, Mapping):
            raise ValueError(f"Checkpoint {observation_id} has invalid claim conversion identity")
        if (
            conversion_identity.get("question") != response_row.get("question")
            or conversion_identity.get("answer") != response_row.get("answer")
            or stable_hash(conversion_identity.get("config"))
            != expected_identity["claim_protocol_sha256"]
            or stable_hash(conversion_identity) != conversion.get("cache_key")
        ):
            raise ValueError(f"Checkpoint {observation_id} changed its QA claim conversion inputs")
        claims = conversion.get("claims")
        if not isinstance(claims, list) or claims != [row.get("claim") for row in sentence_rows]:
            raise ValueError(f"Checkpoint {observation_id} changed its verbalized NLI claims")
    return response_row, sentence_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate independent sentence- and response-level NLI reliability scores."
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--selection-ids", type=Path, required=True)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument(
        "--retrieval",
        type=Path,
        help="Canonical one-hit-per-row retrieval JSONL, joined by question_id",
    )
    parser.add_argument("--retrieval-top-k", type=int, default=5)
    parser.add_argument("--response-output", type=Path, required=True)
    parser.add_argument("--sentence-output", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help=(
            "Checkpoint base directory. A verifier/config/input-hash namespace is added "
            "automatically; defaults beside --response-output."
        ),
    )
    parser.add_argument(
        "--resume",
        "--resume-checkpoints",
        dest="resume",
        action="store_true",
        help="Reuse compatible observation checkpoints from an interrupted run.",
    )
    parser.add_argument("--report-point", choices=REPORT_POINTS, required=True)
    parser.add_argument(
        "--run-mode",
        choices=("standard", "graph_noise"),
        default="standard",
        help="Use graph_noise only for provenance-checked gcro_noise_* final-all runs.",
    )
    parser.add_argument("--answer-source", choices=("final", "candidates"), default="final")
    parser.add_argument(
        "--evidence-scope",
        choices=("retrieved", "gold_evidence", "allowed_pool"),
        default="retrieved",
    )
    parser.add_argument("--entailment-threshold", type=float, default=0.5)
    parser.add_argument("--sentence-splitter", choices=("nltk", "regex"), default="nltk")
    parser.add_argument(
        "--claim-mode",
        choices=("qa_verbalized", "answer_sentences_diagnostic"),
        default="qa_verbalized",
        help=(
            "Formal NLI uses public-question/saved-answer declarative claims; "
            "bare answers are diagnostic only."
        ),
    )
    parser.add_argument("--claim-cache-dir", type=Path)
    parser.add_argument("--verifier-factory", help="Alternative module.path:zero_arg_factory")
    parser.add_argument("--model-name", default="flan-t5-large")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="MiniCheck internal pair batch size (the audited upstream default is 16).",
    )
    parser.add_argument(
        "--observation-batch-size",
        type=int,
        default=128,
        help=(
            "Number of answers whose sentence pairs are submitted together. The verifier's "
            "--batch-size still controls its internal GPU batches."
        ),
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int)
    args = parser.parse_args()

    if args.report_point == "gcro_pre_filter" and args.answer_source != "candidates":
        raise ValueError("gcro_pre_filter must score pre-filter candidates, not a final answer")
    if args.report_point != "gcro_pre_filter" and args.answer_source != "final":
        raise ValueError("Only gcro_pre_filter uses --answer-source candidates")
    if args.run_mode == "graph_noise" and args.report_point != "gcro_final_all":
        raise ValueError("graph_noise run mode is restricted to gcro_final_all")
    if not math.isfinite(args.entailment_threshold) or not 0.0 <= args.entailment_threshold <= 1.0:
        raise ValueError("--entailment-threshold must be finite and in [0, 1]")
    if args.retrieval_top_k <= 0:
        raise ValueError("--retrieval-top-k must be positive")
    if args.batch_size <= 0 or args.observation_batch_size <= 0:
        raise ValueError("--batch-size and --observation-batch-size must be positive")
    if args.evidence_scope == "retrieved" and args.retrieval is None:
        raise ValueError("retrieved evidence scope requires an explicit --retrieval artifact")
    if args.response_output.resolve() == args.sentence_output.resolve():
        raise ValueError("--response-output and --sentence-output must be different files")

    selection = load_id_selection(args.selection_ids)
    selection_sha256 = file_sha256(args.selection_ids)
    selection_ids_sha256 = stable_hash(selection.question_ids)
    selection_id_set_sha256 = stable_hash(sorted(selection.question_ids))
    predictions_manifest = validate_artifact(args.predictions)
    examples_manifest = validate_artifact(args.examples)
    if predictions_manifest.stage != "prepare_reliability_inputs":
        raise ValueError("Reliability predictions must come from prepare_reliability_inputs.py")
    if examples_manifest.stage != "prepare_dataset":
        raise ValueError("Reliability examples must come from prepare_dataset")
    if examples_manifest.input_hashes.get("id_selection") != selection_sha256:
        raise ValueError("Reliability examples are not bound to --selection-ids")
    if predictions_manifest.input_hashes.get("published_selection") != selection_sha256:
        raise ValueError("Reliability prediction artifact is not bound to --selection-ids")
    if predictions_manifest.input_hashes.get("examples") != examples_manifest.output_sha256:
        raise ValueError("Reliability prediction artifact was prepared with different examples")
    manifest_metadata = predictions_manifest.metadata or {}
    expected_manifest_selection = {
        "dataset": selection.dataset,
        "root_split": selection.root_split,
        "selection": selection.name,
        "selection_ids_sha256": selection_ids_sha256,
        "selection_id_set_sha256": selection_id_set_sha256,
    }
    for name, expected in expected_manifest_selection.items():
        if manifest_metadata.get(name) != expected:
            raise ValueError(
                f"Reliability prediction manifest has incompatible {name}: "
                f"{manifest_metadata.get(name)!r} != {expected!r}"
            )
    prepared_generation_source = predictions_manifest.input_hashes.get("input")
    prepared_graph_source = predictions_manifest.input_hashes.get("graphs")
    if not prepared_generation_source or not prepared_graph_source:
        raise ValueError("Reliability prediction manifest lacks generation/graph source hashes")
    for name, digest in (
        ("input", prepared_generation_source),
        ("graphs", prepared_graph_source),
    ):
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"Reliability prediction manifest has invalid {name} source SHA-256")
    prepared_retrieval_source = str(manifest_metadata.get("generation_retrieval_sha256", ""))
    if len(prepared_retrieval_source) != 64 or any(
        character not in "0123456789abcdef" for character in prepared_retrieval_source
    ):
        raise ValueError(
            "Reliability prediction manifest lacks a valid generation retrieval SHA-256"
        )
    prepared_model_id = str(manifest_metadata.get("model_id", "")).strip()
    prepared_retriever = str(manifest_metadata.get("retriever", "")).strip()
    if not prepared_model_id or not prepared_retriever:
        raise ValueError("Reliability prediction manifest lacks model_id/retriever provenance")
    expected_report_subset = {
        "baseline_final": "all",
        "gcro_pre_filter": "all",
        "gcro_final_non_fallback": "non_fallback",
        "gcro_final_all": "all",
        "gcro_fallback": "fallback",
    }[args.report_point]
    expected_source_kind = (
        "baseline_results" if args.report_point == "baseline_final" else "gcro_question_results"
    )
    expected_preparation_metadata = {
        "source_kind": expected_source_kind,
        "report_subset": expected_report_subset,
        "run_mode": args.run_mode,
        "generation_source_sha256": prepared_generation_source,
        "structural_graph_sha256": prepared_graph_source,
    }
    for name, expected in expected_preparation_metadata.items():
        if manifest_metadata.get(name) != expected:
            raise ValueError(
                f"Reliability prediction manifest has incompatible {name}: "
                f"{manifest_metadata.get(name)!r} != {expected!r}"
            )

    input_hashes = {
        "published_selection": selection_sha256,
        "predictions": predictions_manifest.output_sha256,
        "examples": examples_manifest.output_sha256,
    }
    retrieval_manifest = None
    if args.retrieval is not None:
        retrieval_manifest = validate_artifact(args.retrieval)
        if retrieval_manifest.input_hashes.get("id_selection") != selection_sha256:
            raise ValueError("Reliability retrieval is not bound to --selection-ids")
        if retrieval_manifest.output_sha256 != prepared_retrieval_source:
            raise ValueError(
                "Reliability evidence retrieval is not the artifact used by answer generation"
            )
        input_hashes["retrieval"] = retrieval_manifest.output_sha256

    prediction_rows = list(iter_jsonl(args.predictions))
    if not prediction_rows:
        raise ValueError("Reliability input contains no prediction rows")
    preflight_noise_contexts: set[tuple[str, str, float]] = set()
    preflight_source_contexts: set[tuple[str, str]] = set()
    preflight_model_retriever_contexts: set[tuple[str, str]] = set()
    for prediction in prediction_rows:
        context = _validate_method_mode(
            prediction,
            report_point=args.report_point,
            run_mode=args.run_mode,
        )
        if context is not None:
            preflight_noise_contexts.add(context)
        question_id = str(prediction.get("question_id", "")).strip()
        model_id = str(prediction.get("model_id", "")).strip()
        retriever = str(prediction.get("retriever", "")).strip()
        if not model_id or not retriever:
            raise ValueError(
                f"Prediction {question_id} requires non-empty model_id/retriever provenance"
            )
        preflight_model_retriever_contexts.add((model_id, retriever))
        if _field(prediction, "dataset") != selection.dataset:
            raise ValueError(
                f"Prediction {question_id} does not belong to dataset {selection.dataset}"
            )
        expected_prediction_provenance = {
            "selection": selection.name,
            "selection_ids_sha256": selection_ids_sha256,
            "selection_id_set_sha256": selection_id_set_sha256,
        }
        for name, expected in expected_prediction_provenance.items():
            if _required_provenance(prediction, name) != expected:
                raise ValueError(f"Prediction {question_id} has incompatible {name} provenance")
        preflight_source_contexts.add(
            (
                _required_provenance(prediction, "generation_source_sha256"),
                _required_provenance(prediction, "structural_graph_sha256"),
            )
        )
        for structural_field in (
            "structural_violation",
            "structural_applicable",
            "structural_unresolved",
        ):
            if not isinstance(prediction.get(structural_field), bool):
                raise ValueError(
                    f"Prediction {question_id} lacks Boolean {structural_field}; run the "
                    "reliability-input preparation stage first"
                )
    _validate_prediction_coverage(
        prediction_rows,
        expected_question_ids=selection.question_ids,
        report_point=args.report_point,
    )
    if args.run_mode == "graph_noise" and len(preflight_noise_contexts) != 1:
        raise ValueError(
            "One graph-noise reliability artifact must contain exactly one method/kind/rate; "
            f"observed={sorted(preflight_noise_contexts)}"
        )
    if len(preflight_source_contexts) != 1:
        raise ValueError(
            "One reliability verifier artifact must contain exactly one generation/graph "
            f"source pair; observed={sorted(preflight_source_contexts)}"
        )
    expected_source_context = (prepared_generation_source, prepared_graph_source)
    if preflight_source_contexts != {expected_source_context}:
        raise ValueError(
            "Reliability rows are not bound to their preparation manifest sources; "
            f"observed={sorted(preflight_source_contexts)}, expected={expected_source_context}"
        )
    if len(preflight_model_retriever_contexts) != 1:
        raise ValueError(
            "One reliability verifier artifact must contain exactly one model/retriever "
            f"context; observed={sorted(preflight_model_retriever_contexts)}"
        )
    if preflight_model_retriever_contexts != {(prepared_model_id, prepared_retriever)}:
        raise ValueError(
            "Reliability rows disagree with their preparation manifest model/retriever"
        )
    if retrieval_manifest is not None:
        expected_retrieval_stage = f"retrieval_{next(iter(preflight_model_retriever_contexts))[1]}"
        if retrieval_manifest.stage != expected_retrieval_stage:
            raise ValueError(
                "Reliability retrieval stage does not match prediction provenance; "
                f"{retrieval_manifest.stage!r} != {expected_retrieval_stage!r}"
            )
    if file_sha256(args.predictions) != input_hashes["predictions"]:
        raise ValueError("Reliability predictions changed during provenance preflight")

    examples = _read_examples(args.examples)
    if list(examples) != selection.question_ids:
        raise ValueError("Reliability examples must exactly preserve the published selection order")
    invalid_examples = [
        question_id
        for question_id, row in examples.items()
        if str(row.get("dataset", "")) != selection.dataset
        or str(row.get("split", "")) != selection.root_split
    ]
    if invalid_examples:
        raise ValueError(
            "Reliability examples disagree with selection dataset/root split: "
            f"{invalid_examples[:5]}"
        )
    retrieval_by_question = (
        group_retrieval_hits(
            iter_jsonl(args.retrieval),
            maximum_hits_per_question=args.retrieval_top_k,
        )
        if args.retrieval is not None
        else None
    )
    if retrieval_by_question is not None and set(retrieval_by_question) != set(
        selection.question_ids
    ):
        raise ValueError("Reliability retrieval IDs must exactly match the published selection")
    if retrieval_by_question is not None:
        expected_retriever = next(iter(preflight_model_retriever_contexts))[1]
        incompatible_retrieval = [
            question_id
            for question_id, retrieval in retrieval_by_question.items()
            if retrieval.retriever != expected_retriever
        ]
        if incompatible_retrieval:
            raise ValueError(
                "Reliability retrieval rows disagree with prediction retriever: "
                f"{incompatible_retrieval[:5]}"
            )

    if args.verifier_factory:
        verifier = _load_verifier_factory(args.verifier_factory)
    else:
        if args.cache_dir is None:
            raise ValueError("Pinned MiniCheck requires explicit --cache-dir")
        verifier = MiniCheckVerifier.from_pretrained(
            model_name=args.model_name,
            cache_dir=args.cache_dir,
            batch_size=args.batch_size,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
        )
    splitter = (
        nltk_sentence_splitter if args.sentence_splitter == "nltk" else regex_sentence_splitter
    )
    evaluator = ReliabilityEvaluator(
        verifier=verifier,
        entailment_threshold=args.entailment_threshold,
        sentence_splitter=splitter,
    )
    claim_verbalizer = (
        QAClaimVerbalizer(
            gateway=UserModelAdapter(maximum_attempts=1),
            cache_root=args.claim_cache_dir or args.response_output.parent / ".qa_claim_cache",
        )
        if args.claim_mode == "qa_verbalized"
        else None
    )
    verifier_runtime: dict[str, Any]
    if args.verifier_factory:
        verifier_runtime = {
            "loader": "factory",
            "verifier_factory": args.verifier_factory,
        }
    else:
        assert args.cache_dir is not None
        verifier_runtime = {
            "loader": "pinned_minicheck",
            "model_name": args.model_name,
            "cache_dir": str(args.cache_dir.resolve()),
            "batch_size": args.batch_size,
            "observation_batch_size": args.observation_batch_size,
            "tensor_parallel_size": args.tensor_parallel_size,
            "max_model_len": args.max_model_len,
        }
    config = {
        "verifier": verifier.verifier_id,
        "verifier_runtime": verifier_runtime,
        "report_point": args.report_point,
        "run_mode": args.run_mode,
        "answer_source": args.answer_source,
        "evidence_scope": args.evidence_scope,
        "entailment_threshold": args.entailment_threshold,
        "sentence_splitter": args.sentence_splitter,
        "claim_mode": args.claim_mode,
        "claim_verbalizer": None if claim_verbalizer is None else claim_verbalizer.config,
        "retrieval_top_k": args.retrieval_top_k,
        "observation_batch_size": args.observation_batch_size,
        "selection": selection.name,
        "selection_ids_sha256": selection_ids_sha256,
        "selection_id_set_sha256": selection_id_set_sha256,
        "noise_context": (
            list(next(iter(preflight_noise_contexts))) if preflight_noise_contexts else None
        ),
        "generation_source_sha256": next(iter(preflight_source_contexts))[0],
        "structural_graph_sha256": next(iter(preflight_source_contexts))[1],
        "generation_retrieval_sha256": prepared_retrieval_source,
    }
    checkpoint_config = {
        "checkpoint_schema_version": 2,
        "run_config": config,
        "input_hashes": input_hashes,
    }
    checkpoint_namespace = stable_hash(checkpoint_config)
    checkpoint_base = (
        args.checkpoint_dir
        if args.checkpoint_dir is not None
        else args.response_output.parent / f".{args.response_output.name}.reliability-checkpoints"
    )
    checkpoint_store = QuestionArtifactStore(
        checkpoint_base / checkpoint_namespace,
        stage="run_reliability_observation",
        config=checkpoint_config,
    )
    existing_checkpoints = (
        checkpoint_store.items_root.exists()
        and next(checkpoint_store.items_root.glob("*.json"), None) is not None
    )
    if existing_checkpoints and not args.resume:
        raise ValueError(
            "Compatible reliability checkpoints already exist; pass --resume (or "
            "--resume-checkpoints) to reuse them or choose a different --checkpoint-dir: "
            f"{checkpoint_store.root}"
        )

    observation_ids: list[str] = []
    observation_identities: dict[str, dict[str, Any]] = {}
    seen_observation_ids: set[str] = set()
    reused_checkpoint_count = 0
    evaluated_observation_count = 0
    pending_observations: list[dict[str, Any]] = []
    for prediction in prediction_rows:
        question_id = str(prediction.get("question_id", ""))
        if question_id not in examples:
            raise ValueError(f"Prediction has no matching example: {question_id}")
        example = examples[question_id]
        retrieval_override = (
            None
            if retrieval_by_question is None
            else (
                None
                if retrieval_by_question.get(question_id) is None
                else retrieval_by_question[question_id].documents
            )
        )
        retriever_override = (
            None
            if retrieval_by_question is None or retrieval_by_question.get(question_id) is None
            else retrieval_by_question[question_id].retriever
        )
        if (
            args.evidence_scope == "retrieved"
            and retrieval_by_question is not None
            and retrieval_override is None
        ):
            raise ValueError(f"Prediction has no joined retrieval hits: {question_id}")
        item = project_baseline_input(
            example,
            evidence_override=retrieval_override,
            retriever_override=retriever_override,
        )
        evidence = _evidence(
            example,
            scope=args.evidence_scope,
            retrieval_override=retrieval_override,
        )
        fallback_used = _optional_boolean(prediction, "fallback_used")
        if args.report_point.startswith("gcro_") and fallback_used is None:
            raise ValueError(
                f"GCRO reliability row {question_id} must explicitly record fallback_used"
            )
        if args.report_point == "gcro_final_non_fallback" and fallback_used is not False:
            raise ValueError("gcro_final_non_fallback input contains a fallback result")
        if args.report_point == "gcro_fallback" and fallback_used is not True:
            raise ValueError("gcro_fallback input contains a non-fallback result")
        model_id = prediction.get("model_id")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError(f"Prediction {question_id} requires non-empty model_id")
        prediction_retriever = prediction.get("retriever")
        if not isinstance(prediction_retriever, str) or not prediction_retriever.strip():
            raise ValueError(f"Prediction {question_id} requires non-empty retriever")
        if prediction_retriever != item.retriever:
            raise ValueError(
                f"Prediction/retrieval provenance mismatch for {question_id}: "
                f"{prediction_retriever!r} != {item.retriever!r}"
            )
        replicate_id = prediction.get("replicate_id")
        if not isinstance(replicate_id, str) or not replicate_id.strip():
            raise ValueError(f"Prediction {question_id} requires non-empty replicate_id")
        generation_source_sha256 = _required_provenance(prediction, "generation_source_sha256")
        structural_graph_sha256 = _required_provenance(prediction, "structural_graph_sha256")
        noise_kind = (
            str(_field(prediction, "noise_kind")) if args.run_mode == "graph_noise" else None
        )
        noise_rate = (
            float(_field(prediction, "noise_rate")) if args.run_mode == "graph_noise" else None
        )
        for (
            observation_id,
            answer,
            source_row,
            candidate_id,
            candidate_index,
            generation_round,
        ) in _observations(
            prediction,
            answer_source=args.answer_source,
            report_point=args.report_point,
        ):
            if observation_id in seen_observation_ids:
                raise ValueError(f"Duplicate reliability observation_id: {observation_id}")
            seen_observation_ids.add(observation_id)
            method = str(prediction["method"])

            structural_violation = _optional_boolean(source_row, "structural_violation")
            if structural_violation is None:
                structural_violation = _optional_boolean(prediction, "structural_violation")
            structural_applicable = _optional_boolean(source_row, "structural_applicable")
            if structural_applicable is None:
                structural_applicable = _optional_boolean(prediction, "structural_applicable")
            structural_unresolved = _optional_boolean(source_row, "structural_unresolved")
            if structural_unresolved is None:
                structural_unresolved = _optional_boolean(prediction, "structural_unresolved")
            structural_values = {
                "structural_violation": structural_violation,
                "structural_applicable": structural_applicable,
                "structural_unresolved": structural_unresolved,
            }
            present_count = sum(value is not None for value in structural_values.values())
            if present_count not in {0, 3}:
                raise ValueError(
                    f"Structural labels for {observation_id} must be supplied as a complete "
                    "violation/applicable/unresolved triplet"
                )
            if present_count == 3:
                assert structural_violation is not None
                assert structural_applicable is not None
                assert structural_unresolved is not None
                if structural_violation and not structural_applicable:
                    raise ValueError(
                        f"Non-applicable observation {observation_id} cannot be a violation"
                    )
                if structural_unresolved and not structural_applicable:
                    raise ValueError(
                        f"Non-applicable observation {observation_id} cannot be unresolved"
                    )
                if structural_violation and structural_unresolved:
                    raise ValueError(
                        f"Observation {observation_id} cannot be both violated and unresolved"
                    )

            identity = _checkpoint_identity(
                observation_id=observation_id,
                question_id=question_id,
                method=method,
                report_point=args.report_point,
                answer_source=args.answer_source,
                run_mode=args.run_mode,
                evidence_scope=args.evidence_scope,
                external_evaluator=verifier.verifier_id,
                answer=answer,
                evidence=evidence,
                dataset=item.dataset,
                model_id=model_id,
                retriever=prediction_retriever,
                replicate_id=replicate_id,
                candidate_id=candidate_id,
                candidate_index=candidate_index,
                generation_round=generation_round,
                selection=selection.name,
                selection_ids_sha256=selection_ids_sha256,
                selection_id_set_sha256=selection_id_set_sha256,
                generation_source_sha256=generation_source_sha256,
                structural_graph_sha256=structural_graph_sha256,
                noise_kind=noise_kind,
                noise_rate=noise_rate,
            )
            identity["fallback_used"] = fallback_used
            identity["question_sha256"] = stable_hash(item.question)
            if claim_verbalizer is not None:
                identity["claim_protocol_sha256"] = stable_hash(claim_verbalizer.config)
            if present_count == 3:
                identity.update(structural_values)
            observation_ids.append(observation_id)
            observation_identities[observation_id] = identity

            if args.resume and checkpoint_store.contains(observation_id):
                _validated_checkpoint_payload(
                    checkpoint_store,
                    observation_id=observation_id,
                    expected_identity=identity,
                    entailment_threshold=args.entailment_threshold,
                )
                reused_checkpoint_count += 1
                continue

            evaluation_metadata = {
                "report_point": args.report_point,
                "answer_source": args.answer_source,
                "run_mode": args.run_mode,
                "replicate_id": replicate_id,
                "model_id": model_id,
                "retriever": prediction_retriever,
                "candidate_id": candidate_id,
                "candidate_index": candidate_index,
                "generation_round": generation_round,
                "selection": selection.name,
                "selection_ids_sha256": selection_ids_sha256,
                "selection_id_set_sha256": selection_id_set_sha256,
                "generation_source_sha256": generation_source_sha256,
                "structural_graph_sha256": structural_graph_sha256,
                "noise_kind": noise_kind,
                "noise_rate": noise_rate,
            }
            response_context = {
                "report_point": args.report_point,
                "run_mode": args.run_mode,
                "question": item.question,
                "dataset": item.dataset,
                "model_id": model_id,
                "retriever": prediction_retriever,
                "replicate_id": replicate_id,
                "candidate_id": candidate_id,
                "candidate_index": candidate_index,
                "generation_round": generation_round,
                "evidence": list(evidence),
                "fallback_used": fallback_used,
                "selection": selection.name,
                "selection_ids_sha256": selection_ids_sha256,
                "selection_id_set_sha256": selection_id_set_sha256,
                "generation_source_sha256": generation_source_sha256,
                "structural_graph_sha256": structural_graph_sha256,
                "noise_kind": noise_kind,
                "noise_rate": noise_rate,
            }
            pending_observations.append(
                {
                    "request": ReliabilityRequest(
                        observation_id=observation_id,
                        question_id=question_id,
                        method=method,
                        answer=answer,
                        evidence=tuple(evidence),
                        evidence_scope=args.evidence_scope,
                        metadata=evaluation_metadata,
                    ),
                    "identity": identity,
                    "response_context": response_context,
                    "sentence_context": {
                        name: value
                        for name, value in response_context.items()
                        if name not in {"question", "evidence"}
                    },
                    "structural_values": (dict(structural_values) if present_count == 3 else {}),
                }
            )

    if not observation_ids:
        raise ValueError("Reliability input produced no observations")

    for batch_start in range(0, len(pending_observations), args.observation_batch_size):
        batch = pending_observations[batch_start : batch_start + args.observation_batch_size]
        if claim_verbalizer is not None:
            conversions = claim_verbalizer.verbalize_many(
                [
                    (entry["response_context"]["question"], entry["request"].answer)
                    for entry in batch
                ]
            )
            for entry, conversion in zip(batch, conversions, strict=True):
                request = entry["request"]
                entry["request"] = replace(
                    request,
                    claims=tuple(conversion["claims"]),
                    metadata={**request.metadata, "claim_conversion": conversion},
                )
        evaluations = evaluator.evaluate_many(tuple(entry["request"] for entry in batch))
        if len(evaluations) != len(batch):
            raise ValueError("Reliability evaluator changed the observation batch cardinality")
        for entry, evaluation in zip(batch, evaluations, strict=True):
            identity = entry["identity"]
            observation_id = str(identity["observation_id"])
            response_row = {
                **evaluation.response.to_dict(),
                **entry["response_context"],
                **entry["structural_values"],
            }
            observation_sentence_rows = [
                {
                    **sentence.to_dict(),
                    **entry["sentence_context"],
                    **entry["structural_values"],
                }
                for sentence in evaluation.sentences
            ]
            checkpoint_store.put(
                observation_id,
                {
                    "identity": identity,
                    "response": response_row,
                    "sentences": observation_sentence_rows,
                },
            )
            _validated_checkpoint_payload(
                checkpoint_store,
                observation_id=observation_id,
                expected_identity=identity,
                entailment_threshold=args.entailment_threshold,
            )
            evaluated_observation_count += 1

    final_source_hashes = {
        "published_selection": file_sha256(args.selection_ids),
        "predictions": file_sha256(args.predictions),
        "examples": file_sha256(args.examples),
    }
    if args.retrieval is not None:
        final_source_hashes["retrieval"] = file_sha256(args.retrieval)
    if final_source_hashes != input_hashes:
        raise ValueError(
            "Reliability source files changed during evaluation; checkpoints remain isolated, "
            "but final artifacts were not published"
        )

    checkpoint_artifact = checkpoint_store.finalize(
        observation_ids,
        output_name="observation_results.jsonl",
        input_hashes=input_hashes,
        metadata={
            "checkpoint_namespace": checkpoint_namespace,
            "external_evaluator": verifier.verifier_id,
            "evidence_scope": args.evidence_scope,
            "reused_observation_count": reused_checkpoint_count,
            "evaluated_observation_count": evaluated_observation_count,
        },
    )
    response_rows: list[dict[str, Any]] = []
    sentence_rows: list[dict[str, Any]] = []
    for observation_id in observation_ids:
        response_row, observation_sentence_rows = _validated_checkpoint_payload(
            checkpoint_store,
            observation_id=observation_id,
            expected_identity=observation_identities[observation_id],
            entailment_threshold=args.entailment_threshold,
        )
        response_rows.append(response_row)
        sentence_rows.extend(observation_sentence_rows)

    final_input_hashes = {
        **input_hashes,
        "observation_checkpoints": file_sha256(checkpoint_artifact),
    }
    if claim_verbalizer is not None:
        unique_conversions: dict[str, dict[str, Any]] = {}
        for row in response_rows:
            conversion = row.get("metadata", {}).get("claim_conversion")
            if not isinstance(conversion, dict):
                raise ValueError(
                    "Formal QA reliability checkpoint omitted claim conversion provenance"
                )
            key = str(conversion["cache_key"])
            unique_conversions[key] = {k: v for k, v in conversion.items() if k != "cache_hit"}
        conversion_output = args.response_output.with_suffix(".claim_conversions.jsonl")
        write_artifact(
            conversion_output,
            [unique_conversions[key] for key in sorted(unique_conversions)],
            stage="evaluation_qa_claim_verbalization",
            config=claim_verbalizer.config,
            input_hashes=input_hashes,
            metadata={
                "cost_scope": "evaluation_preprocessing_excluded_from_method_inference_cost",
                "deduplicate_qa_pairs_by": "cache_key",
                "deduplicate_physical_cost_across_runs_by": "usage.physical_call_id",
                "observation_count": len(response_rows),
                "unique_qa_count": len(unique_conversions),
                "contains_cached_original_provider_usage": True,
            },
        )
        final_input_hashes["qa_claim_conversions"] = file_sha256(conversion_output)
    checkpoint_metadata = {
        "checkpoint_namespace": checkpoint_namespace,
        "checkpoint_artifact": str(checkpoint_artifact),
        "observation_count": len(observation_ids),
        "reused_observation_count": reused_checkpoint_count,
        "evaluated_observation_count": evaluated_observation_count,
        "external_evaluator": verifier.verifier_id,
        "evidence_scope": args.evidence_scope,
        "run_mode": args.run_mode,
        "claim_mode": args.claim_mode,
        "formal_qa_groundedness": claim_verbalizer is not None,
        "dataset": selection.dataset,
        "root_split": selection.root_split,
        "selection": selection.name,
        "selection_ids_sha256": selection_ids_sha256,
        "selection_id_set_sha256": selection_id_set_sha256,
        "generation_source_sha256": next(iter(preflight_source_contexts))[0],
        "structural_graph_sha256": next(iter(preflight_source_contexts))[1],
        "generation_retrieval_sha256": prepared_retrieval_source,
        "noise_context": (
            list(next(iter(preflight_noise_contexts))) if preflight_noise_contexts else None
        ),
    }
    write_artifact(
        args.response_output,
        response_rows,
        stage="run_reliability_response_level",
        config=config,
        input_hashes=final_input_hashes,
        metadata={
            "aggregation": "all_sentences_supported_and_minimum_probability",
            "independent_from_gcro_scorer": True,
            **checkpoint_metadata,
        },
    )
    write_artifact(
        args.sentence_output,
        sentence_rows,
        stage="run_reliability_sentence_level",
        config=config,
        input_hashes=final_input_hashes,
        metadata={
            "aggregation": "none_sentence_level",
            "independent_from_gcro_scorer": True,
            **checkpoint_metadata,
        },
    )


if __name__ == "__main__":
    main()
