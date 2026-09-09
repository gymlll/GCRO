"""Frozen 100-observation human alignment audit for the external verifier.

The paper plan specifies approximately 100 observations in total, not 100 for
every dataset/backbone cell.  This module samples exactly 100 answer claims
across the six dataset/backbone contexts and the two scientifically central
domains (baseline final answers and GCRO pre-filter candidates).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict

from ..io import stable_hash
from .reliability import ReliabilityObservation

GLOBAL_RELIABILITY_AUDIT_SCHEMA = "gcro_global_reliability_audit_v1"
GLOBAL_RELIABILITY_SAMPLING_PROTOCOL = (
    "dataset_model_report_point_balanced_sha256_rank_unique_question_v1"
)
GLOBAL_RELIABILITY_REPORT_POINTS = ("baseline_final", "gcro_pre_filter")


def audit_identity(observation: ReliabilityObservation) -> str:
    return ":".join(
        (
            observation.dataset,
            observation.model_id,
            observation.report_point,
            observation.method,
            observation.replicate_id,
            observation.observation_id,
        )
    )


def _rank(seed: int, identity: str) -> str:
    return hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()


def select_global_reliability_observations(
    observations: Sequence[ReliabilityObservation],
    *,
    audit_question_ids: Mapping[str, Sequence[str]],
    expected_contexts: Sequence[tuple[str, str]],
    size: int,
    seed: int,
) -> list[ReliabilityObservation]:
    """Select a balanced, deterministic, question-diverse global sample."""

    if size <= 0:
        raise ValueError("Global reliability audit size must be positive")
    contexts = sorted(set(expected_contexts))
    if not contexts or len(contexts) != len(expected_contexts):
        raise ValueError("Expected reliability contexts are empty or duplicated")
    expected_datasets = {dataset for dataset, _model in contexts}
    if set(audit_question_ids) != expected_datasets:
        raise ValueError("Audit question-ID frames do not match the expected datasets")
    frames: dict[str, set[str]] = {}
    for dataset, values in audit_question_ids.items():
        ids = [str(value) for value in values]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"Audit question-ID frame is empty or duplicated: {dataset}")
        frames[dataset] = set(ids)

    eligible: list[ReliabilityObservation] = []
    for row in observations:
        if (row.dataset, row.model_id) not in contexts:
            raise ValueError(
                "Reliability score input contains an unexpected dataset/model context: "
                f"{row.dataset}/{row.model_id}"
            )
        if row.run_mode != "standard" or row.evidence_scope != "retrieved":
            continue
        if row.question_id not in frames[row.dataset]:
            continue
        if row.report_point == "baseline_final":
            eligible.append(row)
        elif (
            row.report_point == "gcro_pre_filter"
            and row.method == "gcro"
            and row.replicate_id == "deterministic"
        ):
            eligible.append(row)

    identities = [audit_identity(row) for row in eligible]
    if len(identities) != len(set(identities)):
        raise ValueError("Global reliability audit has duplicate observation identities")
    primary_strata = [
        (dataset, model, report_point)
        for dataset, model in contexts
        for report_point in GLOBAL_RELIABILITY_REPORT_POINTS
    ]
    grouped: dict[tuple[str, str, str], list[ReliabilityObservation]] = defaultdict(list)
    for row in eligible:
        grouped[(row.dataset, row.model_id, row.report_point)].append(row)
    missing = [stratum for stratum in primary_strata if not grouped[stratum]]
    if missing:
        raise ValueError(f"Global reliability audit lacks required strata: {missing}")

    buckets = {
        stratum: deque(
            sorted(
                grouped[stratum],
                key=lambda row: _rank(seed, audit_identity(row)),
            )
        )
        for stratum in primary_strata
    }
    ordered_strata = sorted(primary_strata, key=lambda value: _rank(seed, repr(value)))
    selected: list[ReliabilityObservation] = []
    # Do not ask an annotator to judge two different methods/candidates for the
    # same question within one dataset/backbone context.
    used_questions: dict[tuple[str, str], set[str]] = defaultdict(set)
    while len(selected) < size:
        progressed = False
        for stratum in ordered_strata:
            if len(selected) >= size:
                break
            bucket = buckets[stratum]
            context = stratum[:2]
            while bucket and bucket[0].question_id in used_questions[context]:
                bucket.popleft()
            if not bucket:
                continue
            row = bucket.popleft()
            used_questions[context].add(row.question_id)
            selected.append(row)
            progressed = True
        if not progressed:
            break
    if len(selected) != size:
        raise ValueError(
            f"Could select only {len(selected)} unique-question observations; requested {size}"
        )
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    for row in selected:
        counts[(row.dataset, row.model_id, row.report_point)] += 1
    if max(counts.values()) - min(counts.values()) > 1 or set(counts) != set(primary_strata):
        raise AssertionError("Global reliability sample is not balanced across primary strata")
    return selected


def build_global_reliability_audit(
    selected: Sequence[ReliabilityObservation],
    *,
    size: int,
    seed: int,
    score_hashes: Mapping[str, str],
    selection_hashes: Mapping[str, str],
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    if len(selected) != size:
        raise ValueError("Selected reliability observations do not match the frozen size")
    selected_identities = [audit_identity(row) for row in selected]
    provenance: dict[str, object] = {
        "schema_version": GLOBAL_RELIABILITY_AUDIT_SCHEMA,
        "sampling_protocol": GLOBAL_RELIABILITY_SAMPLING_PROTOCOL,
        "sample_size_total": size,
        "sampling_seed": seed,
        "report_points": list(GLOBAL_RELIABILITY_REPORT_POINTS),
        "score_artifact_hashes": dict(sorted(score_hashes.items())),
        "audit_selection_hashes": dict(sorted(selection_hashes.items())),
        "selected_identities_sha256": stable_hash(selected_identities),
        "stratum_counts": {
            "|".join(key): value for key, value in sorted(_stratum_counts(selected).items())
        },
    }
    provenance["provenance_sha256"] = stable_hash(provenance)
    packet: list[dict[str, object]] = []
    key: list[dict[str, object]] = []
    for index, row in enumerate(selected, start=1):
        identity = selected_identities[index - 1]
        blind_id = f"REL-{index:03d}-{_rank(seed, identity)[:8]}"
        packet.append(
            {
                "blind_id": blind_id,
                "question": row.question,
                "retrieved_evidence": list(row.evidence),
                "answer_claim": row.answer,
                "human_supported": "",
                "human_annotator_2_supported": "",
                "adjudicated_supported": "",
                "notes": "",
            }
        )
        key.append(
            {
                "blind_id": blind_id,
                "audit_identity": identity,
                "observation_id": row.observation_id,
                "question_id": row.question_id,
                "dataset": row.dataset,
                "model_id": row.model_id,
                "retriever": row.retriever,
                "replicate_id": row.replicate_id,
                "run_mode": row.run_mode,
                "evidence_scope": row.evidence_scope,
                "report_point": row.report_point,
                "method": row.method,
                "candidate_index": row.candidate_index,
                "external_evaluator": row.external_evaluator,
                "entailment_score": row.entailment_score,
                "entailment_threshold": row.entailment_threshold,
                "external_entailed": row.entailed,
                "structural_violation": row.structural_violation,
                "structural_applicable": row.structural_applicable,
                "structural_unresolved": row.structural_unresolved,
                "fallback_used": row.fallback_used,
                "audit_provenance": provenance,
            }
        )
    return packet, key, provenance


def _stratum_counts(
    rows: Sequence[ReliabilityObservation],
) -> dict[tuple[str, str, str], int]:
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    for row in rows:
        counts[(row.dataset, row.model_id, row.report_point)] += 1
    return dict(counts)


def observation_payload(row: ReliabilityObservation) -> dict[str, object]:
    """Public helper used by exact-replay tests and diagnostics."""

    return asdict(row)
