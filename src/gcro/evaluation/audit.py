"""Deterministic, blinded annotation-packet construction."""

from __future__ import annotations

import hashlib
from collections import defaultdict, deque
from dataclasses import asdict, is_dataclass
from typing import Any, Iterable, Mapping, Sequence

from ..io import stable_hash
from .reliability import ReliabilityObservation


TRIPLE_AUDIT_SAMPLING_PROTOCOL = (
    "dataset_stratified_sha256_rank_round_robin_without_replacement_v1"
)
TRIPLE_AUDIT_PROVENANCE_SCHEMA = "gcro_triple_audit_provenance_v1"
RELIABILITY_AUDIT_PROVENANCE_SCHEMA = "gcro_reliability_audit_provenance_v1"
TRIPLE_AUDIT_LABEL_FIELDS = (
    "annotator_1_relation_supported",
    "annotator_1_direction_correct",
    "annotator_1_entity_normalization_correct",
    "annotator_2_relation_supported",
    "annotator_2_direction_correct",
    "annotator_2_entity_normalization_correct",
    "adjudicated_overall_correct",
    "notes",
)
TRIPLE_AUDIT_KEY_FIELDS = (
    "blind_id",
    "audit_identity",
    "question_id",
    "dataset",
    "extractor_id",
    "triple_id",
    "source_document_id",
    "evidence_verified",
    "audit_provenance",
)


def _mapping(record: object) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    if is_dataclass(record):
        return asdict(record)
    raise TypeError(f"Expected a mapping or dataclass, got {type(record).__name__}")


def _rank(seed: int, identity: str) -> str:
    return hashlib.sha256(f"{seed}:{identity}".encode("utf-8")).hexdigest()


def _round_robin_sample(
    rows: Sequence[Mapping[str, Any]],
    *,
    size: int,
    seed: int,
    identity_key: str,
    strata: Sequence[str],
) -> list[Mapping[str, Any]]:
    if size <= 0:
        raise ValueError("Audit sample size must be positive")
    if size > len(rows):
        raise ValueError(f"Requested {size} audit rows but only {len(rows)} are available")
    buckets: dict[tuple[str, ...], deque[Mapping[str, Any]]] = {}
    grouped: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(str(row.get(field, "unknown")) for field in strata)
        grouped[key].append(row)
    for key, values in grouped.items():
        ordered = sorted(values, key=lambda row: _rank(seed, str(row[identity_key])))
        buckets[key] = deque(ordered)
    selected: list[Mapping[str, Any]] = []
    ordered_keys = sorted(buckets, key=lambda key: _rank(seed, repr(key)))
    while len(selected) < size:
        progressed = False
        for key in ordered_keys:
            if buckets[key] and len(selected) < size:
                selected.append(buckets[key].popleft())
                progressed = True
        if not progressed:
            break
    return selected


def seal_triple_audit_provenance(provenance: Mapping[str, object]) -> dict[str, object]:
    """Return a canonical self-checking provenance envelope for every sealed-key row."""

    payload = dict(provenance)
    payload.pop("provenance_sha256", None)
    required = {
        "schema_version",
        "dataset",
        "selection_name",
        "selection_root_split",
        "selection_count",
        "selection_ids_sha256",
        "selection_artifact_sha256",
        "extractor_id",
        "graph_artifact_sha256",
        "sample_size",
        "sampling_seed",
        "sampling_protocol",
        "eligible_triple_count",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"Triple-audit provenance is missing fields: {missing}")
    if payload["schema_version"] != TRIPLE_AUDIT_PROVENANCE_SCHEMA:
        raise ValueError("Triple-audit provenance schema is not the frozen schema")
    if payload["selection_root_split"] != "test":
        raise ValueError("Triple audit must be bound to a published test selection")
    if payload["sampling_protocol"] != TRIPLE_AUDIT_SAMPLING_PROTOCOL:
        raise ValueError("Triple-audit sampling protocol is not the frozen protocol")
    for name in ("dataset", "selection_name", "extractor_id"):
        if not str(payload[name]).strip():
            raise ValueError(f"Triple-audit provenance field {name!r} cannot be empty")
    for name in (
        "selection_ids_sha256",
        "selection_artifact_sha256",
        "graph_artifact_sha256",
    ):
        value = str(payload[name])
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"Triple-audit provenance field {name!r} is not a SHA-256 digest")
    selection_count = int(payload["selection_count"])
    sample_size = int(payload["sample_size"])
    eligible_count = int(payload["eligible_triple_count"])
    sampling_seed = int(payload["sampling_seed"])
    if selection_count <= 0 or sample_size <= 0 or eligible_count < sample_size:
        raise ValueError("Triple-audit provenance contains invalid selection/sample counts")
    payload.update(
        {
            "selection_count": selection_count,
            "sample_size": sample_size,
            "eligible_triple_count": eligible_count,
            "sampling_seed": sampling_seed,
        }
    )
    payload["provenance_sha256"] = stable_hash(payload)
    return payload


def seal_reliability_audit_provenance(
    provenance: Mapping[str, object],
) -> dict[str, object]:
    """Canonicalize the hashes and single experiment stratum sealed into an audit key."""

    payload = dict(provenance)
    payload.pop("provenance_sha256", None)
    required = {
        "schema_version",
        "dataset",
        "score_selection_name",
        "score_selection_ids_sha256",
        "score_selection_id_set_sha256",
        "score_selection_artifact_sha256",
        "audit_selection_name",
        "audit_selection_ids_sha256",
        "audit_selection_id_set_sha256",
        "audit_selection_artifact_sha256",
        "external_scores_sha256",
        "report_point",
        "method",
        "sample_size",
        "seed",
        "stratum",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"Reliability-audit provenance is missing fields: {missing}")
    extra = sorted(set(payload) - required)
    if extra:
        raise ValueError(f"Reliability-audit provenance has unexpected fields: {extra}")
    if payload["schema_version"] != RELIABILITY_AUDIT_PROVENANCE_SCHEMA:
        raise ValueError("Reliability-audit provenance schema is not the frozen schema")
    for name in (
        "dataset",
        "score_selection_name",
        "audit_selection_name",
        "report_point",
        "method",
    ):
        if not str(payload[name]).strip():
            raise ValueError(f"Reliability-audit provenance field {name!r} cannot be empty")
    for name in (
        "score_selection_ids_sha256",
        "score_selection_id_set_sha256",
        "score_selection_artifact_sha256",
        "audit_selection_ids_sha256",
        "audit_selection_id_set_sha256",
        "audit_selection_artifact_sha256",
        "external_scores_sha256",
    ):
        value = str(payload[name])
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError(
                f"Reliability-audit provenance field {name!r} is not a SHA-256 digest"
            )
    sample_size = int(payload["sample_size"])
    seed = int(payload["seed"])
    if sample_size <= 0:
        raise ValueError("Reliability-audit sample_size must be positive")
    stratum = payload["stratum"]
    if not isinstance(stratum, Mapping):
        raise ValueError("Reliability-audit stratum must be an object")
    required_stratum = {
        "dataset",
        "model_id",
        "retriever",
        "replicate_id",
        "run_mode",
        "evidence_scope",
        "external_evaluator",
        "entailment_threshold",
        "selection",
        "selection_ids_sha256",
        "selection_id_set_sha256",
        "generation_source_sha256",
        "structural_graph_sha256",
    }
    if set(stratum) != required_stratum:
        raise ValueError(
            "Reliability-audit stratum has the wrong fields; "
            f"missing={sorted(required_stratum - set(stratum))}, "
            f"extra={sorted(set(stratum) - required_stratum)}"
        )
    if any(
        not str(value).strip()
        for name, value in stratum.items()
        if name != "entailment_threshold"
    ):
        raise ValueError("Reliability-audit stratum contains an empty field")
    for name in (
        "selection_ids_sha256",
        "selection_id_set_sha256",
        "generation_source_sha256",
        "structural_graph_sha256",
    ):
        digest = str(stratum[name])
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ValueError(
                f"Reliability-audit stratum field {name!r} is not a SHA-256 digest"
            )
    if (
        str(stratum["dataset"]) != str(payload["dataset"])
        or str(stratum["selection"]) != str(payload["score_selection_name"])
        or str(stratum["selection_ids_sha256"])
        != str(payload["score_selection_ids_sha256"])
        or str(stratum["selection_id_set_sha256"])
        != str(payload["score_selection_id_set_sha256"])
    ):
        raise ValueError(
            "Reliability-audit stratum is not bound to the sealed score selection"
        )
    threshold = float(stratum["entailment_threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Reliability-audit stratum has an invalid entailment threshold")
    payload["sample_size"] = sample_size
    payload["seed"] = seed
    payload["stratum"] = {**dict(stratum), "entailment_threshold": threshold}
    payload["provenance_sha256"] = stable_hash(payload)
    return payload


def validate_triple_audit_key(
    rows: Iterable[object],
    *,
    expected_provenance: Mapping[str, object],
    expected_question_ids: Sequence[str],
    expected_audit_identities: Sequence[str] | None = None,
    expected_audit_rows: Sequence[Mapping[str, object]] | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Validate the sealed key against actual test artifacts, not only its row count."""

    expected = seal_triple_audit_provenance(expected_provenance)
    records = [dict(_mapping(row)) for row in rows]
    expected_size = int(expected["sample_size"])
    if len(records) != expected_size:
        raise ValueError(
            f"Triple-audit key has {len(records)} rows; expected frozen size {expected_size}"
        )
    allowed_questions = [str(question_id) for question_id in expected_question_ids]
    if len(allowed_questions) != len(set(allowed_questions)) or not allowed_questions:
        raise ValueError("Expected triple-audit question selection is empty or duplicated")
    if len(allowed_questions) != int(expected["selection_count"]):
        raise ValueError("Triple-audit provenance selection_count does not match selected IDs")
    if stable_hash(allowed_questions) != str(expected["selection_ids_sha256"]):
        raise ValueError("Triple-audit provenance selection_ids_sha256 does not match selected IDs")
    allowed_set = set(allowed_questions)
    seen_blind_ids: set[str] = set()
    seen_audit_identities: set[str] = set()
    if expected_audit_identities is not None and expected_audit_rows is not None:
        raise ValueError("Supply replayed triple-audit identities or rows, not both")
    replayed_rows = (
        None if expected_audit_rows is None else [dict(row) for row in expected_audit_rows]
    )
    expected_identities = (
        [str(row.get("audit_identity", "")) for row in replayed_rows]
        if replayed_rows is not None
        else (
            None
            if expected_audit_identities is None
            else [str(identity) for identity in expected_audit_identities]
        )
    )
    if expected_identities is not None and len(expected_identities) != expected_size:
        raise ValueError("Replayed triple-audit sample has the wrong size")
    for index, row in enumerate(records):
        if set(row) != set(TRIPLE_AUDIT_KEY_FIELDS):
            raise ValueError(
                "Triple-audit key row does not match the sealed schema; "
                f"missing={sorted(set(TRIPLE_AUDIT_KEY_FIELDS) - set(row))}, "
                f"extra={sorted(set(row) - set(TRIPLE_AUDIT_KEY_FIELDS))}"
            )
        blind_id = str(row.get("blind_id", "")).strip()
        audit_identity = str(row.get("audit_identity", "")).strip()
        question_id = str(row.get("question_id", "")).strip()
        if not blind_id or not audit_identity or not question_id:
            raise ValueError(f"Triple-audit key row {index} lacks a sealed identity")
        if blind_id in seen_blind_ids or audit_identity in seen_audit_identities:
            raise ValueError("Triple-audit key contains duplicate blind or triple identities")
        seen_blind_ids.add(blind_id)
        seen_audit_identities.add(audit_identity)
        triple_id = str(row.get("triple_id", "")).strip()
        if not triple_id or audit_identity != f"{question_id}:{triple_id}":
            raise ValueError(f"Triple-audit key identity is internally inconsistent for {blind_id}")
        if expected_identities is not None:
            expected_identity = expected_identities[index]
            expected_blind_id = (
                f"KGT-{index + 1:03d}-"
                f"{_rank(int(expected['sampling_seed']), expected_identity)[:8]}"
            )
            if audit_identity != expected_identity or blind_id != expected_blind_id:
                raise ValueError(
                    "Triple-audit key does not reproduce the frozen graph/sample parameters at "
                    f"position {index + 1}"
                )
        if replayed_rows is not None:
            replayed = replayed_rows[index]
            for field in (
                "audit_identity",
                "question_id",
                "dataset",
                "extractor_id",
                "triple_id",
                "source_document_id",
                "evidence_verified",
            ):
                if row[field] != replayed.get(field):
                    raise ValueError(
                        "Triple-audit key does not match the frozen graph row; "
                        f"blind_id={blind_id}, field={field}"
                    )
        if question_id not in allowed_set:
            raise ValueError(
                "Triple-audit key includes question outside the published test selection: "
                f"{question_id}"
            )
        if str(row.get("dataset", "")) != str(expected["dataset"]):
            raise ValueError(f"Triple-audit key dataset mismatch for {blind_id}")
        if str(row.get("extractor_id", "")) != str(expected["extractor_id"]):
            raise ValueError(f"Triple-audit key extractor mismatch for {blind_id}")
        raw_provenance = row.get("audit_provenance")
        if not isinstance(raw_provenance, Mapping):
            raise ValueError(f"Triple-audit key row {blind_id} lacks audit_provenance")
        observed = seal_triple_audit_provenance(raw_provenance)
        if dict(raw_provenance) != observed:
            raise ValueError(f"Triple-audit provenance hash is invalid for {blind_id}")
        if observed != expected:
            raise ValueError(
                f"Triple-audit provenance does not match current inputs for {blind_id}"
            )
    return records, expected


def select_triple_audit_rows(
    graphs: Iterable[object], *, size: int, seed: int
) -> list[Mapping[str, Any]]:
    """Replay the frozen graph-only sampling step for sealed-key verification."""

    return _round_robin_sample(
        flatten_graph_triples(graphs),
        size=size,
        seed=seed,
        identity_key="audit_identity",
        strata=("dataset",),
    )


def join_triple_audit_annotations(
    annotations: Iterable[object],
    key_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Join only human label fields after enforcing a one-to-one blind-ID match."""

    def index(values: Iterable[object], label: str) -> dict[str, dict[str, object]]:
        output: dict[str, dict[str, object]] = {}
        for row_index, raw in enumerate(values):
            row = dict(_mapping(raw))
            blind_id = str(row.get("blind_id", "")).strip()
            if not blind_id:
                raise ValueError(f"{label} row {row_index} lacks blind_id")
            if blind_id in output:
                raise ValueError(f"Duplicate {label} blind_id: {blind_id}")
            output[blind_id] = row
        return output

    key_by_id = index(key_rows, "triple-audit key")
    annotation_by_id = index(annotations, "triple annotation")
    if set(key_by_id) != set(annotation_by_id):
        raise ValueError(
            "Triple annotations and sealed key must contain identical blind IDs; "
            f"missing_annotations={sorted(set(key_by_id) - set(annotation_by_id))[:5]}, "
            f"unknown_annotations={sorted(set(annotation_by_id) - set(key_by_id))[:5]}"
        )
    return [
        {
            **key_row,
            **{
                field: annotation_by_id[str(key_row["blind_id"])].get(field, "")
                for field in TRIPLE_AUDIT_LABEL_FIELDS
            },
        }
        for key_row in key_rows
    ]


def make_reliability_audit_packet(
    observations: Sequence[ReliabilityObservation],
    *,
    question_ids: Sequence[str],
    report_point: str = "gcro_final_all",
    method: str = "gcro",
    seed: int = 42,
    audit_provenance: Mapping[str, object] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Join a published question-ID selection to one auditable row per question.

    ``question_ids`` is deliberately required: the reliability audit is a
    preregistered subset of the test split, not a fresh sample from whatever
    score rows happen to be present at export time.  The input score artifact
    must contain exactly one row for the selected report point and method for
    every published ID.
    """

    rows = [asdict(observation) for observation in observations]
    selected_ids = [str(question_id) for question_id in question_ids]
    if not selected_ids:
        raise ValueError("Reliability audit question-ID selection is empty")
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("Reliability audit question-ID selection contains duplicates")
    selected_id_set = set(selected_ids)
    eligible = [
        row
        for row in rows
        if str(row.get("report_point", "")) == report_point
        and str(row.get("method", "")) == method
        and str(row.get("question_id", "")) in selected_id_set
    ]
    by_question: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in eligible:
        by_question[str(row["question_id"])].append(row)
    missing = [question_id for question_id in selected_ids if question_id not in by_question]
    duplicated = [
        question_id
        for question_id in selected_ids
        if question_id in by_question and len(by_question[question_id]) != 1
    ]
    if missing or duplicated:
        raise ValueError(
            "Reliability audit requires exactly one score row per published question ID for "
            f"report_point={report_point!r}, method={method!r}; "
            f"missing={missing[:5]}, non_unique={duplicated[:5]}"
        )
    selected = [by_question[question_id][0] for question_id in selected_ids]
    stratum_fields = (
        "dataset",
        "model_id",
        "retriever",
        "replicate_id",
        "run_mode",
        "evidence_scope",
        "external_evaluator",
        "entailment_threshold",
        "selection",
        "selection_ids_sha256",
        "selection_id_set_sha256",
        "generation_source_sha256",
        "structural_graph_sha256",
    )
    strata = {
        tuple(row.get(field) for field in stratum_fields)
        for row in selected
    }
    if len(strata) != 1:
        raise ValueError(
            "Reliability audit must contain one complete experiment stratum; "
            f"observed={len(strata)}"
        )
    observed_stratum = dict(zip(stratum_fields, next(iter(strata)), strict=True))
    sealed_provenance = (
        None
        if audit_provenance is None
        else seal_reliability_audit_provenance(audit_provenance)
    )
    if sealed_provenance is not None and sealed_provenance["stratum"] != observed_stratum:
        raise ValueError("Reliability-audit provenance does not match selected score rows")
    if sealed_provenance is not None:
        expected_bindings = {
            "report_point": report_point,
            "method": method,
            "sample_size": len(selected_ids),
            "seed": seed,
            "audit_selection_ids_sha256": stable_hash(selected_ids),
            "audit_selection_id_set_sha256": stable_hash(sorted(selected_ids)),
        }
        for name, expected in expected_bindings.items():
            if sealed_provenance.get(name) != expected:
                raise ValueError(
                    f"Reliability-audit provenance does not bind {name} to the replayed packet"
                )
    incomplete = [
        str(row["observation_id"])
        for row in selected
        if not str(row.get("question", "")).strip()
        or not str(row.get("answer", "")).strip()
        or not row.get("evidence")
    ]
    if incomplete:
        raise ValueError(
            "Reliability audit rows require question, answer, and retrieved evidence; "
            f"incomplete observations={incomplete[:5]}"
        )
    packet: list[dict[str, object]] = []
    key: list[dict[str, object]] = []
    for index, row in enumerate(selected, start=1):
        blind_id = f"REL-{index:03d}-{_rank(seed, str(row['observation_id']))[:8]}"
        packet.append(
            {
                "blind_id": blind_id,
                "question": str(row.get("question", "")),
                "retrieved_evidence": list(row.get("evidence", [])),
                "answer_claim": str(row.get("answer", "")),
                "human_supported": "",
                "human_annotator_2_supported": "",
                "adjudicated_supported": "",
                "notes": "",
            }
        )
        key.append(
            {
                "blind_id": blind_id,
                "observation_id": row["observation_id"],
                "question_id": row["question_id"],
                "dataset": row.get("dataset", ""),
                "model_id": row.get("model_id", ""),
                "retriever": row.get("retriever", ""),
                "replicate_id": row.get("replicate_id", "deterministic"),
                "run_mode": row.get("run_mode", ""),
                "evidence_scope": row.get("evidence_scope", "retrieved"),
                "report_point": row["report_point"],
                "method": row["method"],
                "candidate_index": row.get("candidate_index"),
                "external_evaluator": row["external_evaluator"],
                "entailment_score": row["entailment_score"],
                "entailment_threshold": row["entailment_threshold"],
                "external_entailed": row["entailed"],
                "structural_violation": row["structural_violation"],
                "structural_applicable": row["structural_applicable"],
                "structural_unresolved": row["structural_unresolved"],
                "fallback_used": row["fallback_used"],
                **(
                    {}
                    if sealed_provenance is None
                    else {"audit_provenance": sealed_provenance}
                ),
            }
        )
    return packet, key


def flatten_graph_triples(graphs: Iterable[object]) -> list[dict[str, object]]:
    """Flatten question-level graph records into auditable triple instances."""

    output: list[dict[str, object]] = []
    seen: set[str] = set()
    for raw_graph in graphs:
        outer = _mapping(raw_graph)
        nested = outer.get("graph")
        graph = _mapping(nested) if nested is not None else outer
        raw_question_id = outer.get("question_id", graph.get("question_id"))
        if raw_question_id is None or not str(raw_question_id).strip():
            raise ValueError("Every graph audit row requires a non-empty question_id")
        question_id = str(raw_question_id)
        outer_metadata = outer.get("metadata", {})
        graph_metadata = graph.get("metadata", {})
        metadata = outer_metadata if isinstance(outer_metadata, Mapping) else {}
        if isinstance(graph_metadata, Mapping):
            metadata = {**metadata, **graph_metadata}
        if not isinstance(metadata, Mapping):
            metadata = {}
        for index, raw_triple in enumerate(graph.get("triples", [])):
            triple = _mapping(raw_triple)
            triple_id = str(triple.get("triple_id", f"{question_id}:triple:{index}"))
            head = str(triple.get("head", triple.get("source", ""))).strip()
            relation = str(triple.get("relation", triple.get("predicate", ""))).strip()
            tail = str(triple.get("tail", triple.get("target", ""))).strip()
            if not triple_id.strip() or not head or not relation or not tail:
                raise ValueError(
                    f"Triple {question_id}/{index} requires non-empty ID, head, relation, and tail"
                )
            identity = f"{question_id}:{triple_id}"
            if identity in seen:
                raise ValueError(f"Duplicate extracted triple identity: {identity}")
            seen.add(identity)
            output.append(
                {
                    "audit_identity": identity,
                    "question_id": question_id,
                    "dataset": outer.get(
                        "dataset", graph.get("dataset", metadata.get("dataset", ""))
                    ),
                    "extractor_id": graph.get("extractor_id", ""),
                    "triple_id": triple_id,
                    "head": head,
                    "relation": relation,
                    "tail": tail,
                    "evidence_text": triple.get("evidence_text", ""),
                    "evidence_verified": bool(triple.get("evidence_verified", False)),
                    "source_document_id": triple.get("source_document_id", ""),
                }
            )
    return output


def _join_triple_source_documents(
    triples: Sequence[Mapping[str, object]],
    source_documents: Iterable[object],
) -> list[dict[str, object]]:
    documents: dict[tuple[str, str], Mapping[str, Any]] = {}
    for raw_document in source_documents:
        document = _mapping(raw_document)
        key = (str(document.get("question_id", "")), str(document.get("document_id", "")))
        if not all(key) or not str(document.get("text", "")).strip():
            raise ValueError("Source-document rows require question_id, document_id, and text")
        if key in documents:
            raise ValueError(f"Duplicate source document for triple audit: {key}")
        documents[key] = document

    joined: list[dict[str, object]] = []
    missing: list[tuple[str, str]] = []
    for triple in triples:
        key = (str(triple["question_id"]), str(triple.get("source_document_id", "")))
        document = documents.get(key)
        if document is None:
            missing.append(key)
            continue
        joined.append(
            {
                **triple,
                "source_document_title": str(document.get("title", "")),
                "source_document_text": str(document["text"]),
            }
        )
    if missing:
        raise ValueError(
            "Extracted triples do not resolve to supplied retrieval documents; "
            f"missing={missing[:5]}"
        )
    return joined


def make_triple_audit_packet(
    graphs: Iterable[object],
    *,
    source_documents: Iterable[object],
    size: int = 500,
    seed: int = 42,
    provenance: Mapping[str, object] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Sample 300--500 triples and hide extractor/method metadata from annotators."""

    if not 300 <= size <= 500:
        raise ValueError("The preregistered manual triple audit size must be in [300, 500]")
    triples: list[Mapping[str, object]] = _join_triple_source_documents(
        flatten_graph_triples(graphs), source_documents
    )
    selected = _round_robin_sample(
        triples,
        size=size,
        seed=seed,
        identity_key="audit_identity",
        strata=("dataset",),
    )
    sealed_provenance = (
        None if provenance is None else seal_triple_audit_provenance(provenance)
    )
    if sealed_provenance is not None:
        if int(sealed_provenance["sample_size"]) != size:
            raise ValueError("Triple-audit provenance sample_size disagrees with requested size")
        if int(sealed_provenance["sampling_seed"]) != seed:
            raise ValueError("Triple-audit provenance sampling_seed disagrees with requested seed")
        if int(sealed_provenance["eligible_triple_count"]) != len(triples):
            raise ValueError(
                "Triple-audit provenance eligible_triple_count disagrees with joined triples"
            )
    packet: list[dict[str, object]] = []
    key: list[dict[str, object]] = []
    for index, row in enumerate(selected, start=1):
        blind_id = f"KGT-{index:03d}-{_rank(seed, str(row['audit_identity']))[:8]}"
        packet.append(
            {
                "blind_id": blind_id,
                "head": row["head"],
                "relation": row["relation"],
                "tail": row["tail"],
                "source_document_title": row.get("source_document_title", ""),
                "source_document_text": row["source_document_text"],
                "extracted_evidence_span": row["evidence_text"],
                "annotator_1_relation_supported": "",
                "annotator_1_direction_correct": "",
                "annotator_1_entity_normalization_correct": "",
                "annotator_2_relation_supported": "",
                "annotator_2_direction_correct": "",
                "annotator_2_entity_normalization_correct": "",
                "adjudicated_overall_correct": "",
                "notes": "",
            }
        )
        key_row: dict[str, object] = {
            "blind_id": blind_id,
            "audit_identity": row["audit_identity"],
            "question_id": row["question_id"],
            "dataset": row["dataset"],
            "extractor_id": row["extractor_id"],
            "triple_id": row["triple_id"],
            "source_document_id": row["source_document_id"],
            "evidence_verified": row["evidence_verified"],
        }
        if sealed_provenance is not None:
            key_row["audit_provenance"] = dict(sealed_provenance)
        key.append(key_row)
    return packet, key
