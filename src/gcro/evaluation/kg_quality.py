"""Automatic 2Wiki coverage and human triple-annotation evaluation."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from statistics import mean
from typing import Any

from ..kg.relations import RELATION_EQUIVALENCE_VERSION, relation_equivalent


def _mapping(record: object) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    if is_dataclass(record):
        return asdict(record)
    raise TypeError(f"Expected a mapping or dataclass, got {type(record).__name__}")


class _QueryAnalysisOutcomes:
    def __init__(self) -> None:
        self.question_ids: set[str] = set()
        self.missing = 0
        self.counts = dict.fromkeys((
            "failed_question_count", "repaired_question_count", "repair_calls",
            "response_count", "malformed_response_count", "truncated_response_count",
            "questions_with_truncation_count", "finish_reason_unavailable_count",
        ), 0)

    def observe(self, raw: object) -> None:
        outer = _mapping(raw)
        graph = _mapping(outer.get("graph", outer))
        qid = str(outer.get("question_id", graph.get("question_id", ""))).strip()
        if not qid or qid in self.question_ids:
            raise ValueError("Query-analysis outcomes require unique question IDs")
        self.question_ids.add(qid)
        analysis = _mapping(outer.get("analysis", {}))
        metadata = _mapping(analysis.get("metadata", {}))
        if metadata.get("query_analysis_protocol") != (
            "explicit_failed_query_analysis_after_fixed_repair_v1"
        ):
            self.missing += 1
            return
        attempts = metadata.get("analysis_attempts")
        repairs = metadata.get("json_repair_calls")
        failed = metadata.get("analysis_failed")
        if (
            analysis.get("question_id") != qid
            or type(failed) is not bool
            or type(repairs) is not int or repairs < 0
            or not isinstance(attempts, list) or len(attempts) != repairs + 1
            or any(not isinstance(attempt, Mapping) for attempt in attempts)
        ):
            raise ValueError("Query-analysis outcome metadata is incomplete or inconsistent")
        if failed and not (
            repairs > 0
            and analysis.get("seed_mentions") == []
            and analysis.get("comparison") is None
            and metadata.get("analysis_status") == "structured_output_failed_after_repair"
            and metadata.get("analysis_error")
            and all(attempt.get("validation_error") for attempt in attempts)
        ):
            raise ValueError(
                "Failed query analysis must retain exhausted errors without inferred seeds"
            )
        if not failed and (
            metadata.get("analysis_status") != "success"
            or metadata.get("analysis_error") is not None
            or attempts[-1].get("validation_error") is not None
        ):
            raise ValueError("Successful query analysis has inconsistent validation status")
        if any("finish_reason" not in attempt or "raw_text" not in attempt for attempt in attempts):
            raise ValueError("Query-analysis attempts lack raw output or finish-reason accounting")
        self.counts["failed_question_count"] += int(failed)
        self.counts["repaired_question_count"] += int(repairs > 0)
        self.counts["repair_calls"] += repairs
        self.counts["response_count"] += len(attempts)
        self.counts["malformed_response_count"] += sum(
            bool(attempt.get("validation_error")) for attempt in attempts
        )
        self.counts["truncated_response_count"] += sum(
            attempt["finish_reason"] == "length" for attempt in attempts
        )
        self.counts["questions_with_truncation_count"] += int(
            any(attempt["finish_reason"] == "length" for attempt in attempts)
        )
        self.counts["finish_reason_unavailable_count"] += sum(
            attempt["finish_reason"] is None for attempt in attempts
        )

    def report(self) -> dict[str, Any]:
        total = len(self.question_ids)
        if not total:
            raise ValueError("Query-analysis outcomes require graph-stage rows")
        complete = self.missing == 0
        return {
            "protocol": "explicit_failed_query_analysis_after_fixed_repair_v1",
            "status": "available" if complete else "missing_query_analysis_outcome_metadata",
            "denominator_questions": total,
            "questions_missing_query_analysis_metadata": self.missing,
            **{key: value if complete else None for key, value in self.counts.items()},
            "query_analysis_failure_rate": (
                self.counts["failed_question_count"] / total if complete else None
            ),
            "query_analysis_repair_rate": (
                self.counts["repaired_question_count"] / total if complete else None
            ),
            "query_analysis_truncation_rate": (
                self.counts["questions_with_truncation_count"] / total if complete else None
            ),
            "response_truncation_rate": (
                self.counts["truncated_response_count"] / self.counts["response_count"]
                if complete and self.counts["response_count"] else None
            ),
            "scope_note": "question-only analysis, independent of per-document KG extraction",
        }


def evaluate_query_analysis_outcomes(graphs: Iterable[object]) -> dict[str, Any]:
    outcomes = _QueryAnalysisOutcomes()
    for raw in graphs:
        outcomes.observe(raw)
    return outcomes.report()


def evaluate_graph_construction_outcomes(graphs: Iterable[object]) -> dict[str, Any]:
    """Stream each graph-stage row once, keeping document and question failures separate."""
    query_outcomes = _QueryAnalysisOutcomes()

    def observed_rows():
        for raw in graphs:
            query_outcomes.observe(raw)
            yield raw

    result = evaluate_document_extraction_outcomes(observed_rows())
    result["query_analysis_outcomes"] = query_outcomes.report()
    return result


def evaluate_document_extraction_outcomes(graphs: Iterable[object]) -> dict[str, Any]:
    """Stream explicit extraction availability; unknown historical fields never become zero."""
    fields = (
        "denominator_documents", "failed_document_count", "successful_document_count",
        "successful_empty_document_count", "repaired_document_count", "repair_calls",
        "response_count", "malformed_output_count", "truncated_response_count",
        "documents_with_truncation_count", "finish_reason_unavailable_count",
    )
    totals = dict.fromkeys(fields, 0)
    question_ids: set[str] = set()
    missing = affected = empty = incomplete_traces = 0
    extractors: set[str] = set()
    for raw in graphs:
        outer = _mapping(raw)
        graph = _mapping(outer.get("graph", outer))
        qid = str(outer.get("question_id", graph.get("question_id", ""))).strip()
        if not qid or qid in question_ids or str(graph.get("question_id", qid)) != qid:
            raise ValueError("Extraction outcomes require unique, aligned question IDs")
        question_ids.add(qid)
        extractors.add(str(graph.get("extractor_id", "")))
        metadata = _mapping(graph.get("metadata", {}))
        summary = metadata.get("document_extraction_summary")
        empty += int(not graph.get("triples"))
        if summary is None:
            missing += 1
            continue
        summary = _mapping(summary)
        if any(type(summary.get(key)) is not int or summary[key] < 0 for key in fields):
            raise ValueError("Extraction summary requires explicit non-negative integer counts")
        documents = summary["denominator_documents"]
        if (
            documents != metadata.get("document_count")
            or summary["failed_document_count"] + summary["successful_document_count"] != documents
            or summary["failed_document_count"]
            != len(metadata.get("document_extraction_failures", []))
            or summary["successful_empty_document_count"] > summary["successful_document_count"]
            or summary["repaired_document_count"] > documents
            or summary["documents_with_truncation_count"] > documents
            or summary["truncated_response_count"] > summary["response_count"]
            or summary["malformed_output_count"] > summary["response_count"]
            or summary["finish_reason_unavailable_count"] > summary["response_count"]
        ):
            raise ValueError("Inconsistent document extraction denominator or outcome counts")
        trace_complete = summary.get("attempt_trace_complete") is True
        if trace_complete and summary["response_count"] != documents + summary["repair_calls"]:
            raise ValueError(
                "Complete extraction trace must retain initial and every repair response"
            )
        incomplete_traces += int(not trace_complete)
        affected += int(summary["failed_document_count"] > 0)
        for key in fields:
            totals[key] += summary[key]
    if not question_ids:
        raise ValueError("Extraction outcomes require graph-stage rows")
    complete = missing == 0
    traces_complete = complete and incomplete_traces == 0
    documents = totals["denominator_documents"]
    responses = totals["response_count"]
    return {
        "protocol": "explicit_failed_document_after_fixed_repair_v1",
        "status": "available" if complete else "missing_extraction_outcome_metadata",
        "extractor_ids": sorted(extractors),
        "denominator_questions": len(question_ids),
        "questions_missing_extraction_outcome_metadata": missing,
        "questions_with_incomplete_attempt_traces": incomplete_traces,
        "affected_question_count": affected if complete else None,
        "affected_question_rate": affected / len(question_ids) if complete else None,
        "empty_triple_graph_question_count": empty,
        **{key: value if complete else None for key, value in totals.items()},
        "document_extraction_failure_rate": (
            totals["failed_document_count"] / documents if complete and documents else None
        ),
        "document_repair_rate": (
            totals["repaired_document_count"] / documents if complete and documents else None
        ),
        "document_truncation_rate": (
            totals["documents_with_truncation_count"] / documents
            if traces_complete and documents else None
        ),
        "response_truncation_rate": (
            totals["truncated_response_count"] / responses
            if traces_complete and responses else None
        ),
        "response_malformed_rate": (
            totals["malformed_output_count"] / responses
            if traces_complete and responses else None
        ),
        "denominator_note": "all attempted retrieved documents; all selected questions retained",
        "truncation_note": (
            "only explicit finish_reason=length; missing finish reasons counted separately"
        ),
        "qa_note": (
            "document extraction failure does not imply final-answer abstention or forced QA zero"
        ),
    }


def normalize_graph_text(value: object) -> str:
    """Conservatively normalize graph labels without removing semantic articles."""

    text = unicodedata.normalize("NFKC", str(value)).casefold().replace("_", " ")
    text = "".join(" " if unicodedata.category(char).startswith("P") else char for char in text)
    return re.sub(r"\s+", " ", text).strip()


def _triple_values(triple: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(triple.get("head", triple.get("source", ""))),
        str(triple.get("relation", triple.get("predicate", ""))),
        str(triple.get("tail", triple.get("target", ""))),
    )


def _entity_forms(graph: Mapping[str, Any]) -> tuple[dict[str, set[str]], set[str]]:
    by_id: dict[str, set[str]] = {}
    all_forms: set[str] = set()
    for raw_entity in graph.get("entities", []):
        entity = _mapping(raw_entity)
        entity_id = str(entity.get("entity_id", entity.get("id", entity.get("canonical_name", ""))))
        forms = {
            normalize_graph_text(entity.get("canonical_name", entity.get("name", ""))),
            *(normalize_graph_text(alias) for alias in entity.get("aliases", [])),
        }
        forms.discard("")
        by_id[entity_id] = forms
        all_forms.update(forms)
    return by_id, all_forms


def _predicted_triple_forms(graph: Mapping[str, Any]) -> list[tuple[set[str], str, set[str]]]:
    entity_by_id, _ = _entity_forms(graph)
    output: list[tuple[set[str], str, set[str]]] = []
    for raw_triple in graph.get("triples", []):
        triple = _mapping(raw_triple)
        head, relation, tail = _triple_values(triple)
        head_forms = {normalize_graph_text(head)}
        tail_forms = {normalize_graph_text(tail)}
        head_forms.update(entity_by_id.get(str(triple.get("head_id", "")), set()))
        tail_forms.update(entity_by_id.get(str(triple.get("tail_id", "")), set()))
        head_forms.discard("")
        tail_forms.discard("")
        output.append((head_forms, normalize_graph_text(relation), tail_forms))
    return output


def evaluate_2wiki_gold_coverage(
    examples: Iterable[object],
    graphs: Iterable[object],
) -> dict[str, object]:
    """Measure gold-triple recall, complete-chain coverage, and entity coverage.

    Gold 2Wiki evidences are incomplete reasoning annotations, not exhaustive KG
    labels.  Accordingly this function has no automatic extraction-precision
    output.
    """

    graph_by_question: dict[str, Mapping[str, Any]] = {}
    for raw in graphs:
        outer = _mapping(raw)
        nested = outer.get("graph")
        graph = _mapping(nested) if nested is not None else outer
        raw_question_id = outer.get("question_id", graph.get("question_id"))
        if raw_question_id is None or not str(raw_question_id).strip():
            raise ValueError("Every extracted graph requires a non-empty question_id")
        question_id = str(raw_question_id)
        if question_id in graph_by_question:
            raise ValueError(f"Duplicate graph for question {question_id}")
        graph_by_question[question_id] = graph

    per_question: list[dict[str, object]] = []
    total_gold_triples = 0
    total_matched_triples = 0
    total_gold_entities = 0
    total_covered_entities = 0
    seen_examples: set[str] = set()
    for raw_example in examples:
        example = _mapping(raw_example)
        question_id = str(example["question_id"])
        if question_id in seen_examples:
            raise ValueError(f"Duplicate 2Wiki example question_id: {question_id}")
        seen_examples.add(question_id)
        raw_gold = example.get("gold_triples", [])
        gold_triples = [_triple_values(_mapping(triple)) for triple in raw_gold]
        if not gold_triples:
            continue
        if question_id not in graph_by_question:
            raise ValueError(f"Missing extracted graph for 2Wiki question {question_id}")
        graph = graph_by_question[question_id]
        predicted = _predicted_triple_forms(graph)
        _, predicted_entities = _entity_forms(graph)
        for head_forms, _relation, tail_forms in predicted:
            predicted_entities.update(head_forms)
            predicted_entities.update(tail_forms)

        matched_flags: list[bool] = []
        strict_matched_flags: list[bool] = []
        entity_pair_flags: list[bool] = []
        for gold_head, gold_relation, gold_tail in gold_triples:
            normalized_head = normalize_graph_text(gold_head)
            normalized_relation = normalize_graph_text(gold_relation)
            normalized_tail = normalize_graph_text(gold_tail)
            entity_pair_flags.append(
                any(
                    normalized_head in predicted_heads
                    and normalized_tail in predicted_tails
                    for predicted_heads, _predicted_relation, predicted_tails in predicted
                )
            )
            strict_matched_flags.append(
                any(
                    normalized_head in predicted_heads
                    and normalized_relation == predicted_relation
                    and normalized_tail in predicted_tails
                    for predicted_heads, predicted_relation, predicted_tails in predicted
                )
            )
            matched_flags.append(
                any(
                    normalized_head in predicted_heads
                    and relation_equivalent(normalized_relation, predicted_relation)
                    and normalized_tail in predicted_tails
                    for predicted_heads, predicted_relation, predicted_tails in predicted
                )
            )
        gold_entities = {
            normalize_graph_text(entity)
            for triple in gold_triples
            for entity in (triple[0], triple[2])
            if normalize_graph_text(entity)
        }
        covered_entities = gold_entities & predicted_entities
        total_gold_triples += len(gold_triples)
        total_matched_triples += sum(matched_flags)
        total_gold_entities += len(gold_entities)
        total_covered_entities += len(covered_entities)
        per_question.append(
            {
                "question_id": question_id,
                "gold_triples": len(gold_triples),
                "matched_gold_triples": sum(matched_flags),
                "gold_relation_recall": sum(matched_flags) / len(gold_triples),
                "strict_lexical_matched_gold_triples": sum(strict_matched_flags),
                "strict_lexical_gold_relation_recall": (
                    sum(strict_matched_flags) / len(gold_triples)
                ),
                "entity_pair_coverage": sum(entity_pair_flags) / len(gold_triples),
                "complete_reasoning_chain_covered": all(matched_flags),
                "strict_lexical_complete_reasoning_chain_covered": all(
                    strict_matched_flags
                ),
                "gold_entities": len(gold_entities),
                "covered_gold_entities": len(covered_entities),
                "entity_coverage": (
                    len(covered_entities) / len(gold_entities) if gold_entities else None
                ),
            }
        )
    if not per_question:
        raise ValueError("No examples with 2Wiki gold triples were supplied")
    entity_macro_values = [
        float(row["entity_coverage"])
        for row in per_question
        if row["entity_coverage"] is not None
    ]
    return {
        "n_questions_with_gold_chain": len(per_question),
        "gold_reasoning_relation_recall_micro": total_matched_triples / total_gold_triples,
        "gold_reasoning_relation_recall_macro": mean(
            float(row["gold_relation_recall"]) for row in per_question
        ),
        "reasoning_chain_coverage": mean(
            float(bool(row["complete_reasoning_chain_covered"])) for row in per_question
        ),
        "strict_lexical_gold_reasoning_relation_recall_micro": sum(
            int(row["strict_lexical_matched_gold_triples"]) for row in per_question
        )
        / total_gold_triples,
        "strict_lexical_gold_reasoning_relation_recall_macro": mean(
            float(row["strict_lexical_gold_relation_recall"]) for row in per_question
        ),
        "strict_lexical_reasoning_chain_coverage": mean(
            float(bool(row["strict_lexical_complete_reasoning_chain_covered"]))
            for row in per_question
        ),
        "entity_pair_coverage_micro": sum(
            float(row["entity_pair_coverage"]) * int(row["gold_triples"])
            for row in per_question
        )
        / total_gold_triples,
        "entity_coverage_micro": total_covered_entities / total_gold_entities,
        "entity_coverage_macro": mean(entity_macro_values) if entity_macro_values else None,
        "gold_triples": total_gold_triples,
        "matched_gold_triples": total_matched_triples,
        "gold_entities": total_gold_entities,
        "covered_gold_entities": total_covered_entities,
        "per_question": per_question,
        "scope_note": (
            "2Wiki gold evidences are incomplete; only recall/coverage are valid automatically"
        ),
        "relation_match_protocol": RELATION_EQUIVALENCE_VERSION,
        "relation_match_note": (
            "Primary relation recall uses exact normalization or a frozen conservative lexical "
            "paraphrase family; strict lexical recall is reported as a lower bound."
        ),
    }


_TRUE_LABELS = frozenset({"1", "true", "yes", "y", "supported", "correct"})
_FALSE_LABELS = frozenset({"0", "false", "no", "n", "unsupported", "incorrect"})
_CRITERIA = ("relation_supported", "direction_correct", "entity_normalization_correct")


def parse_binary_label(value: object) -> bool | None:
    if value is None or str(value).strip() == "":
        return None
    normalized = str(value).strip().casefold()
    if normalized in _TRUE_LABELS:
        return True
    if normalized in _FALSE_LABELS:
        return False
    raise ValueError(f"Unrecognized binary annotation label: {value!r}")


def cohen_kappa(labels_a: Sequence[bool], labels_b: Sequence[bool]) -> float | None:
    """Compute binary Cohen's kappa; return null when chance agreement is one."""

    if len(labels_a) != len(labels_b):
        raise ValueError("Cohen kappa inputs must be aligned")
    if not labels_a:
        return None
    observed = sum(
        a == b for a, b in zip(labels_a, labels_b, strict=True)
    ) / len(labels_a)
    p_a = sum(labels_a) / len(labels_a)
    p_b = sum(labels_b) / len(labels_b)
    expected = p_a * p_b + (1.0 - p_a) * (1.0 - p_b)
    if expected == 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def evaluate_triple_annotations(rows: Iterable[object]) -> dict[str, object]:
    """Evaluate complete double annotation and consensus/adjudicated precision."""

    records = [dict(_mapping(row)) for row in rows]
    if not records:
        raise ValueError("Triple annotation evaluation requires rows")
    if any(not str(row.get("blind_id", "")).strip() for row in records):
        raise ValueError("Every triple annotation row requires its frozen blind_id")
    blind_ids = [str(row["blind_id"]) for row in records]
    if len(blind_ids) != len(set(blind_ids)):
        raise ValueError("Triple annotations contain duplicate blind_id values")

    parsed_rows: list[tuple[tuple[bool, ...], tuple[bool, ...], bool | None]] = []
    for row_index, row in enumerate(records):
        labels_a = tuple(
            parse_binary_label(row.get(f"annotator_1_{criterion}"))
            for criterion in _CRITERIA
        )
        labels_b = tuple(
            parse_binary_label(row.get(f"annotator_2_{criterion}"))
            for criterion in _CRITERIA
        )
        if any(value is None for value in (*labels_a, *labels_b)):
            identity = row.get("blind_id", row_index)
            raise ValueError(
                f"Triple {identity} is not fully labeled by both independent annotators"
            )
        parsed_rows.append(
            (
                tuple(bool(value) for value in labels_a),
                tuple(bool(value) for value in labels_b),
                parse_binary_label(row.get("adjudicated_overall_correct")),
            )
        )

    criterion_results: dict[str, dict[str, object]] = {}
    for criterion_index, criterion in enumerate(_CRITERIA):
        paired_a = [labels_a[criterion_index] for labels_a, _labels_b, _adj in parsed_rows]
        paired_b = [labels_b[criterion_index] for _labels_a, labels_b, _adj in parsed_rows]
        criterion_results[criterion] = {
            "n_double_annotated": len(paired_a),
            "annotator_1_positive_rate": mean(paired_a) if paired_a else None,
            "annotator_2_positive_rate": mean(paired_b) if paired_b else None,
            "cohen_kappa": cohen_kappa(paired_a, paired_b),
            "raw_agreement": (
                sum(
                    a == b
                    for a, b in zip(paired_a, paired_b, strict=True)
                )
                / len(paired_a)
                if paired_a
                else None
            ),
        }

    overall_a = [all(labels_a) for labels_a, _labels_b, _adj in parsed_rows]
    overall_b = [all(labels_b) for _labels_a, labels_b, _adj in parsed_rows]
    final_labels: list[bool] = []
    explicit_adjudications = 0
    disagreements = 0
    unresolved_disagreements = 0
    for row_index, (label_a, label_b, adjudicated) in enumerate(
        zip(overall_a, overall_b, (row[2] for row in parsed_rows), strict=True)
    ):
        if adjudicated is not None:
            explicit_adjudications += 1
        if label_a == label_b:
            if adjudicated is not None and adjudicated != label_a:
                identity = records[row_index].get("blind_id", row_index)
                raise ValueError(
                    f"Adjudicated label conflicts with annotator consensus for {identity}"
                )
            final_labels.append(label_a)
        else:
            disagreements += 1
            if adjudicated is None:
                unresolved_disagreements += 1
            else:
                final_labels.append(adjudicated)

    return {
        "annotation_unit": "extracted triple",
        "n_rows": len(records),
        "criteria": criterion_results,
        "overall": {
            "n_double_annotated": len(overall_a),
            "annotator_1_triple_precision": mean(overall_a) if overall_a else None,
            "annotator_2_triple_precision": mean(overall_b) if overall_b else None,
            "cohen_kappa": cohen_kappa(overall_a, overall_b),
            "raw_agreement": (
                sum(
                    a == b
                    for a, b in zip(overall_a, overall_b, strict=True)
                )
                / len(overall_a)
                if overall_a
                else None
            ),
            "n_disagreements": disagreements,
            "n_unresolved_disagreements": unresolved_disagreements,
            "n_explicit_adjudications": explicit_adjudications,
            "n_consensus_or_adjudicated": len(final_labels),
            "adjudicated_triple_precision": (
                mean(final_labels) if not unresolved_disagreements else None
            ),
        },
        "correctness_rule": "all three criteria must be true",
        "final_precision_rule": (
            "annotator consensus plus adjudication for every overall-label disagreement"
        ),
    }
