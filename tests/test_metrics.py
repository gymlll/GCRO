from __future__ import annotations

import math

import pytest

from gcro.evaluation.audit import (
    TRIPLE_AUDIT_PROVENANCE_SCHEMA,
    TRIPLE_AUDIT_SAMPLING_PROTOCOL,
    join_triple_audit_annotations,
    make_triple_audit_packet,
    seal_triple_audit_provenance,
    select_triple_audit_rows,
    validate_triple_audit_key,
)
from gcro.evaluation.cost import summarize_usage_ledger
from gcro.evaluation.kg_quality import cohen_kappa, evaluate_triple_annotations
from gcro.evaluation.qa import exact_match_score, f1_score, normalize_answer, score_answer
from gcro.io import stable_hash


def test_official_normalization_order() -> None:
    assert normalize_answer("  The, QUICK--fox! ") == "quickfox"
    assert exact_match_score("An Eiffel Tower", "Eiffel Tower") == 1.0


def test_f1_uses_counter_not_set_overlap() -> None:
    # Common multiset is {cat: 1, dog: 1}; precision=recall=2/3.
    assert f1_score("cat cat dog", "cat dog dog") == pytest.approx(2.0 / 3.0)


def test_hotpot_yes_no_boundary() -> None:
    assert f1_score("yes indeed", "yes") == 0.0
    assert f1_score("no", "yes") == 0.0
    assert f1_score("yes", "yes") == 1.0
    assert f1_score("noanswer", "answer") == 0.0


def test_empty_answers_follow_squad_boundary() -> None:
    assert f1_score("", "") == 1.0
    assert f1_score("", "something") == 0.0


def test_maximum_over_answer_aliases() -> None:
    score = score_answer("NYC", ["New York City", "NYC"])
    assert score.exact_match == 1.0
    assert score.token_f1 == 1.0
    assert score.matched_reference_for_em == "NYC"


def test_binary_cohen_kappa_and_degenerate_case() -> None:
    assert cohen_kappa([True, True, False, False], [True, True, False, False]) == 1.0
    assert cohen_kappa([True, True], [True, True]) is None


def test_manual_triple_precision_requires_all_three_criteria() -> None:
    rows = [
        {
            "blind_id": "KGT-001",
            "annotator_1_relation_supported": "yes",
            "annotator_1_direction_correct": "yes",
            "annotator_1_entity_normalization_correct": "yes",
            "annotator_2_relation_supported": "yes",
            "annotator_2_direction_correct": "yes",
            "annotator_2_entity_normalization_correct": "yes",
            "adjudicated_overall_correct": "yes",
        },
        {
            "blind_id": "KGT-002",
            "annotator_1_relation_supported": "yes",
            "annotator_1_direction_correct": "no",
            "annotator_1_entity_normalization_correct": "yes",
            "annotator_2_relation_supported": "yes",
            "annotator_2_direction_correct": "no",
            "annotator_2_entity_normalization_correct": "yes",
            "adjudicated_overall_correct": "no",
        },
    ]
    result = evaluate_triple_annotations(rows)
    assert result["overall"]["annotator_1_triple_precision"] == 0.5
    assert result["overall"]["annotator_2_triple_precision"] == 0.5
    assert result["overall"]["adjudicated_triple_precision"] == 0.5
    assert math.isclose(result["overall"]["raw_agreement"], 1.0)


def test_triple_audit_uses_actual_source_document_not_only_claimed_span() -> None:
    graph = {
        "question_id": "q1",
        "extractor_id": "extractor",
        "triples": [
            {
                "triple_id": f"t{index}",
                "head": "A",
                "relation": "related to",
                "tail": f"B{index}",
                "source_document_id": "d1",
                "evidence_text": "extractor claimed span",
                "evidence_verified": False,
            }
            for index in range(300)
        ],
    }
    documents = [
        {
            "question_id": "q1",
            "document_id": "d1",
            "title": "Source",
            "text": "The complete source document used during extraction.",
        }
    ]
    packet, key = make_triple_audit_packet(
        [graph], source_documents=documents, size=300, seed=42
    )
    assert len(packet) == 300
    assert packet[0]["source_document_text"] == documents[0]["text"]
    assert packet[0]["extracted_evidence_span"] == "extractor claimed span"
    assert key[0]["evidence_verified"] is False


def test_triple_audit_key_is_bound_to_selection_graph_and_blind_ids() -> None:
    graph = {
        "question_id": "q1",
        "dataset": "2wikimultihopqa",
        "extractor_id": "qwen2.5-7b-instruct",
        "triples": [
            {
                "triple_id": f"t{index}",
                "head": "A",
                "relation": "related to",
                "tail": f"B{index}",
                "source_document_id": "d1",
                "evidence_text": "evidence",
                "evidence_verified": True,
            }
            for index in range(300)
        ],
    }
    provenance = {
        "schema_version": TRIPLE_AUDIT_PROVENANCE_SCHEMA,
        "dataset": "2wikimultihopqa",
        "selection_name": "test",
        "selection_root_split": "test",
        "selection_count": 1,
        "selection_ids_sha256": stable_hash(["q1"]),
        "selection_artifact_sha256": "b" * 64,
        "extractor_id": "qwen2.5-7b-instruct",
        "graph_artifact_sha256": "c" * 64,
        "sample_size": 300,
        "sampling_seed": 42,
        "sampling_protocol": TRIPLE_AUDIT_SAMPLING_PROTOCOL,
        "eligible_triple_count": 300,
    }
    packet, key = make_triple_audit_packet(
        [graph],
        source_documents=[
            {
                "question_id": "q1",
                "document_id": "d1",
                "title": "source",
                "text": "source document",
            }
        ],
        size=300,
        seed=42,
        provenance=provenance,
    )
    validated, sealed = validate_triple_audit_key(
        key,
        expected_provenance=provenance,
        expected_question_ids=["q1"],
        expected_audit_rows=select_triple_audit_rows([graph], size=300, seed=42),
    )
    assert len(validated) == 300
    assert sealed["graph_artifact_sha256"] == "c" * 64
    annotations = [
        {
            **row,
            "annotator_1_relation_supported": "yes",
            "annotator_1_direction_correct": "yes",
            "annotator_1_entity_normalization_correct": "yes",
            "annotator_2_relation_supported": "yes",
            "annotator_2_direction_correct": "yes",
            "annotator_2_entity_normalization_correct": "yes",
            "adjudicated_overall_correct": "yes",
        }
        for row in packet
    ]
    joined = join_triple_audit_annotations(annotations, key)
    assert [row["blind_id"] for row in joined] == [row["blind_id"] for row in key]
    with pytest.raises(ValueError, match="identical blind IDs"):
        join_triple_audit_annotations(annotations[:-1], key)
    tampered = [{**row} for row in key]
    tampered[0]["audit_provenance"] = {
        **tampered[0]["audit_provenance"],
        "graph_artifact_sha256": "d" * 64,
    }
    with pytest.raises(ValueError, match="provenance hash"):
        validate_triple_audit_key(
            tampered,
            expected_provenance=provenance,
            expected_question_ids=["q1"],
        )
    extra_provenance = seal_triple_audit_provenance(
        {**provenance, "unverified_source_hash": "d" * 64}
    )
    tampered_provenance = [
        {**row, "audit_provenance": extra_provenance} for row in key
    ]
    with pytest.raises(ValueError, match="does not match current inputs"):
        validate_triple_audit_key(
            tampered_provenance,
            expected_provenance=provenance,
            expected_question_ids=["q1"],
        )
    tampered_key_row = [{**row} for row in key]
    tampered_key_row[0]["source_document_id"] = "different-document"
    with pytest.raises(ValueError, match="frozen graph row"):
        validate_triple_audit_key(
            tampered_key_row,
            expected_provenance=provenance,
            expected_question_ids=["q1"],
            expected_audit_rows=select_triple_audit_rows([graph], size=300, seed=42),
        )


def test_cost_keeps_requests_and_completions_distinct() -> None:
    rows = [
        {
            "question_id": "q1",
            "method": "tot_adapted_5call",
            "stage": "baseline_total",
            "calls": 5,
            "requests": 5,
            "completions": 11,
            "input_tokens": None,
            "output_tokens": None,
            "latency_seconds": 2.0,
        },
        {
            "question_id": "q1",
            "method": "gcro",
            "stage": "query_analysis",
            "calls": 1,
            "completions": 1,
            "input_tokens": 10,
            "output_tokens": 5,
            "latency_seconds": 0.5,
        },
    ]
    result = summarize_usage_ledger(rows)
    by_method = {row["method"]: row for row in result["groups"]}
    assert by_method["tot_adapted_5call"]["requests_total"] == 5
    assert by_method["tot_adapted_5call"]["completions_total"] == 11
    assert by_method["tot_adapted_5call"]["input_tokens_per_question"] is None
    assert by_method["gcro"]["kg_extraction_calls_total"] == 1


def test_cost_does_not_claim_complete_tokens_when_retry_attempt_tokens_are_missing() -> None:
    rows = [
        {
            "question_id": "q1",
            "method": "gcro",
            "stage": "generation",
            "calls": 2,
            "requests": 2,
            "completions": 1,
            "input_tokens": 30,
            "output_tokens": 8,
            "latency_seconds": 1.0,
            "metadata": {"failed_attempt_token_usage_available": False},
        }
    ]
    group = summarize_usage_ledger(rows)["groups"][0]
    assert group["requests_total"] == 2
    assert group["completions_total"] == 1
    assert group["input_tokens_observed_total"] == 30
    assert group["output_tokens_observed_total"] == 8
    assert group["rows_with_unmeasured_failed_attempt_tokens"] == 1
    assert group["all_physical_attempt_tokens_measured"] is False
    assert group["input_tokens_per_question"] is None
    assert group["output_tokens_per_question"] is None


def test_cost_does_not_treat_non_generative_bge_request_as_failed_retry() -> None:
    rows = [
        {
            "question_id": "q1",
            "method": "naive_rag",
            "stage": "embedding",
            "calls": 1,
            "requests": 1,
            "completions": 0,
            "input_tokens": 12,
            "output_tokens": 0,
            "latency_seconds": 0.1,
            "metadata": {
                "output_tokens_semantics": "non_generative_zero",
                "transport": {"attempts": 1, "retry_count": 0},
                "failed_attempt_token_usage_available": False,
            },
        }
    ]
    group = summarize_usage_ledger(rows)["groups"][0]
    assert group["requests_total"] == 1
    assert group["completions_total"] == 0
    assert group["rows_with_unmeasured_failed_attempt_tokens"] == 0
    assert group["all_physical_attempt_tokens_measured"] is True
    assert group["input_tokens_per_question"] == 12
    assert group["output_tokens_per_question"] == 0
