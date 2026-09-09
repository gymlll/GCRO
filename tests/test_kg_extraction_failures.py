from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from gcro.config import ExperimentConfig, default_config_path
from gcro.evaluation.kg_quality import evaluate_document_extraction_outcomes
from gcro.evaluation.qa import evaluate_answer_rows
from gcro.experiments.core import build_graph_stage_record, graph_stage_record_from_dict
from gcro.kg.builder import GraphBuilder
from gcro.kg.extraction import DocumentGraphExtractor
from gcro.models.base import GenerationResponse
from gcro.types import Document, QAExample, RetrievalHit


class _Gateway:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        text, finish = reply
        return GenerationResponse(request.request_id, request.model_id, text, 10, 20, 0.1, finish)


_GOOD = json.dumps({
    "entities": [],
    "triples": [{
        "head": "Alice", "relation": "created", "tail": "A Work", "tail_type": "entity",
        "normalized_value": None, "evidence": "Alice created A Work.",
    }],
})


def test_exhausted_document_keeps_both_outputs_and_distinguishes_valid_empty():
    gateway = _Gateway([('{"entities": [', "length"), ('{"triples": ', "length"),
                        ('{"entities": [], "triples": []}', "stop")])
    extractor = DocumentGraphExtractor(gateway, model_id="extractor", max_repairs=1)
    failed = extractor.extract("q", Document("d1", "First", "source one"))
    empty = extractor.extract("q", Document("d2", "Second", "source two"))
    assert failed.extraction_failed is True
    assert failed.status == "structured_output_failed_after_repair"
    assert failed.entities == failed.triples == []
    assert failed.repair_calls == 1
    assert [row["raw_text"] for row in failed.attempts] == ['{"entities": [', '{"triples": ']
    assert all(row["validation_error"] for row in failed.attempts)
    assert all(row["finish_reason"] == "length" for row in failed.attempts)
    assert sum(row["output_tokens"] for row in failed.attempts) == 40
    assert failed.attempts[0]["request_id"] == gateway.requests[0].request_id
    assert not empty.extraction_failed and empty.status == "success"
    graph = GraphBuilder().build("q", "extractor", [failed, empty], {})
    outcome = evaluate_document_extraction_outcomes([graph])
    assert graph.extraction_calls == 3 and graph.malformed_outputs == 2
    assert outcome["denominator_documents"] == 2
    assert outcome["failed_document_count"] == 1
    assert outcome["successful_empty_document_count"] == 1
    assert outcome["document_extraction_failure_rate"] == 0.5
    assert outcome["affected_question_rate"] == 1
    assert outcome["response_truncation_rate"] == 2 / 3


@pytest.mark.parametrize("replies", [
    [ConnectionError("transport failed")],
    [('bad initial output', "stop"), RuntimeError("environment failed during repair")],
])
def test_transport_or_environment_exceptions_still_abort(replies):
    extractor = DocumentGraphExtractor(_Gateway(replies), model_id="extractor", max_repairs=1)
    with pytest.raises((ConnectionError, RuntimeError)):
        extractor.extract("q", Document("d", "title", "source"))


def test_successful_repair_retains_facts_and_the_failed_initial_attempt():
    gateway = _Gateway([('malformed initial', "length"), (_GOOD, "stop")])
    extractor = DocumentGraphExtractor(gateway, model_id="extractor", max_repairs=1)
    extraction = extractor.extract("q", Document("d", "title", "Alice created A Work."))
    assert not extraction.extraction_failed
    assert extraction.status == "success" and extraction.error is None
    assert extraction.repair_calls == 1 and len(extraction.triples) == 1
    assert extraction.attempts[0]["validation_error"]
    assert extraction.attempts[1]["validation_error"] is None
    graph = GraphBuilder().build("q", "extractor", [extraction], {})
    assert graph.malformed_outputs == 1 and graph.extraction_calls == 2


def test_mixed_document_graph_keeps_question_successful_facts_and_normal_qa():
    example = QAExample("q1", "hotpotqa", "test", "Who created A Work?", ["Alice"], [],
                        "entity", "bridge", "entity_path")
    hits = [RetrievalHit("q1", f"d{i}", i, 1.0, "bm25", f"title{i}", "Alice created A Work.")
            for i in (1, 2)]
    gateway = _Gateway([
        ('{"seed_mentions": ["A Work"], "comparison": null}', "stop"),
        ('malformed initial', "stop"), ('malformed repair', "stop"), (_GOOD, "stop"),
    ])
    record = build_graph_stage_record(
        example, hits, gateway, ExperimentConfig.from_files(default_config_path())
    )
    reloaded = graph_stage_record_from_dict(asdict(record))
    assert reloaded.question_id == reloaded.graph.question_id == "q1"
    assert {triple.source_document_id for triple in reloaded.graph.triples} == {"d2"}
    assert reloaded.graph.metadata["document_extraction_failures"][0]["document_id"] == "d1"
    assert reloaded.graph.metadata["document_extraction_summary"]["failed_document_count"] == 1
    assert len(gateway.requests) == 4  # analyzer, initial+repair failure, second document
    qa = evaluate_answer_rows([{
        "question_id": reloaded.question_id, "answer": "Alice", "answers": example.answers,
        "metadata": reloaded.graph.metadata,
    }])
    assert qa["n_questions"] == 1
    assert qa["exact_match"] == qa["token_f1"] == 1.0


def test_unknown_historical_extraction_outcomes_are_not_reported_as_zero_failures():
    outcome = evaluate_document_extraction_outcomes([{
        "question_id": "old", "extractor_id": "extractor", "entities": [], "triples": [],
    }])
    assert outcome["status"] == "missing_extraction_outcome_metadata"
    assert outcome["document_extraction_failure_rate"] is None
    assert outcome["failed_document_count"] is None
    assert outcome["affected_question_count"] is None
