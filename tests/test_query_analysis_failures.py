from __future__ import annotations

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest

from gcro.config import ExperimentConfig, default_config_path
from gcro.constraints import ConstraintEngine, ConstraintPipeline
from gcro.evaluation.kg_quality import evaluate_graph_construction_outcomes
from gcro.experiments.core import build_graph_stage_record, graph_stage_record_from_dict
from gcro.kg.extraction import QueryAnalyzer, query_analysis_schema
from gcro.models.base import GenerationResponse
from gcro.serde import analysis_from_dict
from gcro.types import Candidate, QAExample, RetrievalHit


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
        return GenerationResponse(request.request_id, request.model_id, text, 12, 512, 0.1, finish)


_BAD = '{"seed_mentions":["A"],"comparison":' + ' ' * 120
_EMPTY = '{"seed_mentions":[],"comparison":null}'
_DOC = json.dumps({"entities": [], "triples": [{
    "head": "A", "relation": "created", "tail": "B", "tail_type": "entity",
    "normalized_value": None, "evidence": "A created B.",
}]})


def test_exhausted_query_analysis_keeps_both_attempts_and_never_guesses_seeds():
    gateway = _Gateway([(_BAD, "length"), (_BAD + ' ', "length")])
    analysis = QueryAnalyzer(gateway, model_id="extractor").analyze("q", "Who created B?")
    restored = analysis_from_dict(asdict(analysis))
    assert restored.seed_mentions == [] and restored.comparison is None
    metadata = restored.metadata
    assert metadata["analysis_failed"] is True
    assert metadata["analysis_status"] == "structured_output_failed_after_repair"
    assert metadata["json_repair_calls"] == 1
    assert metadata["analysis_raw_text"] == _BAD + ' '
    assert len(metadata["analysis_attempts"]) == 2
    assert all(attempt["validation_error"] for attempt in metadata["analysis_attempts"])
    assert all(attempt["finish_reason"] == "length" for attempt in metadata["analysis_attempts"])
    assert [row["request_id"] for row in metadata["analysis_attempts"]] == [
        request.request_id for request in gateway.requests
    ]
    assert metadata["analysis_attempts"][0]["raw_text_sha256"] == sha256(_BAD.encode()).hexdigest()
    assert sum(row["output_tokens"] for row in metadata["analysis_attempts"]) == 1024


def test_repaired_success_and_valid_empty_analysis_are_not_failures():
    gateway = _Gateway([(_BAD, "length"), (_EMPTY, "stop"), (_EMPTY, "stop")])
    analyzer = QueryAnalyzer(gateway, model_id="extractor")
    repaired = analyzer.analyze("q1", "Who?")
    empty = analyzer.analyze("q2", "Who?")
    for analysis in (repaired, empty):
        assert analysis.metadata["analysis_failed"] is False
        assert analysis.metadata["analysis_status"] == "success"
        assert analysis.metadata["analysis_error"] is None
        assert analysis.seed_mentions == []
    assert repaired.metadata["json_repair_calls"] == 1
    assert empty.metadata["json_repair_calls"] == 0


@pytest.mark.parametrize("replies", [
    [ConnectionError("HTTP failed")],
    [(_BAD, "length"), RuntimeError("environment failed on repair")],
])
def test_query_transport_or_environment_errors_are_not_failed_analysis_records(replies):
    with pytest.raises((ConnectionError, RuntimeError)):
        QueryAnalyzer(_Gateway(replies), model_id="extractor").analyze("q", "Who?")


@pytest.mark.parametrize("question", [
    "Who created B?", "Who is older, A or B?", "Are A and B from the same country?",
])
def test_bounded_query_grammar_preserves_exact_question_schema_prompt_and_budget(question):
    gateway = _Gateway([(_BAD, "length"), (_EMPTY, "stop")])
    grammar_root = Path(__file__).parents[1] / "configs/grammars"
    analysis = QueryAnalyzer(gateway, model_id="extractor", grammar_directory=grammar_root).analyze(
        "q", question,
    )
    assert analysis.metadata["analysis_failed"] is False
    assert gateway.requests[0].response_grammar == gateway.requests[1].response_grammar
    for request in gateway.requests:
        assert request.response_schema == query_analysis_schema(question)
        assert request.response_format == "grammar"
        assert request.response_grammar
        assert request.max_output_tokens == 512 and request.seed == 42


@pytest.mark.parametrize(("policy", "conclusive"), [("entity_path", True), ("comparison", False)])
def test_failed_query_keeps_documents_and_runs_existing_empty_hard_set_regeneration_fallback(
    policy, conclusive,
):
    example = QAExample("q", "hotpotqa", "test", "Who created B?", ["A"], [],
                        "entity", "bridge", policy)
    hits = [RetrievalHit("q", "d", 1, 1.0, "bm25", "Source", "A created B.")]
    gateway = _Gateway([(_BAD, "length"), (_BAD, "length"), (_DOC, "stop")])
    record = build_graph_stage_record(
        example, hits, gateway, ExperimentConfig.from_files(default_config_path()),
    )
    record = graph_stage_record_from_dict(asdict(record))
    assert len(record.graph.triples) == 1  # Document extraction still runs after failed analysis.
    assert record.query_graph.seed_entity_ids == record.query_graph.entity_ids == []
    assert record.query_graph.paths == []
    initial = [Candidate("q", index, "test", "A", "a") for index in range(5)]
    run = ConstraintPipeline(ConstraintEngine()).apply(
        initial, policy=policy, graph=record.graph, query_graph=record.query_graph,
        analysis=record.analysis,
        regenerate=lambda index, round_number: Candidate(
            "q", index, "restricted_regeneration", "A", "a", generation_round=round_number,
        ),
    )
    assert run.policy == policy
    assert all(not decision.feasible and decision.conclusive is conclusive
               for decision in run.initial_decisions)
    assert run.empty_after_initial_filter and run.regeneration_used and run.fallback_used
    assert len(run.selection_candidates) == 6
    outcome = evaluate_graph_construction_outcomes([record])
    assert outcome["failed_document_count"] == 0
    assert outcome["query_analysis_outcomes"]["failed_question_count"] == 1
    assert outcome["query_analysis_outcomes"]["query_analysis_failure_rate"] == 1.0
    assert outcome["query_analysis_outcomes"]["query_analysis_repair_rate"] == 1.0


def test_missing_historical_query_outcomes_never_become_zero_failures():
    result = evaluate_graph_construction_outcomes([{
        "question_id": "q", "graph": {"question_id": "q", "metadata": {}, "triples": []},
        "analysis": {"question_id": "q", "metadata": {"json_repair_calls": 0}},
    }])["query_analysis_outcomes"]
    assert result["status"] == "missing_query_analysis_outcome_metadata"
    assert result["failed_question_count"] is None
    assert result["query_analysis_failure_rate"] is None
    assert result["query_analysis_repair_rate"] is None
