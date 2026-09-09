from __future__ import annotations

import json
from pathlib import Path

import pytest

from gcro.candidates.generation import CandidateGenerator
from gcro.candidates.parser import recover_truncated_candidate
from gcro.exceptions import StructuredOutputError
from gcro.models.base import GenerationResponse
from gcro.prompting import PromptContext
from gcro.scoring.features import FeatureExtractor
from gcro.types import ConstraintDecision, KnowledgeGraphRecord, QueryGraphRecord, RetrievalHit

_CONTEXT = dict(question_id="q", candidate_index=0, strategy="evidence_first",
                generation_round=0, model_id="model", document_reference_map={"D1": "original-id"})


@pytest.mark.parametrize("raw", [
    '{"answer":"A"', '{"answer":"A",', '{"answer":"A", "rea',
    '{"answer":"A","reasoning"', '{"answer":"A","reasoning": ',
    '{"answer":"A","reasoning":"prefix',
    '{"answer":"A","cited_document_ids":[',
    '{"answer":"A","cited_document_ids":["D1",',
    '{"answer":"A","supporting_entities":["Complete Entity","incomplete',
])
def test_eof_only_prefixes_keep_complete_answer_without_inventing_missing_fields(raw):
    candidate = recover_truncated_candidate(raw, **_CONTEXT)
    assert candidate.answer == "A" and candidate.raw_text == raw
    assert candidate.metadata["partial_serialization"] is True
    assert "answer" in candidate.metadata["complete_fields"]
    assert "incomplete" not in candidate.supporting_entities


@pytest.mark.parametrize("raw", [
    '{"answer":"unfinished', '{"answer":"",', '{"reasoning":"text',
    '{"answer":5,', '{"answer":"A" "reasoning":"bad',
    '{"answer":"A","answer":"B', '{"answer":"A","unknown":"x',
    '{"answer":"A","unknow', '{"answer":"A","rea\\u12',
    '{"answer":"A","reasoning":"bad\\q',
    '{"answer":"A","reasoning":"bad\\uGG',
    '{"answer":"A","reasoning":"bad\nnewline',
    '{"answer":"A","cited_document_ids":[5',
    '{"answer":"A","cited_document_ids":["D1",]',
    '{"answer":"A","cited_document_ids":null',
    '{"answer":"A","supporting_entities":["X" "Y',
    '{"answer":"A"} trailing', '{"answer":"A"}{"answer":"B',
    '{"answer":"A",}', 'prefix {"answer":"A",',
])
def test_syntax_type_duplicate_unknown_or_incomplete_answer_is_never_recovered(raw):
    with pytest.raises(StructuredOutputError):
        recover_truncated_candidate(raw, **_CONTEXT)


@pytest.mark.parametrize(("suffix", "expected"), [
    ('hello\\nworld', "hello\nworld"),
    ('hello\\', "hello"),
    ('hello\\u12', "hello"),
    ('hello\\u4e2d', "hello中"),
    ('hello\\uD83D\\uDE00', "hello😀"),
    ('hello\\uD83D\\uDE', "hello"),
])
def test_reasoning_retains_exact_decodable_prefix_but_never_invents_escape_suffix(suffix, expected):
    candidate = recover_truncated_candidate('{"answer":"A","reasoning":"' + suffix, **_CONTEXT)
    assert candidate.reasoning == expected
    assert candidate.metadata["incomplete_reasoning"] is True


def test_complete_reference_and_entity_items_survive_unknown_ids_and_unfinished_tail():
    raw = ('{"answer":"A","cited_document_ids":["D1","D9"],'
           '"supporting_entities":["Complete Entity","Unfinished\\u12')
    candidate = recover_truncated_candidate(raw, **_CONTEXT)
    assert candidate.cited_document_ids == ["original-id", "D9"]
    assert candidate.supporting_entities == ["Complete Entity"]
    assert candidate.metadata["partial_list_fields"] == ["supporting_entities"]
    assert candidate.metadata["missing_fields"] == ["reasoning"]


def _actual_fixture():
    return json.loads((Path(__file__).parent / "fixtures/candidate_eof_350ec8b8.json").read_text())


def test_actual_final_repair_preserves_answer_and_all_observed_reasoning_for_verbosity():
    fixture = _actual_fixture()
    raw = fixture["attempts"][-1]["raw_text"]
    candidate = recover_truncated_candidate(raw, **_CONTEXT)
    # Independent JSON decoding of this recorded response's known unfinished final string.
    observed = json.loads(raw + '"}')
    assert candidate.answer == observed["answer"]
    assert candidate.reasoning == observed["reasoning"]
    assert len(candidate.reasoning) == 1082
    assert candidate.cited_document_ids == candidate.supporting_entities == []
    assert candidate.metadata["missing_fields"] == ["cited_document_ids", "supporting_entities"]
    features = FeatureExtractor().extract(
        candidate, ConstraintDecision("q", 0, "soft_only", True, False), [],
        KnowledgeGraphRecord("q", "extractor", [], []), QueryGraphRecord("q", [], [], [], []),
    )
    assert features.verbosity == 1.0  # The existing formula sees the actual long reasoning.


class _Gateway:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        text, finish = next(self.replies)
        return GenerationResponse(request.request_id, request.model_id, text, 1, 256, 0.1, finish)


def _prompt_context():
    return PromptContext("q", "Who?", [RetrievalHit("q", "original-id", 1, 1.0, "bm25", "T", "E")])


def test_generator_uses_actual_final_repair_only_and_keeps_five_slots_and_six_calls():
    attempts = _actual_fixture()["attempts"]
    gateway = _Gateway([(row["raw_text"], row["finish_reason"]) for row in attempts]
                       + [('{"answer":"ordinary"}', "stop")] * 4)
    candidates = CandidateGenerator(gateway, model_id="model", temperature=0.0).generate_five(
        _prompt_context(), include_graph=False, method="multi_prompt_no_graph",
    )
    assert len(candidates) == 5 and len(gateway.requests) == 6
    assert [candidate.candidate_index for candidate in candidates] == list(range(5))
    assert candidates[0].raw_text == attempts[-1]["raw_text"]
    assert len(candidates[0].metadata["raw_generation_attempts"]) == 2
    assert candidates[0].metadata["json_repair_calls"] == 1
    assert all(request.max_output_tokens == 256 for request in gateway.requests)


@pytest.mark.parametrize(("max_repairs", "final_finish", "final_text"), [
    (0, "length", '{"answer":"A","reasoning":"tail'),
    (1, "stop", '{"answer":"A","reasoning":"tail'),
    (1, "length", '{"answer":"unfinished'),
    (1, "length", '{"answer":"A","reasoning":"bad\\q'),
])
def test_generator_never_recovers_without_actual_repairs_length_and_valid_prefix(
    max_repairs, final_finish, final_text,
):
    replies = [('malformed initial', "length")] * max_repairs + [(final_text, final_finish)]
    gateway = _Gateway(replies)
    with pytest.raises(StructuredOutputError):
        CandidateGenerator(gateway, model_id="model", temperature=0.0,
                           max_json_repairs=max_repairs).generate_five(
            _prompt_context(), include_graph=False, method="multi_prompt_no_graph",
        )
    assert len(gateway.requests) == max_repairs + 1
