from __future__ import annotations

import json

import pytest

from gcro.baselines import BaselineDocument, BaselineInput, BatchGenerationResponse, Completion
from gcro.baselines.errors import BaselineProtocolError
from gcro.baselines.methods import (
    BaseLLMBaseline,
    CoTRAGBaseline,
    NaiveRAGBaseline,
    SelfConsistencyBaseline,
)
from gcro.baselines.prompts import render_base_prompt, render_cot_rag_prompt, render_rag_prompt
from gcro.baselines.tot import FiveRequestToT, _parse_thought
from gcro.exceptions import StructuredOutputError
from gcro.models.base import GenerationResponse


def _item() -> BaselineInput:
    document = BaselineDocument("d1", "Evidence", "Free evidence contents.", rank=1)
    return BaselineInput("q1", "Original quoted question?", (document,), (document,))


class _SingleGateway:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def generate(self, request):
        self.calls.append(request)
        text, finish = next(self.responses)
        return GenerationResponse(
            request_id=request.request_id, model_id=request.model_id,
            text=text, input_tokens=10, output_tokens=256, latency_seconds=0.1,
            finish_reason=finish,
        )


@pytest.mark.parametrize("baseline,prompt", [
    (BaseLLMBaseline, lambda item: render_base_prompt(item.question)),
    (NaiveRAGBaseline, lambda item: render_rag_prompt(item.question, item.evidence_documents)),
    (CoTRAGBaseline, lambda item: render_cot_rag_prompt(item.question, item.evidence_documents)),
])
def test_one_prompt_method_retains_prompt_budget_and_one_call(baseline, prompt) -> None:
    raw = '{"answer":"A","reasoning":"Only actually emitted reasoning'
    gateway = _SingleGateway([(raw, "length")])
    item = _item()
    result = baseline(gateway, "model", seed=42).run(item)
    assert len(gateway.calls) == result.usage.requests == 1
    request = gateway.calls[0]
    assert request.messages[-1].content == prompt(item)
    assert (request.seed, request.temperature, request.max_output_tokens) == (42, 0, 256)
    assert request.response_format == "grammar" and request.response_grammar
    assert result.answer == "A"
    assert "partial_serialization" not in result.metadata
    assert "partial_serialization" not in result.candidates[0].metadata
    record = result.metadata["baseline_serialization"]["generation_records"][0]
    assert record["raw_generation_attempts"][0]["raw_text"] == raw
    assert record["partial_serialization"] is True
    assert record["json_repair_calls"] == 0


def test_sc_keeps_five_samples_original_seeds_and_votes_with_partial_metadata() -> None:
    answers = ["A", "B", "A", "B", "A"]
    responses = [(json.dumps({"reasoning": "Think first", "answer": answer}), "stop")
                 for answer in answers]
    responses[2] = ('{"answer":"A","reasoning":"actual prefix', "length")
    gateway = _SingleGateway(responses)
    result = SelfConsistencyBaseline(gateway, "model", generation_seed=42).run(_item())
    assert result.answer == "A" and result.usage.requests == 5
    assert result.usage.completions == 5
    assert [request.seed for request in gateway.calls] == [42 * 1_000_003 + i for i in range(5)]
    assert all(request.temperature == 0.7 and request.max_output_tokens == 256
               for request in gateway.calls)
    namespace = result.metadata["baseline_serialization"]
    assert len(namespace["generation_records"]) == 5
    assert namespace["partial_generation_count"] == 1
    assert namespace["vote_records"] == []


@pytest.mark.parametrize("require_answer,raw", [
    (False, '{"answer":"","thought":"visible intermediate'),
    (True, '{"answer":"A","thought":"visible final'),
])
def test_tot_recovery_preserves_original_intermediate_final_answer_checks(require_answer, raw):
    thought, answer = _parse_thought(
        Completion(text=raw, output_tokens=256, finish_reason="length"),
        require_answer=require_answer,
    )
    assert thought.startswith("visible") and bool(answer) == require_answer
    with pytest.raises(BaselineProtocolError):
        _parse_thought(
            Completion(text=raw, output_tokens=256, finish_reason="length"),
            require_answer=not require_answer,
        )


@pytest.mark.parametrize("raw,finish", [
    ('{"thought":"long thought without answer', "length"),
    ('{"answer":"A","thought":', "length"),
    ('{"answer":"A","thought":"prefix', "stop"),
])
def test_tot_cannot_invent_unemitted_answer_or_thought(raw, finish):
    with pytest.raises(StructuredOutputError):
        _parse_thought(
            Completion(text=raw, output_tokens=256, finish_reason=finish), require_answer=True,
        )


class _NativeGateway:
    def __init__(self, *, truncated_vote=False):
        self.calls = []
        self.truncated_vote = truncated_vote

    def generate_batch(self, request, *, n):
        self.calls.append((request, n))
        stage, depth = request.metadata["stage"], request.metadata["depth"]
        if stage == "tot_generation":
            completions = []
            for i in range(n):
                answer = "" if depth == 1 else "A"
                raw = json.dumps({"thought": f"step {depth}/{i}", "answer": answer})
                finish = "stop"
                if i == 0:
                    raw = json.dumps({"answer": answer})[:-1] + ',"thought":"exact prefix'
                    finish = "length"
                completions.append(Completion(text=raw, output_tokens=3, finish_reason=finish))
        else:
            if depth == 1:
                ids = [f"d1:root:c{i}" for i in range(3)]
            else:
                ids = [f"d2:d1:root:c{i}:c{j}" for i in range(2) for j in range(3)]
            raw = json.dumps({"ranked_candidate_ids": ids})
            if self.truncated_vote:
                raw = raw[:-2]
            completions = [Completion(
                text=raw, output_tokens=3,
                finish_reason="length" if self.truncated_vote else "stop",
            )]
        return BatchGenerationResponse(
            request_id=request.request_id, model_id=request.model_id,
            completions=tuple(completions), input_tokens=10, latency_seconds=0.1,
        )


def test_tot_native_layout_and_all_thought_vote_metadata_survive_format_protocol():
    gateway = _NativeGateway()
    result = FiveRequestToT(gateway, "model").run(_item())
    assert [n for request, n in gateway.calls] == [3, 1, 3, 3, 1]
    assert (result.usage.requests, result.usage.completions) == (5, 11)
    assert all(request.max_output_tokens == 256 and request.response_format == "grammar"
               for request, _ in gateway.calls)
    namespace = result.metadata["baseline_serialization"]
    assert len(namespace["generation_records"]) == 9
    assert len(namespace["vote_records"]) == 2
    assert namespace["partial_generation_count"] == 3
    assert all(not row["partial_serialization"] for row in namespace["vote_records"])
    assert len(result.candidates) == 6
    assert all("partial_serialization" not in candidate.metadata for candidate in result.candidates)
    assert all(row["raw_generation_attempts"] for row in namespace["generation_records"])
    votes = [request for request, _ in gateway.calls if request.metadata["stage"] == "tot_vote"]
    assert [request.metadata["baseline_vote_candidate_count"] for request in votes] == [3, 6]
    assert [request.seed for request in votes] == [20041, 30041]
    assert all(request.temperature == 0 for request in votes)
    for request, record in zip(votes, namespace["vote_records"], strict=True):
        ids = request.metadata["baseline_allowed_candidate_ids"]
        assert record["baseline_allowed_candidate_ids"] == ids
        assert request.response_schema["properties"]["ranked_candidate_ids"]["items"]["enum"] == ids


def test_tot_invalid_vote_aborts_without_extra_request_or_rank_guess():
    gateway = _NativeGateway(truncated_vote=True)
    with pytest.raises(StructuredOutputError):
        FiveRequestToT(gateway, "model").run(_item())
    assert [n for request, n in gateway.calls] == [3, 1]
