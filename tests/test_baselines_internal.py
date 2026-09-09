from __future__ import annotations

import json

from gcro.baselines import BaselineDocument, BaselineInput
from gcro.baselines.methods import (
    BaseLLMBaseline,
    FiveStrategyNoGraphBaseline,
    SelfConsistencyBaseline,
)
from gcro.baselines.prompts import FIVE_REASONING_STRATEGIES
from gcro.models.base import GenerationRequest, GenerationResponse


class FakeGateway:
    def __init__(self, answers: list[str], *, attempts: int | None = None) -> None:
        self.answers = iter(answers)
        self.requests: list[GenerationRequest] = []
        self.attempts = attempts

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        answer = next(self.answers)
        text = json.dumps(
            {
                "answer": answer,
                "reasoning": f"reason for {answer}",
                "cited_document_ids": ["d1"],
                "supporting_entities": ["bridge"],
            }
        )
        return GenerationResponse(
            request_id=request.request_id,
            model_id=request.model_id,
            text=text,
            input_tokens=10,
            output_tokens=5,
            latency_seconds=0.1,
            finish_reason="stop",
            raw_response=(
                None
                if self.attempts is None
                else {"attempts": self.attempts, "endpoint": "http://localhost/test"}
            ),
        )

    def embed(self, texts: object, model_id: str) -> object:
        raise AssertionError("not used")

    def rerank(self, query: str, documents: object, model_id: str) -> object:
        raise AssertionError("not used")


def _item() -> BaselineInput:
    document = BaselineDocument("d1", "Evidence", "Bridge facts.", rank=1)
    return BaselineInput("q1", "What is linked?", (document,), (document,), dataset="toy")


def test_base_llm_does_not_put_documents_in_its_prompt() -> None:
    gateway = FakeGateway(["answer"])
    result = BaseLLMBaseline(gateway, "model").run(_item())
    assert result.answer == "answer"
    assert "Bridge facts" not in gateway.requests[0].messages[-1].content
    assert result.usage.requests == 1
    assert result.usage.completions == 1


def test_baseline_usage_counts_transport_retries_as_physical_requests() -> None:
    result = BaseLLMBaseline(FakeGateway(["answer"], attempts=3), "model").run(_item())
    assert result.usage.requests == 3
    assert result.usage.completions == 1
    assert result.usage.traces[0].metadata["transport"]["retry_count"] == 2


def test_self_consistency_is_five_samples_for_one_generation_seed() -> None:
    gateway = FakeGateway(["A", "B", "A", "B", "A"])
    result = SelfConsistencyBaseline(gateway, "model", generation_seed=43).run(_item())
    assert result.answer == "A"
    assert result.generation_seed == 43
    assert result.usage.requests == 5
    assert result.usage.completions == 5
    assert result.usage.input_tokens == 50
    assert result.usage.output_tokens == 25
    assert len({request.seed for request in gateway.requests}) == 5
    assert all(request.temperature == 0.7 for request in gateway.requests)


def test_no_graph_baseline_uses_the_exact_five_gcro_strategies() -> None:
    gateway = FakeGateway(["A", "A", "B", "C", "D"])
    result = FiveStrategyNoGraphBaseline(gateway, "model").run(_item())
    assert tuple(candidate.strategy for candidate in result.candidates) == FIVE_REASONING_STRATEGIES
    assert result.answer == "A"
    assert result.usage.requests == 5
    assert all(request.temperature == 0.0 for request in gateway.requests)
    assert all(request.metadata["graph_content_present"] is False for request in gateway.requests)
    assert all(
        "Graph guidance:" not in request.messages[-1].content for request in gateway.requests
    )
    for candidate in result.candidates:
        assert candidate.metadata["document_reference_map"] == {"D1": "d1"}
        assert candidate.metadata["raw_cited_document_ids"] == ["d1"]
        assert candidate.metadata["raw_generation_attempts"][0]["raw_text"] == candidate.raw_text
