from __future__ import annotations

import json

import pytest

from gcro.baselines import (
    BaselineDocument,
    BaselineInput,
    BatchGenerationResponse,
    Completion,
    FiveRequestToT,
)
from gcro.baselines.contracts import SingleCompletionBatchGateway
from gcro.baselines.errors import BaselineProtocolError, MethodIntegrityError
from gcro.models.base import GenerationRequest, GenerationResponse


class FakeNativeBatchGateway:
    def __init__(self, *, attempts: int | None = None) -> None:
        self.calls: list[tuple[GenerationRequest, int]] = []
        self.attempts = attempts

    def generate_batch(
        self,
        request: GenerationRequest,
        *,
        n: int,
    ) -> BatchGenerationResponse:
        self.calls.append((request, n))
        stage = request.metadata["stage"]
        depth = int(request.metadata["depth"])
        completions: list[Completion] = []
        if stage == "tot_generation":
            parent_id = str(request.metadata["parent_id"])
            for index in range(n):
                answer = "" if depth == 1 else f"answer-{parent_id}-{index}"
                completions.append(
                    Completion(
                        text=json.dumps(
                            {"thought": f"thought-{depth}-{parent_id}-{index}", "answer": answer}
                        ),
                        output_tokens=2,
                    )
                )
        else:
            if depth == 1:
                ids = [f"d1:root:c{index}" for index in range(3)]
            else:
                ids = [
                    f"d2:d1:root:c{parent}:c{child}" for parent in range(2) for child in range(3)
                ]
            completions.append(
                Completion(
                    text=json.dumps({"ranked_candidate_ids": ids}),
                    output_tokens=2,
                )
            )
        return BatchGenerationResponse(
            request_id=request.request_id,
            model_id=request.model_id,
            completions=tuple(completions),
            input_tokens=10,
            latency_seconds=1.0,
            raw_response=(None if self.attempts is None else {"attempts": self.attempts}),
        )


def _item() -> BaselineInput:
    document = BaselineDocument("d1", "Evidence", "Fact one. Fact two.", rank=1)
    return BaselineInput("q1", "Question?", (document,), (document,))


def test_strict_tot_uses_exactly_five_http_requests_and_no_synthesis() -> None:
    gateway = FakeNativeBatchGateway()
    result = FiveRequestToT(gateway, "model").run(_item())
    assert [n for _request, n in gateway.calls] == [3, 1, 3, 3, 1]
    assert result.usage.requests == 5
    assert result.usage.completions == 11
    assert result.usage.input_tokens == 50
    assert result.usage.output_tokens == 22
    assert result.usage.latency_seconds == 5.0
    assert result.metadata["sampled_trajectory_count"] == 9
    assert result.metadata["no_final_synthesis_call"] is True
    assert len(result.candidates) == 6
    assert result.answer == "answer-d1:root:c0-0"


class FakeSingleGateway:
    def generate(self, request: GenerationRequest) -> GenerationResponse:
        raise AssertionError("Strict ToT must reject n=3 before calling this gateway")


def test_strict_tot_refuses_to_expand_native_n_into_multiple_requests() -> None:
    baseline = FiveRequestToT(SingleCompletionBatchGateway(FakeSingleGateway()), "model")
    with pytest.raises(BaselineProtocolError, match="native"):
        baseline.run(_item())


def test_strict_tot_fails_closed_when_transport_retries_break_five_request_budget() -> None:
    baseline = FiveRequestToT(FakeNativeBatchGateway(attempts=2), "model")
    with pytest.raises(MethodIntegrityError, match="exactly five HTTP requests"):
        baseline.run(_item())
