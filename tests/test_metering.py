from __future__ import annotations

import pytest

from gcro.models.metering import contextualize_usage
from gcro.types import UsageRecord


def _record(*, calls: int = 1, attempts: object = 3) -> UsageRecord:
    return UsageRecord(
        question_id="q1",
        method="gcro",
        stage="generation",
        model_id="model",
        calls=calls,
        input_tokens=10,
        output_tokens=5,
        latency_seconds=0.1,
        metadata={"transport": {"attempts": attempts}},
    )


def test_contextualized_usage_separates_physical_attempts_from_completions() -> None:
    row = contextualize_usage([_record()], dataset="toy", retriever="bm25")[0]
    assert row["calls"] == row["requests"] == 3
    assert row["completions"] == 1
    assert row["metadata"]["request_count_semantics"] == "physical_transport_attempts"
    assert row["metadata"]["failed_attempt_token_usage_available"] is False


@pytest.mark.parametrize("attempts", [True, 0, "3"])
def test_contextualized_usage_rejects_invalid_transport_attempts(attempts: object) -> None:
    with pytest.raises(ValueError, match="Transport attempts"):
        contextualize_usage([_record(attempts=attempts)], dataset="toy", retriever="bm25")


def test_contextualized_usage_rejects_attempts_below_successful_calls() -> None:
    with pytest.raises(ValueError, match="no smaller"):
        contextualize_usage(
            [_record(calls=2, attempts=1)],
            dataset="toy",
            retriever="bm25",
        )
