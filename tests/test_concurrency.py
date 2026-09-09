from __future__ import annotations

import argparse
import threading

import pytest

from gcro.concurrency import ordered_parallel_map, positive_worker_count
from gcro.io import iter_jsonl
from gcro.store import QuestionArtifactStore


@pytest.mark.parametrize("value", ["0", "-1", 0, -2, True, "not-an-int"])
def test_positive_worker_count_rejects_invalid_values(value: object) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        positive_worker_count(value)  # type: ignore[arg-type]


def test_ordered_parallel_map_is_concurrent_but_yields_input_order() -> None:
    second_started = threading.Event()

    def work(value: int) -> int:
        if value == 0:
            if not second_started.wait(timeout=2.0):
                raise AssertionError("second task was not started concurrently")
        else:
            second_started.set()
        return value * 10

    assert list(ordered_parallel_map(work, [0, 1], workers=2)) == [0, 10]


def test_ordered_parallel_map_serial_path_preserves_call_order() -> None:
    calls: list[int] = []

    def work(value: int) -> int:
        calls.append(value)
        return -value

    assert list(ordered_parallel_map(work, [2, 1, 3], workers=1)) == [-2, -1, -3]
    assert calls == [2, 1, 3]


def test_ordered_parallel_map_propagates_worker_failure() -> None:
    def work(value: int) -> int:
        if value == 1:
            raise RuntimeError("closed")
        return value

    iterator = ordered_parallel_map(work, [0, 1, 2], workers=2)
    assert next(iterator) == 0
    with pytest.raises(RuntimeError, match="closed"):
        next(iterator)


def test_ordered_parallel_map_bounds_uncheckpointed_work_on_failure() -> None:
    started: list[int] = []
    lock = threading.Lock()

    def work(value: int) -> int:
        with lock:
            started.append(value)
        if value == 0:
            raise RuntimeError("first unit failed")
        return value

    with pytest.raises(RuntimeError, match="first unit failed"):
        list(ordered_parallel_map(work, range(20), workers=3))

    assert set(started).issubset({0, 1, 2})


def test_coordinator_checkpoint_pair_recovers_torn_question_and_keeps_id_order(
    tmp_path,
) -> None:
    question_ids = ["q0", "q1", "q2"]
    config = {"frozen": True}
    result_store = QuestionArtifactStore(
        tmp_path / "results", stage="result", config=config
    )
    usage_store = QuestionArtifactStore(
        tmp_path / "usage", stage="usage", config=config
    )

    def first_attempt(question_id: str) -> tuple[str, dict[str, str], list[dict[str, str]]]:
        if question_id == "q1":
            raise RuntimeError("question failed")
        return question_id, {"question_id": question_id}, [{"question_id": question_id}]

    with pytest.raises(RuntimeError, match="question failed"):
        for question_id, payload, usage in ordered_parallel_map(
            first_attempt, question_ids, workers=2
        ):
            result_store.put(question_id, payload)
            usage_store.put(question_id, usage)

    assert result_store.contains("q0") and usage_store.contains("q0")
    assert not result_store.contains("q1") and not usage_store.contains("q1")
    # Simulate termination between the two atomic store writes.  Pair-aware
    # resume must redo q1 rather than treating the stale result as complete.
    result_store.put("q1", {"question_id": "q1", "attempt": "torn"})
    pending = [
        question_id
        for question_id in question_ids
        if not (
            result_store.contains(question_id)
            and usage_store.contains(question_id)
        )
    ]
    assert pending == ["q1", "q2"]

    def resumed(question_id: str) -> tuple[str, dict[str, str], list[dict[str, str]]]:
        return question_id, {"question_id": question_id}, [{"question_id": question_id}]

    for question_id, payload, usage in ordered_parallel_map(
        resumed, pending, workers=2
    ):
        result_store.put(question_id, payload)
        usage_store.put(question_id, usage)

    output = result_store.finalize(question_ids)
    assert [row["question_id"] for row in iter_jsonl(output)] == question_ids
    assert all(usage_store.contains(question_id) for question_id in question_ids)
