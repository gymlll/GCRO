"""Small deterministic concurrency helpers for question-granular stages."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TypeVar

_Input = TypeVar("_Input")
_Output = TypeVar("_Output")


def positive_worker_count(value: str | int) -> int:
    """Parse and validate a worker count without accepting booleans or zero."""

    if isinstance(value, bool):
        raise argparse.ArgumentTypeError("worker count must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "worker count must be a positive integer"
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("worker count must be a positive integer")
    return parsed


def parallelism_metadata(
    workers: int,
    *,
    parallel_unit: str,
    checkpoint_commit_order: str,
) -> dict[str, object]:
    """Describe runtime-only scheduling without changing scientific config."""

    if not parallel_unit.strip() or not checkpoint_commit_order.strip():
        raise ValueError("Parallel unit and checkpoint commit order must be non-empty")

    return {
        "execution": {
            "workers": positive_worker_count(workers),
            "parallel_unit": parallel_unit,
            "checkpoint_commit_order": checkpoint_commit_order,
            "scientific_config_parameter": False,
        }
    }


def question_parallelism_metadata(workers: int) -> dict[str, object]:
    """Describe runtime-only question scheduling for an artifact manifest."""

    return parallelism_metadata(
        workers,
        parallel_unit="question",
        checkpoint_commit_order="frozen_question_ids",
    )


def ordered_parallel_map(
    function: Callable[[_Input], _Output],
    items: Iterable[_Input],
    *,
    workers: int = 1,
    thread_name_prefix: str = "gcro-question",
) -> Iterator[_Output]:
    """Apply ``function`` concurrently while yielding in exact input order.

    The serial path calls the function directly and therefore preserves the
    historical execution semantics.  In the threaded path, every exception is
    re-raised at its deterministic input position.  Futures that have not
    started are cancelled, and the executor is fully joined before the error
    escapes so that no model call can continue after a stage reports failure.

    Stage functions must treat one input as an isolated transaction.  In
    particular, model-backed callers create a question-local usage collector
    and gateway wrapper inside ``function``; this helper deliberately owns no
    mutable experiment state.
    """

    validated_workers = positive_worker_count(workers)
    if validated_workers == 1:
        for item in items:
            yield function(item)
        return

    executor = ThreadPoolExecutor(
        max_workers=validated_workers,
        thread_name_prefix=thread_name_prefix,
    )
    source = iter(items)
    futures: deque[Future[_Output]] = deque()
    for _ in range(validated_workers):
        try:
            item = next(source)
        except StopIteration:
            break
        futures.append(executor.submit(function, item))
    try:
        while futures:
            future = futures.popleft()
            result = future.result()
            # Yield before replenishing the queue.  The caller therefore gets
            # to persist this completed question before another model request
            # is admitted, and at most ``workers`` questions are ever in
            # flight without a checkpoint.
            yield result
            try:
                item = next(source)
            except StopIteration:
                continue
            futures.append(executor.submit(function, item))
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
