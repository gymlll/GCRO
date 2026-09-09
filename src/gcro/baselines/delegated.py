"""Narrow integration seam for GCRO ablations owned by the main pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..exceptions import ModelNotConfiguredError
from .contracts import (
    BaselineCandidate,
    BaselineInput,
    BaselineResult,
    BaselineUsage,
    normalize_answer,
)
from .errors import BaselineProtocolError, MethodIntegrityError
from .prompts import FIVE_REASONING_STRATEGIES


@dataclass(slots=True, frozen=True)
class GCROExecutionRequest:
    """Explicit intervention flags; the main pipeline must not infer an ablation by name."""

    item: BaselineInput
    method: str
    strategies: tuple[str, ...]
    use_graph_conditioned_prompts: bool
    use_graph_scoring: bool
    apply_hard_filtering: bool
    temperature: float = 0.0
    maximum_json_repairs: int = 1


@dataclass(slots=True, frozen=True)
class GCROExecutionOutput:
    model_id: str
    answer: str
    candidates: tuple[BaselineCandidate, ...]
    selected_candidate_ids: tuple[str, ...]
    usage: BaselineUsage
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class GCROExecutor(Protocol):
    """Bridge to graph extraction/scoring/constraint pipeline artifacts."""

    def execute(self, request: GCROExecutionRequest) -> GCROExecutionOutput:
        """Execute exactly the interventions declared on ``request``."""


class UnconfiguredGCROExecutor:
    def execute(self, request: GCROExecutionRequest) -> GCROExecutionOutput:
        raise ModelNotConfiguredError(
            f"{request.method} requires a configured GCRO pipeline adapter. Supply a GCROExecutor; "
            "the baseline layer will not substitute a prompt-only approximation."
        )


@dataclass(slots=True)
class _GCRODelegatedBaseline:
    name: str
    executor: GCROExecutor
    use_graph_conditioned_prompts: bool
    use_graph_scoring: bool
    apply_hard_filtering: bool
    maximum_json_repairs: int = 1

    def run(self, item: BaselineInput) -> BaselineResult:
        request = GCROExecutionRequest(
            item=item,
            method=self.name,
            strategies=FIVE_REASONING_STRATEGIES,
            use_graph_conditioned_prompts=self.use_graph_conditioned_prompts,
            use_graph_scoring=self.use_graph_scoring,
            apply_hard_filtering=self.apply_hard_filtering,
            maximum_json_repairs=self.maximum_json_repairs,
        )
        output = self.executor.execute(request)
        self._validate_output(output)
        return BaselineResult(
            question_id=item.question_id,
            method=self.name,
            model_id=output.model_id,
            answer=output.answer.strip(),
            normalized_answer=normalize_answer(output.answer),
            pool_hash=item.pool_hash,
            evidence_hash=item.evidence_hash,
            retriever=item.retriever,
            candidates=output.candidates,
            selected_candidate_ids=output.selected_candidate_ids,
            usage=output.usage,
            metadata={
                **output.metadata,
                "intervention": {
                    "use_graph_conditioned_prompts": self.use_graph_conditioned_prompts,
                    "use_graph_scoring": self.use_graph_scoring,
                    "apply_hard_filtering": self.apply_hard_filtering,
                },
                "strategies": list(FIVE_REASONING_STRATEGIES),
                "maximum_json_repairs": self.maximum_json_repairs,
                "json_repair_policy": "shared_candidate_generator",
                "gold_free_input": True,
            },
        )

    def _validate_output(self, output: GCROExecutionOutput) -> None:
        if not output.answer.strip():
            raise BaselineProtocolError(f"{self.name} executor returned an empty answer")
        initial_candidates = tuple(
            candidate
            for candidate in output.candidates
            if candidate.generation_round == 0
        )
        if len(initial_candidates) != len(FIVE_REASONING_STRATEGIES):
            raise MethodIntegrityError(
                f"{self.name} returned {len(initial_candidates)} generation-round-zero "
                "candidates; exactly the five preregistered candidates are required"
            )
        indices = tuple(candidate.candidate_index for candidate in initial_candidates)
        if indices != tuple(range(len(FIVE_REASONING_STRATEGIES))):
            raise MethodIntegrityError(
                f"{self.name} initial candidate indices must be 0..4 in order, got {indices}"
            )
        initial_strategies = tuple(candidate.strategy for candidate in initial_candidates)
        if initial_strategies != FIVE_REASONING_STRATEGIES:
            raise MethodIntegrityError(
                f"{self.name} changed the initial strategy set/order: {initial_strategies}"
            )
        for candidate in initial_candidates:
            repair_calls = candidate.metadata.get("json_repair_calls")
            if (
                isinstance(repair_calls, bool)
                or not isinstance(repair_calls, int)
                or not 0 <= repair_calls <= self.maximum_json_repairs
            ):
                raise MethodIntegrityError(
                    f"{self.name} candidate {candidate.candidate_id!r} lacks auditable JSON "
                    "repair accounting under the shared policy"
                )
        candidate_ids = {candidate.candidate_id for candidate in output.candidates}
        if (
            not output.selected_candidate_ids
            or not set(output.selected_candidate_ids) <= candidate_ids
        ):
            raise BaselineProtocolError(
                f"{self.name} selected IDs are empty or outside its returned candidates"
            )


class GraphScoreNoFilterBaseline(_GCRODelegatedBaseline):
    def __init__(self, executor: GCROExecutor, *, maximum_json_repairs: int = 1) -> None:
        super().__init__(
            name="graph_score_no_filter",
            executor=executor,
            use_graph_conditioned_prompts=True,
            use_graph_scoring=True,
            apply_hard_filtering=False,
            maximum_json_repairs=maximum_json_repairs,
        )


class FullGCROBaseline(_GCRODelegatedBaseline):
    def __init__(self, executor: GCROExecutor, *, maximum_json_repairs: int = 1) -> None:
        super().__init__(
            name="gcro",
            executor=executor,
            use_graph_conditioned_prompts=True,
            use_graph_scoring=True,
            apply_hard_filtering=True,
            maximum_json_repairs=maximum_json_repairs,
        )
