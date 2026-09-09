"""Held-out-safe simplex grid tuning on tune candidates only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..types import Candidate, CandidateScore
from .aggregate import AnswerAggregator
from .features import ScoringFeatures
from .scorer import PENALTY_NAMES, REWARD_NAMES, ScorerWeights


@dataclass(slots=True)
class TuningCandidate:
    candidate: Candidate
    features: ScoringFeatures
    exact_correct: bool
    token_f1: float


@dataclass(slots=True)
class TuningResult:
    weights: ScorerWeights
    exact_match: float
    token_f1: float
    evaluated_weight_vectors: int
    trials: list[dict[str, object]]


def simplex_vectors(dimension: int, step: float) -> Iterable[tuple[float, ...]]:
    if dimension <= 0:
        raise ValueError("simplex dimension must be positive")
    if step <= 0.0:
        raise ValueError("grid step must be positive")
    bins = round(1.0 / step)
    if bins <= 0 or abs(bins * step - 1.0) > 1e-9:
        raise ValueError("grid step must divide 1.0 exactly")

    def compositions(total: int, parts: int, prefix: tuple[int, ...] = ()):
        if parts == 1:
            yield (*prefix, total)
            return
        for value in range(total + 1):
            yield from compositions(total - value, parts - 1, (*prefix, value))

    for composition in compositions(bins, dimension):
        yield tuple(value / bins for value in composition)


class WeightTuner:
    def __init__(
        self,
        *,
        grid_step: float = 0.1,
        aggregation_rule: str = "vote_then_mean_score",
        tuning_scope: str = "global_pooled_tune",
    ) -> None:
        self.grid_step = grid_step
        self.aggregator = AnswerAggregator(aggregation_rule)
        self.tuning_scope = tuning_scope

    def tune(self, by_question: dict[str, list[TuningCandidate]]) -> TuningResult:
        if not by_question:
            raise ValueError("No tune candidates supplied")
        empty_groups = sorted(question_id for question_id, rows in by_question.items() if not rows)
        if empty_groups:
            raise ValueError(
                f"Tune candidate groups must be non-empty; empty groups={empty_groups[:5]}"
            )
        feature_names = (*REWARD_NAMES, *PENALTY_NAMES)
        best: tuple[float, float, tuple[float, ...]] | None = None
        count = 0
        trials: list[dict[str, object]] = []
        for vector in simplex_vectors(len(feature_names), self.grid_step):
            count += 1
            reward_weights = dict(zip(REWARD_NAMES, vector[: len(REWARD_NAMES)], strict=True))
            penalty_weights = dict(zip(PENALTY_NAMES, vector[len(REWARD_NAMES) :], strict=True))
            em_values: list[float] = []
            f1_values: list[float] = []
            for rows in by_question.values():
                candidate_scores = []
                for row in rows:
                    rewards, penalties = row.features.rewards(), row.features.penalties()
                    total = sum(reward_weights[name] * rewards[name] for name in REWARD_NAMES)
                    total -= sum(penalty_weights[name] * penalties[name] for name in PENALTY_NAMES)
                    candidate_scores.append(
                        CandidateScore(
                            row.candidate.question_id,
                            row.candidate.candidate_index,
                            total,
                            rewards,
                            penalties,
                            True,
                        )
                    )
                prediction = self.aggregator.aggregate(
                    [row.candidate for row in rows],
                    candidate_scores,
                    method="tuning",
                    model_id="tuning",
                )
                selected_group = [
                    row
                    for row in rows
                    if row.candidate.normalized_answer == prediction.normalized_answer
                ]
                em_values.append(float(any(row.exact_correct for row in selected_group)))
                f1_values.append(max(row.token_f1 for row in selected_group))
            em = sum(em_values) / len(em_values)
            f1 = sum(f1_values) / len(f1_values)
            trials.append(
                {
                    "vector": dict(zip(feature_names, vector, strict=True)),
                    "exact_match": em,
                    "token_f1": f1,
                }
            )
            key = (em, f1, tuple(-value for value in vector))
            if best is None or key > (best[0], best[1], tuple(-v for v in best[2])):
                best = (em, f1, vector)
        assert best is not None
        vector = best[2]
        return TuningResult(
            weights=ScorerWeights(
                rewards=dict(zip(REWARD_NAMES, vector[: len(REWARD_NAMES)], strict=True)),
                penalties=dict(zip(PENALTY_NAMES, vector[len(REWARD_NAMES) :], strict=True)),
                tuning_scope=self.tuning_scope,
            ),
            exact_match=best[0],
            token_f1=best[1],
            evaluated_weight_vectors=count,
            trials=trials,
        )
