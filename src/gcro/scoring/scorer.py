"""Multi-objective score with fully serializable weights."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from ..exceptions import ConfigurationError
from ..types import Candidate, CandidateScore, ConstraintDecision
from .features import ScoringFeatures

REWARD_NAMES = ("document_support", "graph_coverage", "path_alignment", "evidence_citation")
PENALTY_NAMES = ("unsupported_entity", "structural_inconsistency", "verbosity")


@dataclass(slots=True)
class ScorerWeights:
    rewards: dict[str, float] = field(default_factory=dict)
    penalties: dict[str, float] = field(default_factory=dict)
    tuning_scope: str = "global_pooled_tune"
    source_artifact: str = ""

    def validate(self, require_nonzero: bool = True) -> None:
        missing_rewards = set(REWARD_NAMES) - set(self.rewards)
        missing_penalties = set(PENALTY_NAMES) - set(self.penalties)
        extras = (set(self.rewards) - set(REWARD_NAMES)) | (
            set(self.penalties) - set(PENALTY_NAMES)
        )
        if missing_rewards or missing_penalties or extras:
            raise ConfigurationError(
                f"Invalid scorer weights; missing rewards={missing_rewards}, "
                f"missing penalties={missing_penalties}, extras={extras}"
            )
        all_weights = [*self.rewards.values(), *self.penalties.values()]
        if any(value < 0 for value in all_weights):
            raise ConfigurationError("Scorer reward/penalty magnitudes must be non-negative")
        if require_nonzero and not any(value > 0 for value in all_weights):
            raise ConfigurationError(
                "Scorer weights are still zero placeholders; run tune-scorer on tune candidates"
            )


class MultiObjectiveScorer:
    def __init__(self, weights: ScorerWeights, *, require_nonzero: bool = True) -> None:
        weights.validate(require_nonzero=require_nonzero)
        self.weights = weights

    def score(
        self,
        candidate: Candidate,
        decision: ConstraintDecision,
        features: ScoringFeatures,
    ) -> CandidateScore:
        rewards = features.rewards()
        penalties = features.penalties()
        total = sum(self.weights.rewards[name] * rewards[name] for name in REWARD_NAMES)
        total -= sum(self.weights.penalties[name] * penalties[name] for name in PENALTY_NAMES)
        return CandidateScore(
            question_id=candidate.question_id,
            candidate_index=candidate.candidate_index,
            total=float(total),
            rewards=rewards,
            penalties=penalties,
            feasible=decision.feasible,
        )

    @classmethod
    def from_mappings(
        cls,
        rewards: Mapping[str, float],
        penalties: Mapping[str, float],
        *,
        tuning_scope: str = "global_pooled_tune",
        source_artifact: str = "",
        require_nonzero: bool = True,
    ) -> "MultiObjectiveScorer":
        return cls(
            ScorerWeights(dict(rewards), dict(penalties), tuning_scope, source_artifact),
            require_nonzero=require_nonzero,
        )

