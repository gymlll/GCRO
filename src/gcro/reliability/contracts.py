"""Independent NLI contracts that cannot access GCRO graph/scoring objects."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(slots=True, frozen=True)
class NLIPairScore:
    premise: str
    claim: str
    verifier_label: int
    support_probability: float
    used_chunks: Any = None
    support_probability_per_chunk: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.verifier_label not in {0, 1}:
            raise ValueError("NLI verifier_label must be 0 or 1")
        if not 0.0 <= self.support_probability <= 1.0:
            raise ValueError("NLI support_probability must be in [0, 1]")


@runtime_checkable
class NLIVerifier(Protocol):
    """Pairwise evidence-entails-claim scoring only."""

    @property
    def verifier_id(self) -> str:
        """Stable evaluator and model identifier."""

    def score_pairs(
        self,
        premises: Sequence[str],
        claims: Sequence[str],
    ) -> Sequence[NLIPairScore]:
        """Score aligned premise/claim pairs in input order."""
