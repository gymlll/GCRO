"""Common retrieval contract for per-question distractor pools."""

from __future__ import annotations

from typing import Protocol

from ..types import QAExample, RetrievalHit


class QuestionPoolRetriever(Protocol):
    name: str

    def retrieve(self, example: QAExample) -> list[RetrievalHit]:
        """Rank only ``example.documents`` for ``example.question``."""

        ...
