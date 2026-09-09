"""MiniCheck adapter pinned to the independently installed author implementation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..exceptions import ModelNotConfiguredError
from .contracts import NLIPairScore

MINICHECK_REPOSITORY = "https://github.com/Liyan06/MiniCheck.git"
MINICHECK_COMMIT = "b58b9fa69acbd1015ec970fa65dd752413a053d2"
MINICHECK_CODE_LICENSE = "Apache-2.0"


@dataclass(slots=True)
class MiniCheckVerifier:
    """Wrap the upstream ``MiniCheck.score(docs, claims)`` four-output API.

    ``scorer`` is injected so importing this module never imports torch, transformers, vLLM, or
    MiniCheck.  Use :meth:`from_pretrained` only inside the isolated MiniCheck environment.
    """

    scorer: Any
    model_name: str
    source_commit: str = MINICHECK_COMMIT

    @property
    def verifier_id(self) -> str:
        return f"minicheck:{self.model_name}@{self.source_commit}"

    @classmethod
    def from_pretrained(
        cls,
        *,
        model_name: str,
        cache_dir: str | Path,
        batch_size: int = 16,
        tensor_parallel_size: int = 1,
        max_model_len: int | None = None,
    ) -> "MiniCheckVerifier":
        try:
            from minicheck.minicheck import MiniCheck
        except ImportError as exc:
            raise ModelNotConfiguredError(
                "MiniCheck is not installed in this interpreter. Run the pinned isolated "
                "environment setup and invoke run_reliability.py with that environment's Python."
            ) from exc
        kwargs: dict[str, Any] = {
            "model_name": model_name,
            "cache_dir": str(cache_dir),
            "batch_size": batch_size,
            "tensor_parallel_size": tensor_parallel_size,
        }
        if max_model_len is not None:
            kwargs["max_model_len"] = max_model_len
        scorer = MiniCheck(**kwargs)
        return cls(scorer=scorer, model_name=model_name)

    def score_pairs(
        self,
        premises: Sequence[str],
        claims: Sequence[str],
    ) -> Sequence[NLIPairScore]:
        if len(premises) != len(claims):
            raise ValueError("MiniCheck premises and claims must have equal length")
        if not premises:
            return ()
        raw = self.scorer.score(docs=list(premises), claims=list(claims))
        if not isinstance(raw, (tuple, list)) or len(raw) != 4:
            raise ValueError(
                "Pinned MiniCheck score() must return "
                "(pred_labels, max_support_probs, used_chunks, support_prob_per_chunk)"
            )
        labels, probabilities, used_chunks, per_chunk = (_as_list(value) for value in raw)
        expected = len(premises)
        for name, values in (
            ("pred_labels", labels),
            ("max_support_probs", probabilities),
            ("used_chunks", used_chunks),
            ("support_prob_per_chunk", per_chunk),
        ):
            if len(values) != expected:
                raise ValueError(
                    f"MiniCheck returned {len(values)} {name} values for {expected} pairs"
                )
        output: list[NLIPairScore] = []
        for index, (premise, claim) in enumerate(zip(premises, claims, strict=True)):
            label = int(_scalar(labels[index]))
            probability = float(_scalar(probabilities[index]))
            output.append(
                NLIPairScore(
                    premise=premise,
                    claim=claim,
                    verifier_label=label,
                    support_probability=probability,
                    used_chunks=_json_safe(used_chunks[index]),
                    support_probability_per_chunk=_json_safe(per_chunk[index]),
                    metadata={
                        "source_repository": MINICHECK_REPOSITORY,
                        "source_commit": self.source_commit,
                        "model_name": self.model_name,
                        "official_document_chunk_aggregation": "maximum_support_probability",
                    },
                )
            )
        return tuple(output)


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        converted = value.tolist()
        return converted if isinstance(converted, list) else [converted]
    return list(value)


def _scalar(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return str(value)
