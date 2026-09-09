"""Sentence-level NLI scoring and separately derived response-level aggregates."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .contracts import NLIPairScore, NLIVerifier

EvidenceScope = Literal["retrieved", "gold_evidence", "allowed_pool"]
SentenceSplitter = Callable[[str], Sequence[str]]

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
_DISALLOWED_VERIFIER_IDS = ("token_overlap", "graph_coverage", "gcro_scorer")


def regex_sentence_splitter(answer: str) -> tuple[str, ...]:
    """Dependency-free deterministic splitter; use locked NLTK Punkt for the main result."""

    return tuple(part.strip() for part in _SENTENCE_BOUNDARY.split(answer.strip()) if part.strip())


def nltk_sentence_splitter(answer: str) -> tuple[str, ...]:
    """Use the NLTK resource/version installed in the isolated MiniCheck environment."""

    try:
        from nltk.tokenize import sent_tokenize
    except ImportError as exc:
        raise RuntimeError("NLTK is required for nltk_sentence_splitter") from exc
    return tuple(part.strip() for part in sent_tokenize(answer.strip()) if part.strip())


@dataclass(slots=True, frozen=True)
class SentenceReliability:
    observation_id: str
    question_id: str
    method: str
    sentence_index: int
    claim: str
    verifier_label: int
    support_probability: float
    supported_at_threshold: bool
    entailment_threshold: float
    external_evaluator: str
    evidence_scope: EvidenceScope
    used_chunks: Any = None
    support_probability_per_chunk: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class ResponseReliability:
    observation_id: str
    question_id: str
    method: str
    answer: str
    all_sentences_supported: bool
    minimum_support_probability: float
    supported_sentence_rate: float
    sentence_count: int
    entailment_threshold: float
    external_evaluator: str
    evidence_scope: EvidenceScope
    sentence_observation_ids: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Also expose names consumed by ``gcro.evaluation.reliability``."""

        return {
            **asdict(self),
            "entailment_score": self.minimum_support_probability,
            "entailed": self.all_sentences_supported,
        }


@dataclass(slots=True, frozen=True)
class ReliabilityEvaluation:
    response: ResponseReliability
    sentences: tuple[SentenceReliability, ...]


@dataclass(slots=True, frozen=True)
class ReliabilityRequest:
    """One response-level request for batched sentence entailment scoring."""

    observation_id: str
    question_id: str
    method: str
    answer: str
    evidence: tuple[str, ...]
    evidence_scope: EvidenceScope
    metadata: dict[str, Any] = field(default_factory=dict)
    claims: tuple[str, ...] | None = None


@dataclass(slots=True, frozen=True)
class _PreparedRequest:
    request: ReliabilityRequest
    evidence_text: str
    claims: tuple[str, ...]
    score_start: int
    score_end: int


@dataclass(slots=True)
class ReliabilityEvaluator:
    verifier: NLIVerifier
    entailment_threshold: float = 0.5
    sentence_splitter: SentenceSplitter = nltk_sentence_splitter

    def __post_init__(self) -> None:
        if not 0.0 <= self.entailment_threshold <= 1.0:
            raise ValueError("entailment_threshold must be in [0, 1]")
        verifier_id = self.verifier.verifier_id.casefold()
        if any(fragment in verifier_id for fragment in _DISALLOWED_VERIFIER_IDS):
            raise ValueError(
                f"Reliability evaluator {self.verifier.verifier_id!r} is not independent of GCRO"
            )

    def evaluate(
        self,
        *,
        observation_id: str,
        question_id: str,
        method: str,
        answer: str,
        evidence: Sequence[str],
        evidence_scope: EvidenceScope,
        metadata: dict[str, Any] | None = None,
    ) -> ReliabilityEvaluation:
        request = ReliabilityRequest(
            observation_id=observation_id,
            question_id=question_id,
            method=method,
            answer=answer,
            evidence=tuple(evidence),
            evidence_scope=evidence_scope,
            metadata=dict(metadata or {}),
        )
        return self.evaluate_many((request,))[0]

    def evaluate_many(
        self,
        requests: Sequence[ReliabilityRequest],
    ) -> tuple[ReliabilityEvaluation, ...]:
        """Score all sentence pairs from several answers in one verifier call.

        The verifier still controls its internal GPU batch size.  This method only
        removes the expensive one-model-call-per-answer boundary while preserving
        request order and the exact sentence/response aggregation semantics.
        """

        if not requests:
            return ()
        prepared: list[_PreparedRequest] = []
        premises: list[str] = []
        claims: list[str] = []
        for request in requests:
            current = self._prepare_request(
                request,
                score_start=len(claims),
            )
            prepared.append(current)
            premises.extend([current.evidence_text] * len(current.claims))
            claims.extend(current.claims)

        pair_scores = (
            tuple(self.verifier.score_pairs(premises=premises, claims=claims)) if claims else ()
        )
        if len(pair_scores) != len(claims):
            raise ValueError(
                f"Verifier returned {len(pair_scores)} scores for {len(claims)} answer sentences"
            )
        for expected_premise, expected_claim, pair_score in zip(
            premises,
            claims,
            pair_scores,
            strict=True,
        ):
            if pair_score.claim != expected_claim or pair_score.premise != expected_premise:
                raise ValueError("Verifier changed or reordered an aligned premise/claim pair")

        return tuple(
            self._assemble_evaluation(
                item,
                pair_scores[item.score_start : item.score_end],
            )
            for item in prepared
        )

    def _prepare_request(
        self,
        request: ReliabilityRequest,
        *,
        score_start: int,
    ) -> _PreparedRequest:
        if (
            not request.observation_id.strip()
            or not request.question_id.strip()
            or not request.method.strip()
        ):
            raise ValueError("observation_id, question_id, and method must be non-empty")
        if not request.evidence or not any(value.strip() for value in request.evidence):
            raise ValueError("Reliability evaluation requires an explicit non-empty evidence set")
        evidence_text = "\n\n".join(value.strip() for value in request.evidence if value.strip())
        raw_claims = (
            request.claims
            if request.claims is not None
            else tuple(self.sentence_splitter(request.answer))
            if request.answer.strip()
            else ()
        )
        if request.claims is not None and bool(request.answer.strip()) != bool(request.claims):
            raise ValueError("Explicit QA claims must preserve empty/non-empty answer status")
        if not all(isinstance(claim, str) for claim in raw_claims):
            raise ValueError("Sentence splitter must return strings")
        claims = tuple(claim.strip() for claim in raw_claims if claim.strip())
        return _PreparedRequest(
            request=request,
            evidence_text=evidence_text,
            claims=claims,
            score_start=score_start,
            score_end=score_start + len(claims),
        )

    def _assemble_evaluation(
        self,
        prepared: _PreparedRequest,
        pair_scores: Sequence[NLIPairScore],
    ) -> ReliabilityEvaluation:
        request = prepared.request
        base_metadata = dict(request.metadata)
        if not prepared.claims:
            response = ResponseReliability(
                observation_id=request.observation_id,
                question_id=request.question_id,
                method=request.method,
                answer=request.answer,
                all_sentences_supported=False,
                minimum_support_probability=0.0,
                supported_sentence_rate=0.0,
                sentence_count=0,
                entailment_threshold=self.entailment_threshold,
                external_evaluator=self.verifier.verifier_id,
                evidence_scope=request.evidence_scope,
                sentence_observation_ids=(),
                metadata={**base_metadata, "empty_answer": True},
            )
            return ReliabilityEvaluation(response=response, sentences=())

        if len(pair_scores) != len(prepared.claims):
            raise ValueError("Internal reliability score slice does not match its request")
        sentences = tuple(
            self._sentence_record(
                observation_id=request.observation_id,
                question_id=request.question_id,
                method=request.method,
                sentence_index=index,
                pair_score=score,
                evidence_scope=request.evidence_scope,
                metadata=base_metadata,
            )
            for index, score in enumerate(pair_scores)
        )
        supported = [sentence.supported_at_threshold for sentence in sentences]
        probabilities = [sentence.support_probability for sentence in sentences]
        response = ResponseReliability(
            observation_id=request.observation_id,
            question_id=request.question_id,
            method=request.method,
            answer=request.answer,
            all_sentences_supported=all(supported),
            minimum_support_probability=min(probabilities),
            supported_sentence_rate=sum(supported) / len(supported),
            sentence_count=len(sentences),
            entailment_threshold=self.entailment_threshold,
            external_evaluator=self.verifier.verifier_id,
            evidence_scope=request.evidence_scope,
            sentence_observation_ids=tuple(
                f"{request.observation_id}:sentence:{index}" for index in range(len(sentences))
            ),
            metadata={
                **base_metadata,
                "response_aggregation": {
                    "label": "all_sentences_supported",
                    "probability": "minimum_sentence_support_probability",
                },
                "sentence_splitter": _callable_name(self.sentence_splitter),
                "claim_source": (
                    "explicit_qa_declarative_claims"
                    if request.claims is not None
                    else "answer_sentence_splitter"
                ),
            },
        )
        return ReliabilityEvaluation(response=response, sentences=sentences)

    def _sentence_record(
        self,
        *,
        observation_id: str,
        question_id: str,
        method: str,
        sentence_index: int,
        pair_score: NLIPairScore,
        evidence_scope: EvidenceScope,
        metadata: dict[str, Any],
    ) -> SentenceReliability:
        # MiniCheck's upstream implementation uses a strict > 0.5 comparison for its standard
        # models, so the experiment threshold is also strict rather than >=.
        supported = pair_score.support_probability > self.entailment_threshold
        return SentenceReliability(
            observation_id=f"{observation_id}:sentence:{sentence_index}",
            question_id=question_id,
            method=method,
            sentence_index=sentence_index,
            claim=pair_score.claim,
            verifier_label=pair_score.verifier_label,
            support_probability=pair_score.support_probability,
            supported_at_threshold=supported,
            entailment_threshold=self.entailment_threshold,
            external_evaluator=self.verifier.verifier_id,
            evidence_scope=evidence_scope,
            used_chunks=pair_score.used_chunks,
            support_probability_per_chunk=pair_score.support_probability_per_chunk,
            metadata={**metadata, **pair_score.metadata},
        )


def _callable_name(value: Callable[..., Any]) -> str:
    module = getattr(value, "__module__", "")
    name = getattr(value, "__qualname__", getattr(value, "__name__", type(value).__name__))
    return f"{module}.{name}" if module else str(name)
