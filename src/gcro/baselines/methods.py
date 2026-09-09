"""Prompt-only baselines with explicit decoding and usage accounting."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..candidates import CandidateGenerator
from ..models.base import (
    EmbeddingResponse,
    GenerationRequest,
    GenerationResponse,
    Message,
    ModelGateway,
    RerankResponse,
)
from ..models.structured import extract_json_object, require_fields
from ..prompting import PromptBuilder, PromptContext
from ..types import RetrievalHit
from .contracts import (
    BaselineCandidate,
    BaselineInput,
    BaselineResult,
    BaselineUsage,
    CallTrace,
    normalize_answer,
)
from .errors import BaselineProtocolError, MethodIntegrityError
from .prompts import (
    FIVE_REASONING_STRATEGIES,
    SYSTEM_PROMPT,
    render_base_prompt,
    render_cot_rag_prompt,
    render_rag_prompt,
)
from .structured_output import (
    BASELINE_FORMAT_PROTOCOL,
    BASELINE_PARSE_PROTOCOL,
    baseline_request_format,
    parse_baseline_output,
)

AnswerParser = Callable[[str], tuple[str, str]]


def parse_json_answer(text: str) -> tuple[str, str]:
    value = require_fields(extract_json_object(text), {"answer": str, "reasoning": str})
    answer = value["answer"].strip()
    if not answer:
        raise BaselineProtocolError("Model returned an empty 'answer' field")
    return answer, value["reasoning"].strip()


def _parse_answer_response(
    response: GenerationResponse, parser: AnswerParser,
) -> tuple[str, str, dict[str, Any]]:
    if parser is not parse_json_answer:
        answer, reasoning = parser(response.text)
        return answer, reasoning, {"partial_serialization": False, "json_repair_calls": 0}
    value, metadata = parse_baseline_output(
        response.text, kind="answer_reasoning", finish_reason=response.finish_reason,
    )
    answer = value["answer"].strip()
    if not answer:
        raise BaselineProtocolError("Model returned an empty 'answer' field")
    metadata["raw_generation_attempts"] = [{
        "request_id": response.request_id, "raw_text": response.text,
        "finish_reason": response.finish_reason,
        "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
    }]
    return answer, value["reasoning"].strip(), metadata


def _trace(response: GenerationResponse, *, stage: str, metadata: dict[str, Any]) -> CallTrace:
    raw = response.raw_response if isinstance(response.raw_response, dict) else {}
    transport = {
        key: raw[key]
        for key in (
            "attempts",
            "endpoint",
            "service_response_id",
            "service_created",
            "service_model",
            "token_count_source",
        )
        if key in raw
    }
    attempts = transport.get("attempts", 1)
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts <= 0:
        raise BaselineProtocolError(f"Invalid generation transport attempt count: {attempts!r}")
    if "attempts" in transport:
        transport["retry_count"] = attempts - 1
    return CallTrace(
        request_id=response.request_id,
        stage=stage,
        requests=attempts,
        completions=1,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        latency_seconds=response.latency_seconds,
        metadata={
            "finish_reason": response.finish_reason,
            "transport": transport,
            "failed_attempt_token_usage_available": False,
            **metadata,
        },
    )


def _validate_response(response: GenerationResponse, request: GenerationRequest) -> None:
    if response.request_id != request.request_id:
        raise BaselineProtocolError(
            f"Generation request_id mismatch: {response.request_id!r} != {request.request_id!r}"
        )
    if response.model_id != request.model_id:
        raise BaselineProtocolError(
            f"Generation model_id mismatch: {response.model_id!r} != {request.model_id!r}"
        )
    if response.latency_seconds < 0:
        raise BaselineProtocolError("Generation latency cannot be negative")
    for field_name, value in (
        ("input_tokens", response.input_tokens),
        ("output_tokens", response.output_tokens),
    ):
        if value is not None and value < 0:
            raise BaselineProtocolError(f"Generation {field_name} cannot be negative")


def _winning_candidate(candidates: Sequence[BaselineCandidate]) -> BaselineCandidate:
    if not candidates:
        raise BaselineProtocolError("Cannot vote over an empty candidate sequence")
    counts = Counter(candidate.normalized_answer for candidate in candidates)
    # Candidate order is the preregistered final tie breaker.
    return max(candidates, key=lambda candidate: counts[candidate.normalized_answer])


@dataclass(slots=True)
class _SinglePromptBaseline:
    name: str
    gateway: ModelGateway
    model_id: str
    prompt_builder: Callable[[BaselineInput], str]
    temperature: float = 0.0
    max_output_tokens: int = 256
    seed: int | None = 42
    answer_parser: AnswerParser = parse_json_answer

    def run(self, item: BaselineInput) -> BaselineResult:
        output_format, format_metadata = baseline_request_format("answer_reasoning")
        request = GenerationRequest(
            request_id=f"{item.question_id}:{self.name}:0",
            model_id=self.model_id,
            messages=(
                Message(role="system", content=SYSTEM_PROMPT),
                Message(role="user", content=self.prompt_builder(item)),
            ),
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            seed=self.seed,
            **output_format,
            metadata={
                "question_id": item.question_id,
                "method": self.name,
                "stage": "answer_generation",
                "gold_free_input": True,
                **format_metadata,
            },
        )
        response = self.gateway.generate(request)
        _validate_response(response, request)
        answer, reasoning, serialization = _parse_answer_response(response, self.answer_parser)
        serialization.update(format_metadata)
        candidate = BaselineCandidate(
            candidate_id="c0",
            answer=answer,
            normalized_answer=normalize_answer(answer),
            raw_text=response.text,
            strategy=self.name,
            candidate_index=0,
            generation_round=0,
            metadata={"reasoning": reasoning, "baseline_serialization": serialization},
        )
        trace = _trace(
            response, stage="answer_generation",
            metadata={"candidate_id": "c0", "baseline_serialization": serialization},
        )
        return BaselineResult(
            question_id=item.question_id,
            method=self.name,
            model_id=response.model_id,
            answer=answer,
            normalized_answer=candidate.normalized_answer,
            pool_hash=item.pool_hash,
            evidence_hash=item.evidence_hash,
            retriever=item.retriever,
            candidates=(candidate,),
            selected_candidate_ids=(candidate.candidate_id,),
            usage=BaselineUsage.from_traces([trace]),
            generation_seed=self.seed,
            metadata={
                "temperature": self.temperature, "gold_free_input": True,
                "baseline_serialization": {
                    "baseline_parse_protocol": BASELINE_PARSE_PROTOCOL,
                    "baseline_format_protocol": BASELINE_FORMAT_PROTOCOL,
                    "generation_records": [
                        {"candidate_id": "c0", "stage": "answer_generation", **serialization}
                    ],
                    "vote_records": [],
                    "partial_generation_count": int(serialization["partial_serialization"]),
                },
            },
        )


class BaseLLMBaseline(_SinglePromptBaseline):
    def __init__(
        self,
        gateway: ModelGateway,
        model_id: str,
        *,
        max_output_tokens: int = 256,
        seed: int | None = 42,
    ) -> None:
        super().__init__(
            name="base_llm",
            gateway=gateway,
            model_id=model_id,
            prompt_builder=lambda item: render_base_prompt(item.question),
            max_output_tokens=max_output_tokens,
            seed=seed,
        )


class NaiveRAGBaseline(_SinglePromptBaseline):
    def __init__(
        self,
        gateway: ModelGateway,
        model_id: str,
        *,
        max_output_tokens: int = 256,
        seed: int | None = 42,
    ) -> None:
        super().__init__(
            name="naive_rag",
            gateway=gateway,
            model_id=model_id,
            prompt_builder=_rag_prompt,
            max_output_tokens=max_output_tokens,
            seed=seed,
        )


class CoTRAGBaseline(_SinglePromptBaseline):
    def __init__(
        self,
        gateway: ModelGateway,
        model_id: str,
        *,
        max_output_tokens: int = 256,
        seed: int | None = 42,
    ) -> None:
        super().__init__(
            name="cot_rag",
            gateway=gateway,
            model_id=model_id,
            prompt_builder=_cot_prompt,
            max_output_tokens=max_output_tokens,
            seed=seed,
        )


def _require_evidence(item: BaselineInput, method: str) -> None:
    if not item.evidence_documents:
        raise MethodIntegrityError(
            f"{method} requires explicit ranked evidence_documents; refusing to substitute the "
            "whole distractor pool"
        )


def _rag_prompt(item: BaselineInput) -> str:
    _require_evidence(item, "naive_rag")
    return render_rag_prompt(item.question, item.evidence_documents)


def _cot_prompt(item: BaselineInput) -> str:
    _require_evidence(item, "cot_rag")
    return render_cot_rag_prompt(item.question, item.evidence_documents)


@dataclass(slots=True)
class SelfConsistencyBaseline:
    """Five stochastic CoT-RAG samples for one preregistered generation seed."""

    gateway: ModelGateway
    model_id: str
    generation_seed: int
    samples: int = 5
    temperature: float = 0.7
    max_output_tokens: int = 256
    answer_parser: AnswerParser = parse_json_answer
    name: str = "self_consistency"

    def __post_init__(self) -> None:
        if self.samples != 5:
            raise MethodIntegrityError(
                "The preregistered self-consistency baseline requires 5 samples"
            )
        if self.temperature != 0.7:
            raise MethodIntegrityError("The preregistered self-consistency temperature is 0.7")

    def run(self, item: BaselineInput) -> BaselineResult:
        _require_evidence(item, self.name)
        output_format, format_metadata = baseline_request_format("answer_reasoning")
        candidates: list[BaselineCandidate] = []
        traces: list[CallTrace] = []
        observed_model_ids: set[str] = set()
        for sample_index in range(self.samples):
            request_seed = self.generation_seed * 1_000_003 + sample_index
            request = GenerationRequest(
                request_id=f"{item.question_id}:{self.name}:{self.generation_seed}:{sample_index}",
                model_id=self.model_id,
                messages=(
                    Message(role="system", content=SYSTEM_PROMPT),
                    Message(
                        role="user",
                        content=render_cot_rag_prompt(item.question, item.evidence_documents),
                    ),
                ),
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
                seed=request_seed,
                **output_format,
                metadata={
                    "question_id": item.question_id,
                    "method": self.name,
                    "stage": "self_consistency_sample",
                    "generation_seed": self.generation_seed,
                    "sample_index": sample_index,
                    "gold_free_input": True,
                    **format_metadata,
                },
            )
            response = self.gateway.generate(request)
            _validate_response(response, request)
            observed_model_ids.add(response.model_id)
            answer, reasoning, serialization = _parse_answer_response(response, self.answer_parser)
            serialization.update(format_metadata)
            candidate = BaselineCandidate(
                candidate_id=f"c{sample_index}",
                answer=answer,
                normalized_answer=normalize_answer(answer),
                raw_text=response.text,
                strategy="cot_sample",
                candidate_index=sample_index,
                generation_round=0,
                metadata={
                    "reasoning": reasoning,
                    "sample_index": sample_index,
                    "request_seed": request_seed,
                    "baseline_serialization": serialization,
                },
            )
            candidates.append(candidate)
            traces.append(
                _trace(
                    response,
                    stage="self_consistency_sample",
                    metadata={"candidate_id": candidate.candidate_id, "request_seed": request_seed,
                              "baseline_serialization": serialization},
                )
            )
        if len(observed_model_ids) != 1:
            raise BaselineProtocolError(
                f"One self-consistency run returned multiple model IDs: {observed_model_ids}"
            )
        selected = _winning_candidate(candidates)
        return BaselineResult(
            question_id=item.question_id,
            method=self.name,
            model_id=next(iter(observed_model_ids)),
            answer=selected.answer,
            normalized_answer=selected.normalized_answer,
            pool_hash=item.pool_hash,
            evidence_hash=item.evidence_hash,
            retriever=item.retriever,
            candidates=tuple(candidates),
            selected_candidate_ids=(selected.candidate_id,),
            usage=BaselineUsage.from_traces(traces),
            generation_seed=self.generation_seed,
            metadata={
                "temperature": self.temperature,
                "sample_count": self.samples,
                "vote": "normalized_answer_majority_then_earliest_candidate",
                "gold_free_input": True,
                "baseline_serialization": {
                    "baseline_parse_protocol": BASELINE_PARSE_PROTOCOL,
                    "baseline_format_protocol": BASELINE_FORMAT_PROTOCOL,
                    "generation_records": [
                        {"candidate_id": candidate.candidate_id,
                         "stage": "self_consistency_sample",
                         **candidate.metadata["baseline_serialization"]}
                        for candidate in candidates
                    ],
                    "vote_records": [],
                    "partial_generation_count": sum(
                        bool(candidate.metadata["baseline_serialization"]["partial_serialization"])
                        for candidate in candidates
                    ),
                },
            },
        )


@dataclass(slots=True)
class FiveStrategyNoGraphBaseline:
    gateway: ModelGateway
    model_id: str
    max_output_tokens: int = 256
    seed: int | None = 42
    max_json_repairs: int = 1
    name: str = "multi_prompt_no_graph"

    def run(self, item: BaselineInput) -> BaselineResult:
        _require_evidence(item, self.name)
        prompt_context = _as_prompt_context(item)
        if self.seed is None:
            raise MethodIntegrityError("No-graph paired baseline requires an explicit seed")
        if self.max_json_repairs < 0:
            raise MethodIntegrityError("max_json_repairs cannot be negative")
        recording_gateway = _RecordingGateway(self.gateway)
        generator = CandidateGenerator(
            recording_gateway,
            model_id=self.model_id,
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
            seed=self.seed,
            max_json_repairs=self.max_json_repairs,
            prompt_builder=PromptBuilder(),
        )
        generated = generator.generate_five(
            prompt_context,
            include_graph=False,
            method=self.name,
        )
        candidates: list[BaselineCandidate] = []
        observed_model_ids: set[str] = set()
        traces: list[CallTrace] = []
        for request, response in recording_gateway.calls:
            _validate_response(response, request)
            observed_model_ids.add(response.model_id)
            traces.append(
                _trace(
                    response,
                    stage=str(request.metadata.get("stage", "candidate_generation")),
                    metadata={
                        "candidate_index": request.metadata.get("candidate_index"),
                        "strategy": request.metadata.get("strategy"),
                        "generation_round": request.metadata.get("generation_round", 0),
                        "json_repair": request.metadata.get("stage") == "candidate_json_repair",
                    },
                )
            )
        for parsed in generated:
            candidate = BaselineCandidate(
                candidate_id=f"c{parsed.candidate_index}",
                answer=parsed.answer,
                normalized_answer=parsed.normalized_answer,
                raw_text=parsed.raw_text,
                strategy=parsed.strategy,
                candidate_index=parsed.candidate_index,
                generation_round=parsed.generation_round,
                metadata={
                    **parsed.metadata,
                    "reasoning": parsed.reasoning,
                    "cited_document_ids": list(parsed.cited_document_ids),
                    "supporting_entities": list(parsed.supporting_entities),
                    "candidate_index": parsed.candidate_index,
                    "json_repair_calls": parsed.metadata.get("json_repair_calls", 0),
                },
            )
            candidates.append(candidate)
        if len(candidates) != len(FIVE_REASONING_STRATEGIES):
            raise MethodIntegrityError("No-graph baseline did not preserve all five strategies")
        if len(observed_model_ids) != 1:
            raise BaselineProtocolError(
                f"One no-graph run returned multiple model IDs: {observed_model_ids}"
            )
        selected = _winning_candidate(candidates)
        return BaselineResult(
            question_id=item.question_id,
            method=self.name,
            model_id=next(iter(observed_model_ids)),
            answer=selected.answer,
            normalized_answer=selected.normalized_answer,
            pool_hash=item.pool_hash,
            evidence_hash=item.evidence_hash,
            retriever=item.retriever,
            candidates=tuple(candidates),
            selected_candidate_ids=(selected.candidate_id,),
            usage=BaselineUsage.from_traces(traces),
            generation_seed=self.seed,
            metadata={
                "temperature": 0.0,
                "strategies": list(FIVE_REASONING_STRATEGIES),
                "graph_content_present": False,
                "max_json_repairs": self.max_json_repairs,
                "json_repair_calls": sum(
                    int(candidate.metadata.get("json_repair_calls", 0)) for candidate in candidates
                ),
                "json_repair_policy": "shared_candidate_generator",
                "vote": "normalized_answer_majority_then_earliest_candidate",
                "gold_free_input": True,
            },
        )


class _RecordingGateway:
    """Record CandidateGenerator calls so repairs remain fully metered."""

    def __init__(self, gateway: ModelGateway) -> None:
        self.gateway = gateway
        self.calls: list[tuple[GenerationRequest, GenerationResponse]] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        response = self.gateway.generate(request)
        self.calls.append((request, response))
        return response

    def embed(self, texts: Sequence[str], model_id: str) -> EmbeddingResponse:
        return self.gateway.embed(texts, model_id)

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        model_id: str,
    ) -> RerankResponse:
        return self.gateway.rerank(query, documents, model_id)


def _as_prompt_context(item: BaselineInput) -> PromptContext:
    hits = [
        RetrievalHit(
            question_id=item.question_id,
            document_id=document.document_id,
            rank=document.rank or index,
            score=0.0,
            retriever="provided_ranked_evidence",
            title=document.title,
            text=document.text,
            metadata={"gold_free_projection": True},
        )
        for index, document in enumerate(item.evidence_documents, start=1)
    ]
    return PromptContext(
        question_id=item.question_id,
        question=item.question,
        retrieval_hits=hits,
    )
