"""Strict model-facing extraction with visible repair calls and no hidden fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..exceptions import StructuredOutputError
from ..io import stable_hash
from ..models.base import GenerationRequest, GenerationResponse, Message, ModelGateway
from ..models.structured import extract_json_object
from ..routing.policy import route_question
from ..text import normalize_entity
from ..types import ComparisonSpec, Document, QueryAnalysisRecord
from .prompts import (
    DOCUMENT_EXTRACTION_PROMPT_VERSION,
    DOCUMENT_EXTRACTION_SYSTEM,
    QUERY_ANALYSIS_PROMPT_VERSION,
    QUERY_ANALYSIS_SYSTEM,
    document_extraction_user,
    query_analysis_user,
)


@dataclass(slots=True)
class ExtractedEntity:
    name: str
    aliases: list[str]
    entity_type: str


@dataclass(slots=True)
class ExtractedTriple:
    head: str
    relation: str
    tail: str
    tail_type: str
    normalized_value: str | float | None
    evidence: str


@dataclass(slots=True)
class DocumentExtraction:
    document_id: str
    entities: list[ExtractedEntity]
    triples: list[ExtractedTriple]
    repair_calls: int
    raw_text: str
    extraction_failed: bool = False
    status: str = "success"
    error: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)


def _extraction_attempt(response: GenerationResponse, repair_count: int) -> dict[str, Any]:
    return {
        "repair_index": repair_count,
        "request_id": response.request_id,
        "model_id": response.model_id,
        "raw_text": response.text,
        "raw_text_sha256": sha256(response.text.encode("utf-8")).hexdigest(),
        "finish_reason": response.finish_reason,
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "latency_seconds": response.latency_seconds,
        "validation_error": None,
    }


_ENTITY_TYPES = {"person", "organization", "location", "work", "event", "date", "number", "other"}
_TAIL_TYPES = {"entity", "date", "number", "boolean", "string"}


def document_extraction_schema(max_triples: int) -> dict[str, Any]:
    """Constrain field syntax/types only; factual contents remain model-generated."""
    string = {"type": "string", "minLength": 1}
    entity_properties = {
        "name": string,
        "aliases": {"type": "array", "items": string},
        "type": {"type": "string", "enum": sorted(_ENTITY_TYPES)},
    }
    triple_properties = {
        "head": string,
        "relation": string,
        "tail": string,
        "tail_type": {"type": "string", "enum": sorted(_TAIL_TYPES)},
        "normalized_value": {"type": ["string", "number", "null"]},
        "evidence": string,
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["entities", "triples"],
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(entity_properties),
                    "properties": entity_properties,
                },
            },
            "triples": {
                "type": "array",
                "maxItems": max_triples,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(triple_properties),
                    "properties": triple_properties,
                },
            },
        },
    }


_COMPARISON_OPERATORS = {
    "same",
    "different",
    "min",
    "max",
    "first",
    "earlier",
    "later",
    "older",
    "younger",
    "less",
    "more",
    "lower",
    "higher",
    "shorter",
    "longer",
    "smaller",
    "larger",
    "fewer",
    "greater",
    "newer",
}


def query_analysis_schema(question: str) -> dict[str, Any]:
    string = {"type": "string", "minLength": 1}
    comparison_properties = {
        "mode": {"type": "string", "enum": ["choice", "equality", "ordering"]},
        "left_entity": string,
        "right_entity": string,
        "attribute": string,
        "operator": {"type": "string", "enum": sorted(_COMPARISON_OPERATORS)},
        "answer_form": {"type": "string", "enum": ["entity", "yes_no"]},
    }
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["seed_mentions", "comparison"],
        "properties": {
            "seed_mentions": {"type": "array", "items": string},
            "comparison": {
                "anyOf": [
                    {"type": "null"},
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": list(comparison_properties),
                        "properties": comparison_properties,
                    },
                ]
            },
        },
    }
    # The existing question-only policy owns the answer surface. In particular,
    # "Who is older ...?" is an entity choice, not a yes/no proposition, and
    # "How many years older ...?" has no supported hard comparison predicate.
    if route_question(question).policy != "comparison":
        schema["properties"]["comparison"] = {"type": "null"}
    else:
        first_word = question.strip().split(maxsplit=1)[0].casefold()
        if first_word in {"who", "which", "what", "whose"}:
            comparison_properties["answer_form"]["enum"] = ["entity"]
        elif first_word in {
            "is",
            "are",
            "was",
            "were",
            "do",
            "does",
            "did",
            "has",
            "have",
            "had",
            "can",
            "could",
            "will",
            "would",
            "should",
        }:
            comparison_properties["answer_form"]["enum"] = ["yes_no"]
    return schema


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StructuredOutputError(f"{name} must be a non-empty string")
    return value.strip()


def _entity_name(value: Any, name: str) -> str:
    original = _string(value, name)
    if not normalize_entity(original):
        raise StructuredOutputError(f"{name} must remain non-empty after entity normalization")
    return original


def parse_document_extraction(text: str, document_id: str, max_triples: int) -> DocumentExtraction:
    value = extract_json_object(text)
    entities_raw, triples_raw = value.get("entities"), value.get("triples")
    if not isinstance(entities_raw, list) or not isinstance(triples_raw, list):
        raise StructuredOutputError("KG output requires list fields entities and triples")
    if len(triples_raw) > max_triples:
        raise StructuredOutputError(
            f"KG output has {len(triples_raw)} triples; maximum is {max_triples}"
        )
    entities: list[ExtractedEntity] = []
    for index, raw in enumerate(entities_raw):
        if not isinstance(raw, dict):
            raise StructuredOutputError(f"entities[{index}] must be an object")
        aliases = raw.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(alias, str) for alias in aliases):
            raise StructuredOutputError(f"entities[{index}].aliases must be a string list")
        entity_type = str(raw.get("type", "other")).strip().casefold()
        if entity_type not in _ENTITY_TYPES:
            entity_type = "other"
        entities.append(
            ExtractedEntity(
                name=_entity_name(raw.get("name"), f"entities[{index}].name"),
                aliases=[alias.strip() for alias in aliases if alias.strip()],
                entity_type=entity_type,
            )
        )
    triples: list[ExtractedTriple] = []
    for index, raw in enumerate(triples_raw):
        if not isinstance(raw, dict):
            raise StructuredOutputError(f"triples[{index}] must be an object")
        tail_type = str(raw.get("tail_type", "entity")).strip().casefold()
        # These are subtypes of an entity, not invalid facts. Keep the original
        # JSON in raw_text while canonicalizing the unambiguous schema alias.
        if tail_type in {"person", "organization", "location", "work", "event"}:
            tail_type = "entity"
        if tail_type not in _TAIL_TYPES:
            raise StructuredOutputError(f"triples[{index}].tail_type is unsupported: {tail_type}")
        normalized = raw.get("normalized_value")
        if normalized is not None and not isinstance(normalized, (str, int, float)):
            raise StructuredOutputError(f"triples[{index}].normalized_value has invalid type")
        triples.append(
            ExtractedTriple(
                head=_entity_name(raw.get("head"), f"triples[{index}].head"),
                relation=_string(raw.get("relation"), f"triples[{index}].relation"),
                tail=(
                    _entity_name(raw.get("tail"), f"triples[{index}].tail")
                    if tail_type == "entity"
                    else _string(raw.get("tail"), f"triples[{index}].tail")
                ),
                tail_type=tail_type,
                normalized_value=float(normalized) if isinstance(normalized, int) else normalized,
                evidence=_string(raw.get("evidence"), f"triples[{index}].evidence"),
            )
        )
    return DocumentExtraction(document_id, entities, triples, 0, text)


class DocumentGraphExtractor:
    def __init__(
        self,
        gateway: ModelGateway,
        *,
        model_id: str,
        max_output_tokens: int = 1536,
        max_triples: int = 40,
        max_repairs: int = 1,
        seed: int = 42,
        response_grammar: str | None = None,
    ) -> None:
        self.gateway = gateway
        self.model_id = model_id
        self.max_output_tokens = max_output_tokens
        self.max_triples = max_triples
        self.max_repairs = max_repairs
        self.seed = seed
        self.response_grammar = response_grammar

    def _request(
        self, question_id: str, document: Document, messages: tuple[Message, ...], suffix: str
    ):
        request_id = stable_hash(
            {
                "v": DOCUMENT_EXTRACTION_PROMPT_VERSION,
                "q": question_id,
                "d": document.document_id,
                "suffix": suffix,
                "messages": [message.content for message in messages],
            }
        )[:24]
        return GenerationRequest(
            request_id=request_id,
            model_id=self.model_id,
            messages=messages,
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
            seed=self.seed,
            response_format="grammar" if self.response_grammar is not None else "json_schema",
            response_schema=document_extraction_schema(self.max_triples),
            response_grammar=self.response_grammar,
            metadata={
                "question_id": question_id,
                "document_id": document.document_id,
                "method": "gcro",
                "stage": "kg_extraction" if suffix == "initial" else "kg_extraction_repair",
                "prompt_version": DOCUMENT_EXTRACTION_PROMPT_VERSION,
            },
        )

    def extract(self, question_id: str, document: Document) -> DocumentExtraction:
        messages = (
            Message("system", DOCUMENT_EXTRACTION_SYSTEM),
            Message(
                "user",
                document_extraction_user(
                    document.document_id, document.title, document.text, self.max_triples
                ),
            ),
        )
        response = self.gateway.generate(self._request(question_id, document, messages, "initial"))
        text = response.text
        last_error = ""
        attempts = [_extraction_attempt(response, 0)]
        for repair_count in range(self.max_repairs + 1):
            try:
                parsed = parse_document_extraction(text, document.document_id, self.max_triples)
                parsed.repair_calls = repair_count
                parsed.raw_text = text
                parsed.attempts = attempts
                return parsed
            except StructuredOutputError as exc:
                last_error = str(exc)
                attempts[-1]["validation_error"] = last_error
                if repair_count >= self.max_repairs:
                    break
                repair_messages = (
                    Message("system", DOCUMENT_EXTRACTION_SYSTEM),
                    Message(
                        "user",
                        "Repair the following invalid output. "
                        "Preserve only document-supported facts. "
                        f"Validation error: {last_error}\n\n"
                        f"Original document:\n{document.text}\n\nInvalid output:\n{text}",
                    ),
                )
                response = self.gateway.generate(
                    self._request(
                        question_id, document, repair_messages, f"repair_{repair_count + 1}"
                    )
                )
                text = response.text
                attempts.append(_extraction_attempt(response, repair_count + 1))
        # Only exhausted model-content validation failures reach this branch.
        # Transport/model/environment exceptions still propagate. A failed document
        # contributes no accepted facts, while its question and other documents remain.
        return DocumentExtraction(
            document_id=document.document_id,
            entities=[],
            triples=[],
            repair_calls=len(attempts) - 1,
            raw_text=text,
            extraction_failed=True,
            status="structured_output_failed_after_repair",
            error=last_error,
            attempts=attempts,
        )


def parse_query_analysis(text: str, question_id: str, model_id: str) -> QueryAnalysisRecord:
    value = extract_json_object(text)
    mentions = value.get("seed_mentions")
    if not isinstance(mentions, list) or not all(isinstance(item, str) for item in mentions):
        raise StructuredOutputError("query seed_mentions must be a string list")
    mentions = [item.strip() for item in mentions if item.strip()]
    comparison_raw = value.get("comparison")
    comparison = None
    if comparison_raw is not None:
        if not isinstance(comparison_raw, dict):
            raise StructuredOutputError("comparison must be null or an object")
        comparison = ComparisonSpec(
            mode=_string(comparison_raw.get("mode"), "comparison.mode").casefold(),
            left_entity=_string(comparison_raw.get("left_entity"), "comparison.left_entity"),
            right_entity=_string(comparison_raw.get("right_entity"), "comparison.right_entity"),
            attribute=_string(comparison_raw.get("attribute"), "comparison.attribute").casefold(),
            operator=_string(comparison_raw.get("operator"), "comparison.operator").casefold(),
            answer_form=_string(
                comparison_raw.get("answer_form"), "comparison.answer_form"
            ).casefold(),
        )
        if comparison.mode not in {"choice", "equality", "ordering"}:
            raise StructuredOutputError(f"unsupported comparison mode: {comparison.mode}")
        if comparison.operator not in _COMPARISON_OPERATORS:
            raise StructuredOutputError(f"unsupported comparison operator: {comparison.operator}")
        if comparison.answer_form not in {"entity", "yes_no"}:
            raise StructuredOutputError(
                f"unsupported comparison answer_form: {comparison.answer_form}"
            )
    return QueryAnalysisRecord(question_id, mentions, comparison, model_id)


class QueryAnalyzer:
    def __init__(
        self,
        gateway: ModelGateway,
        *,
        model_id: str,
        max_output_tokens: int = 512,
        max_repairs: int = 1,
        seed: int = 42,
        grammar_directory: str | Path | None = None,
    ) -> None:
        self.gateway = gateway
        self.model_id = model_id
        if max_output_tokens <= 0:
            raise ValueError("Query analysis max_output_tokens must be positive")
        if max_repairs < 0:
            raise ValueError("Query analysis max_repairs cannot be negative")
        self.max_output_tokens = max_output_tokens
        self.max_repairs = max_repairs
        self.seed = seed
        self.grammar_directory = grammar_directory

    def analyze(self, question_id: str, question: str) -> QueryAnalysisRecord:
        schema = query_analysis_schema(question)
        response_grammar = None
        if self.grammar_directory is not None:
            from .grammar import load_query_analysis_grammar

            response_grammar = load_query_analysis_grammar(self.grammar_directory, schema)
        messages = (
            Message("system", QUERY_ANALYSIS_SYSTEM),
            Message("user", query_analysis_user(question)),
        )
        base_request_id = stable_hash(
            {"v": QUERY_ANALYSIS_PROMPT_VERSION, "q": question_id, "question": question}
        )[:24]

        def request(current_messages: tuple[Message, ...], repair_index: int) -> GenerationRequest:
            return GenerationRequest(
                request_id=(
                    base_request_id
                    if repair_index == 0
                    else f"{base_request_id}-repair-{repair_index}"
                ),
                model_id=self.model_id,
                messages=current_messages,
                temperature=0.0,
                max_output_tokens=self.max_output_tokens,
                seed=self.seed,
                response_format="grammar" if response_grammar is not None else "json_schema",
                response_schema=schema,
                response_grammar=response_grammar,
                metadata={
                    "question_id": question_id,
                    "method": "gcro",
                    "stage": ("query_analysis" if repair_index == 0 else "query_analysis_repair"),
                    "repair_index": repair_index,
                    "prompt_version": QUERY_ANALYSIS_PROMPT_VERSION,
                },
            )

        response = self.gateway.generate(request(messages, 0))
        raw_text = response.text
        attempts = [_extraction_attempt(response, 0)]
        last_error = ""

        def metadata(failed: bool) -> dict[str, Any]:
            return {
                "query_analysis_protocol": "explicit_failed_query_analysis_after_fixed_repair_v1",
                "analysis_failed": failed,
                "analysis_status": "structured_output_failed_after_repair" if failed else "success",
                "analysis_error": last_error if failed else None,
                "json_repair_calls": len(attempts) - 1,
                "question_sha256": stable_hash(question),
                "analysis_attempts": attempts,
                "analysis_raw_text": raw_text,
                "query_analysis_schema_sha256": stable_hash(schema),
                "query_analysis_grammar_sha256": (
                    sha256(response_grammar.encode("utf-8")).hexdigest()
                    if response_grammar is not None else None
                ),
            }

        for repair_index in range(self.max_repairs + 1):
            try:
                analysis = parse_query_analysis(raw_text, question_id, self.model_id)
                analysis.metadata.update(metadata(False))
                return analysis
            except StructuredOutputError as exc:
                last_error = str(exc)
                attempts[-1]["validation_error"] = last_error
                if repair_index >= self.max_repairs:
                    break
                repair_messages = (
                    Message(
                        "system",
                        QUERY_ANALYSIS_SYSTEM,
                    ),
                    Message(
                        "user",
                        "Repair this query-analysis JSON without answering the question or adding "
                        "entities absent from it. "
                        f"Validation error: {last_error}\n\nQuestion:\n{question}\n\n"
                        f"Invalid output:\n{raw_text}",
                    ),
                )
                response = self.gateway.generate(request(repair_messages, repair_index + 1))
                raw_text = response.text
                attempts.append(_extraction_attempt(response, repair_index + 1))
        if self.max_repairs > 0 and len(attempts) == self.max_repairs + 1:
            # Exhausted content-validation failures have no inferred seed/comparison.
            # Model/HTTP/grammar/environment exceptions never enter this branch.
            return QueryAnalysisRecord(
                question_id=question_id,
                seed_mentions=[],
                comparison=None,
                model_id=self.model_id,
                metadata=metadata(True),
            )
        raise StructuredOutputError(
            f"Query analysis failed for {question_id} after repair: {last_error}"
        )
