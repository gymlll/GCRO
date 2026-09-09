"""Generate five indexed candidates or an explicitly metered restricted regeneration."""

from __future__ import annotations

from hashlib import sha256

from ..exceptions import StructuredOutputError
from ..io import stable_hash
from ..models.base import GenerationRequest, Message, ModelGateway
from ..prompting import PROMPT_VERSION, STRATEGIES, PromptBuilder, PromptContext
from ..types import Candidate
from .grammar import CANDIDATE_FORMAT_PROTOCOL, candidate_output_schema, load_candidate_grammar
from .parser import parse_candidate, recover_truncated_candidate


class CandidateGenerator:
    def __init__(
        self,
        gateway: ModelGateway,
        *,
        model_id: str,
        temperature: float,
        max_output_tokens: int = 256,
        seed: int = 42,
        max_json_repairs: int = 1,
        regeneration_include_paths: bool = True,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self.gateway = gateway
        self.model_id = model_id
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.seed = seed
        self.max_json_repairs = max_json_repairs
        self.regeneration_include_paths = regeneration_include_paths
        self.prompts = prompt_builder or PromptBuilder()
        self.response_schema = candidate_output_schema()
        self.response_grammar = load_candidate_grammar()
        self.format_metadata = {
            "candidate_format_protocol": CANDIDATE_FORMAT_PROTOCOL,
            "candidate_schema_sha256": stable_hash(self.response_schema),
            "candidate_grammar_sha256": sha256(self.response_grammar.encode("utf-8")).hexdigest(),
        }

    def _generate_one(
        self,
        context: PromptContext,
        *,
        strategy: str,
        candidate_index: int,
        prompt: str,
        method: str,
        generation_round: int,
        graph_content_present: bool,
        path_content_present: bool,
    ) -> Candidate:
        document_references = self.prompts.document_reference_map(context)
        messages = (Message("system", self.prompts.system_message), Message("user", prompt))
        request_id = stable_hash(
            {
                "prompt_version": PROMPT_VERSION,
                "question_id": context.question_id,
                "candidate_index": candidate_index,
                "strategy": strategy,
                "model_id": self.model_id,
                "temperature": self.temperature,
                "seed": self.seed,
                "round": generation_round,
                "messages": [message.content for message in messages],
            }
        )[:24]
        request = GenerationRequest(
            request_id=request_id,
            model_id=self.model_id,
            messages=messages,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            seed=self.seed,
            response_format="grammar",
            response_schema=self.response_schema,
            response_grammar=self.response_grammar,
            metadata={
                "question_id": context.question_id,
                "method": method,
                "stage": "candidate_generation" if generation_round == 0 else "regeneration",
                "strategy": strategy,
                "candidate_index": candidate_index,
                "generation_round": generation_round,
                "prompt_version": PROMPT_VERSION,
                "graph_content_present": graph_content_present,
                "path_content_present": path_content_present,
                "document_reference_map": document_references,
                **self.format_metadata,
            },
        )
        response = self.gateway.generate(request)
        raw_text = response.text
        raw_attempts = [{
            "request_id": response.request_id,
            "raw_text": raw_text,
            "finish_reason": response.finish_reason,
        }]
        candidate_context = {
            "question_id": context.question_id,
            "candidate_index": candidate_index,
            "strategy": strategy,
            "generation_round": generation_round,
            "model_id": self.model_id,
            "document_reference_map": document_references,
        }
        last_error = ""
        for repair_index in range(self.max_json_repairs + 1):
            try:
                candidate = parse_candidate(raw_text, **candidate_context)
                candidate.metadata["json_repair_calls"] = repair_index
                candidate.metadata["raw_generation_attempts"] = raw_attempts
                candidate.metadata["prompt_version"] = PROMPT_VERSION
                candidate.metadata.update(self.format_metadata)
                return candidate
            except StructuredOutputError as exc:
                last_error = str(exc)
                raw_attempts[-1]["validation_error"] = last_error
                if repair_index >= self.max_json_repairs:
                    break
                repair_messages = (
                    Message(
                        "system",
                        "Return exactly one valid compact, single-line JSON object with fields "
                        "answer, reasoning, cited_document_ids, and supporting_entities. Use no "
                        "indentation or whitespace outside strings. Compress reasoning to at most "
                        "20 English words. Preserve the original answer and every distinct cited "
                        "document and complete supporting entity name; do not omit references or "
                        "shorten names to save space. Use the supplied D1, D2, etc. document "
                        "references. Do not change a valid answer merely to repair syntax.",
                    ),
                    Message(
                        "user",
                        f"Original task and evidence:\n{prompt}\n\n"
                        f"Validation error: {last_error}\n\nInvalid output:\n{raw_text}",
                    ),
                )
                repair_request = GenerationRequest(
                    request_id=f"{request_id}-repair-{repair_index + 1}",
                    model_id=self.model_id,
                    messages=repair_messages,
                    temperature=0.0,
                    max_output_tokens=self.max_output_tokens,
                    seed=self.seed,
                    response_format="grammar",
                    response_schema=self.response_schema,
                    response_grammar=self.response_grammar,
                    metadata={**request.metadata, "stage": "candidate_json_repair"},
                )
                response = self.gateway.generate(repair_request)
                raw_text = response.text
                raw_attempts.append({
                    "request_id": response.request_id,
                    "raw_text": raw_text,
                    "finish_reason": response.finish_reason,
                })
        if (
            self.max_json_repairs > 0
            and len(raw_attempts) == self.max_json_repairs + 1
            and response.finish_reason == "length"
        ):
            try:
                candidate = recover_truncated_candidate(raw_text, **candidate_context)
            except StructuredOutputError as exc:
                last_error = str(exc)
            else:
                candidate.metadata.update(
                    json_repair_calls=self.max_json_repairs,
                    raw_generation_attempts=raw_attempts,
                    prompt_version=PROMPT_VERSION,
                    **self.format_metadata,
                )
                return candidate
        raise StructuredOutputError(
            f"Candidate generation failed for {context.question_id}/{strategy}: {last_error}"
        )

    def generate_five(
        self,
        context: PromptContext,
        *,
        include_graph: bool,
        method: str,
        include_paths: bool = True,
    ) -> list[Candidate]:
        return [
            self._generate_one(
                context,
                strategy=strategy,
                candidate_index=index,
                prompt=self.prompts.build(
                    strategy,
                    context,
                    include_graph=include_graph,
                    include_paths=include_paths,
                ),
                method=method,
                generation_round=0,
                graph_content_present=include_graph,
                path_content_present=include_graph and include_paths,
            )
            for index, strategy in enumerate(STRATEGIES)
        ]

    def regenerate_restricted(
        self,
        context: PromptContext,
        *,
        candidate_index: int,
        generation_round: int,
        method: str = "gcro",
    ) -> Candidate:
        return self._generate_one(
            context,
            strategy="restricted_regeneration",
            candidate_index=candidate_index,
            prompt=self.prompts.build_restricted_regeneration(
                context, include_paths=self.regeneration_include_paths
            ),
            method=method,
            generation_round=generation_round,
            graph_content_present=True,
            path_content_present=self.regeneration_include_paths,
        )
