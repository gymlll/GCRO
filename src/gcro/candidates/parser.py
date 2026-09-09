"""Strict candidate JSON parser with no answer-altering post-processing."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ..evaluation.qa import normalize_answer
from ..exceptions import StructuredOutputError
from ..models.structured import extract_json_object
from ..types import Candidate

CANDIDATE_PARSE_PROTOCOL = "candidate_eof_prefix_recovery_v1"
_CANDIDATE_FIELDS = ("answer", "reasoning", "cited_document_ids", "supporting_entities")


class _CandidateJSONPrefix:
    """Recognize the schema's complete tokens and an EOF-only unfinished suffix."""

    def __init__(self, text: str):
        self.text = text
        self.position = 0
        self.fields: dict[str, Any] = {}
        self.seen: set[str] = set()
        self.complete: set[str] = set()
        self.incomplete: set[str] = set()
        self.partial_lists: set[str] = set()
        self.incomplete_key = False
        self.incomplete_escape = False

    def _error(self, reason: str) -> None:
        raise StructuredOutputError(f"Candidate EOF recovery rejected: {reason}")

    def _space(self) -> None:
        while self.position < len(self.text) and self.text[self.position] in " \t\r\n":
            self.position += 1

    def _at_end(self) -> bool:
        self._space()
        return self.position == len(self.text)

    def _expect(self, character: str) -> None:
        if self.position >= len(self.text) or self.text[self.position] != character:
            self._error(f"expected {character!r} at position {self.position}")
        self.position += 1

    def _string(self) -> tuple[str, bool]:
        self.incomplete_escape = False
        start = self.position
        self._expect('"')

        def decoded(end: int, complete: bool) -> tuple[str, bool]:
            # Only close an internal parser representation. No semantic characters
            # are invented, and raw_text always remains the actual response.
            token = self.text[start:end] if complete else self.text[start:end] + '"'
            value = json.loads(token)
            if not complete and value and 0xD800 <= ord(value[-1]) <= 0xDBFF:
                self.incomplete_escape = True
                value = value[:-1]  # A dangling high surrogate is not a decoded character.
            try:
                value.encode("utf-8")
            except UnicodeEncodeError:
                self._error("unpaired Unicode surrogate")
            return value, complete

        while self.position < len(self.text):
            character = self.text[self.position]
            if character == '"':
                self.position += 1
                return decoded(self.position, True)
            if ord(character) < 0x20:
                self._error("unescaped control character in string")
            if character == "\\":
                escape_start = self.position
                self.position += 1
                if self.position == len(self.text):
                    self.incomplete_escape = True
                    return decoded(escape_start, False)
                escape = self.text[self.position]
                if escape == "u":
                    digits = self.text[self.position + 1:self.position + 5]
                    if any(digit not in "0123456789abcdefABCDEF" for digit in digits):
                        self._error("invalid Unicode escape")
                    if len(digits) < 4:
                        self.incomplete_escape = True
                        self.position = len(self.text)
                        return decoded(escape_start, False)
                    self.position += 5
                    continue
                if escape not in '"\\/bfnrt':
                    self._error("invalid string escape")
            self.position += 1
        return decoded(self.position, False)

    def _array(self, key: str) -> bool:
        self._expect("[")
        values: list[str] = []
        self.fields[key] = values
        if self._at_end():
            return False
        if self.text[self.position] == "]":
            self.position += 1
            return True
        while True:
            value, complete = self._string()
            if not complete:
                return False
            values.append(value)
            if self._at_end():
                return False
            if self.text[self.position] == "]":
                self.position += 1
                return True
            self._expect(",")
            if self._at_end():
                return False
            # A trailing comma followed by ']' is a syntax error, not EOF.

    def parse(self) -> dict[str, Any]:
        self._space()
        self._expect("{")
        while not self._at_end():
            key, complete = self._string()
            if not complete:
                if self.incomplete_escape:
                    self._error("unfinished escape in a field name")
                if not any(
                    name.startswith(key) for name in _CANDIDATE_FIELDS if name not in self.seen
                ):
                    self._error("unfinished field name cannot match an unused schema field")
                self.incomplete_key = True
                break
            if key not in _CANDIDATE_FIELDS or key in self.seen:
                self._error("unknown or duplicate field")
            self.seen.add(key)
            if self._at_end():
                self.incomplete.add(key)
                break
            self._expect(":")
            if self._at_end():
                self.incomplete.add(key)
                break
            if key in {"answer", "reasoning"}:
                value, complete = self._string()
                if complete or key == "reasoning":
                    self.fields[key] = value
            else:
                complete = self._array(key)
                if not complete:
                    self.partial_lists.add(key)
            if not complete:
                self.incomplete.add(key)
                break
            self.complete.add(key)
            if self._at_end():
                break
            if self.text[self.position] == "}":
                self._error("object already closed; recovery only accepts an EOF-truncated object")
            self._expect(",")
        if self.position != len(self.text):
            self._error("unconsumed non-EOF suffix")
        if "answer" not in self.complete or not self.fields["answer"].strip():
            self._error("no complete non-empty answer")
        return self.fields


def recover_truncated_candidate(text: str, **candidate_context: Any) -> Candidate:
    """Recover a final length-truncated response after the caller exhausted actual repairs.

    This function performs no retry/finish-reason inference. The generator owns
    those gates; offline replay must enforce the same gates before calling it.
    """
    prefix = _CandidateJSONPrefix(text)
    fields = prefix.parse()
    candidate = parse_candidate(json.dumps(fields, ensure_ascii=False), **candidate_context)
    candidate.raw_text = text
    candidate.metadata.update(
        partial_serialization=True,
        candidate_parse_protocol=CANDIDATE_PARSE_PROTOCOL,
        recovered_fields=[key for key in _CANDIDATE_FIELDS if key in fields],
        complete_fields=[key for key in _CANDIDATE_FIELDS if key in prefix.complete],
        incomplete_fields=[key for key in _CANDIDATE_FIELDS if key in prefix.incomplete],
        missing_fields=[key for key in _CANDIDATE_FIELDS if key not in prefix.seen],
        partial_list_fields=[key for key in _CANDIDATE_FIELDS if key in prefix.partial_lists],
        incomplete_field_name=prefix.incomplete_key,
        incomplete_reasoning="reasoning" in prefix.incomplete,
    )
    return candidate


def _string_list(value: Any, field: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise StructuredOutputError(f"candidate field {field!r} must be a string list")
    return [item.strip() for item in value if item.strip()]


def parse_candidate(
    text: str,
    *,
    question_id: str,
    candidate_index: int,
    strategy: str,
    generation_round: int,
    model_id: str,
    document_reference_map: Mapping[str, str] | None = None,
) -> Candidate:
    value = extract_json_object(text)
    answer = value.get("answer")
    reasoning = value.get("reasoning", "")
    if not isinstance(answer, str) or not answer.strip():
        raise StructuredOutputError("candidate answer must be a non-empty string")
    if not isinstance(reasoning, str):
        raise StructuredOutputError("candidate reasoning must be a string")
    answer = answer.strip()
    raw_citations = _string_list(value.get("cited_document_ids"), "cited_document_ids")
    references = dict(document_reference_map or {})
    return Candidate(
        question_id=question_id,
        candidate_index=candidate_index,
        strategy=strategy,
        answer=answer,
        normalized_answer=normalize_answer(answer),
        reasoning=reasoning.strip(),
        # Restore exact supplied references only. Unknown references remain visible
        # for downstream citation validation; no case-folding or heuristic guesses.
        cited_document_ids=[references.get(citation, citation) for citation in raw_citations],
        supporting_entities=_string_list(value.get("supporting_entities"), "supporting_entities"),
        raw_text=text,
        generation_round=generation_round,
        model_id=model_id,
        metadata={
            "candidate_parse_protocol": CANDIDATE_PARSE_PROTOCOL,
            "partial_serialization": False,
            "document_reference_map": references,
            "raw_cited_document_ids": raw_citations,
            "document_reference_protocol": "retrieval_rank_short_ids_v1",
        },
    )
