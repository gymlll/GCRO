"""Pure-format baseline grammars and bounded, no-call EOF recovery."""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..exceptions import StructuredOutputError
from ..io import stable_hash
from ..models.structured import require_fields

BASELINE_FORMAT_PROTOCOL = "baseline_json_fields_bounded_whitespace_permutation_union_v1"
BASELINE_PARSE_PROTOCOL = "baseline_complete_answer_eof_prefix_v1"
BASELINE_VOTE_FORMAT_PROTOCOL = "baseline_vote_exact_id_permutation_bounded_whitespace_v1"
COMPILER_VERSION = "0.2.3"
COMPILE_PARAMETERS = {
    "any_whitespace": True,
    "max_whitespace_cnt": 8,
    "strict_mode": True,
    "any_order": False,
}
FIELD_ORDER_POLICY = "union_of_all_required_field_permutations_each_field_exactly_once"
BASELINE_SCHEMA_KINDS = ("answer_reasoning", "answer_thought", "ranked_candidate_ids")


def baseline_output_schema(kind: str) -> dict[str, Any]:
    if kind == "answer_reasoning":
        properties = {"answer": {"type": "string"}, "reasoning": {"type": "string"}}
    elif kind == "answer_thought":
        properties = {"answer": {"type": "string"}, "thought": {"type": "string"}}
    elif kind == "ranked_candidate_ids":
        properties = {"ranked_candidate_ids": {"type": "array", "items": {"type": "string"}}}
    else:
        raise ValueError(f"Unknown baseline serialization contract: {kind}")
    return {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }


def baseline_grammar_metadata_path(kind: str) -> Path:
    schema_sha = stable_hash(baseline_output_schema(kind))
    return Path(__file__).resolve().parents[3] / "configs" / "grammars" / (
        f"baseline_{kind}.{schema_sha}.metadata.json"
    )


def load_baseline_grammar(kind: str, metadata_path: str | Path | None = None) -> str:
    path = (
        Path(metadata_path).expanduser().resolve()
        if metadata_path is not None else baseline_grammar_metadata_path(kind)
    )
    schema = baseline_output_schema(kind)
    schema_sha = stable_hash(schema)
    prefix = f"baseline_{kind}.{schema_sha}"
    metadata = json.loads(path.read_text())
    if (
        metadata.get("protocol") != BASELINE_FORMAT_PROTOCOL
        or metadata.get("schema_kind") != kind
        or metadata.get("schema_source")
        != "gcro.baselines.structured_output.baseline_output_schema"
        or metadata.get("schema_canonicalization") != "gcro.io.canonical_json_utf8"
        or metadata.get("schema_sha256") != schema_sha
        or metadata.get("compile_parameters") != COMPILE_PARAMETERS
        or metadata.get("field_order_policy") != FIELD_ORDER_POLICY
        or metadata.get("compiler", {}).get("package") != "xgrammar"
        or metadata.get("compiler", {}).get("version") != COMPILER_VERSION
        or metadata.get("runtime_transport") != "structured_outputs.grammar"
        or metadata.get("schema_file") != f"{prefix}.schema.json"
        or metadata.get("grammar_file") != f"{prefix}.ebnf"
    ):
        raise ValueError("Frozen baseline grammar does not match its schema/protocol")
    schema_path = (path.parent / metadata["schema_file"]).resolve()
    grammar_path = (path.parent / metadata["grammar_file"]).resolve()
    if schema_path.parent != path.parent or grammar_path.parent != path.parent:
        raise ValueError("Frozen baseline grammar assets escape their directory")
    stored = json.loads(schema_path.read_text())
    if stored != schema or stable_hash(stored) != schema_sha:
        raise ValueError("Frozen baseline grammar schema is stale or altered")
    grammar_bytes = grammar_path.read_bytes()
    if hashlib.sha256(grammar_bytes).hexdigest() != metadata.get("grammar_sha256"):
        raise ValueError("Frozen baseline EBNF SHA256 mismatch")
    grammar = grammar_bytes.decode("utf-8")
    if not grammar.strip():
        raise ValueError("Frozen baseline EBNF is empty")
    return grammar


@lru_cache(maxsize=3)
def _frozen_format(kind: str) -> tuple[str, dict[str, str]]:
    grammar = load_baseline_grammar(kind)
    return grammar, {
        "baseline_format_protocol": BASELINE_FORMAT_PROTOCOL,
        "baseline_schema_kind": kind,
        "baseline_schema_sha256": stable_hash(baseline_output_schema(kind)),
        "baseline_grammar_sha256": hashlib.sha256(grammar.encode()).hexdigest(),
        "baseline_field_order": "any_order_preserves_reasoning_or_thought_before_answer",
    }


def baseline_request_format(kind: str) -> tuple[dict[str, Any], dict[str, str]]:
    grammar, metadata = _frozen_format(kind)
    return {
        "response_format": "grammar",
        "response_schema": baseline_output_schema(kind),
        "response_grammar": grammar,
    }, dict(metadata)


def baseline_vote_request_format(
    candidate_ids: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Encode every ranking permutation, without preferring a rank or adding a call.

    One grammar state represents the IDs still to emit. The frozen two-depth ToT
    has three and six candidates, requiring at most 63 nonempty subset states.
    Literal terminals contain canonical JSON strings, then EBNF string escaping;
    candidate text can never introduce a grammar production or JSON field.
    """
    if (
        not 1 <= len(candidate_ids) <= 6
        or any(not isinstance(value, str) or not value for value in candidate_ids)
        or len(set(candidate_ids)) != len(candidate_ids)
    ):
        raise ValueError("ToT vote grammar requires 1..6 distinct nonempty candidate IDs")
    identifiers = tuple(candidate_ids)
    count = len(identifiers)
    schema = baseline_output_schema("ranked_candidate_ids")
    schema["properties"]["ranked_candidate_ids"].update({
        "items": {"type": "string", "enum": list(identifiers)},
        "minItems": count, "maxItems": count, "uniqueItems": True,
    })
    full_mask = (1 << count) - 1
    key = json.dumps('"ranked_candidate_ids"')
    lines = [
        f'root ::= ws "{{" ws {key} ws ":" ws "[" ws '
        f'vote_ids_{full_mask} ws "]" ws "}}" ws',
        r'ws ::= [ \t\r\n]{0,8}',
    ]
    terminals = [json.dumps(json.dumps(value, ensure_ascii=True)) for value in identifiers]
    for mask in range(1, full_mask + 1):
        choices = []
        for index, terminal in enumerate(terminals):
            if mask & (1 << index):
                remaining = mask ^ (1 << index)
                choices.append(
                    terminal + (f' ws "," ws vote_ids_{remaining}' if remaining else "")
                )
        lines.append(f"vote_ids_{mask} ::= " + " | ".join(choices))
    grammar = "\n".join(lines) + "\n"
    metadata = {
        "baseline_format_protocol": BASELINE_FORMAT_PROTOCOL,
        "baseline_vote_format_protocol": BASELINE_VOTE_FORMAT_PROTOCOL,
        "baseline_schema_kind": "ranked_candidate_ids",
        "baseline_schema_sha256": stable_hash(schema),
        "baseline_grammar_sha256": hashlib.sha256(grammar.encode()).hexdigest(),
        "baseline_allowed_candidate_ids": list(identifiers),
        "baseline_vote_candidate_count": count,
        "baseline_vote_subset_state_count": full_mask,
        "baseline_field_order": "one_rank_field_all_candidate_id_permutations_allowed",
    }
    return {
        "response_format": "grammar", "response_schema": schema,
        "response_grammar": grammar,
    }, metadata


class _StringObjectPrefix:
    """Decode only visible complete scalars and the exact auxiliary string prefix."""

    def __init__(self, text: str, auxiliary: str):
        self.text, self.auxiliary, self.position = text, auxiliary, 0
        self.fields: dict[str, str] = {}
        self.seen: set[str] = set()
        self.complete: set[str] = set()
        self.incomplete: set[str] = set()
        self.incomplete_escape = False

    def error(self, reason: str) -> None:
        raise StructuredOutputError(f"Baseline EOF recovery rejected: {reason}")

    def end(self) -> bool:
        while self.position < len(self.text) and self.text[self.position] in " \t\r\n":
            self.position += 1
        return self.position == len(self.text)

    def expect(self, token: str) -> None:
        if self.position >= len(self.text) or self.text[self.position] != token:
            self.error(f"expected {token!r} at position {self.position}")
        self.position += 1

    def string(self) -> tuple[str, bool]:
        self.incomplete_escape = False
        start = self.position
        self.expect('"')

        def decode(end: int, complete: bool) -> tuple[str, bool]:
            token = self.text[start:end] + ("" if complete else '"')
            value = json.loads(token)
            if not complete and value and 0xD800 <= ord(value[-1]) <= 0xDBFF:
                value = value[:-1]
                self.incomplete_escape = True
            try:
                value.encode("utf-8")
            except UnicodeEncodeError:
                self.error("unpaired Unicode surrogate")
            return value, complete

        while self.position < len(self.text):
            character = self.text[self.position]
            if character == '"':
                self.position += 1
                return decode(self.position, True)
            if ord(character) < 0x20:
                self.error("unescaped control character")
            if character == "\\":
                escape_start = self.position
                self.position += 1
                if self.position == len(self.text):
                    self.incomplete_escape = True
                    return decode(escape_start, False)
                escape = self.text[self.position]
                if escape == "u":
                    digits = self.text[self.position + 1:self.position + 5]
                    if any(digit not in "0123456789abcdefABCDEF" for digit in digits):
                        self.error("invalid Unicode escape")
                    if len(digits) < 4:
                        self.incomplete_escape = True
                        self.position = len(self.text)
                        return decode(escape_start, False)
                    self.position += 5
                    continue
                if escape not in '"\\/bfnrt':
                    self.error("invalid string escape")
            self.position += 1
        return decode(self.position, False)

    def parse(self) -> dict[str, str]:
        self.end()
        self.expect("{")
        allowed = {"answer", self.auxiliary}
        while not self.end():
            key, closed = self.string()
            if not closed:
                # No partial field name can help meet both required fields.
                self.error("unfinished field name")
            if key not in allowed or key in self.seen:
                self.error("unknown or duplicate field")
            self.seen.add(key)
            if self.end():
                self.incomplete.add(key)
                break
            self.expect(":")
            if self.end():
                self.incomplete.add(key)
                break
            value, closed = self.string()
            if closed or key == self.auxiliary:
                self.fields[key] = value
            if not closed:
                self.incomplete.add(key)
                break
            self.complete.add(key)
            if self.end():
                break
            if self.text[self.position] == "}":
                self.error("object is closed; not an EOF-truncated response")
            self.expect(",")
            if self.end() and self.seen == allowed:
                self.error("trailing comma cannot precede another legal field")
        if self.position != len(self.text):
            self.error("unconsumed non-EOF suffix")
        if "answer" not in self.complete:
            self.error("answer was not completely emitted")
        if self.auxiliary not in self.fields:
            self.error(f"missing emitted {self.auxiliary}")
        return self.fields


def _complete_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, re.IGNORECASE | re.DOTALL)
    if fence:
        stripped = fence.group(1).strip()

    def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise StructuredOutputError("Baseline output contains a duplicate field")
            value[key] = item
        return value

    try:
        value = json.loads(stripped, object_pairs_hook=unique_keys)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError(f"Malformed baseline JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise StructuredOutputError("Baseline structured response must be a JSON object")
    return value


def parse_baseline_output(
    text: str, *, kind: str, finish_reason: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Keep complete-output parsing; recover only an actual length EOF, never ranks.

    Existing semantic checks (nonempty answer/final thought, empty intermediate
    answer, exact vote-ID permutation) remain with their original callers.
    """
    schema = baseline_output_schema(kind)
    required = {key: list if value["type"] == "array" else str
                for key, value in schema["properties"].items()}
    metadata: dict[str, Any] = {
        "baseline_parse_protocol": BASELINE_PARSE_PROTOCOL,
        "partial_serialization": False,
        "json_repair_calls": 0,
        "raw_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "finish_reason": finish_reason,
    }
    try:
        value = require_fields(_complete_object(text), required)
        metadata.update(
            complete_fields=sorted(required), recovered_fields=[],
            incomplete_fields=[], missing_fields=[],
            incomplete_reasoning=False, incomplete_thought=False, incomplete_escape=False,
        )
        return value, metadata
    except StructuredOutputError:
        if finish_reason != "length" or kind == "ranked_candidate_ids":
            raise
    auxiliary = "reasoning" if kind == "answer_reasoning" else "thought"
    prefix = _StringObjectPrefix(text, auxiliary)
    value = prefix.parse()
    metadata.update(
        partial_serialization=True,
        complete_fields=sorted(prefix.complete),
        recovered_fields=list(value),
        incomplete_fields=sorted(prefix.incomplete),
        missing_fields=sorted(set(required) - prefix.seen),
        incomplete_reasoning=auxiliary == "reasoning" and auxiliary in prefix.incomplete,
        incomplete_thought=auxiliary == "thought" and auxiliary in prefix.incomplete,
        incomplete_escape=prefix.incomplete_escape,
    )
    return value, metadata
