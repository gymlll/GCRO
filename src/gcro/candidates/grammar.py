"""Frozen candidate serialization grammar; answer and evidence strings stay free."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..io import stable_hash

CANDIDATE_FORMAT_PROTOCOL = "candidate_four_fields_bounded_whitespace_v1"
GRAMMAR_PROTOCOL = "gcro-json-schema-ebnf-bounded-whitespace-v1"
COMPILER_VERSION = "0.2.3"
MAX_STRUCTURAL_WHITESPACE = 8


def candidate_output_schema() -> dict[str, Any]:
    """The existing four-field prompt contract, with no factual value restrictions.

    Field order puts the answer first. Empty/insufficient answers retain their
    existing parser semantics; string contents and list lengths are not bounded
    or enumerated from the question, graph, documents or gold annotations.
    """
    properties = {
        "answer": {"type": "string"},
        "reasoning": {"type": "string"},
        "cited_document_ids": {"type": "array", "items": {"type": "string"}},
        "supporting_entities": {"type": "array", "items": {"type": "string"}},
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def default_candidate_grammar_metadata_path() -> Path:
    directory = Path(__file__).resolve().parents[3] / "configs" / "grammars"
    return directory / f"candidate.{stable_hash(candidate_output_schema())}.metadata.json"


def load_candidate_grammar(metadata_path: str | Path | None = None) -> str:
    """Load verified EBNF bytes without importing a compiler or making service calls."""
    path = (
        Path(metadata_path).expanduser().resolve()
        if metadata_path is not None
        else default_candidate_grammar_metadata_path()
    )
    schema = candidate_output_schema()
    schema_sha = stable_hash(schema)
    prefix = f"candidate.{schema_sha}"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(metadata, dict)
        or metadata.get("protocol") != GRAMMAR_PROTOCOL
        or metadata.get("candidate_format_protocol") != CANDIDATE_FORMAT_PROTOCOL
        or metadata.get("schema_source") != "gcro.candidates.grammar.candidate_output_schema"
        or metadata.get("schema_canonicalization") != "gcro.io.canonical_json_utf8"
        or metadata.get("schema_sha256") != schema_sha
        or metadata.get("compile_parameters")
        != {
            "any_whitespace": True,
            "max_whitespace_cnt": MAX_STRUCTURAL_WHITESPACE,
            "strict_mode": True,
            "any_order": False,
        }
        or not isinstance(metadata.get("compiler"), dict)
        or metadata["compiler"].get("package") != "xgrammar"
        or metadata["compiler"].get("version") != COMPILER_VERSION
        or metadata.get("runtime_transport") != "structured_outputs.grammar"
        or metadata.get("grammar_encoding") != "utf-8"
        or metadata.get("schema_file") != f"{prefix}.schema.json"
        or metadata.get("grammar_file") != f"{prefix}.ebnf"
    ):
        raise ValueError("Frozen candidate grammar does not match its schema/protocol")
    schema_path = (path.parent / metadata["schema_file"]).resolve()
    grammar_path = (path.parent / metadata["grammar_file"]).resolve()
    if schema_path.parent != path.parent or grammar_path.parent != path.parent:
        raise ValueError("Frozen candidate grammar assets escape their directory")
    stored_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if stored_schema != schema or stable_hash(stored_schema) != schema_sha:
        raise ValueError("Frozen candidate grammar schema asset is stale or altered")
    grammar_bytes = grammar_path.read_bytes()
    if hashlib.sha256(grammar_bytes).hexdigest() != metadata.get("grammar_sha256"):
        raise ValueError("Frozen candidate grammar EBNF SHA256 mismatch")
    grammar = grammar_bytes.decode("utf-8")
    if not grammar.strip():
        raise ValueError("Frozen candidate grammar EBNF is empty")
    return grammar
