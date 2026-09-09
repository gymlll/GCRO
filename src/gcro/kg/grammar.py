"""Load frozen schema grammars without a runtime compiler dependency."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..io import stable_hash

GRAMMAR_PROTOCOL = "gcro-json-schema-ebnf-bounded-whitespace-v1"
DOCUMENT_MAX_TRIPLES = 40
MAX_STRUCTURAL_WHITESPACE = 8
QUERY_COMPILER_VERSION = "0.2.3"


def query_analysis_schema_variants() -> dict[str, dict[str, Any]]:
    """Enumerate the four existing schema branches, without model prompting.

    These synthetic strings only select branches of the unchanged local schema
    function. They are never added to model messages or used for evaluation.
    """
    from .extraction import query_analysis_schema

    selectors = {
        "null": "What is Alpha's name?",
        "entity": "Who is older, Alpha or Beta?",
        "yes_no": "Is Alpha older than Beta?",
        "entity_or_yes_no": "Between Alpha and Beta, who is older?",
    }
    variants = {name: query_analysis_schema(text) for name, text in selectors.items()}
    if len({stable_hash(schema) for schema in variants.values()}) != 4:
        raise ValueError("Query analysis no longer has the four approved schema variants")
    return variants


def load_query_analysis_grammar(
    metadata_directory: str | Path, schema: dict[str, Any],
) -> str:
    """Select one approved query grammar by schema SHA, verifying both assets."""
    schema_sha = stable_hash(schema)
    variants = query_analysis_schema_variants()
    matching = [name for name, approved in variants.items() if approved == schema]
    if len(matching) != 1:
        raise ValueError("Unknown query-analysis schema; no approved frozen grammar")
    directory = Path(metadata_directory).expanduser().resolve()
    prefix = f"query_analysis.{schema_sha}"
    metadata_path = directory / f"{prefix}.metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        not isinstance(metadata, dict)
        or metadata.get("protocol") != GRAMMAR_PROTOCOL
        or metadata.get("schema_source") != "gcro.kg.extraction.query_analysis_schema"
        or metadata.get("schema_parameters") != {"variant": matching[0]}
        or metadata.get("schema_canonicalization") != "gcro.io.canonical_json_utf8"
        or metadata.get("schema_sha256") != schema_sha
        or metadata.get("compile_parameters") != {
            "any_whitespace": True,
            "max_whitespace_cnt": MAX_STRUCTURAL_WHITESPACE,
            "strict_mode": True,
            "any_order": False,
        }
        or not isinstance(metadata.get("compiler"), dict)
        or metadata["compiler"].get("package") != "xgrammar"
        or metadata["compiler"].get("version") != QUERY_COMPILER_VERSION
        or metadata.get("runtime_transport") != "structured_outputs.grammar"
        or metadata.get("grammar_encoding") != "utf-8"
        or metadata.get("schema_file") != f"{prefix}.schema.json"
        or metadata.get("grammar_file") != f"{prefix}.ebnf"
    ):
        raise ValueError("Frozen query grammar does not match the approved schema/protocol")
    schema_path = (directory / metadata["schema_file"]).resolve()
    grammar_path = (directory / metadata["grammar_file"]).resolve()
    if schema_path.parent != directory or grammar_path.parent != directory:
        raise ValueError("Frozen query grammar assets escape their directory")
    stored_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if stored_schema != schema or stable_hash(stored_schema) != schema_sha:
        raise ValueError("Frozen query grammar schema asset is stale or altered")
    grammar_bytes = grammar_path.read_bytes()
    if hashlib.sha256(grammar_bytes).hexdigest() != metadata.get("grammar_sha256"):
        raise ValueError("Frozen query grammar EBNF SHA256 mismatch")
    grammar = grammar_bytes.decode("utf-8")
    if not grammar.strip():
        raise ValueError("Frozen query grammar EBNF is empty")
    return grammar


def load_document_extraction_grammar(
    metadata_path: str | Path, *, max_triples: int = DOCUMENT_MAX_TRIPLES
) -> str:
    """Verify the current schema and both asset hashes, then return the EBNF text.

    This loader deliberately supports only the approved max-40 document schema
    with at most eight whitespace characters between JSON elements. Unknown or
    stale assets fail closed; no compilation, subprocess, or service call occurs.
    """
    from .extraction import document_extraction_schema

    path = Path(metadata_path).expanduser().resolve()
    metadata = json.loads(path.read_text(encoding="utf-8"))
    schema = document_extraction_schema(max_triples)
    schema_sha = stable_hash(schema)
    if (
        not isinstance(metadata, dict)
        or max_triples != DOCUMENT_MAX_TRIPLES
        or metadata.get("protocol") != GRAMMAR_PROTOCOL
        or metadata.get("schema_parameters") != {"max_triples": DOCUMENT_MAX_TRIPLES}
        or metadata.get("schema_canonicalization") != "gcro.io.canonical_json_utf8"
        or metadata.get("schema_sha256") != schema_sha
        or metadata.get("compile_parameters")
        != {
            "any_whitespace": True,
            "max_whitespace_cnt": MAX_STRUCTURAL_WHITESPACE,
            "strict_mode": True,
            "any_order": False,
        }
        or metadata.get("runtime_transport") != "structured_outputs.grammar"
        or metadata.get("grammar_encoding") != "utf-8"
    ):
        raise ValueError("Frozen KG grammar does not match the current approved schema/protocol")

    def asset_path(field: str) -> Path:
        name = metadata.get(field)
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError(f"KG grammar metadata.{field} must be a local asset filename")
        candidate = (path.parent / name).resolve()
        if candidate.parent != path.parent:
            raise ValueError(f"KG grammar metadata.{field} escapes its asset directory")
        return candidate

    stored_schema = json.loads(asset_path("schema_file").read_text(encoding="utf-8"))
    if stable_hash(stored_schema) != schema_sha or stored_schema != schema:
        raise ValueError("Frozen KG grammar schema asset is stale or altered")
    grammar_bytes = asset_path("grammar_file").read_bytes()
    if hashlib.sha256(grammar_bytes).hexdigest() != metadata.get("grammar_sha256"):
        raise ValueError("Frozen KG grammar EBNF SHA256 mismatch")
    grammar = grammar_bytes.decode("utf-8")
    if not grammar.strip():
        raise ValueError("Frozen KG grammar EBNF is empty")
    return grammar
