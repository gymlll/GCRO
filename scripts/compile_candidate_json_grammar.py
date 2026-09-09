"""Offline candidate-format compilation; never invoked by runtime model clients."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

from gcro.candidates.grammar import (
    CANDIDATE_FORMAT_PROTOCOL,
    COMPILER_VERSION,
    GRAMMAR_PROTOCOL,
    MAX_STRUCTURAL_WHITESPACE,
    candidate_output_schema,
    default_candidate_grammar_metadata_path,
)
from gcro.io import canonical_json, stable_hash, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_candidate_grammar_metadata_path().parent,
    )
    args = parser.parse_args()
    version = importlib.metadata.version("xgrammar")
    if version != COMPILER_VERSION:
        raise ValueError(f"Candidate grammar compilation requires xgrammar {COMPILER_VERSION}")
    import xgrammar

    schema = candidate_output_schema()
    schema_sha = stable_hash(schema)
    directory = args.output_dir.expanduser().resolve()
    prefix = f"candidate.{schema_sha}"
    for suffix in (".metadata.json", ".schema.json", ".ebnf"):
        path = directory / f"{prefix}{suffix}"
        if path.exists():
            raise FileExistsError(f"Refusing to replace frozen candidate grammar asset: {path}")
    grammar = str(
        xgrammar.Grammar.from_json_schema(
            schema,
            any_whitespace=True,
            max_whitespace_cnt=MAX_STRUCTURAL_WHITESPACE,
            strict_mode=True,
            any_order=False,
        )
    )
    grammar_bytes = grammar.encode("utf-8")
    metadata = {
        "protocol": GRAMMAR_PROTOCOL,
        "candidate_format_protocol": CANDIDATE_FORMAT_PROTOCOL,
        "schema_sha256": schema_sha,
        "schema_canonicalization": "gcro.io.canonical_json_utf8",
        "schema_file": f"{prefix}.schema.json",
        "grammar_file": f"{prefix}.ebnf",
        "grammar_sha256": hashlib.sha256(grammar_bytes).hexdigest(),
        "grammar_encoding": "utf-8",
        "schema_source": "gcro.candidates.grammar.candidate_output_schema",
        "compiler": {
            "package": "xgrammar",
            "version": version,
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "module_path": str(Path(xgrammar.__file__).resolve()),
        },
        "compile_parameters": {
            "any_whitespace": True,
            "max_whitespace_cnt": MAX_STRUCTURAL_WHITESPACE,
            "strict_mode": True,
            "any_order": False,
        },
        "preserved": [
            "free_answer_and_reasoning_strings",
            "free_document_reference_and_entity_string_arrays",
            "prompt_messages_output_budget_temperature_seed_and_repair_count",
            "existing_strict_eof_recovery_gate_and_parser",
        ],
        "modified": [
            "four_required_fields_in_answer_first_order",
            "no_additional_or_repeated_object_fields",
            "json_inter_element_whitespace_bound",
        ],
        "runtime_transport": "structured_outputs.grammar",
        "model_service_calls": 0,
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / metadata["grammar_file"]).write_bytes(grammar_bytes)
    (directory / metadata["schema_file"]).write_text(canonical_json(schema) + "\n")
    metadata_path = directory / f"{prefix}.metadata.json"
    write_json(metadata_path, metadata)
    print(json.dumps({"metadata": str(metadata_path), **metadata}, sort_keys=True))


if __name__ == "__main__":
    main()
