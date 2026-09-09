"""Offline compilation of the four unchanged query schemas with bounded whitespace.

No model requests are sent. Runtime loading verifies checked-in assets and
does not import xgrammar or invoke this compiler.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

from gcro.io import canonical_json, stable_hash, write_json
from gcro.kg.grammar import (
    GRAMMAR_PROTOCOL,
    MAX_STRUCTURAL_WHITESPACE,
    QUERY_COMPILER_VERSION,
    query_analysis_schema_variants,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "grammars",
    )
    args = parser.parse_args()
    version = importlib.metadata.version("xgrammar")
    if version != QUERY_COMPILER_VERSION:
        raise ValueError(f"Query grammar compilation requires xgrammar {QUERY_COMPILER_VERSION}")
    import xgrammar

    directory = args.output_dir.expanduser().resolve()
    variants = query_analysis_schema_variants()
    for schema in variants.values():
        prefix = f"query_analysis.{stable_hash(schema)}"
        for suffix in (".metadata.json", ".schema.json", ".ebnf"):
            path = directory / f"{prefix}{suffix}"
            if path.exists():
                raise FileExistsError(f"Refusing to replace frozen query grammar asset: {path}")
    directory.mkdir(parents=True, exist_ok=True)
    summaries = []
    for variant, schema in variants.items():
        schema_sha = stable_hash(schema)
        prefix = f"query_analysis.{schema_sha}"
        grammar = str(xgrammar.Grammar.from_json_schema(
            schema, any_whitespace=True, max_whitespace_cnt=MAX_STRUCTURAL_WHITESPACE,
            strict_mode=True, any_order=False,
        ))
        grammar_bytes = grammar.encode("utf-8")
        metadata = {
            "protocol": GRAMMAR_PROTOCOL,
            "schema_sha256": schema_sha,
            "schema_canonicalization": "gcro.io.canonical_json_utf8",
            "schema_file": f"{prefix}.schema.json",
            "grammar_file": f"{prefix}.ebnf",
            "grammar_sha256": hashlib.sha256(grammar_bytes).hexdigest(),
            "grammar_encoding": "utf-8",
            "schema_source": "gcro.kg.extraction.query_analysis_schema",
            "schema_parameters": {"variant": variant},
            "compiler": {
                "package": "xgrammar", "version": version,
                "python_executable": sys.executable,
                "python_version": sys.version.split()[0],
                "module_path": str(Path(xgrammar.__file__).resolve()),
            },
            "compile_parameters": {
                "any_whitespace": True, "max_whitespace_cnt": MAX_STRUCTURAL_WHITESPACE,
                "strict_mode": True, "any_order": False,
            },
            "preserved": [
                "question_only_router_policy_and_schema_variants",
                "schema_fields_types_enums_and_required_properties",
                "schema_string_contents",
                "model_prompt_max_output_tokens_512_seed_temperature",
            ],
            "modified": ["json_inter_element_whitespace_bound"],
            "runtime_transport": "structured_outputs.grammar",
            "model_service_calls": 0,
        }
        (directory / metadata["grammar_file"]).write_bytes(grammar_bytes)
        (directory / metadata["schema_file"]).write_text(
            canonical_json(schema) + "\n", encoding="utf-8",
        )
        metadata_path = directory / f"{prefix}.metadata.json"
        write_json(metadata_path, metadata)
        summaries.append({
            "variant": variant, "metadata": str(metadata_path),
            "schema_sha256": schema_sha, "grammar_sha256": metadata["grammar_sha256"],
        })
    print(json.dumps({"compiled": summaries, "model_service_calls": 0}, sort_keys=True))


if __name__ == "__main__":
    main()
