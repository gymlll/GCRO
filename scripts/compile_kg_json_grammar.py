"""Offline compilation of the unchanged KG schema with bounded JSON whitespace.

Runtime clients load the checked-in EBNF by canonical schema SHA256; this tool is
never invoked by a model request and performs no service calls.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

from gcro.io import canonical_json, stable_hash
from gcro.kg.extraction import document_extraction_schema

PROTOCOL = "gcro-json-schema-ebnf-bounded-whitespace-v1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-triples", type=int, default=40)
    parser.add_argument("--max-whitespace-count", type=int, default=8)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "grammars",
    )
    args = parser.parse_args()
    if args.max_triples < 1 or args.max_whitespace_count < 1:
        raise ValueError("Triple and whitespace limits must be positive")
    import xgrammar

    schema = document_extraction_schema(args.max_triples)
    schema_sha = stable_hash(schema)
    grammar = str(
        xgrammar.Grammar.from_json_schema(
            schema,
            any_whitespace=True,
            max_whitespace_cnt=args.max_whitespace_count,
        )
    )
    grammar_bytes = grammar.encode("utf-8")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"kg_document.{schema_sha}"
    grammar_path = output_dir / f"{prefix}.ebnf"
    schema_path = output_dir / f"{prefix}.schema.json"
    metadata_path = output_dir / f"{prefix}.metadata.json"
    for path in (grammar_path, schema_path, metadata_path):
        if path.exists():
            raise FileExistsError(f"Refusing to replace frozen grammar asset: {path}")
    metadata = {
        "protocol": PROTOCOL,
        "schema_sha256": schema_sha,
        "schema_canonicalization": "gcro.io.canonical_json_utf8",
        "schema_file": schema_path.name,
        "grammar_file": grammar_path.name,
        "grammar_sha256": hashlib.sha256(grammar_bytes).hexdigest(),
        "grammar_encoding": "utf-8",
        "schema_source": "gcro.kg.extraction.document_extraction_schema",
        "schema_parameters": {"max_triples": args.max_triples},
        "compiler": {
            "package": "xgrammar",
            "version": importlib.metadata.version("xgrammar"),
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "module_path": str(Path(xgrammar.__file__).resolve()),
        },
        "compile_parameters": {
            "any_whitespace": True,
            "max_whitespace_cnt": args.max_whitespace_count,
            "strict_mode": True,
            "any_order": False,
        },
        "preserved": [
            "schema_fields_types_and_required_properties",
            "schema_string_contents",
            "schema_array_constraints",
            "model_prompt_generation_budget_seed_temperature",
        ],
        "modified": ["json_inter_element_whitespace_bound"],
        "runtime_transport": "structured_outputs.grammar",
        "model_service_calls": 0,
    }
    grammar_path.write_bytes(grammar_bytes)
    schema_path.write_text(canonical_json(schema) + "\n", encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"metadata": str(metadata_path), **metadata}, sort_keys=True))


if __name__ == "__main__":
    main()
