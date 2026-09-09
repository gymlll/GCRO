"""Offline compilation of the three existing prompt-baseline JSON contracts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from itertools import permutations
from pathlib import Path

from gcro.baselines.structured_output import (
    BASELINE_FORMAT_PROTOCOL,
    BASELINE_SCHEMA_KINDS,
    COMPILE_PARAMETERS,
    COMPILER_VERSION,
    FIELD_ORDER_POLICY,
    baseline_grammar_metadata_path,
    baseline_output_schema,
)
from gcro.io import canonical_json, stable_hash, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if importlib.metadata.version("xgrammar") != COMPILER_VERSION:
        raise ValueError(f"Baseline grammar compilation requires xgrammar {COMPILER_VERSION}")
    import xgrammar

    for kind in BASELINE_SCHEMA_KINDS:
        schema = baseline_output_schema(kind)
        schema_sha = stable_hash(schema)
        directory = args.output_dir or baseline_grammar_metadata_path(kind).parent
        prefix = f"baseline_{kind}.{schema_sha}"
        for suffix in (".metadata.json", ".schema.json", ".ebnf"):
            if (directory / f"{prefix}{suffix}").exists():
                raise FileExistsError(f"Refusing to replace frozen baseline grammar: {prefix}")
        # xgrammar 0.2.3 any_order=True permits repeated known keys. Enumerating
        # the (at most two) exact field orders permits either original reasoning
        # order while keeping every required field present exactly once.
        branches = []
        for order in permutations(schema["required"]):
            ordered_schema = {
                **schema,
                "properties": {key: schema["properties"][key] for key in order},
                "required": list(order),
            }
            branches.append(xgrammar.Grammar.from_json_schema(
                ordered_schema, **COMPILE_PARAMETERS,
            ))
        grammar = str(xgrammar.Grammar.union(*branches))
        data = grammar.encode()
        metadata = {
            "protocol": BASELINE_FORMAT_PROTOCOL,
            "schema_kind": kind,
            "schema_source": "gcro.baselines.structured_output.baseline_output_schema",
            "schema_canonicalization": "gcro.io.canonical_json_utf8",
            "schema_sha256": schema_sha,
            "schema_file": f"{prefix}.schema.json",
            "grammar_file": f"{prefix}.ebnf",
            "grammar_sha256": hashlib.sha256(data).hexdigest(),
            "compiler": {"package": "xgrammar", "version": COMPILER_VERSION,
                         "python_executable": sys.executable},
            "compile_parameters": COMPILE_PARAMETERS,
            "field_order_policy": FIELD_ORDER_POLICY,
            "runtime_transport": "structured_outputs.grammar",
            "field_order": "any_order_preserves_original_reasoning_and_thought_order",
            "model_service_calls": 0,
        }
        directory.mkdir(parents=True, exist_ok=True)
        (directory / metadata["grammar_file"]).write_bytes(data)
        (directory / metadata["schema_file"]).write_text(canonical_json(schema) + "\n")
        write_json(directory / f"{prefix}.metadata.json", metadata)
        print(json.dumps(metadata, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
