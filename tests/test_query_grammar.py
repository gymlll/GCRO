from __future__ import annotations

import builtins
import json
import shutil
from pathlib import Path

import pytest

from gcro.io import stable_hash
from gcro.kg.extraction import query_analysis_schema
from gcro.kg.grammar import load_query_analysis_grammar, query_analysis_schema_variants

ASSETS = Path(__file__).resolve().parents[1] / "configs" / "grammars"


def test_all_four_current_schema_branches_have_distinct_frozen_grammars(monkeypatch):
    original_import = builtins.__import__

    def without_compiler(name, *args, **kwargs):
        if name == "xgrammar" or name.startswith("xgrammar."):
            raise AssertionError("Runtime loading must not import the compiler")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_compiler)
    variants = query_analysis_schema_variants()
    assert set(variants) == {"null", "entity", "yes_no", "entity_or_yes_no"}
    assert variants["null"]["properties"]["comparison"] == {"type": "null"}
    for variant in ("entity", "yes_no", "entity_or_yes_no"):
        values = variants[variant]["properties"]["comparison"]["anyOf"]
        expected = ["entity", "yes_no"] if variant == "entity_or_yes_no" else [variant]
        assert values[1]["properties"]["answer_form"]["enum"] == expected
    grammars = [load_query_analysis_grammar(ASSETS, schema) for schema in variants.values()]
    assert len(set(grammars)) == 4
    assert all("root ::=" in grammar for grammar in grammars)


def test_original_failure_question_keeps_its_current_null_policy():
    question = "Was Victoriana Mejía Marulanda or Fyodor Tuvin born first?"
    schema = query_analysis_schema(question)
    assert schema == query_analysis_schema_variants()["null"]
    assert "root ::=" in load_query_analysis_grammar(ASSETS, schema)


@pytest.mark.parametrize(
    "alteration", ["grammar", "schema", "whitespace", "path_escape", "compiler", "variant"],
)
def test_query_loader_rejects_changed_assets_and_protocol(tmp_path, alteration):
    schema = query_analysis_schema_variants()["null"]
    prefix = f"query_analysis.{stable_hash(schema)}"
    for source in ASSETS.glob(f"{prefix}.*"):
        shutil.copyfile(source, tmp_path / source.name)
    metadata_path = tmp_path / f"{prefix}.metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if alteration == "grammar":
        path = tmp_path / metadata["grammar_file"]
        path.write_text(path.read_text() + "\n")
    elif alteration == "schema":
        path = tmp_path / metadata["schema_file"]
        changed = json.loads(path.read_text())
        changed["additionalProperties"] = True
        path.write_text(json.dumps(changed))
    elif alteration == "whitespace":
        metadata["compile_parameters"]["max_whitespace_cnt"] = 9
    elif alteration == "path_escape":
        metadata["grammar_file"] = "../outside.ebnf"
    elif alteration == "compiler":
        metadata["compiler"]["version"] = "0.0.0"
    else:
        metadata["schema_parameters"]["variant"] = "entity"
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        load_query_analysis_grammar(tmp_path, schema)


def test_unknown_query_schema_and_missing_variant_fail_closed(tmp_path):
    schema = query_analysis_schema_variants()["null"]
    with pytest.raises(FileNotFoundError):
        load_query_analysis_grammar(tmp_path, schema)
    schema["properties"]["new_field"] = {"type": "string"}
    with pytest.raises(ValueError, match="Unknown query-analysis schema"):
        load_query_analysis_grammar(ASSETS, schema)
