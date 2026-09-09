from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from gcro.kg.grammar import load_document_extraction_grammar

ASSETS = Path(__file__).resolve().parents[1] / "configs" / "grammars"
METADATA = ASSETS / (
    "kg_document.456b0d8f98cf2a331577942bbcaa2ecf03d8eec6f7f7c1a90d08b889ba980eda.metadata.json"
)


def test_frozen_document_grammar_matches_current_schema() -> None:
    grammar = load_document_extraction_grammar(METADATA)
    assert "root ::=" in grammar
    with pytest.raises(ValueError, match="current approved schema"):
        load_document_extraction_grammar(METADATA, max_triples=39)


@pytest.mark.parametrize("alteration", ["grammar", "schema", "whitespace", "path_escape"])
def test_loader_rejects_changed_or_misdirected_assets(tmp_path: Path, alteration: str) -> None:
    for path in ASSETS.iterdir():
        if path.is_file():
            shutil.copyfile(path, tmp_path / path.name)
    metadata_path = tmp_path / METADATA.name
    metadata = json.loads(metadata_path.read_text())
    if alteration == "grammar":
        grammar_path = tmp_path / metadata["grammar_file"]
        grammar_path.write_text(grammar_path.read_text() + "\n")
    elif alteration == "schema":
        schema_path = tmp_path / metadata["schema_file"]
        schema = json.loads(schema_path.read_text())
        schema["properties"]["triples"]["maxItems"] = 39
        schema_path.write_text(json.dumps(schema))
    elif alteration == "whitespace":
        metadata["compile_parameters"]["max_whitespace_cnt"] = 999
        metadata_path.write_text(json.dumps(metadata))
    else:
        metadata["grammar_file"] = "../outside.ebnf"
        metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        load_document_extraction_grammar(metadata_path)
