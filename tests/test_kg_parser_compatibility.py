from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from gcro.config import ExperimentConfig
from gcro.kg import DocumentGraphExtractor, GraphBuilder, QueryGraphBuilder
from gcro.models.base import GenerationResponse
from gcro.types import Document, QueryAnalysisRecord
from scripts.replay_kg_parser_compatibility import (
    _parser_remainder,
    compare_results,
    replay_record,
)

CODE = Path(__file__).resolve().parents[1]


def _fixture():
    config = ExperimentConfig.from_files(CODE / "configs/base.yaml")
    text = json.dumps(
        {
            "entities": [{"name": "Alpha", "type": "person", "aliases": []}],
            "triples": [],
        }
    )

    class Gateway:
        def generate(self, request):
            return GenerationResponse(
                request.request_id,
                request.model_id,
                text,
                15,
                10,
                0.25,
                "stop",
            )

    document = Document("q::0", "Alpha", "Alpha is a person.")
    extraction = DocumentGraphExtractor(
        Gateway(),
        model_id=config.require("kg.extractor_model"),
    ).extract("q", document)
    graph = GraphBuilder().build(
        "q",
        config.require("kg.extractor_model"),
        [extraction],
        {document.document_id: document.text},
    )
    graph.metadata.update(
        dataset="hotpotqa",
        split="tune",
        retriever="bm25",
        document_grammar_asset=config.require("kg.structured_output_grammar"),
        query_grammar_directory=config.require("kg.query_analysis_grammar_directory"),
    )
    analysis = QueryAnalysisRecord(
        "q",
        ["Alpha"],
        model_id=config.require("kg.extractor_model"),
        metadata={"original_query_provenance": "preserve verbatim"},
    )
    query = config.require("query_graph")
    query_graph = QueryGraphBuilder(
        **{
            key: query[key]
            for key in (
                "bfs_hops",
                "maximum_path_length",
                "maximum_paths",
                "seed_match_threshold",
            )
        }
    ).build(graph, analysis)
    record = {
        "question_id": "q",
        "analysis": asdict(analysis),
        "graph": asdict(graph),
        "query_graph": asdict(query_graph),
    }
    return config, {
        "scope": "hotpotqa/tune",
        "record": record,
        "documents": {
            "q::0": {
                "document_id": document.document_id,
                "title": document.title,
                "text": document.text,
            },
        },
    }


def test_replay_reconstructs_graph_and_preserves_original_query_metadata():
    config, item = _fixture()
    result = replay_record(item, config, CODE)
    assert not result["mismatches"]
    assert result["rebuilt_payload_sha256"] == result["original_payload_sha256"]
    assert compare_results(result, copy.deepcopy(result))["equivalent"]


@pytest.mark.parametrize("mutation", ["parsed_value", "error_message", "graph_payload"])
def test_comparison_rejects_any_semantic_error_message_or_graph_change(mutation):
    config, item = _fixture()
    old = replay_record(item, config, CODE)
    current = copy.deepcopy(old)
    if mutation == "parsed_value":
        current["attempts"][0]["outcome"]["parsed"]["entities"][0]["name"] = "Beta"
    elif mutation == "error_message":
        old["attempts"][0]["outcome"] = {
            "status": "structured_output_error",
            "error_type": "StructuredOutputError",
            "error": "old error message",
        }
        current["attempts"][0]["outcome"] = {
            **old["attempts"][0]["outcome"],
            "error": "changed error message",
        }
    else:
        current["rebuilt_payload_sha256"] = "changed"
    assert not compare_results(old, current)["equivalent"]


def test_replay_will_not_consume_unrecorded_response_or_hide_trace_changes():
    config, item = _fixture()
    item["record"]["graph"]["metadata"]["document_extractions"][0]["attempts"][0]["request_id"] = (
        "wrong"
    )
    result = replay_record(item, config, CODE)
    assert any(row["reason"] == "document_replay_exception" for row in result["mismatches"])


def test_worker_loads_parser_from_explicit_isolated_source(tmp_path):
    _, item = _fixture()
    source = tmp_path / "code"
    shutil.copytree(CODE / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(CODE / "configs", source / "configs")
    inputs, output = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    inputs.write_text(json.dumps(item) + "\n")
    subprocess.run(
        [
            sys.executable,
            str(CODE / "scripts/replay_kg_parser_compatibility.py"),
            "--worker",
            "--code-root",
            str(source),
            "--inputs",
            str(inputs),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    identity = json.loads(output.with_suffix(".identity.json").read_text())
    assert identity["parser_path"] == str(source / "src/gcro/kg/extraction.py")
    assert identity["model_service_calls"] == 0
    assert not json.loads(output.read_text())["mismatches"]


def test_source_scope_check_rejects_changes_outside_parser(tmp_path):
    old, current = tmp_path / "old.py", tmp_path / "current.py"
    old.write_text(
        "def parse_document_extraction(): return 1\ndef query_analysis_schema(): return 2\n"
    )
    current.write_text(
        "from ..text import normalize_entity\n"
        "def _entity_name(): return 3\n"
        "def parse_document_extraction(): return 4\n"
        "def query_analysis_schema(): return 2\n",
    )
    assert _parser_remainder(old) == _parser_remainder(current)
    current.write_text(current.read_text().replace("return 2", "return 5"))
    assert _parser_remainder(old) != _parser_remainder(current)
