from __future__ import annotations

import builtins
import hashlib
import json
import os
import shutil
import subprocess

import pytest

from gcro.candidates import CandidateGenerator
from gcro.candidates.grammar import (
    CANDIDATE_FORMAT_PROTOCOL,
    candidate_output_schema,
    default_candidate_grammar_metadata_path,
    load_candidate_grammar,
)
from gcro.io import stable_hash
from gcro.models.base import GenerationResponse
from gcro.prompting import STRATEGIES, PromptBuilder, PromptContext
from gcro.types import KnowledgeGraphRecord, QueryGraphRecord


def _context():
    return PromptContext(
        "q",
        "Who wrote Lulu?",
        [],
        KnowledgeGraphRecord("q", "extractor", [], []),
        QueryGraphRecord("q", [], [], [], []),
    )


def _output():
    return {
        "answer": 'Lulu / D1 / 未列出的 "人物"',
        "reasoning": "An unrestricted explanation.",
        "cited_document_ids": ["D999", "not-a-listed-reference"],
        "supporting_entities": ["Unlisted full entity name", "Lulu", "D1"],
    }


def test_schema_has_only_existing_free_fields_and_answer_first():
    schema = candidate_output_schema()
    assert schema["required"] == [
        "answer",
        "reasoning",
        "cited_document_ids",
        "supporting_entities",
    ]
    assert list(schema["properties"]) == schema["required"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["answer"] == {"type": "string"}
    assert schema["properties"]["reasoning"] == {"type": "string"}
    for field in ("cited_document_ids", "supporting_entities"):
        assert schema["properties"][field] == {"type": "array", "items": {"type": "string"}}


def test_runtime_loader_is_independent_of_compiler_and_working_directory(tmp_path, monkeypatch):
    original_import = builtins.__import__

    def no_compiler(name, *args, **kwargs):
        if name == "xgrammar" or name.startswith("xgrammar."):
            raise AssertionError("Runtime must not import xgrammar")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_compiler)
    monkeypatch.chdir(tmp_path)
    assert "root ::=" in load_candidate_grammar()


@pytest.mark.parametrize("change", ["grammar", "schema", "whitespace", "compiler", "path"])
def test_loader_rejects_changed_or_misdirected_assets(tmp_path, change):
    original = default_candidate_grammar_metadata_path()
    metadata = json.loads(original.read_text())
    for name in (original.name, metadata["schema_file"], metadata["grammar_file"]):
        shutil.copyfile(original.parent / name, tmp_path / name)
    if change == "grammar":
        path = tmp_path / metadata["grammar_file"]
        path.write_text(path.read_text() + "\n")
    elif change == "schema":
        path = tmp_path / metadata["schema_file"]
        schema = json.loads(path.read_text())
        schema["properties"]["answer"]["enum"] = ["invented restriction"]
        path.write_text(json.dumps(schema))
    elif change == "whitespace":
        metadata["compile_parameters"]["max_whitespace_cnt"] = 9
    elif change == "compiler":
        metadata["compiler"]["version"] = "unfrozen"
    else:
        metadata["grammar_file"] = "../outside.ebnf"
    path = tmp_path / original.name
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        load_candidate_grammar(path)


@pytest.mark.parametrize("mode", ["graph", "graph_no_path", "no_graph", "regeneration"])
def test_every_mode_and_repair_share_grammar_preserving_parameters_and_prompts(mode):
    class Gateway:
        def __init__(self):
            self.requests = []

        def generate(self, request):
            self.requests.append(request)
            raw = '{"answer":"unfinished' if len(self.requests) == 1 else json.dumps(_output())
            return GenerationResponse(
                request.request_id,
                request.model_id,
                raw,
                10,
                12,
                0.2,
                "length" if len(self.requests) == 1 else "stop",
            )

    context, gateway = _context(), Gateway()
    generator = CandidateGenerator(gateway, model_id="test-model", temperature=0.7, seed=29)
    builder = PromptBuilder()
    if mode == "regeneration":
        candidates = [
            generator.regenerate_restricted(context, candidate_index=7, generation_round=1)
        ]
        expected_prompt = builder.build_restricted_regeneration(context)
    else:
        candidates = generator.generate_five(
            context,
            include_graph=mode != "no_graph",
            include_paths=mode != "graph_no_path",
            method="multi_prompt_no_graph" if mode == "no_graph" else "gcro",
        )
        expected_prompt = builder.build(
            STRATEGIES[0],
            context,
            include_graph=mode != "no_graph",
            include_paths=mode != "graph_no_path",
        )
    initial, repair = gateway.requests[:2]
    assert initial.messages[0].content == builder.system_message
    assert initial.messages[1].content == expected_prompt
    assert initial.temperature == 0.7 and repair.temperature == 0.0
    assert initial.seed == repair.seed == 29
    assert all(request.max_output_tokens == 256 for request in gateway.requests)
    assert len(gateway.requests) == (2 if mode == "regeneration" else 6)
    assert repair.metadata["stage"] == "candidate_json_repair"
    assert repair.messages[1].content == (
        f"Original task and evidence:\n{expected_prompt}\n\n"
        "Validation error: No JSON object found in model response\n\n"
        'Invalid output:\n{"answer":"unfinished'
    )
    assert "Compress reasoning to at most 20 English words" in repair.messages[0].content
    for request in gateway.requests:
        assert request.response_format == "grammar"
        assert request.response_schema == candidate_output_schema()
        assert request.response_grammar == load_candidate_grammar()
        assert request.metadata["candidate_schema_sha256"] == stable_hash(candidate_output_schema())
        assert (
            request.metadata["candidate_grammar_sha256"]
            == hashlib.sha256(
                request.response_grammar.encode(),
            ).hexdigest()
        )
        assert request.metadata["candidate_format_protocol"] == CANDIDATE_FORMAT_PROTOCOL
    assert all(candidate.answer == _output()["answer"] for candidate in candidates)
    assert candidates[0].cited_document_ids == _output()["cited_document_ids"]
    assert candidates[0].supporting_entities == _output()["supporting_entities"]
    assert all(
        candidate.metadata["candidate_format_protocol"] == CANDIDATE_FORMAT_PROTOCOL
        for candidate in candidates
    )


def test_ebnf_rejects_unknown_duplicate_fields_but_preserves_free_string_values(tmp_path):
    # Opt in explicitly to an independent compiler environment. The regular test
    # and inference environments do not need xgrammar installed/importable.
    python = os.environ.get("GCRO_XGRAMMAR_TEST_PYTHON")
    if not python:
        pytest.skip("Set GCRO_XGRAMMAR_TEST_PYTHON to an isolated xgrammar 0.2.3 interpreter")
    metadata_path = default_candidate_grammar_metadata_path()
    metadata = json.loads(metadata_path.read_text())
    grammar_path = metadata_path.parent / metadata["grammar_file"]
    free = _output()
    free["answer"] += " unrestricted" * 100
    free["reasoning"] = "inside" + " " * 32 + 'string with \\ and "quotes" and 人物'
    compact = json.dumps(free, ensure_ascii=False, separators=(",", ":"))
    cases = [
        {"name": "free_values_and_escapes", "text": compact, "accepted": True},
        {
            "name": "structural_eight_spaces",
            "text": compact.replace('{"answer"', '{        "answer"', 1),
            "accepted": True,
        },
        {
            "name": "structural_nine_spaces",
            "text": compact.replace('{"answer"', '{         "answer"', 1),
            "accepted": False,
        },
        {
            "name": "unknown_Lulu",
            "text": '{"answer":"a","reasoning":"r","Lulu":1929}',
            "accepted": False,
        },
        {
            "name": "unknown_D1",
            "text": '{"answer":"a","reasoning":"r","D1":1979}',
            "accepted": False,
        },
        {"name": "duplicate_answer", "text": '{"answer":"a","answer":"b"}', "accepted": False},
        {"name": "missing_required_fields", "text": '{"answer":"a"}', "accepted": False},
        {
            "name": "wrong_field_order",
            "text": (
                '{"reasoning":"r","answer":"a",'
                '"cited_document_ids":[],"supporting_entities":[]}'
            ),
            "accepted": False,
        },
    ]
    input_path = tmp_path / "cases.json"
    input_path.write_text(json.dumps(cases, ensure_ascii=False))
    script = r"""
import importlib.metadata, json, sys
from pathlib import Path
import xgrammar as xgr
assert importlib.metadata.version("xgrammar") == "0.2.3"
grammar = Path(sys.argv[1]).read_text()
info = xgr.TokenizerInfo([bytes([i]) for i in range(256)], vocab_type=xgr.VocabType.RAW)
compiled = xgr.GrammarCompiler(info).compile_grammar(grammar)
results = []
for case in json.loads(Path(sys.argv[2]).read_text()):
    matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
    accepted = matcher.accept_string(case["text"]) and matcher.is_completed()
    assert accepted == case["accepted"], (case["name"], accepted)
    results.append({"name": case["name"], "accepted": accepted})
print(json.dumps(results))
"""
    result = subprocess.run(
        [python, "-c", script, str(grammar_path), str(input_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert len(json.loads(result.stdout)) == len(cases)
