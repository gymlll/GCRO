from __future__ import annotations

import json
import os
import shutil
import subprocess
from itertools import permutations
from pathlib import Path

import pytest

from gcro.baselines.structured_output import (
    BASELINE_SCHEMA_KINDS,
    COMPILE_PARAMETERS,
    baseline_grammar_metadata_path,
    baseline_output_schema,
    baseline_vote_request_format,
    load_baseline_grammar,
    parse_baseline_output,
)
from gcro.exceptions import StructuredOutputError


@pytest.mark.parametrize("kind", BASELINE_SCHEMA_KINDS)
def test_assets_are_bound_to_existing_free_field_contracts(kind: str, tmp_path: Path) -> None:
    schema = baseline_output_schema(kind)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    assert COMPILE_PARAMETERS["any_order"] is False  # union permits both exact orders
    assert all("enum" not in field for field in schema["properties"].values())
    path = baseline_grammar_metadata_path(kind)
    metadata = json.loads(path.read_text())
    for asset in (path.name, metadata["grammar_file"], metadata["schema_file"]):
        shutil.copyfile(path.parent / asset, tmp_path / asset)
    assert load_baseline_grammar(kind, tmp_path / path.name) == load_baseline_grammar(kind)
    grammar_path = tmp_path / metadata["grammar_file"]
    grammar_path.write_text(grammar_path.read_text() + "\n")
    with pytest.raises(ValueError, match="SHA256"):
        load_baseline_grammar(kind, tmp_path / path.name)


def test_loader_rejects_order_parameter_drift(tmp_path: Path) -> None:
    path = baseline_grammar_metadata_path("answer_thought")
    metadata = json.loads(path.read_text())
    metadata["compile_parameters"]["any_order"] = True
    target = tmp_path / path.name
    target.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="schema/protocol"):
        load_baseline_grammar("answer_thought", target)


@pytest.mark.parametrize("auxiliary", ["reasoning", "thought"])
def test_eof_keeps_complete_answer_and_exact_emitted_auxiliary_prefix(auxiliary: str) -> None:
    text = '{"answer":"A","' + auxiliary + '":"Lulu \\"quoted\\" \\u4e2d\\u12'
    value, metadata = parse_baseline_output(
        text, kind="answer_" + auxiliary, finish_reason="length",
    )
    assert value == {"answer": "A", auxiliary: 'Lulu "quoted" 中'}
    assert metadata["partial_serialization"] is True
    assert metadata["complete_fields"] == ["answer"]
    assert metadata["incomplete_fields"] == [auxiliary]
    assert metadata["incomplete_escape"] is True
    assert metadata["incomplete_" + auxiliary] is True
    assert metadata["json_repair_calls"] == 0


@pytest.mark.parametrize("auxiliary", ["reasoning", "thought"])
def test_thinking_first_and_answer_first_are_both_parsed_without_reordering(auxiliary: str) -> None:
    for value in ({auxiliary: "think first", "answer": "A"},
                  {"answer": "A", auxiliary: "think first"}):
        raw = json.dumps(value)
        complete, meta = parse_baseline_output(
            raw, kind="answer_" + auxiliary, finish_reason="stop",
        )
        assert complete == value and meta["partial_serialization"] is False
        recovered, meta = parse_baseline_output(
            raw[:-1], kind="answer_" + auxiliary, finish_reason="length",
        )
        assert recovered == value and meta["partial_serialization"] is True
        assert meta["incomplete_fields"] == []


@pytest.mark.parametrize("raw", [
    '{"reasoning":"too long',  # no answer, even though thought-first is allowed
    '{"answer":"not closed',
    '{"answer":"A","reasoning":',  # no actually emitted auxiliary string
    '{"answer":"A","Lulu":"1929',
    '{"answer":"A","answer":"A',
    '{"answer":"A","reasoning":"R","D1":"x',
    '{"answer":"A","reasoning":"R",',
    '{"answer":"A" "reasoning":"R',
    '{"answer":"A","reasoning":12',
    '{"answer":"A","reasoning":"bad\\q',
    '{"answer":"A","reasoning":"bad\\u12x',
    '{"answer":"A","reasoning":"bad\n',
    '{"answer":"A","reasoning":"\\udc00',
    '{"answer":"A","rea\\u12',
    '{"answer":"A","reasoning":"R"}{"answer":"B',
])
def test_eof_rejects_missing_answer_and_non_json_prefixes(raw: str) -> None:
    with pytest.raises(StructuredOutputError):
        parse_baseline_output(raw, kind="answer_reasoning", finish_reason="length")


@pytest.mark.parametrize("finish_reason", [None, "stop", "content_filter"])
def test_recovery_requires_actual_length_finish(finish_reason: str | None) -> None:
    with pytest.raises(StructuredOutputError):
        parse_baseline_output(
            '{"answer":"A","reasoning":"R',
            kind="answer_reasoning", finish_reason=finish_reason,
        )


def test_rank_never_recovers_or_synthesizes_ids() -> None:
    with pytest.raises(StructuredOutputError):
        parse_baseline_output(
            '{"ranked_candidate_ids":["d1","d2"',
            kind="ranked_candidate_ids", finish_reason="length",
        )


def test_frozen_grammars_accept_both_orders_and_only_restrict_serialization() -> None:
    python = os.environ.get("GCRO_XGRAMMAR_TEST_PYTHON")
    if not python:
        pytest.skip("Set GCRO_XGRAMMAR_TEST_PYTHON for independent frozen EBNF matcher")
    cases = []
    for auxiliary in ("reasoning", "thought"):
        kind = "answer_" + auxiliary
        for fields in ({"answer": "Free D1 Lulu 雨", auxiliary: 'quote " / ' + " " * 20},
                       {auxiliary: "before answer", "answer": ""}):
            cases.append((kind, json.dumps(fields, ensure_ascii=True), True))
        cases.extend([
            (kind, '{' + " " * 8 + '"answer":"A","' + auxiliary + '":"R"}', True),
            (kind, '{' + " " * 9 + '"answer":"A","' + auxiliary + '":"R"}', False),
            (kind, '{"answer":"A","' + auxiliary + '":"R","Lulu":"1929"}', False),
            (kind, '{"answer":"A","' + auxiliary + '":"R","D1":"X"}', False),
            (kind, '{"answer":"A","' + auxiliary + '":"R","answer":"B"}', False),
            (kind, '{"answer":"A"}', False),
        ])
    cases.extend([
        ("ranked_candidate_ids", '{"ranked_candidate_ids":["free D1","任意 ID"]}', True),
        ("ranked_candidate_ids", '{"ranked_candidate_ids":[1]}', False),
        ("ranked_candidate_ids", '{"ranked_candidate_ids":[],"Lulu":[]}', False),
    ])
    script = '''
import json, sys, xgrammar as xgr
payload = json.load(sys.stdin)
info = xgr.TokenizerInfo([bytes([i]) for i in range(256)], vocab_type=xgr.VocabType.RAW)
compiled = {kind: xgr.GrammarCompiler(info).compile_grammar(grammar)
            for kind, grammar in payload["grammars"].items()}
for kind, text, expected in payload["cases"]:
    matcher = xgr.GrammarMatcher(compiled[kind], terminate_without_stop_token=True)
    observed = matcher.accept_string(text) and matcher.is_completed()
    assert observed == expected, (kind, text, observed, expected)
print("matcher cases passed", len(payload["cases"]))
'''
    result = subprocess.run(
        [python, "-c", script], input=json.dumps({
            "grammars": {kind: load_baseline_grammar(kind) for kind in BASELINE_SCHEMA_KINDS},
            "cases": cases,
        }), text=True, capture_output=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_original_5ac4_failures_replay_without_calls() -> None:
    root = Path("/data/gaiyiming/gcro_tcss_revision_20260905/smoke/"
                "baseline_contract_5ac4e13f_launch_v5")
    if not root.is_dir():
        pytest.skip("Original local diagnostic journal is unavailable")
    response = json.loads((root / "llama3-8b-instruct/cot_rag/call_00.response.json").read_text())
    value, metadata = parse_baseline_output(
        response["text"], kind="answer_reasoning", finish_reason=response["finish_reason"],
    )
    assert value["answer"] == "Johann Gottlieb Fichte"
    assert metadata["partial_serialization"] is True
    for relative in ("qwen2.5-7b-instruct/naive_rag/call_00.response.json",
                     "llama3-8b-instruct/self_consistency/call_01.response.json"):
        response = json.loads((root / relative).read_text())
        with pytest.raises(StructuredOutputError):
            parse_baseline_output(
                response["text"], kind="answer_reasoning",
                finish_reason=response["finish_reason"],
            )
    response = json.loads((root / "qwen2.5-7b-instruct/tot_official_structure/"
                          "call_02.response.json").read_text())
    choice = response["completions"][2]
    assert choice["finish_reason"] == "stop"
    with pytest.raises(StructuredOutputError, match="missing field 'answer'"):
        parse_baseline_output(
            choice["text"], kind="answer_thought", finish_reason=choice["finish_reason"],
        )


@pytest.mark.parametrize("identifiers", [[], ["x", "x"], [""], [None], list("1234567")])
def test_vote_grammar_refuses_invalid_or_out_of_plan_id_sets(identifiers) -> None:
    with pytest.raises(ValueError, match="distinct nonempty"):
        baseline_vote_request_format(identifiers)


def test_dynamic_vote_grammar_accepts_all_permutations_and_no_missing_or_extra_ids() -> None:
    python = os.environ.get("GCRO_XGRAMMAR_TEST_PYTHON")
    if not python:
        pytest.skip("Set GCRO_XGRAMMAR_TEST_PYTHON for independent dynamic EBNF matcher")
    groups = []
    for identifiers in (
        [f"d1:root:c{i}" for i in range(3)],
        [f"d2:d1:root:c{i}:c{j}" for i in range(2) for j in range(3)],
        ['quote"slash\\', 'line\n雪', 'x"\nroot ::= "bad'],
    ):
        output, metadata = baseline_vote_request_format(identifiers)
        field = output["response_schema"]["properties"]["ranked_candidate_ids"]
        assert field["minItems"] == field["maxItems"] == len(identifiers)
        assert field["uniqueItems"] is True and field["items"]["enum"] == identifiers
        assert metadata["baseline_allowed_candidate_ids"] == identifiers
        assert metadata["baseline_vote_subset_state_count"] == 2 ** len(identifiers) - 1
        cases = [(json.dumps({"ranked_candidate_ids": order}), True)
                 for order in permutations(identifiers)]
        for invalid in (
            identifiers[:-1],  # actual original final-vote failure: one omitted ID
            identifiers + [identifiers[0]],
            identifiers[:-1] + [identifiers[0]],
            identifiers[:-1] + ["unknown"],
            [],
        ):
            cases.append((json.dumps({"ranked_candidate_ids": invalid}), False))
        correct = json.dumps({"ranked_candidate_ids": identifiers})
        cases.extend([
            ('{' + " " * 8 + correct[1:], True),
            ('{' + " " * 9 + correct[1:], False),
            (correct[:-1] + ',"Lulu":"1929"}', False),
            (correct[:-1] + ',"ranked_candidate_ids":[]}', False),
        ])
        groups.append({"grammar": output["response_grammar"], "cases": cases})
    script = '''
import json, sys, xgrammar as xgr
info = xgr.TokenizerInfo([bytes([i]) for i in range(256)], vocab_type=xgr.VocabType.RAW)
for group in json.load(sys.stdin):
    compiled = xgr.GrammarCompiler(info).compile_grammar(group["grammar"])
    for text, expected in group["cases"]:
        matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
        observed = matcher.accept_string(text) and matcher.is_completed()
        assert observed == expected, (text, expected, observed)
print("all 3! / 6! and adversarial rankings passed")
'''
    result = subprocess.run(
        [python, "-c", script], input=json.dumps(groups), text=True,
        capture_output=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
