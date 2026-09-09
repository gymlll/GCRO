from __future__ import annotations

from copy import deepcopy

import pytest

from gcro.baselines.structured_output import baseline_request_format, parse_baseline_output
from scripts.build_experiment_report import baseline_outcomes

ARTIFACT = {"path": "/formal/results.jsonl", "sha256": "data", "manifest_sha256": "manifest"}


def _completion(index, *, kind="answer_reasoning", partial=False):
    if kind == "ranked_candidate_ids":
        raw = '{"ranked_candidate_ids":["a","b"]}'
    else:
        auxiliary = "thought" if kind == "answer_thought" else "reasoning"
        raw = '{"answer":"yes","' + auxiliary + '":"actual explanation'
        if not partial:
            raw += '"}'
    finish = "length" if partial else "stop"
    _, parsed = parse_baseline_output(raw, kind=kind, finish_reason=finish)
    _, formatting = baseline_request_format(kind)
    return {
        **parsed, **formatting, "candidate_id": f"c{index}",
        "raw_generation_attempts": [{
            "request_id": f"request-{kind}-{index}", "completion_index": 0,
            "raw_text": raw, "finish_reason": finish,
        }],
    }


def _result(method, *, partial_index=None):
    count = {"base_llm": 1, "self_consistency": 5, "tot_5_request": 9}[method]
    kind = "answer_thought" if method == "tot_5_request" else "answer_reasoning"
    generations = [_completion(i, kind=kind, partial=i == partial_index) for i in range(count)]
    votes = ([_completion(i, kind="ranked_candidate_ids") for i in range(2)]
             if method == "tot_5_request" else [])
    return {
        "question_id": "q1", "dataset": "hotpotqa", "model_id": "qwen2.5-7b-instruct",
        "retriever": "bm25", "method": method, "selection": "test", "replicate_id": "seed-42",
        "answer": "yes",
        "metadata": {"baseline_serialization": {
            "generation_records": generations, "vote_records": votes,
            "partial_generation_count": int(partial_index is not None),
        }},
        "candidates": [
            {"answer": "yes", "metadata": {"baseline_serialization": item}}
            for item in (generations[-6:] if method == "tot_5_request" else generations)
        ],
    }


def test_baseline_eof_uses_own_namespace_without_candidate_repair_requirement():
    result = _result("base_llm", partial_index=0)
    group = baseline_outcomes([result], ARTIFACT)["groups"][0]
    baseline = group["baseline_serialization"]
    assert baseline["denominator_generation_completions"] == 1
    assert baseline["generation_eof_recovery_count"] == 1
    assert baseline["generation_eof_recovery_rate"] == 1
    assert group["candidate_serialization"]["protocol_recorded_candidates"] == 0
    assert group["candidate_serialization"]["partial_serialization_count"] == 0


def test_tot_uses_nine_thoughts_and_two_votes_without_counting_six_final_copies():
    group = baseline_outcomes([_result("tot_5_request", partial_index=8)], ARTIFACT)["groups"][0]
    summary = group["baseline_serialization"]
    assert summary["denominator_generation_completions"] == 9
    assert summary["denominator_vote_completions"] == 2
    assert summary["generation_eof_recovery_count"] == 1
    assert summary["recorded_complete_generation_json_count"] == 8
    assert summary["recorded_complete_vote_json_count"] == 2
    assert summary["incomplete_thought_count"] == 1


def test_missing_and_unknown_metadata_are_explicit_and_do_not_become_zero_rate():
    result = _result("self_consistency")
    namespace = result["metadata"]["baseline_serialization"]
    namespace["generation_records"] = namespace["generation_records"][:4]
    namespace["generation_records"][0]["baseline_parse_protocol"] = "unrecognized-protocol"
    summary = baseline_outcomes([result], ARTIFACT)["groups"][0]["baseline_serialization"]
    assert summary["denominator_generation_completions"] == 4
    assert summary["missing_generation_records"] == 1
    assert summary["unknown_generation_protocol_records"] == 1
    assert summary["generation_eof_recovery_count"] is None
    assert summary["generation_eof_recovery_rate"] is None


def test_absent_namespace_is_reported_as_missing_evidence():
    result = _result("base_llm")
    result["metadata"] = {}
    summary = baseline_outcomes([result], ARTIFACT)["groups"][0]["baseline_serialization"]
    assert summary["denominator_generation_completions"] == 0
    assert summary["missing_generation_records"] == 1
    assert summary["generation_eof_recovery_count"] is None


@pytest.mark.parametrize("change", ["wrong_raw_sha", "false_eof", "duplicate"])
def test_invalid_baseline_eof_evidence_is_rejected(change):
    result = _result("self_consistency", partial_index=0)
    rows = result["metadata"]["baseline_serialization"]["generation_records"]
    if change == "wrong_raw_sha":
        rows[0]["raw_text_sha256"] = "changed"
    elif change == "false_eof":
        rows[0]["partial_serialization"] = False
    else:
        rows[1] = deepcopy(rows[0])
    with pytest.raises(ValueError):
        baseline_outcomes([result], ARTIFACT)
