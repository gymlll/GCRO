from __future__ import annotations

import json
from pathlib import Path

from gcro.io import stable_hash, write_json
from scripts.replay_candidate_truncation import replay_model

COMPLETE = '{"answer":"Paris","reasoning":"In France","cited_document_ids":["D1"]}'


def _journal(tmp_path: Path, responses: list[tuple[str, str]]) -> Path:
    root = tmp_path / "smoke" / "model_run"
    source = tmp_path / "smoke" / "saved_inputs"
    write_json(
        source / "questions" / stable_hash("q")[:24] / "retrieval.json",
        [
            {
                "question_id": "q",
                "document_id": "q::1",
                "rank": 1,
            }
        ],
    )
    write_json(
        root / "input_manifest.json",
        {
            "model": "model",
            "source_root": str(source),
            "selected_question_ids": ["q"],
            "config": {"generation": {"max_json_repair_attempts": 1}},
        },
    )
    write_json(root / "summary.json", {"status": "finished"})
    for index, (content, finish) in enumerate(responses):
        request_id = "base" if index == 0 else f"base-repair-{index}"
        p = root / "model_requests" / "00" / f"call{index}.request.json"
        write_json(
            p,
            {
                "request_id": request_id,
                "question_id": "q",
                "model_id": "model",
                "attempt": 1,
                "metadata": {
                    "candidate_index": 0,
                    "generation_round": 0,
                    "method": "gcro",
                    "strategy": "evidence_first",
                    "stage": "candidate_generation" if index == 0 else "candidate_json_repair",
                },
            },
        )
        write_json(
            p.with_name(f"call{index}.completion.json"),
            {
                "http_status": 200,
                "usage": {"completion_tokens": 256},
                "response_body": json.dumps(
                    {"choices": [{"finish_reason": finish, "message": {"content": content}}]}
                ),
            },
        )
    return root


def test_replay_never_recovers_initial_length_without_actual_final_repair(tmp_path: Path) -> None:
    root = _journal(tmp_path, [('{"answer":"Paris","reasoning":"long', "length")])

    def forbidden(*args, **kwargs):
        raise AssertionError("Initial incomplete output must not trigger recovery")

    report = replay_model(root, tmp_path / "smoke" / "out", forbidden)
    assert report["partial_recovered_final_outputs"] == 0
    assert len(report["unrecoverable_final_outputs"]) == 1
    assert len(report["unobserved_initial_candidate_slots"]) == 9


def test_replay_counts_real_repair_and_checks_complete_field_identity(tmp_path: Path) -> None:
    root = _journal(
        tmp_path, [('{"answer":"Paris","reasoning":"long', "length"), (COMPLETE, "stop")]
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Complete repair must use the normal parser")

    report = replay_model(root, tmp_path / "smoke" / "out", forbidden)
    assert report["complete_field_changes"] == []
    assert report["unrecoverable_final_outputs"] == []
    assert len(report["initial_failures_resolved_by_actual_repair"]) == 1
    assert (
        report["initial_failures_resolved_by_actual_repair"][0]["initial_finish_reason"] == "length"
    )
