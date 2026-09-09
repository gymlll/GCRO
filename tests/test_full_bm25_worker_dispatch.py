"""Exercise generated retrieval commands through the real CLI acceptance boundary."""

from __future__ import annotations

import sys

import pytest
import test_full_campaign_orchestrator as campaign_tests

import scripts.build_retrieval_cache as retrieval


@pytest.mark.parametrize("workers", [1, 9, 32])
@pytest.mark.parametrize("resume", [False, True])
def test_all_full_retrieval_commands_reach_the_real_cache_builder(
    monkeypatch, capsys, workers, resume
):
    campaign = campaign_tests._campaign(workers=workers, resume=resume)
    tasks = [task for task in campaign.tasks if task.category.startswith("retrieval_")]
    assert {task.category for task in tasks} == {"retrieval_bm25", "retrieval_bge_rerank"}
    calls = []

    def capture_builder(**kwargs):
        calls.append(kwargs)
        return {"offline_cli_acceptance_only": True}

    monkeypatch.setattr(retrieval, "build_one_cache", capture_builder)
    for task in tasks:
        before = len(calls)
        monkeypatch.setattr(sys, "argv", task.argv[1:])
        retrieval.main()
        assert len(calls) == before + 1
        call = calls[-1]
        expected_workers = 1 if call["retriever_name"] == "bm25" else workers
        assert call["workers"] == expected_workers
        assert call["dataset"] == task.context["dataset"]
        assert call["selection_name"] == task.context["selection"]
        assert call["retriever_name"] == task.context["retriever"]
        assert call["resume_checkpoints"] == (resume and call["retriever_name"] == "bge_rerank")
    capsys.readouterr()


def test_original_full_bm25_command_fails_before_any_cache_work(monkeypatch):
    campaign = campaign_tests._campaign(workers=32)
    task = next(task for task in campaign.tasks if task.category == "retrieval_bm25")
    argv = list(task.argv[1:])
    argv[argv.index("--workers") + 1] = "32"
    monkeypatch.setattr(sys, "argv", argv)

    def forbidden_builder(**kwargs):
        pytest.fail("The original BM25 CLI must reject unsupported workers before any work")

    monkeypatch.setattr(retrieval, "build_one_cache", forbidden_builder)
    with pytest.raises(ValueError, match="greater than one applies only to BGE"):
        retrieval.main()
