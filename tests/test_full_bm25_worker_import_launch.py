"""A worker-dispatch repair retains exact failed-head guards and historical costs."""

import pytest
import test_validation_import_launch as prior_launch_tests

from scripts.build_experiment_report import build_report, render_markdown

FULL_BM25_WORKER_PROTOCOL = "gcro-full-bm25-worker-dispatch-only-import-v1"


@pytest.mark.parametrize("mode", [
    "matching_failed_head", "wrong_failed_head", "wrong_source_snapshot",
    "restored_no_head", "restored_different_policy", "no_resume",
])
def test_worker_dispatch_import_retains_failed_head_and_policy_guards(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(prior_launch_tests, "VALIDATION_PROTOCOL", FULL_BM25_WORKER_PROTOCOL)
    prior_launch_tests.test_validation_import_requires_exact_failed_head_and_source_policy(
        tmp_path, monkeypatch, mode
    )


def test_worker_dispatch_report_preserves_completed_gates_and_cost_boundaries(tmp_path):
    report = build_report(tmp_path, [], [])
    report["compatible_artifact_import"] = {
        "protocol": FULL_BM25_WORKER_PROTOCOL,
        "full_bm25_worker_only_import": True,
        "candidate_artifacts_imported": True,
        "imported_file_count": 57447,
        "source_snapshot_path": "/evidence/v10.json",
        "source_snapshot_sha256": "source-hash",
        "path": "/evidence/proof.json",
        "sha256": "proof-hash",
        "source_failed_state": {"path": "/evidence/failed.json", "sha256": "failed-hash"},
        "preserved_artifact_backup": {"path": "/archive/v10.tar.gz", "sha256": "backup-hash"},
        "ancestor_import_chain": [{"path": "/evidence/v9-v10.json", "sha256": "ancestor-hash"}],
    }
    markdown = render_markdown(report)
    assert "71 项完整任务" in markdown
    assert "BM25 worker 参数改为 1" in markdown
    assert "11 次未提交" in markdown and "无法恢复" in markdown
    assert "不能声称已精确统计所有物理尝试" in markdown
    assert "完整重跑 1000 题" in markdown and "只新增 700 题" in markdown
    assert "两条真实生成流" in markdown and "逻辑请求编号" in markdown
    assert "上界 0.003 未达预设正向门槛 0.005" in markdown
    assert "不能继续据此把已经完成的 v10 批次记为未完成" in markdown
    assert "未导入旧调参权重" not in markdown
    assert "ancestor-hash" in markdown and "backup-hash" in markdown
