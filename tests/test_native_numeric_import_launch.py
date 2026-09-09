"""Numeric field compatibility cannot bypass frozen state or conceal failed-attempt cost."""

import pytest
import test_validation_import_launch as prior_launch_tests

from scripts.build_experiment_report import build_report, render_markdown

NATIVE_NUMERIC_PROTOCOL = "gcro-native-numeric-short-answer-lexeme-import-v1"


@pytest.mark.parametrize("mode", [
    "matching_failed_head", "wrong_failed_head", "wrong_source_snapshot",
    "restored_no_head", "restored_different_policy", "no_resume",
])
def test_numeric_import_retains_failed_head_and_policy_guards(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(prior_launch_tests, "VALIDATION_PROTOCOL", NATIVE_NUMERIC_PROTOCOL)
    prior_launch_tests.test_validation_import_requires_exact_failed_head_and_source_policy(
        tmp_path, monkeypatch, mode
    )


def test_numeric_import_report_distinguishes_partial_checkpoints_and_unknown_old_cost(tmp_path):
    report = build_report(tmp_path, [], [])
    report["compatible_artifact_import"] = {
        "protocol": NATIVE_NUMERIC_PROTOCOL,
        "native_numeric_only_import": True,
        "candidate_artifacts_imported": True,
        "imported_file_count": 12,
        "source_snapshot_path": "/evidence/v9.json",
        "source_snapshot_sha256": "source-hash",
        "path": "/evidence/proof.json",
        "sha256": "proof-hash",
        "source_failed_state": {"path": "/evidence/failed.json", "sha256": "failed-hash"},
        "preserved_artifact_backup": {"path": "/archive/v9.tar.gz", "sha256": "backup-hash"},
        "ancestor_import_chain": [{"path": "/evidence/v8-v9.json", "sha256": "ancestor-hash"}],
    }
    markdown = render_markdown(report)
    assert '完整的 `{"answer":2011}`' in markdown
    assert "57 项完整任务" in markdown and "387 个 Qwen7 方法断点" in markdown
    assert "11 次旧尝试" in markdown and "无法恢复" in markdown
    assert "不能声称已精确统计所有物理尝试" in markdown
    assert "2011.0、1e3" in markdown and "原样保留" in markdown
    assert "未导入旧调参权重" not in markdown
    assert "ancestor-hash" in markdown and "backup-hash" in markdown
