"""The sidecar repair preserves failed-head protection and published statistics."""

import pytest
import test_validation_import_launch as prior_launch_tests

from gcro.diversity_validation_provenance import DIVERSITY_VALIDATION_PROTOCOL
from scripts.build_experiment_report import build_report, render_markdown


@pytest.mark.parametrize(
    "mode",
    [
        "matching_failed_head", "wrong_failed_head", "wrong_source_snapshot",
        "restored_no_head", "restored_different_policy", "no_resume",
    ],
)
def test_diversity_import_retains_failed_head_and_policy_guards(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(prior_launch_tests, "VALIDATION_PROTOCOL", DIVERSITY_VALIDATION_PROTOCOL)
    prior_launch_tests.test_validation_import_requires_exact_failed_head_and_source_policy(
        tmp_path, monkeypatch, mode
    )


def test_diversity_import_report_keeps_completed_statistics_and_original_cost(tmp_path):
    report = build_report(tmp_path, [], [])
    report["compatible_artifact_import"] = {
        "protocol": DIVERSITY_VALIDATION_PROTOCOL,
        "validation_only_import": True,
        "diversity_validation_only_import": True,
        "candidate_artifacts_imported": True,
        "imported_file_count": 12,
        "source_snapshot_path": "/evidence/v8.json",
        "source_snapshot_sha256": "source-hash",
        "path": "/evidence/proof.json",
        "sha256": "proof-hash",
        "source_failed_state": {"path": "/evidence/failed.json", "sha256": "failed-hash"},
        "preserved_artifact_backup": {"path": "/archive/v8.tar.gz", "sha256": "backup-hash"},
        "ancestor_import_chain": [{"path": "/evidence/v7-v8.json", "sha256": "ancestor-hash"}],
    }
    markdown = render_markdown(report)
    assert "v8 已发布的 Gate2 配对统计和候选多样性" in markdown
    assert "candidates_manifest:0" in markdown
    assert "未导入旧调参权重、Gate 或下游结果" not in markdown
    assert "launch_v8 仅完成本地统计而无新增模型请求" in markdown
    assert "launch_v9" in markdown
    assert "统计、多样性子步骤的成功回执" in markdown
    assert "ancestor-hash" in markdown and "backup-hash" in markdown
