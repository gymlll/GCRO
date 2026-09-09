from __future__ import annotations

import pytest

from gcro.reporting.tables import flatten_report


def test_global_reliability_table_preserves_overall_and_subgroups() -> None:
    report = {
        "sample_size_total": 100,
        "overall": {
            "n_double_human_annotated": 100,
            "external_vs_human": {"accuracy": 0.84, "cohen_kappa": 0.61},
        },
        "subgroups": {
            "dataset:hotpotqa": {
                "n_double_human_annotated": 34,
                "external_vs_human": {"accuracy": 0.82},
            },
            "report_point:gcro_pre_filter": {
                "n_double_human_annotated": 50,
                "external_vs_human": {"accuracy": 0.86},
            },
        },
        "sampling_provenance": {"provenance_sha256": "abc"},
    }

    rows = flatten_report("global_reliability", report)

    assert [row["stratum"] for row in rows] == [
        "overall",
        "dataset:hotpotqa",
        "report_point:gcro_pre_filter",
    ]
    assert rows[0]["sample_size_total"] == 100
    assert rows[0]["external_vs_human.accuracy"] == 0.84
    assert rows[1]["n_double_human_annotated"] == 34
    assert '"provenance_sha256": "abc"' in str(rows[0]["sampling_provenance"])


def test_global_reliability_table_rejects_missing_sections() -> None:
    with pytest.raises(ValueError, match="Malformed global reliability"):
        flatten_report("global_reliability", {"overall": {}})
