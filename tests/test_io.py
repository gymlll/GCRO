from __future__ import annotations

from pathlib import Path

import pytest

from gcro.io import ensure_distinct_output_paths


def test_distinct_output_paths_reject_output_alias(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    with pytest.raises(ValueError, match="must be distinct"):
        ensure_distinct_output_paths((output, output), ())


def test_distinct_output_paths_reject_input_overwrite(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    with pytest.raises(ValueError, match="cannot overwrite"):
        ensure_distinct_output_paths((source,), (source,))


def test_distinct_output_paths_accept_disjoint_paths(tmp_path: Path) -> None:
    ensure_distinct_output_paths(
        (tmp_path / "report.json", tmp_path / "scores.jsonl"),
        (tmp_path / "examples.jsonl", tmp_path / "predictions.jsonl"),
    )
