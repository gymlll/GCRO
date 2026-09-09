#!/usr/bin/env python3
"""Export one evaluator report to lossless JSON/CSV/LaTeX table files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gcro.reporting.tables import load_and_flatten, write_table_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kind",
        required=True,
        choices=(
            "qa",
            "cost",
            "candidate_diversity",
            "constraint",
            "reliability",
            "global_reliability",
            "statistics",
            "kg_quality",
            "scorer",
            "e2",
            "gate",
        ),
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    parser.add_argument("--columns", help="optional comma-separated column order/subset")
    args = parser.parse_args()
    columns = (
        [value.strip() for value in args.columns.split(",") if value.strip()]
        if args.columns
        else None
    )
    outputs = write_table_bundle(
        load_and_flatten(args.kind, args.input), args.output_stem, columns=columns
    )
    print(json.dumps(outputs, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
