#!/usr/bin/env python3
"""Materialize a published ID selection as an ordered prepared-example JSONL."""

from __future__ import annotations

import argparse
from pathlib import Path

from gcro.data.serialization import load_prepared_examples
from gcro.data.splits import load_id_selection
from gcro.io import file_sha256, write_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = load_id_selection(args.ids)
    examples = load_prepared_examples(args.prepared, selection.question_ids)
    if any(example.dataset != selection.dataset for example in examples):
        raise ValueError("Prepared dataset does not match ID selection")
    if any(example.split != selection.root_split for example in examples):
        raise ValueError("Prepared root split does not match ID selection")
    write_artifact(
        args.output,
        examples,
        stage="materialize_selection",
        config={
            "dataset": selection.dataset,
            "selection": selection.name,
            "parent": selection.parent,
            "root_split": selection.root_split,
        },
        input_hashes={
            "prepared": file_sha256(args.prepared),
            "ids": file_sha256(args.ids),
        },
        metadata={"ordered_exact_selection": True, "question_count": len(examples)},
    )


if __name__ == "__main__":
    main()
