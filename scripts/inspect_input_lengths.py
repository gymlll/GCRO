"""Audit fixed BM25 input lengths without generating or scoring test answers."""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoTokenizer

from gcro.data import load_prepared_examples
from gcro.io import write_json_artifact
from gcro.retrieval import BM25Retriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        "/data/huggingface/hub/models--NousResearch--Meta-Llama-3-8B-Instruct/"
        "snapshots/53346005fb0ef11d3b6a83b12c895cca40156b6c",
        local_files_only=True,
    )
    retriever = BM25Retriever(top_k=5)
    groups = {}
    for path in sorted(args.data_root.glob("*/prepared/*.jsonl")):
        rows = []
        for example in load_prepared_examples(path):
            hits = retriever.retrieve(example)
            text = example.question + "\n" + "\n".join(hit.text for hit in hits)
            length = len(tokenizer.encode(text, add_special_tokens=False))
            rows.append({"question_id": example.question_id, "tokens": length})
        groups[str(path)] = {
            "count": len(rows),
            "maximum": max(row["tokens"] for row in rows),
            "above_6000": sum(row["tokens"] > 6000 for row in rows),
            "longest": sorted(rows, key=lambda row: row["tokens"], reverse=True)[:5],
        }
    write_json_artifact(
        args.output,
        groups,
        stage="inspect_input_lengths",
        config={"retriever": "bm25", "k": 5, "tokenizer": "llama3-8b"},
    )


if __name__ == "__main__":
    main()
