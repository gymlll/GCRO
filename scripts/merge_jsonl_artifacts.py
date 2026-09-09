#!/usr/bin/env python3
"""Merge completed JSONL artifacts with an explicit uniqueness key."""

from __future__ import annotations

import argparse
from pathlib import Path

from gcro.io import file_sha256, iter_jsonl, validate_artifact, write_artifact


def _nested(row: dict[str, object], dotted: str) -> object:
    value: object = row
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"Merge identity field {dotted!r} is missing")
        value = value[part]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument(
        "--identity-fields",
        required=True,
        help="comma-separated fields, e.g. dataset,model_id,retriever,question_id,candidate_index",
    )
    parser.add_argument("--stage", default="merge_jsonl_artifacts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fields = [field.strip() for field in args.identity_fields.split(",") if field.strip()]
    if not fields:
        raise ValueError("At least one identity field is required")
    resolved = [path.expanduser().resolve() for path in args.input]
    if len(resolved) != len(set(resolved)):
        raise ValueError("The same input artifact was supplied more than once")
    if args.output.expanduser().resolve() in set(resolved):
        raise ValueError("Merge output must not overwrite any source artifact")
    if args.stage == "merge_e2_candidate_analysis" and fields != [
        "dataset",
        "model_id",
        "retriever",
        "question_id",
        "candidate_index",
    ]:
        raise ValueError(
            "The E2 merge requires the frozen dataset/model/retriever/question/candidate identity"
        )

    rows: list[dict[str, object]] = []
    identities: set[tuple[str, ...]] = set()
    source_counts: dict[str, int] = {}
    source_stages: dict[str, str] = {}
    source_config_hashes: dict[str, str] = {}
    for path in resolved:
        source_manifest = validate_artifact(path)
        source_stages[str(path)] = source_manifest.stage
        source_config_hashes[str(path)] = source_manifest.config_hash
        count = 0
        for raw in iter_jsonl(path):
            row = dict(raw)
            identity = tuple(str(_nested(row, field)) for field in fields)
            if identity in identities:
                raise ValueError(f"Duplicate merged identity {identity} from {path}")
            identities.add(identity)
            rows.append(row)
            count += 1
        source_counts[str(path)] = count
    if not rows:
        raise ValueError("Cannot merge empty artifacts")
    if args.stage == "merge_e2_candidate_analysis":
        if len(resolved) != 2 or set(source_stages.values()) != {
            "build_candidate_analysis"
        }:
            raise ValueError(
                "E2 must merge exactly two build_candidate_analysis artifacts (BM25 and BGE)"
            )
    write_artifact(
        args.output,
        rows,
        stage=args.stage,
        config={"identity_fields": fields, "sources": [str(path) for path in resolved]},
        input_hashes={
            **{str(index): file_sha256(path) for index, path in enumerate(resolved)},
            **{
                f"{index}_manifest": file_sha256(
                    path.with_suffix(path.suffix + ".manifest.json")
                )
                for index, path in enumerate(resolved)
            },
        },
        metadata={
            "source_record_counts": source_counts,
            "source_stages": source_stages,
            "source_config_hashes": source_config_hashes,
            "identity_fields": fields,
        },
    )


if __name__ == "__main__":
    main()
