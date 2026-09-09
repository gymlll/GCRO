#!/usr/bin/env python3
"""Export tune questions for independent route-label annotation."""

from __future__ import annotations

import argparse
from pathlib import Path

from gcro.evaluation.routing import ROUTER_AUDIT_CONFIG, build_router_audit_rows
from gcro.io import file_sha256, iter_jsonl, write_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, action="append", required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    args = parser.parse_args()

    examples = [row for path in args.examples for row in iter_jsonl(path)]
    packet, key = build_router_audit_rows(examples)
    hashes = {f"examples_{index}": file_sha256(path) for index, path in enumerate(args.examples)}
    write_artifact(
        args.packet,
        packet,
        stage="export_router_audit_packet",
        config=ROUTER_AUDIT_CONFIG,
        input_hashes=hashes,
        metadata={"blinded": True, "double_annotation_required": True},
    )
    write_artifact(
        args.key,
        key,
        stage="export_router_audit_key",
        config=ROUTER_AUDIT_CONFIG,
        input_hashes=hashes,
        metadata={"sealed": True, "double_annotation_required": True},
    )


if __name__ == "__main__":
    main()
