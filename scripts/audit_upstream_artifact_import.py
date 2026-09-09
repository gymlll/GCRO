#!/usr/bin/env python3
"""Publish unchanged upstream import evidence across candidate serialization changes."""

from __future__ import annotations

import argparse
from pathlib import Path
from uuid import uuid4

from snapshot_campaign_inputs import _code_inventory, _model_transport_environment

from gcro.io import stable_hash, write_json_artifact
from gcro.upstream_provenance import (
    UPSTREAM_PROTOCOL,
    UPSTREAM_STAGE,
    build_upstream_import,
    validate_upstream_import,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-snapshot", type=Path, required=True)
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output_manifest = args.output.with_suffix(args.output.suffix + ".manifest.json")
    if args.output.exists() or output_manifest.exists():
        raise FileExistsError("Refusing to overwrite an upstream import proof")
    proof = build_upstream_import(
        args.source_snapshot,
        args.source_archive,
        args.campaign_root,
        _code_inventory(Path(__file__).resolve().parents[1]),
        _model_transport_environment()["GCRO_MODEL_JOURNAL_ROOT"],
    )
    provisional = args.output.parent / f".unvalidated-upstream-{uuid4().hex}.json"
    write_json_artifact(
        provisional,
        proof,
        stage=UPSTREAM_STAGE,
        config={"protocol": UPSTREAM_PROTOCOL},
        input_hashes={
            "source_snapshot": proof["source_snapshot_sha256"],
            "source_archive": proof["source_archive_sha256"],
            "ancestor_import": proof["ancestor_import"]["sha256"],
            "artifact_inventory": proof["artifact_inventory_sha256"],
            "upstream_dependencies": proof["source_change_audit"]["dependency_inventory_sha256"],
            "target_code_inventory": stable_hash(proof["target_code_inventory"]),
        },
    )
    validate_upstream_import(provisional, require_exact_inventory=True)
    provisional.rename(args.output)
    provisional.with_suffix(provisional.suffix + ".manifest.json").rename(output_manifest)
    print({
        "status": "passed", "proof": str(args.output),
        "imported_files": len(proof["artifact_files"]),
        "upstream_dependencies": len(proof["source_change_audit"]["dependency_files"]),
        "candidate_artifacts_imported": False,
    })


if __name__ == "__main__":
    main()
