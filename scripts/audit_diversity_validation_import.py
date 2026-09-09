#!/usr/bin/env python3
"""Publish preserved v8 outputs across the candidate-sidecar validator repair."""

from __future__ import annotations

import argparse
from pathlib import Path
from uuid import uuid4

from snapshot_campaign_inputs import _code_inventory, _model_transport_environment

from gcro.diversity_validation_provenance import (
    DIVERSITY_VALIDATION_PROTOCOL,
    DIVERSITY_VALIDATION_STAGE,
    build_diversity_validation_import,
    validate_diversity_validation_import,
)
from gcro.io import write_json_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source-snapshot",
        "source-archive",
        "campaign-root",
        "source-failed-state",
        "preserved-artifact-backup",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    sidecar = args.output.with_suffix(args.output.suffix + ".manifest.json")
    if args.output.exists() or sidecar.exists():
        raise FileExistsError("Refusing to overwrite a diversity validation import proof")
    proof = build_diversity_validation_import(
        args.source_snapshot,
        args.source_archive,
        args.campaign_root,
        _code_inventory(Path(__file__).resolve().parents[1]),
        _model_transport_environment()["GCRO_MODEL_JOURNAL_ROOT"],
        args.source_failed_state,
        args.preserved_artifact_backup,
    )
    provisional = args.output.parent / f".unvalidated-diversity-{uuid4().hex}.json"
    write_json_artifact(
        provisional,
        proof,
        stage=DIVERSITY_VALIDATION_STAGE,
        config={"protocol": DIVERSITY_VALIDATION_PROTOCOL},
        input_hashes={
            "source_snapshot": proof["source_snapshot_sha256"],
            "source_archive": proof["source_archive_sha256"],
            "source_failed_state": proof["source_failed_state"]["sha256"],
            "ancestor_import": proof["ancestor_import"]["sha256"],
            "artifact_inventory": proof["artifact_inventory_sha256"],
            "target_code_inventory": proof["target_code_inventory_sha256"],
        },
    )
    validate_diversity_validation_import(provisional, require_exact_inventory=True)
    provisional.rename(args.output)
    provisional.with_suffix(provisional.suffix + ".manifest.json").rename(sidecar)
    print(
        {
            "status": "passed",
            "proof": str(args.output),
            "imported_files": len(proof["artifact_files"]),
            "completed_stages": len(proof["completed_stage_audit"]),
            "diversity_validation_only_import": True,
            "records_regenerated": False,
        }
    )


if __name__ == "__main__":
    main()
