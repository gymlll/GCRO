#!/usr/bin/env python3
"""Publish an explicit artifact import proof after a narrow KG parser repair."""

from __future__ import annotations

import argparse
from pathlib import Path
from uuid import uuid4

from snapshot_campaign_inputs import _code_inventory, _model_transport_environment

from gcro.io import file_sha256, read_json, stable_hash, validate_artifact, write_json_artifact
from gcro.provenance import (
    IMPORT_PROTOCOL,
    IMPORT_STAGE,
    artifact_file_inventory,
    audit_source_change,
    scientific_input_identity,
    validate_compatible_import,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-snapshot", type=Path, required=True)
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--parser-equivalence", type=Path, required=True)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.output.exists()
        or args.output.with_suffix(args.output.suffix + ".manifest.json").exists()
    ):
        raise FileExistsError("Refusing to overwrite a compatible import proof")
    source = read_json(args.source_snapshot)
    validate_artifact(args.source_snapshot)
    validate_artifact(args.parser_equivalence)
    project = Path(__file__).resolve().parents[1]
    current = _code_inventory(project)
    inventory = artifact_file_inventory(args.campaign_root)
    replay = read_json(args.parser_equivalence)
    proof = {
        "protocol": IMPORT_PROTOCOL,
        "status": "passed",
        "campaign_root": str(args.campaign_root.resolve()),
        "source_snapshot_path": str(args.source_snapshot.resolve()),
        "source_snapshot_sha256": file_sha256(args.source_snapshot),
        "source_snapshot_manifest_sha256": file_sha256(
            args.source_snapshot.with_suffix(args.source_snapshot.suffix + ".manifest.json")
        ),
        "source_archive_path": str(args.source_archive.resolve()),
        "source_archive_sha256": file_sha256(args.source_archive),
        "target_code_inventory_sha256": stable_hash(current),
        "scientific_input_identity_sha256": stable_hash(scientific_input_identity(source)),
        "source_journal_environment": source["model_transport_environment"][
            "GCRO_MODEL_JOURNAL_ROOT"
        ],
        "target_journal_environment": _model_transport_environment()["GCRO_MODEL_JOURNAL_ROOT"],
        "source_change_audit": audit_source_change(source, current, project, args.source_archive),
        "parser_equivalence_path": str(args.parser_equivalence.resolve()),
        "parser_equivalence_sha256": file_sha256(args.parser_equivalence),
        "parser_equivalence_manifest_sha256": file_sha256(
            args.parser_equivalence.with_suffix(args.parser_equivalence.suffix + ".manifest.json")
        ),
        "artifact_files": inventory,
        "artifact_inventory_sha256": stable_hash(inventory),
        "coverage": {key: replay[key] for key in ("checkpoint_count", "attempt_count")},
        "interpretation": (
            "Previously committed artifacts retained with original raw responses and usage; "
            "not regenerated under the target freeze. Uncommitted in-flight responses are excluded."
        ),
        "representation_limitation": (
            "Source-supported punctuation-only entity names may be unrepresentable under the "
            "unchanged entity normalization; this is not a factual-error judgment."
        ),
    }
    provisional = args.output.parent / f".unvalidated-{uuid4().hex}.json"
    write_json_artifact(
        provisional,
        proof,
        stage=IMPORT_STAGE,
        config={"protocol": IMPORT_PROTOCOL},
        input_hashes={
            "source_snapshot": proof["source_snapshot_sha256"],
            "parser_equivalence": proof["parser_equivalence_sha256"],
            "artifact_inventory": proof["artifact_inventory_sha256"],
            "target_code_inventory": proof["target_code_inventory_sha256"],
        },
    )
    validate_compatible_import(provisional, require_exact_inventory=True)
    provisional.rename(args.output)
    provisional.with_suffix(provisional.suffix + ".manifest.json").rename(
        args.output.with_suffix(args.output.suffix + ".manifest.json")
    )
    print(
        {
            "status": "passed",
            "proof": str(args.output),
            "imported_files": len(inventory),
            **proof["coverage"],
        }
    )


if __name__ == "__main__":
    main()
