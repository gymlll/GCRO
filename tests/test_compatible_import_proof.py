"""Exercise compatible-import gates with real artifacts, sidecars and source bytes."""

from __future__ import annotations

import io
import tarfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from gcro.exceptions import ArtifactError
from gcro.io import file_sha256, stable_hash, validate_artifact, write_json_artifact
from gcro.provenance import (
    IMPORT_PROTOCOL,
    IMPORT_STAGE,
    PARSER_PATH,
    REPLAY_STAGE,
    artifact_file_inventory,
    audit_source_change,
    scientific_input_identity,
    validate_compatible_import,
)


def _sidecar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def _publish_proof(case: SimpleNamespace) -> None:
    write_json_artifact(
        case.proof_path,
        case.proof,
        stage=IMPORT_STAGE,
        config={"protocol": IMPORT_PROTOCOL},
        input_hashes={
            "source_snapshot": case.proof["source_snapshot_sha256"],
            "parser_equivalence": case.proof["parser_equivalence_sha256"],
            "artifact_inventory": case.proof["artifact_inventory_sha256"],
            "target_code_inventory": case.proof["target_code_inventory_sha256"],
        },
    )
    validate_artifact(case.proof_path)
    case.target["compatible_artifact_import"] = {
        "path": str(case.proof_path),
        "sha256": file_sha256(case.proof_path),
        "manifest_sha256": file_sha256(_sidecar(case.proof_path)),
    }


def _publish_replay(case: SimpleNamespace) -> None:
    write_json_artifact(
        case.replay_path,
        case.replay,
        stage=REPLAY_STAGE,
        config={"fixture": "one committed checkpoint, one parser attempt"},
        input_hashes={
            "old_freeze": file_sha256(case.source_path),
            "old_source_archive": file_sha256(case.archive),
        },
    )
    validate_artifact(case.replay_path)
    case.proof.update(
        parser_equivalence_sha256=file_sha256(case.replay_path),
        parser_equivalence_manifest_sha256=file_sha256(_sidecar(case.replay_path)),
    )


@pytest.fixture
def import_case(tmp_path: Path) -> SimpleNamespace:
    root = tmp_path / "campaign"
    project = tmp_path / "project"
    old_parser = tmp_path / "old_extraction.py"
    old_text = (
        "def _string(value):\n    return value.strip()\n\n"
        "def parse_document_extraction(value):\n    return _string(value)\n"
    )
    new_text = (
        "from ..text import normalize_entity\n\n"
        "def _string(value):\n    return value.strip()\n\n"
        "def _entity_name(value):\n    name = _string(value)\n"
        "    if not normalize_entity(name):\n        raise ValueError('empty')\n"
        "    return name\n\n"
        "def parse_document_extraction(value):\n    return _entity_name(value)\n"
    )
    old_parser.write_text(old_text)
    new_parser = project / PARSER_PATH
    new_parser.parent.mkdir(parents=True)
    new_parser.write_text(new_text)
    archive = tmp_path / "old_sources.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        content = old_text.encode()
        member = tarfile.TarInfo(f"code/{PARSER_PATH}")
        member.size = len(content)
        handle.addfile(member, io.BytesIO(content))
    source_inventory = [{"path": PARSER_PATH, "sha256": file_sha256(old_parser)}]
    target_inventory = [{"path": PARSER_PATH, "sha256": file_sha256(new_parser)}]
    source = {
        "configuration": {"seed": 20260905, "max_output_tokens": 8192},
        "model_transport_environment": {
            "GCRO_MODEL_JOURNAL_ROOT": {
                "effective_value": str(tmp_path / "old_journal"),
                "is_set": True,
            },
            "GCRO_MODEL_TIMEOUT_SECONDS": {"effective_value": "600", "is_set": True},
        },
        "code_inventory": source_inventory,
        "code_inventory_sha256": stable_hash(source_inventory),
    }
    source_path = tmp_path / "old_freeze.json"
    write_json_artifact(source_path, source, stage="snapshot_campaign_inputs", config={})
    target = deepcopy(source)
    target["code_inventory"] = target_inventory
    target["code_inventory_sha256"] = stable_hash(target_inventory)
    target_journal = target["model_transport_environment"]["GCRO_MODEL_JOURNAL_ROOT"]
    target_journal["effective_value"] = str(tmp_path / "new_journal")

    artifact = root / "artifacts" / "graphs" / "checkpoint.json"
    write_json_artifact(artifact, {"question_id": "question-a"}, stage="extract_kg", config={})
    validate_artifact(artifact)
    inventory = artifact_file_inventory(root)
    audit = audit_source_change(source, target_inventory, project, archive)
    replay_script = tmp_path / "replay.py"
    replay_script.write_text("# Offline replay implementation fixture.\n")
    replay = {
        "status": "passed",
        "source_snapshot_sha256": file_sha256(source_path),
        "source_archive_sha256": file_sha256(archive),
        "old_parser_sha256": audit["old_parser_sha256"],
        "new_parser_sha256": audit["new_parser_sha256"],
        "checkpoint_count": 1,
        "attempt_count": 1,
        "changed_attempt_count": 0,
        "differences": [],
        "input_files": deepcopy(inventory),
        "replay_script_path": str(replay_script),
        "replay_script_sha256": file_sha256(replay_script),
    }
    replay_path = tmp_path / "parser_equivalence.json"
    proof = {
        "protocol": IMPORT_PROTOCOL,
        "status": "passed",
        "campaign_root": str(root),
        "source_snapshot_path": str(source_path),
        "source_snapshot_sha256": file_sha256(source_path),
        "source_snapshot_manifest_sha256": file_sha256(_sidecar(source_path)),
        "source_archive_path": str(archive),
        "source_archive_sha256": file_sha256(archive),
        "target_code_inventory_sha256": stable_hash(target_inventory),
        "scientific_input_identity_sha256": stable_hash(scientific_input_identity(source)),
        "source_journal_environment": source["model_transport_environment"][
            "GCRO_MODEL_JOURNAL_ROOT"
        ],
        "target_journal_environment": deepcopy(target_journal),
        "source_change_audit": audit,
        "parser_equivalence_path": str(replay_path),
        "artifact_files": inventory,
        "artifact_inventory_sha256": stable_hash(inventory),
        "coverage": {"checkpoint_count": 1, "attempt_count": 1},
    }
    case = SimpleNamespace(
        root=root,
        source=source,
        source_path=source_path,
        archive=archive,
        artifact=artifact,
        target=target,
        replay=replay,
        replay_path=replay_path,
        proof=proof,
        proof_path=tmp_path / "compatible_import.json",
    )
    _publish_replay(case)
    _publish_proof(case)
    return case


def test_valid_import_changes_only_journal_location_and_never_rewrites_files(import_case):
    case = import_case
    paths = [
        *[Path(row["path"]) for row in case.proof["artifact_files"]],
        case.source_path,
        _sidecar(case.source_path),
        case.archive,
        case.replay_path,
        _sidecar(case.replay_path),
        case.proof_path,
        _sidecar(case.proof_path),
    ]
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}
    assert scientific_input_identity(case.source) == scientific_input_identity(case.target)
    assert case.proof["source_journal_environment"] != case.proof["target_journal_environment"]
    assert validate_compatible_import(case.proof_path, case.target, True) == case.proof
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths} == before


def test_same_size_imported_byte_change_is_rejected(import_case):
    case = import_case
    before = case.artifact.read_bytes()
    changed = before.replace(b"question-a", b"question-b")
    assert changed != before and len(changed) == len(before)
    case.artifact.write_bytes(changed)
    with pytest.raises(ValueError, match="Imported artifact or replay input changed"):
        validate_compatible_import(case.proof_path, case.target)


def test_missing_imported_file_is_rejected_even_without_exact_inventory(import_case):
    case = import_case
    case.artifact.unlink()
    with pytest.raises(ValueError, match="Imported artifact or replay input changed"):
        validate_compatible_import(case.proof_path, case.target, False)


def test_new_artifacts_are_allowed_only_after_exact_import_validation(import_case):
    case = import_case
    assert validate_compatible_import(case.proof_path, case.target, True)["status"] == "passed"
    write_json_artifact(
        case.root / "results" / "later.json", {"new": True}, stage="later_stage", config={}
    )
    with pytest.raises(ValueError, match="not exactly the verified import inventory"):
        validate_compatible_import(case.proof_path, case.target, True)
    assert validate_compatible_import(case.proof_path, case.target, False)["status"] == "passed"


def test_changed_old_freeze_is_rejected_even_with_valid_replacement_sidecar(import_case):
    case = import_case
    case.source["configuration"]["seed"] += 1
    write_json_artifact(
        case.source_path, case.source, stage="snapshot_campaign_inputs", config={}
    )
    validate_artifact(case.source_path)
    with pytest.raises(ValueError, match="Source freeze/archive identity changed"):
        validate_compatible_import(case.proof_path, case.target)


def test_snapshot_proof_mount_digest_is_required(import_case):
    case = import_case
    case.target["compatible_artifact_import"]["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="attachment digest/path mismatch"):
        validate_compatible_import(case.proof_path, case.target)


def test_parser_audit_hash_must_match_equivalence_replay(import_case):
    case = import_case
    case.proof["source_change_audit"]["new_parser_sha256"] = "0" * 64
    _publish_proof(case)
    with pytest.raises(ValueError, match="Parser replay does not establish"):
        validate_compatible_import(case.proof_path, case.target)


def test_different_target_code_inventory_is_rejected(import_case):
    case = import_case
    case.target["code_inventory"][0]["sha256"] = "0" * 64
    case.target["code_inventory_sha256"] = stable_hash(case.target["code_inventory"])
    with pytest.raises(ValueError, match="different target source inventory"):
        validate_compatible_import(case.proof_path, case.target)


def test_timeout_change_is_not_treated_as_journal_relocation(import_case):
    case = import_case
    case.target["model_transport_environment"]["GCRO_MODEL_TIMEOUT_SECONDS"][
        "effective_value"
    ] = "900"
    with pytest.raises(ValueError, match="Scientific inputs changed"):
        validate_compatible_import(case.proof_path, case.target)


def test_scientific_configuration_change_is_rejected(import_case):
    case = import_case
    case.target["configuration"]["max_output_tokens"] = 16384
    with pytest.raises(ValueError, match="Scientific inputs changed"):
        validate_compatible_import(case.proof_path, case.target)


def test_nonequivalent_attempt_is_rejected_with_all_proof_digests_refreshed(import_case):
    case = import_case
    case.replay["changed_attempt_count"] = 1
    case.replay["differences"] = [{"request_id": "attempt-a", "error_message_changed": True}]
    _publish_replay(case)
    _publish_proof(case)
    with pytest.raises(ValueError, match="Parser replay does not establish"):
        validate_compatible_import(case.proof_path, case.target)


def test_replay_file_tampering_is_rejected_by_real_artifact_manifest(import_case):
    case = import_case
    case.replay_path.write_bytes(case.replay_path.read_bytes() + b" ")
    with pytest.raises(ArtifactError, match="Checksum mismatch"):
        validate_compatible_import(case.proof_path, case.target)
