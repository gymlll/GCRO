"""Explicit, byte-verified import of unaffected artifacts across a parser fix.

This is a narrow migration protocol, not permission to resume with changed
scientific inputs. Previously completed model outputs must have identical old
and new parsing outcomes, including validation errors used in repair prompts.
"""

from __future__ import annotations

import ast
import difflib
import tarfile
from pathlib import Path
from typing import Any

from .io import file_sha256, read_json, stable_hash, validate_artifact

IMPORT_PROTOCOL = "gcro-normalized-entity-parser-compatible-import-v1"
IMPORT_STAGE = "audit_compatible_artifact_import"
REPLAY_STAGE = "kg_parser_compatibility_replay"
PARSER_PATH = "src/gcro/kg/extraction.py"
PLUMBING_FILES = {
    "src/gcro/provenance.py",
    "scripts/audit_compatible_artifact_import.py",
    "scripts/replay_kg_parser_compatibility.py",
    "scripts/snapshot_campaign_inputs.py",
    "scripts/verify_campaign_input_freeze.py",
    "scripts/run_complete_campaign.py",
    "scripts/build_experiment_report.py",
}
DOCUMENTATION_FILES = {
    "docs/TAKEOVER_DECISIONS.md",
    "docs/DESIGN_DECISIONS.md",
    "docs/RUN_ORDER.md",
    "docs/COMPATIBLE_ARTIFACT_IMPORT.md",
}


def compatible_import_inventory_roots(root: Path) -> tuple[Path, ...]:
    return tuple(root / name for name in ("artifacts", "runs", "results", "audits"))


def artifact_file_inventory(root: Path) -> list[dict[str, Any]]:
    records = []
    for directory in compatible_import_inventory_roots(root.resolve()):
        for path in sorted(directory.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Compatible import cannot follow artifact symlinks: {path}")
            if path.is_file():
                records.append(
                    {
                        "path": str(path.resolve()),
                        "size_bytes": path.stat().st_size,
                        "sha256": file_sha256(path),
                    }
                )
    return sorted(records, key=lambda row: row["path"])


def scientific_input_identity(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Exclude only source inventory, provenance attachment and HTTP journal location."""
    identity = {
        key: value
        for key, value in snapshot.items()
        if key not in {"code_inventory", "code_inventory_sha256", "compatible_artifact_import"}
    }
    transport = dict(identity["model_transport_environment"])
    journal = transport.pop("GCRO_MODEL_JOURNAL_ROOT", None)
    if journal is None:
        raise ValueError("Source freeze does not record the HTTP journal environment")
    identity["model_transport_environment"] = transport
    return identity


def _source_from_archive(archive: Path, name: str) -> str:
    with tarfile.open(archive, "r:gz") as handle:
        member = handle.getmember(f"code/{name}")
        if not member.isfile():
            raise ValueError("Archived scientific source must be a regular file")
        stream = handle.extractfile(member)
        if stream is None:
            raise ValueError("Missing archived scientific source")
        return stream.read().decode("utf-8")


def audit_source_change(
    source_snapshot: dict[str, Any],
    current_inventory: list[dict[str, Any]],
    project_root: Path,
    source_archive: Path,
) -> dict[str, Any]:
    before = {row["path"]: row["sha256"] for row in source_snapshot["code_inventory"]}
    after = {row["path"]: row["sha256"] for row in current_inventory}
    changed = sorted(
        name for name in before.keys() | after.keys() if before.get(name) != after.get(name)
    )
    if PARSER_PATH not in changed:
        raise ValueError("This import protocol requires the normalized-entity parser fix")
    for name in changed:
        test_file = name.startswith("tests/") and Path(name).suffix in {".py", ".json"}
        if (
            name != PARSER_PATH
            and name not in PLUMBING_FILES | DOCUMENTATION_FILES
            and not test_file
        ):
            raise ValueError(f"Source change is outside the narrow import protocol: {name}")
        if name in before and name not in after:
            raise ValueError(f"Compatible import does not permit deleting source files: {name}")
    old_text = _source_from_archive(source_archive, PARSER_PATH)
    from hashlib import sha256

    if sha256(old_text.encode()).hexdigest() != before[PARSER_PATH]:
        raise ValueError("Archived parser does not match the source freeze")
    new_text = (project_root / PARSER_PATH).read_text(encoding="utf-8")
    old_nodes = ast.parse(old_text).body
    new_nodes = ast.parse(new_text).body

    def definitions(nodes: list[ast.stmt]) -> dict[str, str]:
        return {
            node.name: ast.dump(node, include_attributes=False)
            for node in nodes
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        }

    old_defs, new_defs = definitions(old_nodes), definitions(new_nodes)
    if set(old_defs) - set(new_defs) or set(new_defs) - set(old_defs) != {"_entity_name"}:
        raise ValueError("Parser fix added or removed an unexpected scientific definition")
    changed_definitions = [name for name in old_defs if old_defs[name] != new_defs[name]]
    if changed_definitions != ["parse_document_extraction"]:
        raise ValueError(f"Scientific request/schema logic changed: {changed_definitions}")

    def other_nodes(nodes: list[ast.stmt], *, current: bool) -> list[str]:
        result = []
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                continue
            if (
                current
                and isinstance(node, ast.ImportFrom)
                and node.level == 2
                and node.module == "text"
            ):
                if [(alias.name, alias.asname) for alias in node.names] == [
                    ("normalize_entity", None)
                ]:
                    continue
            result.append(ast.dump(node, include_attributes=False))
        return result

    if other_nodes(old_nodes, current=False) != other_nodes(new_nodes, current=True):
        raise ValueError("Parser constants or unrelated imports changed")
    return {
        "changed_files": changed,
        "changed_scientific_definitions": changed_definitions,
        "added_scientific_definitions": ["_entity_name"],
        "old_parser_sha256": before[PARSER_PATH],
        "new_parser_sha256": after[PARSER_PATH],
        "parser_diff": "".join(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile="source_freeze/extraction.py",
                tofile="target_freeze/extraction.py",
            )
        ),
    }


def _verify_file(row: dict[str, Any]) -> Path:
    path = Path(str(row["path"])).expanduser().resolve()
    if (
        not path.is_file()
        or path.stat().st_size != row["size_bytes"]
        or file_sha256(path) != row["sha256"]
    ):
        raise ValueError(f"Imported artifact or replay input changed: {path}")
    return path


def validate_compatible_import(
    proof_path: str | Path,
    snapshot: dict[str, Any] | None = None,
    require_exact_inventory: bool = False,
) -> dict[str, Any]:
    path = Path(proof_path).expanduser().resolve()
    manifest = validate_artifact(path)
    proof = read_json(path)
    if (
        manifest.stage != IMPORT_STAGE
        or manifest.record_count != 1
        or proof.get("protocol") != IMPORT_PROTOCOL
        or proof.get("status") != "passed"
    ):
        raise ValueError("Not a complete compatible-artifact import proof")
    source_path = Path(proof["source_snapshot_path"])
    source_manifest = validate_artifact(source_path)
    if (
        source_manifest.stage != "snapshot_campaign_inputs"
        or file_sha256(source_path) != proof["source_snapshot_sha256"]
        or file_sha256(source_path.with_suffix(source_path.suffix + ".manifest.json"))
        != proof["source_snapshot_manifest_sha256"]
        or file_sha256(proof["source_archive_path"]) != proof["source_archive_sha256"]
    ):
        raise ValueError("Source freeze/archive identity changed")
    source = read_json(source_path)
    if stable_hash(scientific_input_identity(source)) != proof["scientific_input_identity_sha256"]:
        raise ValueError("Source scientific input identity mismatch")
    source_journal = source["model_transport_environment"]["GCRO_MODEL_JOURNAL_ROOT"]
    target_journal = proof["target_journal_environment"]
    if (
        source_journal != proof["source_journal_environment"]
        or {key: value for key, value in source_journal.items() if key != "effective_value"}
        != {key: value for key, value in target_journal.items() if key != "effective_value"}
    ):
        raise ValueError("Only the effective HTTP journal path may change during import")
    replay_path = Path(proof["parser_equivalence_path"])
    replay_manifest = validate_artifact(replay_path)
    replay = read_json(replay_path)
    if (
        replay_manifest.stage != REPLAY_STAGE
        or replay.get("status") != "passed"
        or file_sha256(replay_path) != proof["parser_equivalence_sha256"]
        or file_sha256(replay_path.with_suffix(replay_path.suffix + ".manifest.json"))
        != proof["parser_equivalence_manifest_sha256"]
        or replay.get("source_snapshot_sha256") != proof["source_snapshot_sha256"]
        or replay.get("source_archive_sha256") != proof["source_archive_sha256"]
        or replay.get("changed_attempt_count") != 0
        or replay.get("differences") != []
        or replay.get("checkpoint_count", 0) <= 0
        or replay.get("attempt_count", 0) <= 0
        or replay.get("old_parser_sha256") != proof["source_change_audit"]["old_parser_sha256"]
        or replay.get("new_parser_sha256") != proof["source_change_audit"]["new_parser_sha256"]
        or file_sha256(replay["replay_script_path"]) != replay["replay_script_sha256"]
    ):
        raise ValueError("Parser replay does not establish an unchanged completed-artifact chain")
    root = Path(proof["campaign_root"]).resolve()
    roots = compatible_import_inventory_roots(root)
    rows = proof.get("artifact_files")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Compatible import has an empty artifact inventory")
    paths = set()
    for row in rows:
        artifact_path = _verify_file(row)
        if not any(artifact_path.is_relative_to(directory) for directory in roots):
            raise ValueError("Imported artifact is outside the declared campaign roots")
        if str(artifact_path) in paths:
            raise ValueError("Duplicate imported artifact path")
        paths.add(str(artifact_path))
    if stable_hash(rows) != proof["artifact_inventory_sha256"]:
        raise ValueError("Import artifact inventory hash mismatch")
    replay_paths = set()
    for row in replay["input_files"]:
        replay_input = _verify_file(row)
        replay_paths.add(str(replay_input))
        if (
            any(replay_input.is_relative_to(directory) for directory in roots)
            and str(replay_input) not in paths
        ):
            raise ValueError("Parser replay input is missing from the imported artifact closure")
    for imported_path in paths:
        if (
            Path(imported_path).is_relative_to(root / "artifacts" / "graphs")
            and imported_path not in replay_paths
        ):
            raise ValueError("Imported KG file is outside the parser replay coverage")
    if proof.get("coverage") != {
        key: replay[key] for key in ("checkpoint_count", "attempt_count")
    }:
        raise ValueError("Import coverage does not match the parser replay")
    if require_exact_inventory and artifact_file_inventory(root) != rows:
        raise ValueError("Existing artifact namespace is not exactly the verified import inventory")
    if snapshot is not None:
        mount = snapshot.get("compatible_artifact_import")
        if (
            not isinstance(mount, dict)
            or Path(str(mount.get("path", ""))).expanduser().resolve() != path
            or mount.get("sha256") != file_sha256(path)
            or mount.get("manifest_sha256")
            != file_sha256(path.with_suffix(path.suffix + ".manifest.json"))
        ):
            raise ValueError("Snapshot compatible import attachment digest/path mismatch")
        if snapshot.get("code_inventory_sha256") != proof["target_code_inventory_sha256"]:
            raise ValueError("Import proof belongs to a different target source inventory")
        if stable_hash(snapshot.get("code_inventory")) != proof["target_code_inventory_sha256"]:
            raise ValueError("Target source inventory digest is invalid")
        if (
            stable_hash(scientific_input_identity(snapshot))
            != proof["scientific_input_identity_sha256"]
        ):
            raise ValueError("Scientific inputs changed beyond the permitted journal location")
        if (
            snapshot.get("model_transport_environment", {}).get("GCRO_MODEL_JOURNAL_ROOT")
            != proof["target_journal_environment"]
        ):
            raise ValueError("Target HTTP journal location is not the one declared in the import")
    return proof
