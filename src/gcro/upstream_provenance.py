"""Explicitly import unchanged upstream stages across candidate serialization changes.

The legacy KG-parser import remains independently validated. This protocol
imports no candidate, scoring, baseline, gate, or evaluation outputs.
"""

from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path
from types import FunctionType
from typing import Any

from . import provenance as legacy
from .io import file_sha256, read_json, stable_hash, validate_artifact

UPSTREAM_PROTOCOL = "gcro-unchanged-upstream-candidate-format-import-v1"
UPSTREAM_STAGE = "audit_upstream_artifact_import"
UPSTREAM_DIRECTORIES = ("data", "retrieval", "graphs", "plans")
SOURCE_PREFIXES = ("src/", "scripts/", "configs/", "deployments/")
BASELINE_ASSET_STEMS = (
    "baseline_answer_reasoning.9aa4c531d39f6fc29a0057b51138972d2c7b62d773422ef36d66349b479b76da",
    "baseline_answer_thought.a6426b45bdd529adc096a35293ecc9306f8c9a599528433b53c5f3a7ad6be4db",
    "baseline_ranked_candidate_ids.24be504790a96923c132575fc640543ee6308d4210d74fd0f0bd4119bff6c4c9",
)
SOURCE_CHANGE_ALLOWLIST = frozenset({
    "src/gcro/candidates/generation.py",
    "src/gcro/candidates/grammar.py",
    "scripts/compile_candidate_json_grammar.py",
    "tests/test_candidate_grammar.py",
    "src/gcro/baselines/methods.py",
    "src/gcro/baselines/tot.py",
    "src/gcro/baselines/registry.py",
    "src/gcro/baselines/structured_output.py",
    "src/gcro/baselines/structured_gateway.py",
    "scripts/compile_baseline_json_grammars.py",
    "tests/test_baseline_structured_output.py",
    "tests/test_baseline_structured_gateway.py",
    "tests/test_baseline_format_integration.py",
    "configs/grammars/candidate.74b040d113060eb6a46b3d5db74883e54f35c52f617dd09832abfb8b7524f5b4.ebnf",
    "configs/grammars/candidate.74b040d113060eb6a46b3d5db74883e54f35c52f617dd09832abfb8b7524f5b4.schema.json",
    "configs/grammars/candidate.74b040d113060eb6a46b3d5db74883e54f35c52f617dd09832abfb8b7524f5b4.metadata.json",
    "src/gcro/upstream_provenance.py",
    "scripts/audit_upstream_artifact_import.py",
    "scripts/snapshot_campaign_inputs.py",
    "scripts/verify_campaign_input_freeze.py",
    "scripts/run_complete_campaign.py",
    "scripts/build_experiment_report.py",
    "tests/test_upstream_artifact_import.py",
    "tests/test_baseline_serialization_report.py",
    "docs/COMPATIBLE_ARTIFACT_IMPORT.md",
    "docs/TAKEOVER_DECISIONS.md",
    "docs/DESIGN_DECISIONS.md",
    "docs/RUN_ORDER.md",
} | {
    f"configs/grammars/{stem}.{suffix}"
    for stem in BASELINE_ASSET_STEMS for suffix in ("ebnf", "schema.json", "metadata.json")
})
REQUIRED_UPSTREAM_FILES = frozenset({
    "configs/base.yaml",
    "configs/experiment_matrix.yaml",
    "scripts/prepare_data.py",
    "scripts/extract_kg.py",
    "src/gcro/experiments/core.py",
    "src/gcro/kg/extraction.py",
    "src/gcro/kg/builder.py",
    "src/gcro/kg/prompts.py",
    "src/gcro/kg/query_graph.py",
    "src/gcro/kg/grammar.py",
    "src/gcro/models/base.py",
    "src/gcro/models/user_adapter.py",
    "src/gcro/text.py",
    "src/gcro/config.py",
    "src/gcro/io.py",
    "src/gcro/store.py",
    "src/gcro/provenance.py",
    "scripts/replay_kg_parser_compatibility.py",
})


def _sidecar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def _inventory_index(rows: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("Source inventory must be a non-empty list")
    result = {}
    for row in rows:
        name = row["path"]
        if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Source inventory path must remain inside the project")
        if name in result:
            raise ValueError("Duplicate source inventory path")
        result[name] = row
    return result


def audit_upstream_source(
    source: dict[str, Any], target_inventory: list[dict[str, Any]], archive: Path,
) -> dict[str, Any]:
    """Closed-world source diff: every undeclared byte must remain identical."""
    if stable_hash(source["code_inventory"]) != source["code_inventory_sha256"]:
        raise ValueError("Source freeze inventory digest is invalid")
    before = _inventory_index(source["code_inventory"])
    after = _inventory_index(target_inventory)
    if not REQUIRED_UPSTREAM_FILES <= before.keys() & after.keys():
        raise ValueError("Required upstream dependency is absent from a source inventory")
    if before.keys() - after.keys():
        raise ValueError("Upstream import does not permit source deletion")
    changed = sorted(
        name for name in before.keys() | after.keys() if before.get(name) != after.get(name)
    )
    if "src/gcro/candidates/generation.py" not in changed:
        raise ValueError("This protocol requires the declared candidate serialization change")
    if set(changed) - SOURCE_CHANGE_ALLOWLIST:
        raise ValueError(
            f"Source change is outside upstream import allowlist: "
            f"{sorted(set(changed) - SOURCE_CHANGE_ALLOWLIST)}"
        )
    dependencies = [
        before[name] for name in sorted(before)
        if name.startswith(SOURCE_PREFIXES) and name not in SOURCE_CHANGE_ALLOWLIST
    ]
    archived_sources = [before[name] for name in sorted(before) if name.startswith(SOURCE_PREFIXES)]
    with tarfile.open(archive, "r:gz") as handle:
        names = handle.getnames()
        if len(names) != len(set(names)):
            raise ValueError("Source archive contains duplicate member names")
        for row in archived_sources:
            member = handle.getmember(f"code/{row['path']}")
            if not member.isfile():
                raise ValueError("Frozen source archive entry is not a regular file")
            stream = handle.extractfile(member)
            if stream is None:
                raise ValueError("Frozen source archive entry is missing")
            content = stream.read()
            if (
                hashlib.sha256(content).hexdigest() != row["sha256"]
                or ("size_bytes" in row and len(content) != row["size_bytes"])
            ):
                raise ValueError(f"Source archive bytes differ from freeze: {row['path']}")
    return {
        "changed_files": changed,
        "source_change_allowlist": sorted(SOURCE_CHANGE_ALLOWLIST),
        "dependency_files": dependencies,
        "dependency_inventory_sha256": stable_hash(dependencies),
        "archived_source_inventory_sha256": stable_hash(archived_sources),
        "upstream_scientific_source_changed": False,
    }


def upstream_artifact_inventory(root: Path) -> list[dict[str, Any]]:
    rows = legacy.artifact_file_inventory(root)
    allowed = tuple(root.resolve() / "artifacts" / name for name in UPSTREAM_DIRECTORIES)
    for row in rows:
        if not any(Path(row["path"]).is_relative_to(directory) for directory in allowed):
            raise ValueError(f"Non-upstream artifact is still active: {row['path']}")
    if not rows:
        raise ValueError("Upstream import has no existing artifacts")
    return rows


def _mounted_proof(path: Path, snapshot: dict[str, Any]) -> None:
    mount = snapshot.get("compatible_artifact_import")
    if (
        not isinstance(mount, dict)
        or Path(str(mount.get("path", ""))).expanduser().resolve() != path
        or mount.get("sha256") != file_sha256(path)
        or mount.get("manifest_sha256") != file_sha256(_sidecar(path))
    ):
        raise ValueError("Snapshot import attachment digest/path mismatch")


def validate_historical_legacy_import(
    source: dict[str, Any], archive: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the unchanged legacy validator with a strictly enumerated source view.

    Only source rows already named in its replay may resolve to archive bytes.
    Artifact, journal, proof and other evidence paths always use the filesystem.
    The isolated function globals never replace live module functions.
    """
    mount = source["compatible_artifact_import"]
    path = Path(mount["path"]).expanduser().resolve()
    _mounted_proof(path, source)
    ancestor = read_json(path)
    replay = read_json(ancestor["parser_equivalence_path"])
    project = Path(source["project_root"]).resolve()
    frozen = _inventory_index(source["code_inventory"])
    historical = {}
    with tarfile.open(archive, "r:gz") as handle:
        names = handle.getnames()
        if len(names) != len(set(names)):
            raise ValueError("Historical source archive contains duplicate members")
        for row in replay["input_files"]:
            replay_path = Path(row["path"]).resolve()
            if not replay_path.is_relative_to(project):
                continue
            name = replay_path.relative_to(project).as_posix()
            if not name.startswith(SOURCE_PREFIXES):
                continue
            bound = frozen.get(name)
            if (
                bound is None or bound["sha256"] != row["sha256"]
                or bound.get("size_bytes") != row["size_bytes"]
                or str(replay_path) != row["path"]
            ):
                raise ValueError("Historical replay source row differs from v5 frozen inventory")
            if str(replay_path) in historical:
                raise ValueError("Duplicate historical replay source row")
            member = handle.getmember(f"code/{name}")
            if not member.isfile():
                raise ValueError("Historical source archive entry is not a regular file")
            stream = handle.extractfile(member)
            if stream is None:
                raise ValueError("Historical source archive entry is absent")
            content = stream.read()
            if (
                len(content) != row["size_bytes"]
                or hashlib.sha256(content).hexdigest() != row["sha256"]
            ):
                raise ValueError("Historical source archive bytes do not match frozen replay row")
            historical[str(replay_path)] = dict(row)
    if str(project / "src/gcro/candidates/generation.py") not in historical:
        raise ValueError("Legacy replay does not enumerate the changed candidate source")

    def historical_sha256(raw_path, *args, **kwargs):
        row = historical.get(str(Path(raw_path).expanduser().resolve()))
        if row is not None:
            return row["sha256"]
        return legacy.file_sha256(raw_path, *args, **kwargs)

    def historical_verify_file(row):
        row_path = Path(row["path"]).expanduser().resolve()
        archived = historical.get(str(row_path))
        if archived is not None:
            if row != archived:
                raise ValueError("Historical source resolver received a different replay row")
            return row_path
        return legacy._verify_file(row)

    original = legacy.validate_compatible_import
    isolated = FunctionType(
        original.__code__,
        {
            **original.__globals__,
            "file_sha256": historical_sha256,
            "_verify_file": historical_verify_file,
        },
        name="validate_legacy_with_frozen_source_view",
        argdefs=original.__defaults__,
        closure=original.__closure__,
    )
    result = isolated(path, snapshot=source, require_exact_inventory=False)
    files = [historical[name] for name in sorted(historical)]
    return result, {
        "mode": "enumerated_legacy_replay_sources_from_frozen_archive",
        "archive_path": str(archive.resolve()),
        "archive_sha256": file_sha256(archive),
        "historical_source_files": files,
        "historical_source_file_count": len(files),
        "historical_source_inventory_sha256": stable_hash(files),
        "current_source_bytes_claimed_unchanged": False,
    }


def validate_upstream_import(
    proof_path: str | Path, snapshot: dict[str, Any] | None = None,
    require_exact_inventory: bool = False,
) -> dict[str, Any]:
    path = Path(proof_path).expanduser().resolve()
    manifest = validate_artifact(path)
    proof = read_json(path)
    if (
        manifest.stage != UPSTREAM_STAGE or manifest.record_count != 1
        or proof.get("protocol") != UPSTREAM_PROTOCOL or proof.get("status") != "passed"
    ):
        raise ValueError("Not a complete unchanged-upstream import proof")
    source_path = Path(proof["source_snapshot_path"])
    source_manifest = validate_artifact(source_path)
    if (
        source_manifest.stage != "snapshot_campaign_inputs"
        or file_sha256(source_path) != proof["source_snapshot_sha256"]
        or file_sha256(_sidecar(source_path)) != proof["source_snapshot_manifest_sha256"]
        or file_sha256(proof["source_archive_path"]) != proof["source_archive_sha256"]
    ):
        raise ValueError("Upstream import source freeze/archive identity changed")
    source = read_json(source_path)
    if (
        stable_hash(legacy.scientific_input_identity(source))
        != proof["scientific_input_identity_sha256"]
    ):
        raise ValueError("Upstream import scientific input identity mismatch")
    target_inventory = proof["target_code_inventory"]
    if stable_hash(target_inventory) != proof["target_code_inventory_sha256"]:
        raise ValueError("Upstream import target inventory digest is invalid")
    audit = audit_upstream_source(source, target_inventory, Path(proof["source_archive_path"]))
    if audit != proof["source_change_audit"]:
        raise ValueError("Upstream source dependency proof is inconsistent")
    inherited = source.get("compatible_artifact_import")
    if not isinstance(inherited, dict) or inherited != proof.get("ancestor_import"):
        raise ValueError("Upstream import must preserve the source freeze's nested import")
    ancestor, historical_view = validate_historical_legacy_import(
        source, Path(proof["source_archive_path"]),
    )
    if historical_view != proof.get("historical_source_view"):
        raise ValueError("Historical source view does not match the upstream proof")
    root = Path(proof["campaign_root"]).resolve()
    if Path(ancestor["campaign_root"]).resolve() != root:
        raise ValueError("Nested import belongs to a different campaign root")
    rows = proof["artifact_files"]
    if (
        not isinstance(rows, list) or not rows
        or stable_hash(rows) != proof["artifact_inventory_sha256"]
    ):
        raise ValueError("Upstream artifact inventory digest is invalid")
    if (
        proof.get("candidate_artifacts_imported") is not False
        or proof.get("import_scope") != "unchanged_data_retrieval_kg_and_preparation_plans_only"
    ):
        raise ValueError("Upstream proof must explicitly exclude all candidate artifacts")
    allowed = tuple(root / "artifacts" / name for name in UPSTREAM_DIRECTORIES)
    indexed = {}
    for row in rows:
        artifact = legacy._verify_file(row)
        if str(artifact) != row["path"] or not any(
            artifact.is_relative_to(directory) for directory in allowed
        ):
            raise ValueError("Import contains a non-upstream or non-canonical artifact path")
        if str(artifact) in indexed:
            raise ValueError("Duplicate upstream artifact path")
        indexed[str(artifact)] = row
    for row in ancestor["artifact_files"]:
        if indexed.get(row["path"]) != row:
            raise ValueError("Ancestor imported artifact is absent or changed in upstream closure")
    if require_exact_inventory and upstream_artifact_inventory(root) != rows:
        raise ValueError("Existing namespace differs from the exact upstream import inventory")
    source_journal = source["model_transport_environment"]["GCRO_MODEL_JOURNAL_ROOT"]
    target_journal = proof["target_journal_environment"]
    if (
        source_journal != proof["source_journal_environment"]
        or {key: value for key, value in source_journal.items() if key != "effective_value"}
        != {key: value for key, value in target_journal.items() if key != "effective_value"}
    ):
        raise ValueError("Only the effective journal location may change during upstream import")
    if snapshot is not None:
        _mounted_proof(path, snapshot)
        if (
            snapshot.get("code_inventory") != target_inventory
            or snapshot.get("code_inventory_sha256") != proof["target_code_inventory_sha256"]
            or stable_hash(legacy.scientific_input_identity(snapshot))
            != proof["scientific_input_identity_sha256"]
            or snapshot.get("model_transport_environment", {}).get("GCRO_MODEL_JOURNAL_ROOT")
            != target_journal
        ):
            raise ValueError("Target freeze changes upstream sources or scientific inputs")
    return proof


def validate_artifact_import(
    proof_path: str | Path, snapshot: dict[str, Any] | None = None,
    require_exact_inventory: bool = False,
) -> dict[str, Any]:
    """Dispatch only the two explicit audited import protocols."""
    stage = validate_artifact(proof_path).stage
    if stage == legacy.IMPORT_STAGE:
        return legacy.validate_compatible_import(proof_path, snapshot, require_exact_inventory)
    if stage == UPSTREAM_STAGE:
        return validate_upstream_import(proof_path, snapshot, require_exact_inventory)
    raise ValueError("Unsupported artifact import protocol")


def build_upstream_import(
    source_snapshot_path: Path, source_archive: Path, campaign_root: Path,
    target_inventory: list[dict[str, Any]], target_journal: dict[str, Any],
) -> dict[str, Any]:
    """Prepare proof content; callers must validate it before publishing."""
    source_snapshot_path = source_snapshot_path.resolve()
    source = read_json(source_snapshot_path)
    if validate_artifact(source_snapshot_path).stage != "snapshot_campaign_inputs":
        raise ValueError("Upstream source is not a frozen input artifact")
    inventory = upstream_artifact_inventory(campaign_root)
    ancestor = source.get("compatible_artifact_import")
    if not isinstance(ancestor, dict):
        raise ValueError("Source freeze is missing its legacy import provenance")
    source_audit = audit_upstream_source(source, target_inventory, source_archive)
    _, historical_view = validate_historical_legacy_import(source, source_archive)
    return {
        "protocol": UPSTREAM_PROTOCOL,
        "status": "passed",
        "campaign_root": str(campaign_root.resolve()),
        "source_snapshot_path": str(source_snapshot_path),
        "source_snapshot_sha256": file_sha256(source_snapshot_path),
        "source_snapshot_manifest_sha256": file_sha256(_sidecar(source_snapshot_path)),
        "source_archive_path": str(source_archive.resolve()),
        "source_archive_sha256": file_sha256(source_archive),
        "target_code_inventory": target_inventory,
        "target_code_inventory_sha256": stable_hash(target_inventory),
        "scientific_input_identity_sha256": stable_hash(legacy.scientific_input_identity(source)),
        "source_journal_environment": source["model_transport_environment"][
            "GCRO_MODEL_JOURNAL_ROOT"
        ],
        "target_journal_environment": target_journal,
        "source_change_audit": source_audit,
        "historical_source_view": historical_view,
        "ancestor_import": ancestor,
        "artifact_files": inventory,
        "artifact_inventory_sha256": stable_hash(inventory),
        "candidate_artifacts_imported": False,
        "import_scope": "unchanged_data_retrieval_kg_and_preparation_plans_only",
        "interpretation": "Upstream artifacts retain original bytes and costs, including the "
        "nested legacy KG-parser import. All old candidate products are excluded; "
        "candidate generation restarts under the target freeze.",
    }
