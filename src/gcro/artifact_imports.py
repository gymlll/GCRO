"""Dispatch explicit import protocols without changing historical validators."""

from pathlib import Path
from typing import Any

from .diversity_validation_provenance import (
    DIVERSITY_VALIDATION_STAGE,
    validate_diversity_validation_import,
)
from .full_bm25_worker_provenance import (
    FULL_BM25_WORKER_STAGE,
    validate_full_bm25_worker_import,
)
from .generation_provenance import GENERATION_STAGE, validate_generation_import
from .io import validate_artifact
from .native_numeric_provenance import NATIVE_NUMERIC_STAGE, validate_native_numeric_import
from .upstream_provenance import validate_artifact_import as validate_historical_import
from .validation_provenance import VALIDATION_STAGE, validate_validation_import


def validate_artifact_import(
    proof_path: str | Path,
    snapshot: dict[str, Any] | None = None,
    require_exact_inventory: bool = False,
) -> dict[str, Any]:
    stage = validate_artifact(proof_path).stage
    if stage == FULL_BM25_WORKER_STAGE:
        return validate_full_bm25_worker_import(proof_path, snapshot, require_exact_inventory)
    if stage == NATIVE_NUMERIC_STAGE:
        return validate_native_numeric_import(proof_path, snapshot, require_exact_inventory)
    if stage == DIVERSITY_VALIDATION_STAGE:
        return validate_diversity_validation_import(proof_path, snapshot, require_exact_inventory)
    if stage == VALIDATION_STAGE:
        return validate_validation_import(proof_path, snapshot, require_exact_inventory)
    if stage == GENERATION_STAGE:
        return validate_generation_import(proof_path, snapshot, require_exact_inventory)
    return validate_historical_import(proof_path, snapshot, require_exact_inventory)
