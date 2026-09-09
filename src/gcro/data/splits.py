"""Frozen seed-42 source-order permutations and nested ID selections."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..io import SCHEMA_VERSION, file_sha256, read_json, stable_hash, write_json

SELECTION_ALGORITHM = "numpy.default_rng(seed).permutation(source_order_indices)"


@dataclass(slots=True, frozen=True)
class IDSelection:
    dataset: str
    name: str
    parent: str
    root_split: str
    question_ids: list[str]


@dataclass(slots=True)
class DatasetSplitBundle:
    dataset: str
    source_path: str
    source_sha256: str
    source_count: int
    source_ids_sha256: str
    seed: int
    numpy_version: str
    bit_generator: str
    selections: dict[str, IDSelection]


def subset_applies_to_dataset(*, dataset: str, name: str, spec: dict[str, Any]) -> bool:
    """Return whether a frozen subset is defined for ``dataset``.

    ``datasets`` is an optional explicit allow-list on a subset specification.
    The older ``gate_<dataset>`` naming convention remains an additional safety
    restriction, so a malformed allow-list cannot make a dataset-specific Gate
    selection leak into another benchmark.
    """

    raw_datasets = spec.get("datasets")
    if raw_datasets is not None:
        if (
            not isinstance(raw_datasets, list)
            or not raw_datasets
            or any(not isinstance(value, str) or not value for value in raw_datasets)
            or len(raw_datasets) != len(set(raw_datasets))
        ):
            raise ValueError(
                f"Subset {name} datasets must be a non-empty list of unique dataset names"
            )
        if dataset not in raw_datasets:
            return False
    if name == "gate_expanded":
        return dataset == "hotpotqa"
    if name.startswith("gate_"):
        return name == f"gate_{dataset}"
    return True


def build_split_bundle(
    *,
    dataset: str,
    source_path: str | Path,
    source_ids: list[str],
    seed: int,
    tune_size: int,
    test_size: int,
    subset_specs: dict[str, dict[str, Any]],
) -> DatasetSplitBundle:
    """Build disjoint tune/test selections and deterministic nested prefixes.

    The permutation is explicitly over integer positions in the unmodified source order.
    No implicit sorting or stratification is performed.
    """

    ids = [str(question_id) for question_id in source_ids]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{dataset} source IDs are not unique")
    if tune_size <= 0 or test_size <= 0:
        raise ValueError("Tune and test sizes must be positive")
    if tune_size + test_size > len(ids):
        raise ValueError(
            f"{dataset} has {len(ids)} IDs but tune+test requires {tune_size + test_size}"
        )

    generator = np.random.default_rng(int(seed))
    permutation = generator.permutation(len(ids))
    tune_ids = [ids[int(index)] for index in permutation[:tune_size]]
    test_ids = [ids[int(index)] for index in permutation[tune_size : tune_size + test_size]]
    selections: dict[str, IDSelection] = {
        "tune": IDSelection(dataset, "tune", "source", "tune", tune_ids),
        "test": IDSelection(dataset, "test", "source", "test", test_ids),
    }

    pending = {
        name: dict(spec)
        for name, spec in subset_specs.items()
        if subset_applies_to_dataset(dataset=dataset, name=name, spec=spec)
    }
    # Keep the published tuning and held-out test permutation slices unchanged.
    # The conditional Gate expansion appends unused development observations,
    # never held-out test questions, and is not a scorer-tuning selection.
    expansion = pending.pop("gate_expanded", None)
    if expansion is not None:
        size = int(expansion["size"])
        start = tune_size + test_size
        stop = start + size - tune_size
        if (
            expansion.get("parent") != "source_unused_plus_tune"
            or expansion.get("root_split") != "gate_dev"
            or size <= tune_size
            or stop > len(ids)
        ):
            raise ValueError("Gate expansion requires tune IDs plus enough unused dev IDs")
        expansion_ids = tune_ids + [ids[int(index)] for index in permutation[start:stop]]
        selections["gate_expanded"] = IDSelection(
            dataset, "gate_expanded", "source_unused_plus_tune", "gate_dev", expansion_ids
        )
    while pending:
        progress = False
        for name, spec in list(pending.items()):
            parent = str(spec["parent"])
            if parent not in selections:
                continue
            size = int(spec["size"])
            parent_ids = selections[parent].question_ids
            if size <= 0 or size > len(parent_ids):
                raise ValueError(
                    f"Subset {dataset}/{name} requests {size} IDs from parent {parent} "
                    f"with {len(parent_ids)} IDs"
                )
            selections[name] = IDSelection(
                dataset=dataset,
                name=name,
                parent=parent,
                root_split=selections[parent].root_split,
                question_ids=list(parent_ids[:size]),
            )
            del pending[name]
            progress = True
        if not progress:
            unresolved = {name: spec.get("parent") for name, spec in pending.items()}
            raise ValueError(f"Subset parents are missing or cyclic for {dataset}: {unresolved}")

    resolved_source = Path(source_path).expanduser().resolve()
    return DatasetSplitBundle(
        dataset=dataset,
        source_path=str(resolved_source),
        source_sha256=file_sha256(resolved_source),
        source_count=len(ids),
        source_ids_sha256=stable_hash(ids),
        seed=int(seed),
        numpy_version=np.__version__,
        bit_generator=type(generator.bit_generator).__name__,
        selections=selections,
    )


def _selection_payload(bundle: DatasetSplitBundle, selection: IDSelection) -> dict[str, Any]:
    unused_slice = None
    if selection.name == "gate_expanded":
        permutation_slice = None
        selection_rule = "tune_plus_unused_source_permutation_slice"
        start = len(bundle.selections["tune"].question_ids) + len(
            bundle.selections["test"].question_ids
        )
        unused_slice = [
            start,
            start + len(selection.question_ids) - len(bundle.selections["tune"].question_ids),
        ]
    elif selection.parent == "source":
        if selection.name == "tune":
            permutation_slice = [0, len(selection.question_ids)]
        elif selection.name == "test":
            start = len(bundle.selections["tune"].question_ids)
            permutation_slice = [start, start + len(selection.question_ids)]
        else:
            raise ValueError(f"Unexpected source-level selection: {selection.name}")
        selection_rule = "source_order_permutation_slice"
    else:
        permutation_slice = None
        selection_rule = "prefix_of_parent_selection"
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "gcro_question_id_selection",
        "dataset": bundle.dataset,
        "name": selection.name,
        "parent": selection.parent,
        "root_split": selection.root_split,
        "count": len(selection.question_ids),
        "seed": bundle.seed,
        "selection_algorithm": SELECTION_ALGORITHM,
        "selection_rule": selection_rule,
        "source_permutation_slice": permutation_slice,
        **({"source_unused_permutation_slice": unused_slice} if unused_slice else {}),
        "source_path": bundle.source_path,
        "source_sha256": bundle.source_sha256,
        "source_count": bundle.source_count,
        "source_ids_sha256": bundle.source_ids_sha256,
        "numpy_version": bundle.numpy_version,
        "bit_generator": bundle.bit_generator,
        "ids_sha256": stable_hash(selection.question_ids),
        "question_ids": selection.question_ids,
    }


def write_split_bundle(output_root: str | Path, bundle: DatasetSplitBundle) -> Path:
    """Write complete tune/test/subset ID manifests and a dataset-level index."""

    dataset_root = Path(output_root) / bundle.dataset
    ids_root = dataset_root / "ids"
    entries: dict[str, Any] = {}
    for name, selection in bundle.selections.items():
        path = ids_root / f"{name}.json"
        write_json(path, _selection_payload(bundle, selection))
        entries[name] = {
            "path": str(path.resolve()),
            "count": len(selection.question_ids),
            "parent": selection.parent,
            "root_split": selection.root_split,
            "sha256": file_sha256(path),
            "ids_sha256": stable_hash(selection.question_ids),
        }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "gcro_dataset_split_manifest",
        "dataset": bundle.dataset,
        "source_path": bundle.source_path,
        "source_sha256": bundle.source_sha256,
        "source_count": bundle.source_count,
        "source_ids_sha256": bundle.source_ids_sha256,
        "seed": bundle.seed,
        "selection_algorithm": SELECTION_ALGORITHM,
        "numpy_version": bundle.numpy_version,
        "bit_generator": bundle.bit_generator,
        "selections": entries,
    }
    manifest_path = dataset_root / "split_manifest.json"
    write_json(manifest_path, manifest)
    return manifest_path


def load_id_selection(path: str | Path) -> IDSelection:
    """Load and integrity-check one published ID selection."""

    raw = read_json(path)
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"ID selection schema mismatch: {path}")
    if raw.get("artifact_kind") != "gcro_question_id_selection":
        raise ValueError(f"Unexpected ID selection artifact kind: {path}")
    if raw.get("root_split") not in {"tune", "test", "gate_dev"}:
        raise ValueError(f"Invalid root split in ID selection: {path}")
    question_ids = [str(question_id) for question_id in raw.get("question_ids", [])]
    if int(raw.get("count", -1)) != len(question_ids):
        raise ValueError(f"ID selection count mismatch: {path}")
    if len(question_ids) != len(set(question_ids)):
        raise ValueError(f"ID selection contains duplicate IDs: {path}")
    if raw.get("ids_sha256") != stable_hash(question_ids):
        raise ValueError(f"ID selection hash mismatch: {path}")
    if raw.get("name") == "gate_expanded":
        tune = load_id_selection(Path(path).with_name("tune.json"))
        test = load_id_selection(Path(path).with_name("test.json"))
        start = len(tune.question_ids) + len(test.question_ids)
        if (
            raw.get("dataset") != "hotpotqa"
            or raw.get("parent") != "source_unused_plus_tune"
            or raw.get("root_split") != "gate_dev"
            or raw.get("selection_rule") != "tune_plus_unused_source_permutation_slice"
            or raw.get("source_permutation_slice") is not None
            or len(question_ids) != 1000
            or len(tune.question_ids) != 500
            or raw.get("source_unused_permutation_slice") != [start, start + 500]
            or question_ids[:500] != tune.question_ids
            or set(question_ids) & set(test.question_ids)
        ):
            raise ValueError(f"Invalid isolated development Gate expansion: {path}")
    return IDSelection(
        dataset=str(raw["dataset"]),
        name=str(raw["name"]),
        parent=str(raw["parent"]),
        root_split=str(raw["root_split"]),
        question_ids=question_ids,
    )


def selection_path(data_root: str | Path, dataset: str, name: str) -> Path:
    return Path(data_root) / dataset / "ids" / f"{name}.json"
