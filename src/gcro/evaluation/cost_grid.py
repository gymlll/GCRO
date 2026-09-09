"""Frozen comparison-family completeness checks for formal cost reporting."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..config import ExperimentConfig
from ..data import IDSelection, load_id_selection
from ..io import stable_hash

FORMAL_COST_FAMILIES: dict[str, str] = {
    "primary_qa": "primary_qa",
    "prompt_baselines": "prompt_baselines",
    "gate3_large_backbone": "gate3_large_backbone",
    "stronger_backbone": "stronger_backbone",
    "stronger_backbone_full_optional": "stronger_backbone_full_optional",
    "retrieval_robustness": "retrieval_robustness",
}
SHARED_KG_SUFFIX = "__shared_kg"
COMPOSED_COST_METHODS = {"gcro", "graph_score_no_filter"}
BASELINE_RETRIEVAL_COMPOSITION = "baseline_plus_shared_retrieval_v1"
STOCHASTIC_METHOD_CONFIG = {
    "self_consistency": "baselines.self_consistency.generation_seeds",
    "tot_5_request": "baselines.tree_of_thoughts.generation_seeds",
    "tot_official_structure": "baselines.tree_of_thoughts.generation_seeds",
}
FROZEN_STOCHASTIC_SEEDS = ("42", "43", "44")
ContextKey = tuple[str, str, str, str, str]


@dataclass(slots=True, frozen=True)
class FormalCostGrid:
    family: str
    matrix_key: str
    datasets: tuple[str, ...]
    selection: str
    retriever: str
    backbones: tuple[str, ...]
    methods: tuple[str, ...]
    replicates_by_method: Mapping[str, tuple[str, ...]]
    deterministic_seed: int
    kg_extractor_model: str

    @property
    def expected_contexts(self) -> set[ContextKey]:
        return {
            (method, dataset, backbone, self.retriever, replicate)
            for dataset in self.datasets
            for backbone in self.backbones
            for method in self.methods
            for replicate in self.replicates_by_method[method]
        }


def _unique_strings(values: object, *, label: str) -> tuple[str, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"Formal cost matrix {label} must be a sequence")
    output = tuple(str(value).strip() for value in values)
    if not output or any(not value for value in output) or len(output) != len(set(output)):
        raise ValueError(f"Formal cost matrix {label} is empty or duplicated: {output}")
    return output


def formal_cost_grid(config: ExperimentConfig, family: str) -> FormalCostGrid:
    if family not in FORMAL_COST_FAMILIES:
        raise ValueError(
            f"Unknown formal cost family {family!r}; choose one of {sorted(FORMAL_COST_FAMILIES)}"
        )
    matrix_key = FORMAL_COST_FAMILIES[family]
    raw = config.require(f"experiment_matrix.{matrix_key}")
    if not isinstance(raw, Mapping):
        raise ValueError(f"experiment_matrix.{matrix_key} must be an object")
    datasets = _unique_strings(raw.get("datasets"), label=f"{matrix_key}.datasets")
    methods = _unique_strings(raw.get("methods"), label=f"{matrix_key}.methods")
    selection = str(raw.get("selection", "")).strip()
    retriever = str(raw.get("retriever", "")).strip()
    if not selection or not retriever:
        raise ValueError(f"Formal cost matrix {matrix_key} lacks selection/retriever")
    raw_backbones = raw.get("backbones")
    if raw_backbones is None:
        raw_backbones = config.require("experiment_matrix.primary_qa.backbones")
    backbones = _unique_strings(raw_backbones, label=f"{matrix_key}.backbones")

    deterministic_repetitions = int(
        config.require("experiment_matrix.statistical_inference.deterministic_repetitions")
    )
    if deterministic_repetitions != 1:
        raise ValueError("Formal cost reporting requires one deterministic replicate")
    matrix_stochastic = {
        str(value)
        for value in config.require("experiment_matrix.statistical_inference.stochastic_methods")
    }
    if matrix_stochastic != {"self_consistency", "tot_5_request"}:
        raise ValueError(f"Frozen stochastic-method protocol changed: {sorted(matrix_stochastic)}")
    replicates_by_method: dict[str, tuple[str, ...]] = {}
    for method in methods:
        seed_path = STOCHASTIC_METHOD_CONFIG.get(method)
        if seed_path is None:
            replicates_by_method[method] = ("deterministic",)
            continue
        seeds = _unique_strings(config.require(seed_path), label=seed_path)
        if seeds != FROZEN_STOCHASTIC_SEEDS:
            raise ValueError(
                f"Formal {method} cost reporting requires generation seeds "
                f"{FROZEN_STOCHASTIC_SEEDS}, observed={seeds}"
            )
        replicates_by_method[method] = tuple(f"generation_seed_{seed}" for seed in seeds)
    return FormalCostGrid(
        family=family,
        matrix_key=matrix_key,
        datasets=datasets,
        selection=selection,
        retriever=retriever,
        backbones=backbones,
        methods=methods,
        replicates_by_method=replicates_by_method,
        deterministic_seed=int(config.require("seed")),
        kg_extractor_model=str(config.require("kg.extractor_model")),
    )


def load_formal_cost_selections(
    paths: Sequence[Path],
    *,
    grid: FormalCostGrid,
    config: ExperimentConfig,
) -> dict[str, IDSelection]:
    selections: dict[str, IDSelection] = {}
    for supplied_path in paths:
        path = supplied_path.expanduser().resolve()
        selection = load_id_selection(path)
        if selection.dataset in selections:
            raise ValueError(f"Duplicate formal selection for dataset {selection.dataset}: {path}")
        if (
            path.name != f"{grid.selection}.json"
            or path.parent.name != "ids"
            or path.parent.parent.name != selection.dataset
        ):
            raise ValueError(
                "Formal cost selection must use canonical <dataset>/ids/<selection>.json "
                f"layout: {path}"
            )
        if selection.name != grid.selection or selection.root_split != "test":
            raise ValueError(
                f"Formal selection does not match {grid.family}: "
                f"{selection.dataset}/{selection.name}/{selection.root_split}"
            )
        if grid.selection == "test":
            expected_count = int(config.require("splits.test_size"))
        else:
            expected_count = int(config.require(f"splits.subsets.{grid.selection}.size"))
        if len(selection.question_ids) != expected_count:
            raise ValueError(
                f"Formal selection size mismatch for {selection.dataset}: "
                f"{len(selection.question_ids)} != {expected_count}"
            )
        if not selection.question_ids:
            raise ValueError("Formal selection cannot be empty")
        selections[selection.dataset] = selection
    expected_datasets = set(grid.datasets)
    if set(selections) != expected_datasets:
        raise ValueError(
            f"Formal cost requires one canonical selection for every dataset; "
            f"missing={sorted(expected_datasets - set(selections))}, "
            f"extra={sorted(set(selections) - expected_datasets)}"
        )
    return selections


def _field(row: Mapping[str, object], name: str) -> object | None:
    if name in row:
        return row[name]
    metadata = row.get("metadata")
    return metadata.get(name) if isinstance(metadata, Mapping) else None


def _normalized_seed(row: Mapping[str, object]) -> str:
    value = _field(row, "generation_seed")
    return "deterministic" if value is None or not str(value).strip() else str(value)


def is_shared_kg_row(row: Mapping[str, object]) -> bool:
    return str(_field(row, "method") or "").endswith(SHARED_KG_SUFFIX)


def validate_usage_ledger_provenance(
    rows: Sequence[Mapping[str, object]],
    *,
    stage: str,
    metadata: Mapping[str, object],
) -> set[str]:
    """Enforce the ledger source required for artifact-backed system costs."""

    methods: set[str] = set()
    for row in rows:
        method = str(_field(row, "method") or "").strip()
        if method.endswith(SHARED_KG_SUFFIX):
            method = method[: -len(SHARED_KG_SUFFIX)]
        if not method:
            raise ValueError("Usage ledger row has no method")
        methods.add(method)

    composed_methods = methods & COMPOSED_COST_METHODS
    if composed_methods and stage != "compose_usage_ledger":
        raise ValueError(
            "GCRO and graph_score_no_filter costs must come from the complete output of "
            "compose_usage_ledger.py"
        )
    if stage != "compose_usage_ledger":
        return methods

    if metadata.get("composition_kind") == BASELINE_RETRIEVAL_COMPOSITION:
        manifest_methods = metadata.get("methods")
        if (
            not isinstance(manifest_methods, list)
            or set(str(value) for value in manifest_methods) != methods
            or methods & COMPOSED_COST_METHODS
        ):
            raise ValueError(
                "Baseline+BGE composed usage manifest does not match its ordinary methods"
            )
        if metadata.get("complete_system_cost_ledger") is not True:
            raise ValueError("Baseline+BGE ledger is not marked as a complete system cost")
        if metadata.get("result_artifact_stage") != "run_baselines":
            raise ValueError("Baseline+BGE ledger must bind a run_baselines result artifact")
        if metadata.get("source_stages") != {
            "baseline": "run_baselines_usage_ledger",
            "retrieval": "retrieval_bge_rerank_usage",
        }:
            raise ValueError("Baseline+BGE ledger has an invalid component-stage set")
        if metadata.get("retrieval_cost_policy") != "charge_once_per_method_replicate":
            raise ValueError("Baseline+BGE ledger does not use the frozen fair retrieval policy")
        if any(
            _field(row, "component") == "retrieval"
            and _field(row, "cost_allocation") != "shared_retrieval_charged_per_method_replicate"
            for row in rows
        ):
            raise ValueError("Baseline+BGE retrieval rows have inconsistent cost allocation")
        return methods

    manifest_method = str(metadata.get("method", "")).strip()
    if manifest_method not in COMPOSED_COST_METHODS or methods != {manifest_method}:
        raise ValueError(
            "Composed usage manifest method does not exactly match its ledger rows: "
            f"manifest={manifest_method!r}, rows={sorted(methods)}"
        )
    if metadata.get("complete_system_cost_ledger") is not True:
        raise ValueError("Composed usage is not marked as a complete system-cost ledger")
    expected_result_stage = "run_gcro" if manifest_method == "gcro" else "run_baselines"
    if metadata.get("result_artifact_stage") != expected_result_stage:
        raise ValueError(f"Composed {manifest_method} usage has the wrong result artifact stage")
    source_stages = metadata.get("source_stages")
    if not isinstance(source_stages, Mapping):
        raise ValueError("Composed usage manifest lacks component source stages")
    expected_stages = {
        "kg": "extract_kg_usage",
        "candidates": "generate_candidates_usage",
        "selection": (
            "gcro_runtime_usage" if manifest_method == "gcro" else "run_baselines_usage_ledger"
        ),
    }
    if manifest_method == "gcro":
        expected_stages["regeneration"] = "generate_restricted_regeneration_candidates_usage"
    if "retrieval" in source_stages:
        expected_stages["retrieval"] = "retrieval_bge_rerank_usage"
    if dict(source_stages) != expected_stages:
        raise ValueError(
            f"Composed {manifest_method} usage has an invalid component-stage set: "
            f"{dict(source_stages)}"
        )
    if (
        manifest_method == "graph_score_no_filter"
        and metadata.get("graph_score_selection_measurement") != "fresh_artifact_replay"
    ):
        raise ValueError(
            "Formal graph_score_no_filter cost requires a fresh artifact-replay "
            "selection measurement"
        )
    return methods


def _validate_shared_kg_row(
    row: Mapping[str, object],
    *,
    grid: FormalCostGrid,
    selections: Mapping[str, IDSelection],
) -> tuple[str, str, str, str]:
    method = str(_field(row, "method") or "")
    base_method = method[: -len(SHARED_KG_SUFFIX)]
    dataset = str(_field(row, "dataset") or "")
    retriever = str(_field(row, "retriever") or "")
    reasoning_model = str(_field(row, "reasoning_model_id") or "")
    if (
        base_method not in COMPOSED_COST_METHODS
        or base_method not in grid.methods
        or dataset not in grid.datasets
        or retriever != grid.retriever
        or reasoning_model not in grid.backbones
        or _field(row, "selection") != grid.selection
        or _field(row, "split") != selections[dataset].root_split
        or _field(row, "replicate_id") != "shared_fixed_extractor"
        or _field(row, "model_id") != grid.kg_extractor_model
        or _field(row, "model_id") != _field(row, "source_model_id")
        or _field(row, "source_method") != "gcro"
        or _field(row, "source_dataset") != dataset
        or _field(row, "source_retriever") != retriever
        or _field(row, "source_selection") != grid.selection
        or _field(row, "source_replicate_id") != "deterministic"
        or _field(row, "source_artifact_stage") != "extract_kg_usage"
        or _field(row, "cost_allocation") != "reported_as_shared_fixed_extractor"
        or _field(row, "kg_cost_policy") != "shared_report_separately"
        or _normalized_seed(row) not in {"deterministic", str(grid.deterministic_seed)}
        or _field(row, "is_fixed_kg_cost") is not True
        or _field(row, "component") != "kg"
    ):
        raise ValueError(f"Invalid shared-KG cost row: {dict(row)}")
    question_id = str(row.get("question_id", ""))
    if question_id not in set(selections[dataset].question_ids):
        raise ValueError(f"Shared-KG row is outside the published selection: {question_id}")
    return base_method, dataset, reasoning_model, retriever


def validate_formal_cost_grid(
    rows: Sequence[Mapping[str, object]],
    *,
    grid: FormalCostGrid,
    selections: Mapping[str, IDSelection],
    row_kind: Literal["usage", "qa"],
) -> dict[str, object]:
    """Reject incomplete/extra family cells, bad replicates, or wrong question IDs."""

    if not rows:
        raise ValueError(f"Formal {row_kind} grid contains no rows")
    if set(selections) != set(grid.datasets):
        raise ValueError("Formal selection map does not match the cost grid datasets")
    expected_contexts = grid.expected_contexts
    ids_by_context: dict[ContextKey, set[str]] = defaultdict(set)
    row_counts_by_context: Counter[ContextKey] = Counter()
    shared_ids: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    shared_rows = 0
    allowed_deterministic_seeds = {
        "deterministic",
        str(grid.deterministic_seed),
    }
    for raw in rows:
        row = dict(raw)
        if is_shared_kg_row(row):
            if row_kind != "usage":
                raise ValueError("QA grids cannot contain shared-KG allocation rows")
            shared_key = _validate_shared_kg_row(
                row,
                grid=grid,
                selections=selections,
            )
            shared_ids[shared_key].add(str(row["question_id"]))
            shared_rows += 1
            continue
        method = str(_field(row, "method") or "")
        dataset = str(_field(row, "dataset") or "")
        model_id = str(_field(row, "model_id") or "")
        retriever = str(_field(row, "retriever") or "")
        replicate_id = str(_field(row, "replicate_id") or "")
        context = (method, dataset, model_id, retriever, replicate_id)
        if context not in expected_contexts:
            raise ValueError(
                f"Formal {grid.family} {row_kind} row is outside the frozen grid: {context}"
            )
        selection = selections[dataset]
        if (
            _field(row, "selection") != grid.selection
            or _field(row, "split") != selection.root_split
        ):
            raise ValueError(f"Formal {row_kind} row has wrong selection/split: {context}")
        seed = _normalized_seed(row)
        if method in STOCHASTIC_METHOD_CONFIG:
            expected_seed = replicate_id.removeprefix("generation_seed_")
            if seed != expected_seed or replicate_id != f"generation_seed_{seed}":
                raise ValueError(
                    f"Stochastic cost row has inconsistent seed/replicate: {context}, seed={seed!r}"
                )
        elif seed not in allowed_deterministic_seeds or replicate_id != "deterministic":
            raise ValueError(
                f"Deterministic cost row has an invalid seed/replicate: {context}, seed={seed!r}"
            )
        question_id = str(row.get("question_id", "")).strip()
        if not question_id:
            raise ValueError(f"Formal {row_kind} row lacks question_id: {context}")
        ids_by_context[context].add(question_id)
        row_counts_by_context[context] += 1

    observed_contexts = set(ids_by_context)
    if observed_contexts != expected_contexts:
        raise ValueError(
            f"Formal {grid.family} {row_kind} grid is incomplete or has extras; "
            f"missing={sorted(expected_contexts - observed_contexts)[:10]}, "
            f"extra={sorted(observed_contexts - expected_contexts)[:10]}"
        )
    for context, observed_ids in ids_by_context.items():
        expected_ids = set(selections[context[1]].question_ids)
        if observed_ids != expected_ids:
            raise ValueError(
                f"Formal {row_kind} context does not exactly cover published IDs: {context}; "
                f"missing={sorted(expected_ids - observed_ids)[:5]}, "
                f"extra={sorted(observed_ids - expected_ids)[:5]}"
            )
        if row_kind == "qa" and row_counts_by_context[context] != len(expected_ids):
            raise ValueError(f"Formal QA context contains duplicate question rows: {context}")
    for shared_key, observed_ids in shared_ids.items():
        expected_ids = set(selections[shared_key[1]].question_ids)
        if observed_ids != expected_ids:
            raise ValueError(f"Shared-KG group does not exactly cover published IDs: {shared_key}")
    return {
        "comparison_family": grid.family,
        "matrix_key": grid.matrix_key,
        "datasets": list(grid.datasets),
        "selection": grid.selection,
        "retriever": grid.retriever,
        "backbones": list(grid.backbones),
        "methods": list(grid.methods),
        "replicates_by_method": {
            method: list(grid.replicates_by_method[method]) for method in grid.methods
        },
        "expected_system_contexts": len(expected_contexts),
        "observed_system_contexts": len(observed_contexts),
        "shared_kg_groups": len(shared_ids),
        "shared_kg_rows": shared_rows,
        "question_counts": {
            dataset: len(selections[dataset].question_ids) for dataset in grid.datasets
        },
        "question_ids_sha256": {
            dataset: stable_hash(selections[dataset].question_ids) for dataset in grid.datasets
        },
    }
