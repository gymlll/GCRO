#!/usr/bin/env python3
"""Build and execute the frozen Phase A--C revision campaign without a shell.

Phase A, Phase B, Gate 1, and Gate 2 are executable.  Gate 3 becomes executable
only when both an author-released LightRAG worker configuration and an explicit
primary small-backbone reference are supplied.  Without both, every valid Gate
3 reference branch is emitted as an unexecuted plan; this orchestrator never
guesses that scientific choice.  Phase B stops at the gate prerequisites and
does not precompute primary-test or ablation results before the gates decide
which claims continue.

Every executable child is launched through ``scripts/run_with_evidence.py``.
Completed outputs are checksum/manifest validated and reused; they are never
overwritten.  Question-level checkpoint stores are reused only with
``--resume``.  No command is passed through a shell.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import yaml

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection, subset_applies_to_dataset
from gcro.experiments.gates import GateMatrixKey, frozen_gate_protocol
from gcro.io import (
    file_sha256,
    iter_jsonl,
    read_json,
    stable_hash,
    validate_artifact,
    write_json_artifact,
)

CAMPAIGN_ROOT = Path("/data/gaiyiming/gcro_tcss_revision_20260905")
PHASE_ORDER = {"A": 0, "B": 1, "C": 2}
ROOT_SELECTIONS = {"tune", "test"}
OFFICIAL_RUN_NAMESPACE_ENV = "GCRO_OFFICIAL_RUN_NAMESPACE"
EXECUTION_LOCK_NAME = "formal_campaign.execution.lock"

GATE_EXPANSION_KINDS = {
    "gate1_inconclusive_expansion": "gate1_constraint_validity",
    "gate2_inconclusive_expansion": "gate2_graph_contribution",
    "gate3_inconclusive_expansion": "gate3_large_backbone",
}


@dataclass(frozen=True, order=True)
class ModelContext:
    dataset: str
    selection: str
    retriever: str
    model: str


@dataclass(frozen=True)
class OutputSpec:
    path: str
    stage: str | None = None

    @property
    def resolved(self) -> Path:
        return Path(self.path)


@dataclass
class CampaignTask:
    task_id: str
    phase: str
    category: str
    argv: list[str]
    outputs: list[OutputSpec]
    dependencies: list[str] = field(default_factory=list)
    required_inputs: list[OutputSpec] = field(default_factory=list)
    checkpoint_roots: list[str] = field(default_factory=list)
    environment: dict[str, str] = field(default_factory=dict)
    execution_policy: str = "automatic"
    blockers: list[str] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    alternative_group: str | None = None


@dataclass(frozen=True)
class CampaignPaths:
    root: Path
    artifact_root: Path
    run_root: Path
    results_root: Path
    evidence_root: Path
    log_root: Path
    ledger: Path
    project_root: Path
    config: Path
    matrix: Path
    dag: Path
    python: Path


@dataclass
class Campaign:
    campaign_kind: str
    config: ExperimentConfig
    matrix: dict[str, Any]
    paths: CampaignPaths
    tasks: list[CampaignTask]
    selection_pairs: list[tuple[str, str]]
    retrieval_pairs: list[tuple[str, str]]
    graph_contexts: list[ModelContext]
    no_graph_contexts: list[ModelContext]
    no_path_contexts: list[ModelContext]
    graph_pairs: list[tuple[str, str]]
    gate3_small_reference_models: list[str]
    gate_trigger_provenance: dict[str, str] | None
    workers: int
    resume: bool


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"YAML root must be an object: {path}")
    return value


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


@contextmanager
def _single_writer_execution_lock(
    lock_path: Path, *, campaign_kind: str, phase: str
) -> Iterator[None]:
    """Hold the cross-campaign, non-blocking formal-execution writer lock."""

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+", encoding="utf-8")
    locked = False
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError as exc:
            handle.seek(0)
            owner = handle.read().strip() or "owner metadata unavailable"
            raise RuntimeError(
                f"Another formal campaign execution holds {lock_path}: {owner}"
            ) from exc
        handle.seek(0)
        handle.truncate()
        json.dump(
            {
                "campaign_kind": campaign_kind,
                "phase": phase,
                "pid": os.getpid(),
                "state": "running",
            },
            handle,
            ensure_ascii=False,
            sort_keys=True,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        yield
    finally:
        if locked:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _attach_official_run_namespaces(
    tasks: Sequence[CampaignTask], *, campaign_identity: str, namespace_prefix: str = "pre-gate"
) -> None:
    """Freeze a unique official-worker namespace into every baseline task environment."""

    observed: set[str] = set()
    for task in tasks:
        if "--official-adapter-config" not in task.argv:
            continue
        namespace = f"{namespace_prefix}-{campaign_identity[:16]}-{task.phase}-{task.task_id}"
        if namespace in observed:
            raise RuntimeError(f"Official run namespace collision: {namespace}")
        observed.add(namespace)
        existing = task.environment.get(OFFICIAL_RUN_NAMESPACE_ENV)
        if existing is not None and existing != namespace:
            raise ValueError(f"Task {task.task_id} overrides reserved {OFFICIAL_RUN_NAMESPACE_ENV}")
        task.environment[OFFICIAL_RUN_NAMESPACE_ENV] = namespace


def _require_list(value: object, *, label: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item for item in value)
    ):
        raise ValueError(f"{label} must be a non-empty string list")
    return list(value)


def _matrix_block(matrix: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = matrix.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"Missing experiment matrix block: {name}")
    return value


def _root_split(config: ExperimentConfig, selection: str) -> str:
    if selection in ROOT_SELECTIONS:
        return selection
    subsets = config.require("splits.subsets")
    if selection in subsets and subsets[selection].get("root_split") == "gate_dev":
        return "gate_dev"
    seen: set[str] = set()
    cursor = selection
    while cursor not in ROOT_SELECTIONS:
        if cursor in seen or cursor not in subsets:
            raise ValueError(f"Unknown or cyclic frozen selection: {selection}")
        seen.add(cursor)
        cursor = str(subsets[cursor]["parent"])
    return cursor


def _selection_size(config: ExperimentConfig, selection: str) -> int:
    if selection == "tune":
        return int(config.require("splits.tune_size"))
    if selection == "test":
        return int(config.require("splits.test_size"))
    return int(config.require(f"splits.subsets.{selection}.size"))


def _selection_parent(config: ExperimentConfig, selection: str) -> str:
    if selection in ROOT_SELECTIONS:
        return "source"
    return str(config.require(f"splits.subsets.{selection}.parent"))


def _dataset_supports_selection(config: ExperimentConfig, dataset: str, selection: str) -> bool:
    if selection in ROOT_SELECTIONS:
        return True
    spec = config.require(f"splits.subsets.{selection}")
    if not isinstance(spec, dict):
        raise ValueError(f"Frozen subset specification must be an object: {selection}")
    return subset_applies_to_dataset(dataset=dataset, name=selection, spec=spec)


def _context_path_parts(context: ModelContext) -> tuple[str, str, str, str]:
    return context.model, context.retriever, context.dataset, context.selection


def _prepared_path(
    paths: CampaignPaths, config: ExperimentConfig, dataset: str, selection: str
) -> Path:
    return (
        paths.artifact_root
        / "data"
        / dataset
        / "prepared"
        / f"{_root_split(config, selection)}.jsonl"
    )


def _ids_path(paths: CampaignPaths, dataset: str, selection: str) -> Path:
    return paths.artifact_root / "data" / dataset / "ids" / f"{selection}.json"


def _materialized_path(paths: CampaignPaths, dataset: str, selection: str) -> Path:
    return paths.artifact_root / "data" / dataset / "materialized" / f"{selection}.jsonl"


def _examples_path(
    paths: CampaignPaths, config: ExperimentConfig, dataset: str, selection: str
) -> Path:
    if selection in ROOT_SELECTIONS:
        return _prepared_path(paths, config, dataset, selection)
    return _materialized_path(paths, dataset, selection)


def _retrieval_path(
    paths: CampaignPaths, dataset: str, selection: str, retriever: str = "bm25"
) -> Path:
    return paths.artifact_root / "retrieval" / retriever / dataset / f"{selection}.jsonl"


def _graph_root(
    paths: CampaignPaths, config: ExperimentConfig, dataset: str, selection: str, retriever: str
) -> Path:
    return (
        paths.artifact_root
        / "graphs"
        / str(config.require("kg.cache_namespace"))
        / retriever
        / dataset
        / selection
    )


def _graph_path(
    paths: CampaignPaths, config: ExperimentConfig, dataset: str, selection: str, retriever: str
) -> Path:
    return _graph_root(paths, config, dataset, selection, retriever) / "records.jsonl"


def _candidate_root(paths: CampaignPaths, context: ModelContext, mode: str) -> Path:
    model, retriever, dataset, selection = _context_path_parts(context)
    return paths.artifact_root / "candidates" / mode / model / retriever / dataset / selection


def _candidate_path(paths: CampaignPaths, context: ModelContext, mode: str) -> Path:
    return _candidate_root(paths, context, mode) / "candidates.jsonl"


def _regeneration_root(
    paths: CampaignPaths, context: ModelContext, candidate_mode: str, policy_mode: str
) -> Path:
    model, retriever, dataset, selection = _context_path_parts(context)
    return (
        paths.artifact_root
        / "candidates"
        / "restricted"
        / policy_mode
        / candidate_mode
        / model
        / retriever
        / dataset
        / selection
    )


def _regeneration_path(
    paths: CampaignPaths,
    context: ModelContext,
    candidate_mode: str = "graph",
    policy_mode: str = "standard",
) -> Path:
    return _regeneration_root(paths, context, candidate_mode, policy_mode) / "records.jsonl"


def _weights_path(paths: CampaignPaths) -> Path:
    return paths.artifact_root / "scoring" / "global_pooled_tune" / "weights.json"


def _script(paths: CampaignPaths, name: str) -> str:
    path = paths.project_root / "scripts" / name
    if not path.is_file():
        raise FileNotFoundError(f"Campaign entrypoint is missing: {path}")
    return str(path)


def _discover_selection_pairs(
    config: ExperimentConfig, matrix: Mapping[str, Any]
) -> list[tuple[str, str]]:
    configured_datasets = set(config.require("datasets"))
    known_selections = ROOT_SELECTIONS | set(config.require("splits.subsets"))
    pairs: set[tuple[str, str]] = set()
    for experiment_name, raw in matrix.items():
        if not isinstance(raw, Mapping) or str(raw.get("priority", "")) != "P0":
            continue
        datasets = raw.get("datasets")
        if not isinstance(datasets, list):
            continue
        dataset_names = [str(dataset) for dataset in datasets]
        if not set(dataset_names) <= configured_datasets:
            raise ValueError(f"{experiment_name} references an unknown dataset")
        selections: list[str] = []
        if isinstance(raw.get("selection"), str):
            selections.append(str(raw["selection"]))
        conditional = raw.get("conditional_diagnostic")
        if isinstance(conditional, Mapping) and isinstance(conditional.get("selection"), str):
            selections.append(str(conditional["selection"]))
        expansion = raw.get("inconclusive_expansion")
        if isinstance(expansion, Mapping) and isinstance(expansion.get("selection"), str):
            selections.append(str(expansion["selection"]))
        if isinstance(raw.get("manual_audit_selection"), str):
            selections.append(str(raw["manual_audit_selection"]))
        for selection in selections:
            if selection not in known_selections:
                raise ValueError(f"{experiment_name} references unknown selection {selection}")
            for dataset in dataset_names:
                if _dataset_supports_selection(config, dataset, selection):
                    pairs.add((dataset, selection))
    return sorted(pairs)


def _contexts_for_method(
    matrix: Mapping[str, Any],
    method: str,
    *,
    primary_retriever: str,
) -> set[ModelContext]:
    contexts: set[ModelContext] = set()
    for experiment_name, raw in matrix.items():
        if not isinstance(raw, Mapping) or str(raw.get("priority", "")) != "P0":
            continue
        methods = raw.get("methods")
        if not isinstance(methods, list) or method not in {str(value) for value in methods}:
            continue
        datasets = _require_list(raw.get("datasets"), label=f"{experiment_name}.datasets")
        backbones = _require_list(raw.get("backbones"), label=f"{experiment_name}.backbones")
        selection = str(raw.get("selection", ""))
        retriever = str(raw.get("retriever", ""))
        if not selection or retriever != primary_retriever:
            raise ValueError(
                f"{experiment_name} must use frozen primary retriever {primary_retriever}"
            )
        contexts.update(
            ModelContext(dataset, selection, retriever, model)
            for dataset in datasets
            for model in backbones
        )
    return contexts


def _frozen_contexts(
    config: ExperimentConfig,
    matrix: Mapping[str, Any],
    gate3_small_reference_model: str | None,
) -> tuple[set[ModelContext], set[ModelContext], set[ModelContext]]:
    primary_retriever = str(config.require("retrieval.primary.name"))
    if primary_retriever != "bm25":
        raise ValueError("Phase A--C requires the frozen primary BM25 retriever")
    primary = _matrix_block(matrix, "primary_qa")
    tuning_datasets = _require_list(primary.get("datasets"), label="primary_qa.datasets")
    tuning_models = _require_list(primary.get("backbones"), label="primary_qa.backbones")
    if str(primary.get("retriever")) != primary_retriever:
        raise ValueError("primary_qa retriever differs from retrieval.primary")

    # Global tuning is the only pre-gate cross-dataset work.  Do not derive this
    # cache from every P0 table: primary-test and ablation contexts belong to the
    # later full campaign, after the frozen gate decisions.
    graph = {
        ModelContext(dataset, "tune", primary_retriever, model)
        for dataset in tuning_datasets
        for model in tuning_models
    }
    no_graph: set[ModelContext] = set()

    gate1 = _matrix_block(matrix, "gate1_constraint_validity")
    gate2 = _matrix_block(matrix, "gate2_graph_contribution")
    gate1_contexts = {
        ModelContext(dataset, str(gate1["selection"]), str(gate1["retriever"]), model)
        for dataset in _require_list(gate1.get("datasets"), label="gate1.datasets")
        for model in _require_list(gate1.get("backbones"), label="gate1.backbones")
    }
    gate2_contexts = {
        ModelContext(dataset, str(gate2["selection"]), str(gate2["retriever"]), model)
        for dataset in _require_list(gate2.get("datasets"), label="gate2.datasets")
        for model in _require_list(gate2.get("backbones"), label="gate2.backbones")
    }
    if gate1_contexts != gate2_contexts or any(
        context.retriever != primary_retriever for context in gate1_contexts
    ):
        raise ValueError("Gate 1/2 must share the frozen HotpotQA/BM25/backbone context")
    graph.update(gate1_contexts)
    if "multi_prompt_no_graph" in set(_require_list(gate2.get("methods"), label="gate2.methods")):
        no_graph.update(gate2_contexts)
    # The Phase A--C contract explicitly asks that graph_no_path and its
    # restricted-regeneration branch be cached.  Keep it on the already-frozen
    # Gate-1/2 subset; never expand it to held-out primary-test ablations here.
    no_path = set(gate1_contexts)

    gate3 = _matrix_block(matrix, "gate3_large_backbone")
    gate3_large = {
        ModelContext(dataset, str(gate3["selection"]), str(gate3["retriever"]), model)
        for dataset in _require_list(gate3.get("datasets"), label="gate3.datasets")
        for model in _require_list(gate3.get("backbones"), label="gate3.backbones")
    }
    if any(context.retriever != primary_retriever for context in gate3_large):
        raise ValueError("Gate 3 must use the frozen primary BM25 retriever")
    graph.update(gate3_large)
    if "multi_prompt_no_graph" in set(_require_list(gate3.get("methods"), label="gate3.methods")):
        no_graph.update(gate3_large)

    if gate3_small_reference_model is not None:
        if gate3_small_reference_model not in tuning_models:
            raise ValueError(
                "--gate3-small-reference-model must be one of primary_qa.backbones: "
                f"{tuning_models}"
            )
        graph.update(
            ModelContext(
                dataset,
                str(gate3["selection"]),
                str(gate3["retriever"]),
                gate3_small_reference_model,
            )
            for dataset in _require_list(gate3.get("datasets"), label="gate3.datasets")
        )
        no_graph.update(
            ModelContext(
                dataset,
                str(gate3["selection"]),
                str(gate3["retriever"]),
                gate3_small_reference_model,
            )
            for dataset in _require_list(gate3.get("datasets"), label="gate3.datasets")
        )
    return graph, no_graph, no_path


def _validate_official_adapter_config(
    path: Path,
    *,
    required_methods: Sequence[str],
    workers: int,
) -> None:
    """Fail before planning an executable Gate 3 around a malformed adapter file."""

    if not path.is_file():
        raise FileNotFoundError(f"Official adapter config does not exist: {path}")
    raw = read_json(path)
    if not isinstance(raw, dict):
        raise ValueError("Official adapter config must be a JSON object keyed by method")
    missing = sorted(set(required_methods) - set(raw))
    if missing:
        raise ValueError(f"Official adapter config is missing Gate-3 methods: {missing}")
    for method, value in raw.items():
        if not isinstance(method, str) or not isinstance(value, dict):
            raise ValueError("Every official adapter entry must map a method name to an object")
        command = value.get("command")
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(part, str) and part and "\x00" not in part for part in command)
        ):
            raise ValueError(f"Official adapter {method}.command must be a non-empty argv list")
        executable = Path(command[0])
        if executable.is_absolute() and (
            not executable.is_file() or not os.access(executable, os.X_OK)
        ):
            raise ValueError(f"Official adapter {method} executable is unavailable: {executable}")
        timeout = value.get("timeout_seconds", 3600.0)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError(f"Official adapter {method}.timeout_seconds must be positive")
        environment = value.get("environment")
        if environment is not None and (
            not isinstance(environment, dict)
            or not all(
                isinstance(key, str) and isinstance(item, str) for key, item in environment.items()
            )
        ):
            raise ValueError(f"Official adapter {method}.environment must map strings to strings")
        if isinstance(environment, Mapping) and OFFICIAL_RUN_NAMESPACE_ENV in environment:
            raise ValueError(
                f"Official adapter {method}.environment may not override reserved "
                f"{OFFICIAL_RUN_NAMESPACE_ENV}"
            )
        if workers > 1 and method in required_methods:
            roots: list[str] = []
            for index, part in enumerate(command):
                if part == "--workspace-root" and index + 1 < len(command):
                    roots.append(command[index + 1])
                elif part.startswith("--workspace-root="):
                    roots.append(part.partition("=")[2])
            if len(roots) != 1 or not roots[0]:
                raise ValueError(
                    f"Parallel official adapter {method} requires exactly one --workspace-root"
                )
            if not _inside(Path(roots[0]), CAMPAIGN_ROOT):
                raise ValueError(
                    f"Official adapter {method} workspace must stay inside campaign root"
                )


def _validate_campaign_dependencies(tasks: Sequence[CampaignTask]) -> None:
    """Check that executable required artifacts are connected by a forward-only DAG."""

    by_id = {task.task_id: task for task in tasks}
    indices = {task.task_id: index for index, task in enumerate(tasks)}
    output_owners = {
        output.resolved.resolve(): task.task_id for task in tasks for output in task.outputs
    }
    ancestors: dict[str, set[str]] = {}
    for task in tasks:
        if len(task.dependencies) != len(set(task.dependencies)):
            raise ValueError(f"Task has duplicate dependencies: {task.task_id}")
        resolved: set[str] = set()
        for dependency in task.dependencies:
            producer = by_id.get(dependency)
            if producer is None:
                if task.execution_policy == "automatic":
                    raise ValueError(
                        f"Automatic task {task.task_id} has unknown dependency {dependency}"
                    )
                continue
            if indices[dependency] >= indices[task.task_id]:
                raise ValueError(
                    f"Dependency must precede consumer: {dependency} -> {task.task_id}"
                )
            if PHASE_ORDER[producer.phase] > PHASE_ORDER[task.phase]:
                raise ValueError(f"Dependency points backward across phases: {dependency}")
            resolved.add(dependency)
            resolved.update(ancestors[dependency])
        ancestors[task.task_id] = resolved
        if task.execution_policy != "automatic":
            continue
        for required in task.required_inputs:
            owner = output_owners.get(required.resolved.resolve())
            if owner is not None and owner not in resolved:
                raise ValueError(
                    f"Automatic task {task.task_id} consumes {required.path} without a DAG "
                    f"path from producer {owner}"
                )


def _validate_pre_gate_scope(matrix: Mapping[str, Any], tasks: Sequence[CampaignTask]) -> None:
    """Keep model/evaluation work off the full held-out test split before gate decisions."""

    allowed = {
        "tune",
        "gate_expanded",
        str(_matrix_block(matrix, "gate1_constraint_validity")["selection"]),
        str(_matrix_block(matrix, "gate3_large_backbone")["selection"]),
    }
    for task in tasks:
        if task.phase not in {"B", "C"}:
            continue
        selection = task.context.get("selection")
        if selection is not None and str(selection) not in allowed:
            raise ValueError(
                f"Pre-gate task escaped the frozen tune/gate subsets: {task.task_id}={selection}"
            )
        for index, argument in enumerate(task.argv[:-1]):
            if argument == "--selection" and task.argv[index + 1] == "test":
                raise ValueError(f"Pre-gate task attempts a full-test experiment: {task.task_id}")


def _task(
    *,
    task_id: str,
    phase: str,
    category: str,
    argv: Sequence[str],
    outputs: Sequence[OutputSpec],
    **kwargs: Any,
) -> CampaignTask:
    if phase not in PHASE_ORDER:
        raise ValueError(f"Unknown phase: {phase}")
    if any(character in task_id for character in "/\\"):
        raise ValueError(f"Unsafe task id: {task_id}")
    return CampaignTask(
        task_id=task_id,
        phase=phase,
        category=category,
        argv=list(argv),
        outputs=list(outputs),
        **kwargs,
    )


def _phase_a_tasks(
    config: ExperimentConfig,
    matrix: Mapping[str, Any],
    paths: CampaignPaths,
    selection_pairs: Sequence[tuple[str, str]],
    retrieval_pairs: Sequence[tuple[str, str]],
) -> list[CampaignTask]:
    tasks: list[CampaignTask] = []
    preflight = paths.artifact_root / "plans" / "campaign_p0_preflight.json"
    tasks.append(
        _task(
            task_id="a00_preflight_matrix",
            phase="A",
            category="preflight",
            argv=[
                str(paths.python),
                _script(paths, "plan_experiment_matrix.py"),
                "--config",
                str(paths.config),
                "--matrix",
                str(paths.matrix),
                "--dag",
                str(paths.dag),
                "--priority",
                "P0",
                "--artifact-root",
                str(paths.artifact_root),
                "--output",
                str(preflight),
            ],
            outputs=[OutputSpec(str(preflight))],
            required_inputs=[
                OutputSpec(str(paths.config)),
                OutputSpec(str(paths.matrix)),
                OutputSpec(str(paths.dag)),
            ],
            context={"config_hash": config.hash, "require_selections": False},
        )
    )

    prepare_outputs: list[OutputSpec] = [
        OutputSpec(str(paths.artifact_root / "data" / "preparation_manifest.json"))
    ]
    datasets = list(config.require("datasets"))
    for dataset in datasets:
        prepare_outputs.extend(
            [
                OutputSpec(
                    str(paths.artifact_root / "data" / dataset / "preparation_manifest.json")
                ),
                OutputSpec(str(paths.artifact_root / "data" / dataset / "split_manifest.json")),
                OutputSpec(str(_prepared_path(paths, config, dataset, "tune")), "prepare_dataset"),
                OutputSpec(str(_prepared_path(paths, config, dataset, "test")), "prepare_dataset"),
            ]
        )
        for selection in ["tune", "test", *config.require("splits.subsets")]:
            if _dataset_supports_selection(config, dataset, selection):
                prepare_outputs.append(OutputSpec(str(_ids_path(paths, dataset, selection))))
                if _root_split(config, selection) == "gate_dev":
                    prepare_outputs.append(OutputSpec(
                        str(_prepared_path(paths, config, dataset, selection)), "prepare_dataset"
                    ))
    prepare_argv = [
        str(paths.python),
        _script(paths, "prepare_data.py"),
        "--config",
        str(paths.config),
        "--output-root",
        str(paths.artifact_root / "data"),
    ]
    for dataset in datasets:
        prepare_argv.extend(["--dataset", dataset])
    tasks.append(
        _task(
            task_id="a01_prepare_data",
            phase="A",
            category="prepare_data",
            argv=prepare_argv,
            outputs=prepare_outputs,
            dependencies=["a00_preflight_matrix"],
            required_inputs=[
                OutputSpec(str(paths.config)),
                *[
                    OutputSpec(str(Path(config.require(f"datasets.{dataset}.source")).resolve()))
                    for dataset in datasets
                ],
            ],
            context={"datasets": datasets},
        )
    )

    for dataset, selection in selection_pairs:
        if selection in ROOT_SELECTIONS:
            continue
        output = _materialized_path(paths, dataset, selection)
        prepared = _prepared_path(paths, config, dataset, selection)
        ids = _ids_path(paths, dataset, selection)
        tasks.append(
            _task(
                task_id=f"a10_materialize_{dataset}_{selection}",
                phase="A",
                category="materialize_selection",
                argv=[
                    str(paths.python),
                    _script(paths, "materialize_selection.py"),
                    "--prepared",
                    str(prepared),
                    "--ids",
                    str(ids),
                    "--output",
                    str(output),
                ],
                outputs=[OutputSpec(str(output), "materialize_selection")],
                dependencies=["a01_prepare_data"],
                required_inputs=[
                    OutputSpec(str(prepared), "prepare_dataset"),
                    OutputSpec(str(ids)),
                ],
                context={"dataset": dataset, "selection": selection},
            )
        )

    ready = paths.artifact_root / "plans" / "campaign_p0_selections_ready.json"
    materialization_ids = [
        task.task_id for task in tasks if task.category == "materialize_selection"
    ]
    tasks.append(
        _task(
            task_id="a20_preflight_frozen_selections",
            phase="A",
            category="preflight",
            argv=[
                str(paths.python),
                _script(paths, "plan_experiment_matrix.py"),
                "--config",
                str(paths.config),
                "--matrix",
                str(paths.matrix),
                "--dag",
                str(paths.dag),
                "--priority",
                "P0",
                "--artifact-root",
                str(paths.artifact_root),
                "--require-selections",
                "--output",
                str(ready),
            ],
            outputs=[OutputSpec(str(ready))],
            dependencies=["a01_prepare_data", *materialization_ids],
            required_inputs=[
                OutputSpec(str(paths.config)),
                OutputSpec(str(paths.matrix)),
                OutputSpec(str(paths.dag)),
            ],
            context={"config_hash": config.hash, "require_selections": True},
        )
    )

    for dataset, selection in retrieval_pairs:
        output = _retrieval_path(paths, dataset, selection)
        tasks.append(
            _task(
                task_id=f"a30_retrieval_bm25_{dataset}_{selection}",
                phase="A",
                category="retrieval_bm25",
                argv=[
                    str(paths.python),
                    _script(paths, "build_retrieval_cache.py"),
                    "--config",
                    str(paths.config),
                    "--data-root",
                    str(paths.artifact_root / "data"),
                    "--output-root",
                    str(paths.artifact_root / "retrieval"),
                    "--dataset",
                    dataset,
                    "--selection",
                    selection,
                    "--retriever",
                    "bm25",
                ],
                outputs=[OutputSpec(str(output), "retrieval_bm25")],
                dependencies=["a20_preflight_frozen_selections"],
                required_inputs=[
                    OutputSpec(str(paths.config)),
                    OutputSpec(
                        str(_prepared_path(paths, config, dataset, selection)), "prepare_dataset"
                    ),
                    OutputSpec(str(_ids_path(paths, dataset, selection))),
                ],
                context={"dataset": dataset, "selection": selection, "retriever": "bm25"},
            )
        )
    return tasks


def _phase_b_tasks(
    config: ExperimentConfig,
    matrix: Mapping[str, Any],
    paths: CampaignPaths,
    graph_contexts: Sequence[ModelContext],
    no_graph_contexts: Sequence[ModelContext],
    no_path_contexts: Sequence[ModelContext],
    graph_pairs: Sequence[tuple[str, str]],
    workers: int,
    include_global_tuning: bool = True,
) -> list[CampaignTask]:
    tasks: list[CampaignTask] = []
    graph_task_ids: dict[tuple[str, str], str] = {}
    for dataset, selection in graph_pairs:
        stage_root = _graph_root(paths, config, dataset, selection, "bm25")
        task_id = f"b10_graph_fixed7b_{dataset}_{selection}"
        graph_task_ids[(dataset, selection)] = task_id
        tasks.append(
            _task(
                task_id=task_id,
                phase="B",
                category="extract_fixed_7b_graph",
                argv=[
                    str(paths.python),
                    _script(paths, "extract_kg.py"),
                    "--config",
                    str(paths.config),
                    "--dataset",
                    dataset,
                    "--selection",
                    selection,
                    "--retriever",
                    "bm25",
                    "--data-root",
                    str(paths.artifact_root / "data"),
                    "--retrieval-root",
                    str(paths.artifact_root / "retrieval"),
                    "--output-root",
                    str(paths.artifact_root / "graphs"),
                    "--workers",
                    str(workers),
                ],
                outputs=[
                    OutputSpec(str(stage_root / "records.jsonl"), "extract_kg"),
                    OutputSpec(str(stage_root / "usage.jsonl"), "extract_kg_usage"),
                ],
                dependencies=[f"a30_retrieval_bm25_{dataset}_{selection}"],
                required_inputs=[
                    OutputSpec(str(paths.config)),
                    OutputSpec(
                        str(_prepared_path(paths, config, dataset, selection)), "prepare_dataset"
                    ),
                    OutputSpec(str(_ids_path(paths, dataset, selection))),
                    OutputSpec(str(_retrieval_path(paths, dataset, selection)), "retrieval_bm25"),
                ],
                checkpoint_roots=[str(stage_root / "items"), str(stage_root / "usage" / "items")],
                context={"dataset": dataset, "selection": selection, "retriever": "bm25"},
            )
        )

    candidate_task_ids: dict[tuple[ModelContext, str], str] = {}
    for mode, contexts in (
        ("graph", graph_contexts),
        ("no_graph", no_graph_contexts),
        ("graph_no_path", no_path_contexts),
    ):
        for context in contexts:
            stage_root = _candidate_root(paths, context, mode)
            task_id = (
                f"b20_candidates_{mode}_{context.model}_{context.retriever}_"
                f"{context.dataset}_{context.selection}"
            )
            candidate_task_ids[(context, mode)] = task_id
            required = [
                OutputSpec(str(paths.config)),
                OutputSpec(
                    str(_prepared_path(paths, config, context.dataset, context.selection)),
                    "prepare_dataset",
                ),
                OutputSpec(str(_ids_path(paths, context.dataset, context.selection))),
                OutputSpec(
                    str(
                        _retrieval_path(
                            paths, context.dataset, context.selection, context.retriever
                        )
                    ),
                    f"retrieval_{context.retriever}",
                ),
            ]
            dependencies: list[str] = [f"a30_retrieval_bm25_{context.dataset}_{context.selection}"]
            if mode != "no_graph":
                required.append(
                    OutputSpec(
                        str(
                            _graph_path(
                                paths, config, context.dataset, context.selection, context.retriever
                            )
                        ),
                        "extract_kg",
                    )
                )
                dependencies.append(graph_task_ids[(context.dataset, context.selection)])
            tasks.append(
                _task(
                    task_id=task_id,
                    phase="B",
                    category=f"generate_candidates_{mode}",
                    argv=[
                        str(paths.python),
                        _script(paths, "generate_candidates.py"),
                        "--config",
                        str(paths.config),
                        "--dataset",
                        context.dataset,
                        "--selection",
                        context.selection,
                        "--retriever",
                        context.retriever,
                        "--model",
                        context.model,
                        "--mode",
                        mode,
                        "--data-root",
                        str(paths.artifact_root / "data"),
                        "--retrieval-root",
                        str(paths.artifact_root / "retrieval"),
                        "--graph-root",
                        str(paths.artifact_root / "graphs"),
                        "--output-root",
                        str(paths.artifact_root / "candidates"),
                        "--workers",
                        str(workers),
                    ],
                    outputs=[
                        OutputSpec(str(stage_root / "candidates.jsonl"), "generate_candidates"),
                        OutputSpec(str(stage_root / "usage.jsonl"), "generate_candidates_usage"),
                    ],
                    dependencies=dependencies,
                    required_inputs=required,
                    checkpoint_roots=[
                        str(stage_root / "items"),
                        str(stage_root / "usage" / "items"),
                    ],
                    context={**asdict(context), "mode": mode},
                )
            )

    regeneration_task_ids: dict[tuple[ModelContext, str, str], str] = {}
    for candidate_mode, policy_mode, contexts in (
        ("graph", "standard", graph_contexts),
        ("graph_no_path", "no_path_information", no_path_contexts),
    ):
        for context in contexts:
            stage_root = _regeneration_root(paths, context, candidate_mode, policy_mode)
            task_id = (
                f"b30_regeneration_{policy_mode}_{context.model}_{context.retriever}_"
                f"{context.dataset}_{context.selection}"
            )
            regeneration_task_ids[(context, candidate_mode, policy_mode)] = task_id
            tasks.append(
                _task(
                    task_id=task_id,
                    phase="B",
                    category=f"restricted_regeneration_{policy_mode}",
                    argv=[
                        str(paths.python),
                        _script(paths, "generate_regeneration_candidates.py"),
                        "--config",
                        str(paths.config),
                        "--dataset",
                        context.dataset,
                        "--selection",
                        context.selection,
                        "--retriever",
                        context.retriever,
                        "--model",
                        context.model,
                        "--candidate-mode",
                        candidate_mode,
                        "--policy-mode",
                        policy_mode,
                        "--artifact-root",
                        str(paths.artifact_root),
                        "--output-root",
                        str(paths.artifact_root / "candidates" / "restricted"),
                        "--workers",
                        str(workers),
                    ],
                    outputs=[
                        OutputSpec(
                            str(stage_root / "records.jsonl"),
                            "generate_restricted_regeneration_candidates",
                        ),
                        OutputSpec(
                            str(stage_root / "usage.jsonl"),
                            "generate_restricted_regeneration_candidates_usage",
                        ),
                    ],
                    dependencies=[candidate_task_ids[(context, candidate_mode)]],
                    required_inputs=[
                        OutputSpec(str(paths.config)),
                        OutputSpec(
                            str(_prepared_path(paths, config, context.dataset, context.selection)),
                            "prepare_dataset",
                        ),
                        OutputSpec(str(_ids_path(paths, context.dataset, context.selection))),
                        OutputSpec(
                            str(
                                _retrieval_path(
                                    paths, context.dataset, context.selection, context.retriever
                                )
                            ),
                            f"retrieval_{context.retriever}",
                        ),
                        OutputSpec(
                            str(
                                _graph_path(
                                    paths,
                                    config,
                                    context.dataset,
                                    context.selection,
                                    context.retriever,
                                )
                            ),
                            "extract_kg",
                        ),
                        OutputSpec(
                            str(_candidate_path(paths, context, candidate_mode)),
                            "generate_candidates",
                        ),
                    ],
                    checkpoint_roots=[
                        str(stage_root / "items"),
                        str(stage_root / "usage" / "items"),
                    ],
                    context={
                        **asdict(context),
                        "candidate_mode": candidate_mode,
                        "policy_mode": policy_mode,
                    },
                )
            )

    if not include_global_tuning:
        return tasks

    primary = _matrix_block(matrix, "primary_qa")
    tune_argv = [
        str(paths.python),
        _script(paths, "tune_scorer.py"),
        "--config",
        str(paths.config),
        "--artifact-root",
        str(paths.artifact_root),
        "--regeneration-root",
        str(paths.artifact_root / "candidates" / "restricted"),
        "--retriever",
        str(config.require("retrieval.primary.name")),
        "--output",
        str(_weights_path(paths)),
    ]
    tune_required: list[OutputSpec] = []
    for dataset in _require_list(primary.get("datasets"), label="primary_qa.datasets"):
        tune_argv.extend(["--dataset", dataset])
        for model in _require_list(primary.get("backbones"), label="primary_qa.backbones"):
            context = ModelContext(dataset, "tune", "bm25", model)
            tune_required.extend(
                [
                    OutputSpec(
                        str(_candidate_path(paths, context, "graph")), "generate_candidates"
                    ),
                    OutputSpec(
                        str(_regeneration_path(paths, context)),
                        "generate_restricted_regeneration_candidates",
                    ),
                ]
            )
    for model in _require_list(primary.get("backbones"), label="primary_qa.backbones"):
        tune_argv.extend(["--model", model])
    trials = _weights_path(paths).with_name("weight_trials.jsonl")
    tasks.append(
        _task(
            task_id="b90_tune_global_scorer",
            phase="B",
            category="global_scorer_tuning",
            argv=tune_argv,
            outputs=[
                OutputSpec(str(_weights_path(paths)), "scorer_weights"),
                OutputSpec(str(trials), "scorer_weight_tuning"),
            ],
            dependencies=[
                regeneration_task_ids[
                    (ModelContext(dataset, "tune", "bm25", model), "graph", "standard")
                ]
                for dataset in _require_list(primary.get("datasets"), label="primary_qa.datasets")
                for model in _require_list(primary.get("backbones"), label="primary_qa.backbones")
            ],
            required_inputs=[OutputSpec(str(paths.config)), *tune_required],
            context={
                "datasets": _require_list(primary.get("datasets"), label="primary_qa.datasets"),
                "models": _require_list(primary.get("backbones"), label="primary_qa.backbones"),
                "retriever": "bm25",
                "selection": "tune",
            },
        )
    )
    return tasks


def _gate_expansion_retrieval_task(
    config: ExperimentConfig,
    paths: CampaignPaths,
) -> CampaignTask:
    """Build/reuse only the HotpotQA expanded-development BM25 cache for a Gate expansion.

    The initial Gate decision already requires the canonical data preparation
    artifacts.  Re-running ``prepare_data`` here would rewrite its shared root
    index and would unnecessarily touch the other benchmarks.
    """

    dataset = "hotpotqa"
    selection = "gate_expanded"
    output = _retrieval_path(paths, dataset, selection)
    return _task(
        task_id=f"a30_retrieval_bm25_{dataset}_{selection}",
        phase="A",
        category="retrieval_bm25",
        argv=[
            str(paths.python),
            _script(paths, "build_retrieval_cache.py"),
            "--config",
            str(paths.config),
            "--data-root",
            str(paths.artifact_root / "data"),
            "--output-root",
            str(paths.artifact_root / "retrieval"),
            "--dataset",
            dataset,
            "--selection",
            selection,
            "--retriever",
            "bm25",
        ],
        outputs=[OutputSpec(str(output), "retrieval_bm25")],
        required_inputs=[
            OutputSpec(str(paths.config)),
            OutputSpec(
                str(_prepared_path(paths, config, dataset, selection)),
                "prepare_dataset",
            ),
            OutputSpec(str(_ids_path(paths, dataset, selection))),
        ],
        context={"dataset": dataset, "selection": selection, "retriever": "bm25"},
    )


def _executor_config_path(paths: CampaignPaths, context: ModelContext) -> Path:
    return (
        paths.root
        / "environment"
        / "campaign_executor_configs"
        / context.model
        / context.retriever
        / context.dataset
        / f"{context.selection}.json"
    )


def _executor_payload(
    paths: CampaignPaths, config: ExperimentConfig, context: ModelContext
) -> dict[str, Any]:
    return {
        "experiment_config": str(paths.config),
        "config_override": None,
        "dataset": context.dataset,
        "split": _root_split(config, context.selection),
        "retriever": context.retriever,
        "model_id": context.model,
        "retrieval": str(
            _retrieval_path(paths, context.dataset, context.selection, context.retriever)
        ),
        "graphs": str(
            _graph_path(paths, config, context.dataset, context.selection, context.retriever)
        ),
        "candidates": str(_candidate_path(paths, context, "graph")),
        "regeneration_candidates": str(_regeneration_path(paths, context)),
        "weights": str(_weights_path(paths)),
    }


def _baseline_gate_tasks(
    *,
    config: ExperimentConfig,
    paths: CampaignPaths,
    gate_name: str,
    context: ModelContext,
    methods: Sequence[str],
    comparison_family: str,
    official_adapter_config: Path | None,
    workers: int,
    resume: bool,
    execution_policy: str = "automatic",
    blockers: Sequence[str] = (),
    alternative_group: str | None = None,
    weights_dependency: str | None = "b90_tune_global_scorer",
) -> tuple[list[CampaignTask], Path, Path, Path]:
    run_dir = (
        paths.run_root
        / "campaign"
        / "gates"
        / gate_name
        / context.model
        / context.retriever
        / context.dataset
        / context.selection
    )
    result_dir = (
        paths.results_root
        / "gates"
        / gate_name
        / context.model
        / context.retriever
        / context.dataset
        / context.selection
    )
    baseline = run_dir / "baseline_results.jsonl"
    usage = run_dir / "baseline_usage.jsonl"
    candidates = run_dir / "baseline_candidates.jsonl"
    checkpoint = run_dir / "checkpoints"
    executor_config = _executor_config_path(paths, context)
    examples_stage = (
        "prepare_dataset" if context.selection in ROOT_SELECTIONS else "materialize_selection"
    )
    argv = [
        str(paths.python),
        _script(paths, "run_baselines.py"),
        "--input",
        str(_examples_path(paths, config, context.dataset, context.selection)),
        "--selection-ids",
        str(_ids_path(paths, context.dataset, context.selection)),
        "--retrieval",
        str(_retrieval_path(paths, context.dataset, context.selection, context.retriever)),
        "--output",
        str(baseline),
        "--usage-output",
        str(usage),
        "--candidates-output",
        str(candidates),
        "--checkpoint-dir",
        str(checkpoint),
        "--model-id",
        context.model,
        "--deterministic-seed",
        str(config.require("seed")),
        "--self-consistency-seeds",
        ",".join(
            str(value) for value in config.require("baselines.self_consistency.generation_seeds")
        ),
        "--max-output-tokens",
        str(config.require("generation.max_output_tokens")),
        "--max-json-repairs",
        str(config.require("generation.max_json_repair_attempts")),
        "--retrieval-top-k",
        str(config.require("retrieval.primary.top_k")),
        "--workers",
        str(workers),
    ]
    if resume:
        checkpoint_index = argv.index("--model-id")
        argv.insert(checkpoint_index, "--resume-checkpoints")
    for method in methods:
        argv.extend(["--method", method])
    if "gcro" in methods:
        argv.extend(
            [
                "--gcro-executor-factory",
                "gcro.baselines.artifact_executor:artifact_executor_from_env",
            ]
        )
    if any(method.startswith(("graphrag_", "lightrag_")) for method in methods):
        if official_adapter_config is None:
            official_adapter_config = paths.root / "environment" / "official_baseline_workers.json"
        argv.extend(["--official-adapter-config", str(official_adapter_config)])

    common = {
        "execution_policy": execution_policy,
        "alternative_group": alternative_group,
        "environment": {"GCRO_EXECUTOR_CONFIG": str(executor_config)},
        "blockers": list(blockers),
    }
    required_inputs = [
        OutputSpec(str(paths.config)),
        OutputSpec(
            str(_examples_path(paths, config, context.dataset, context.selection)),
            examples_stage,
        ),
        OutputSpec(str(_ids_path(paths, context.dataset, context.selection))),
        OutputSpec(
            str(_retrieval_path(paths, context.dataset, context.selection, context.retriever)),
            f"retrieval_{context.retriever}",
        ),
        OutputSpec(
            str(_graph_path(paths, config, context.dataset, context.selection, context.retriever)),
            "extract_kg",
        ),
        OutputSpec(str(_candidate_path(paths, context, "graph")), "generate_candidates"),
        OutputSpec(
            str(_regeneration_path(paths, context)), "generate_restricted_regeneration_candidates"
        ),
        OutputSpec(str(_weights_path(paths)), "scorer_weights"),
    ]
    if any(method.startswith(("graphrag_", "lightrag_")) for method in methods):
        assert official_adapter_config is not None
        required_inputs.append(OutputSpec(str(official_adapter_config)))
    baseline_task = _task(
        task_id=(
            f"c10_{gate_name}_baselines_{context.model}_{context.retriever}_"
            f"{context.dataset}_{context.selection}"
        ),
        phase="C",
        category=f"{gate_name}_baselines",
        argv=argv,
        outputs=[
            OutputSpec(str(baseline), "run_baselines"),
            OutputSpec(str(usage), "run_baselines_usage_ledger"),
            OutputSpec(str(candidates), "run_baselines_candidates"),
        ],
        dependencies=[
            f"b30_regeneration_standard_{context.model}_{context.retriever}_"
            f"{context.dataset}_{context.selection}",
            *([weights_dependency] if weights_dependency is not None else []),
        ],
        required_inputs=required_inputs,
        checkpoint_roots=[str(checkpoint)],
        context={
            **asdict(context),
            "methods": list(methods),
            "executor_config_path": str(executor_config),
            "executor_config_payload": _executor_payload(paths, config, context),
        },
        **common,
    )
    qa = result_dir / "qa.json"
    scores = result_dir / "question_scores.jsonl"
    qa_task = _task(
        task_id=f"c20_{gate_name}_qa_{context.model}_{context.dataset}",
        phase="C",
        category=f"{gate_name}_qa_evaluation",
        argv=[
            str(paths.python),
            _script(paths, "evaluate_predictions.py"),
            "--examples",
            str(_examples_path(paths, config, context.dataset, context.selection)),
            "--predictions",
            str(baseline),
            "--selection-ids",
            str(_ids_path(paths, context.dataset, context.selection)),
            "--output",
            str(qa),
            "--scores-output",
            str(scores),
        ],
        outputs=[
            OutputSpec(str(qa), "evaluate_predictions"),
            OutputSpec(str(scores), "evaluate_predictions_question_scores"),
        ],
        dependencies=[baseline_task.task_id],
        required_inputs=[
            OutputSpec(str(paths.config)),
            OutputSpec(
                str(_examples_path(paths, config, context.dataset, context.selection)),
                examples_stage,
            ),
            OutputSpec(str(_ids_path(paths, context.dataset, context.selection))),
            OutputSpec(str(baseline), "run_baselines"),
        ],
        context={**asdict(context), "comparison_family": comparison_family},
        **common,
    )
    statistics = result_dir / "statistics_exact_match.json"
    stats_argv = [
        str(paths.python),
        _script(paths, "run_statistics.py"),
        "--scores",
        str(scores),
        "--metric",
        "exact_match",
        "--comparison-family",
        comparison_family,
        "--config",
        str(paths.config),
        "--matrix-config",
        str(paths.matrix),
        "--output",
        str(statistics),
    ]
    stats_task = _task(
        task_id=f"c30_{gate_name}_statistics_{context.model}_{context.dataset}",
        phase="C",
        category=f"{gate_name}_statistics",
        argv=stats_argv,
        outputs=[OutputSpec(str(statistics), "run_statistics")],
        dependencies=[qa_task.task_id],
        required_inputs=[
            OutputSpec(str(scores), "evaluate_predictions_question_scores"),
            OutputSpec(str(paths.config)),
            OutputSpec(str(paths.matrix)),
        ],
        context={**asdict(context), "comparison_family": comparison_family},
        **common,
    )
    return [baseline_task, qa_task, stats_task], candidates, scores, statistics


def _phase_c_tasks(
    config: ExperimentConfig,
    matrix: Mapping[str, Any],
    paths: CampaignPaths,
    workers: int,
    resume: bool,
    official_adapter_config: Path | None,
    selected_small_model: str | None,
) -> list[CampaignTask]:
    """Build executable Gate 1/2 and conditionally executable Gate 3 tasks."""

    tasks: list[CampaignTask] = []
    gate1 = _matrix_block(matrix, "gate1_constraint_validity")
    gate1_context = ModelContext(
        _require_list(gate1.get("datasets"), label="gate1.datasets")[0],
        str(gate1["selection"]),
        str(gate1["retriever"]),
        _require_list(gate1.get("backbones"), label="gate1.backbones")[0],
    )
    gcro_root = (
        paths.artifact_root
        / "method_runs"
        / "gcro"
        / gate1_context.model
        / gate1_context.retriever
        / gate1_context.dataset
        / gate1_context.selection
    )
    run_gcro = _task(
        task_id="c01_gate1_run_gcro",
        phase="C",
        category="gate1_gcro",
        argv=[
            str(paths.python),
            _script(paths, "run_gcro.py"),
            "--config",
            str(paths.config),
            "--dataset",
            gate1_context.dataset,
            "--selection",
            gate1_context.selection,
            "--retriever",
            gate1_context.retriever,
            "--model",
            gate1_context.model,
            "--weights",
            str(_weights_path(paths)),
            "--artifact-root",
            str(paths.artifact_root),
            "--output-root",
            str(paths.artifact_root / "method_runs" / "gcro"),
            "--workers",
            str(workers),
        ],
        outputs=[
            OutputSpec(str(gcro_root / "question_results.jsonl"), "run_gcro"),
            OutputSpec(str(gcro_root / "predictions.jsonl"), "gcro_predictions"),
            OutputSpec(str(gcro_root / "runtime_usage.jsonl"), "gcro_runtime_usage"),
        ],
        dependencies=[
            (
                f"b30_regeneration_standard_{gate1_context.model}_"
                f"{gate1_context.retriever}_{gate1_context.dataset}_{gate1_context.selection}"
            ),
            "b90_tune_global_scorer",
        ],
        required_inputs=[
            OutputSpec(str(paths.config)),
            OutputSpec(
                str(_prepared_path(paths, config, gate1_context.dataset, gate1_context.selection)),
                "prepare_dataset",
            ),
            OutputSpec(str(_ids_path(paths, gate1_context.dataset, gate1_context.selection))),
            OutputSpec(
                str(
                    _retrieval_path(
                        paths,
                        gate1_context.dataset,
                        gate1_context.selection,
                        gate1_context.retriever,
                    )
                ),
                f"retrieval_{gate1_context.retriever}",
            ),
            OutputSpec(
                str(
                    _graph_path(
                        paths,
                        config,
                        gate1_context.dataset,
                        gate1_context.selection,
                        gate1_context.retriever,
                    )
                ),
                "extract_kg",
            ),
            OutputSpec(str(_candidate_path(paths, gate1_context, "graph")), "generate_candidates"),
            OutputSpec(
                str(_regeneration_path(paths, gate1_context)),
                "generate_restricted_regeneration_candidates",
            ),
            OutputSpec(str(_weights_path(paths)), "scorer_weights"),
        ],
        checkpoint_roots=[str(gcro_root / "items"), str(gcro_root / "usage" / "items")],
        execution_policy="automatic",
        blockers=[],
        context=asdict(gate1_context),
    )
    tasks.append(run_gcro)
    gate1_output = paths.results_root / "gates" / "gate1_hotpotqa.json"
    tasks.append(
        _task(
            task_id="c02_gate1_decision",
            phase="C",
            category="gate1_evaluation",
            argv=[
                str(paths.python),
                _script(paths, "evaluate_gates.py"),
                "--config",
                str(paths.config),
                "--matrix-config",
                str(paths.matrix),
                "--output",
                str(gate1_output),
                "gate1",
                "--examples",
                str(_examples_path(paths, config, gate1_context.dataset, gate1_context.selection)),
                "--question-results",
                str(gcro_root / "question_results.jsonl"),
                "--selection-ids",
                str(_ids_path(paths, gate1_context.dataset, gate1_context.selection)),
            ],
            outputs=[OutputSpec(str(gate1_output), "evaluate_gate_decision")],
            dependencies=[run_gcro.task_id],
            required_inputs=[
                OutputSpec(str(paths.config)),
                OutputSpec(str(paths.matrix)),
                OutputSpec(
                    str(
                        _examples_path(
                            paths, config, gate1_context.dataset, gate1_context.selection
                        )
                    ),
                    "materialize_selection",
                ),
                OutputSpec(str(_ids_path(paths, gate1_context.dataset, gate1_context.selection))),
                OutputSpec(str(gcro_root / "question_results.jsonl"), "run_gcro"),
            ],
            execution_policy="automatic",
            blockers=[],
            context=asdict(gate1_context),
        )
    )

    gate2 = _matrix_block(matrix, "gate2_graph_contribution")
    gate2_context = ModelContext(
        _require_list(gate2.get("datasets"), label="gate2.datasets")[0],
        str(gate2["selection"]),
        str(gate2["retriever"]),
        _require_list(gate2.get("backbones"), label="gate2.backbones")[0],
    )
    gate2_tasks, gate2_candidates, _, gate2_statistics = _baseline_gate_tasks(
        config=config,
        paths=paths,
        gate_name="gate2",
        context=gate2_context,
        methods=_require_list(gate2.get("methods"), label="gate2.methods"),
        comparison_family="gate2",
        official_adapter_config=None,
        workers=workers,
        resume=resume,
        execution_policy="automatic",
    )
    tasks.extend(gate2_tasks)
    diversity = paths.results_root / "gates" / "gate2" / "diversity.json"
    diversity_task = _task(
        task_id="c35_gate2_diversity",
        phase="C",
        category="gate2_candidate_evaluation",
        argv=[
            str(paths.python),
            _script(paths, "evaluate_candidates.py"),
            "--config",
            str(paths.config),
            "--matrix-config",
            str(paths.matrix),
            "--candidates",
            str(gate2_candidates),
            "--selection-ids",
            str(_ids_path(paths, gate2_context.dataset, gate2_context.selection)),
            "--comparison-family",
            "gate2",
            "--output",
            str(diversity),
        ],
        outputs=[OutputSpec(str(diversity), "evaluate_candidate_diversity")],
        dependencies=[gate2_tasks[0].task_id],
        required_inputs=[
            OutputSpec(str(paths.config)),
            OutputSpec(str(paths.matrix)),
            OutputSpec(str(_ids_path(paths, gate2_context.dataset, gate2_context.selection))),
            OutputSpec(str(gate2_candidates), "run_baselines_candidates"),
        ],
        execution_policy="automatic",
        blockers=[],
        context=asdict(gate2_context),
    )
    tasks.append(diversity_task)
    gate2_output = paths.results_root / "gates" / "gate2_hotpotqa.json"
    tasks.append(
        _task(
            task_id="c40_gate2_decision",
            phase="C",
            category="gate2_evaluation",
            argv=[
                str(paths.python),
                _script(paths, "evaluate_gates.py"),
                "--config",
                str(paths.config),
                "--matrix-config",
                str(paths.matrix),
                "--output",
                str(gate2_output),
                "gate2",
                "--statistics",
                str(gate2_statistics),
                "--diversity",
                str(diversity),
                "--selection-ids",
                str(_ids_path(paths, gate2_context.dataset, gate2_context.selection)),
            ],
            outputs=[OutputSpec(str(gate2_output), "evaluate_gate_decision")],
            dependencies=[gate2_tasks[-1].task_id, diversity_task.task_id],
            required_inputs=[
                OutputSpec(str(paths.config)),
                OutputSpec(str(paths.matrix)),
                OutputSpec(str(_ids_path(paths, gate2_context.dataset, gate2_context.selection))),
                OutputSpec(str(gate2_statistics), "run_statistics"),
                OutputSpec(str(diversity), "evaluate_candidate_diversity"),
            ],
            execution_policy="automatic",
            blockers=[],
            context=asdict(gate2_context),
        )
    )

    gate3 = _matrix_block(matrix, "gate3_large_backbone")
    large_model = _require_list(gate3.get("backbones"), label="gate3.backbones")[0]
    allowed_small = _require_list(
        _matrix_block(matrix, "primary_qa").get("backbones"),
        label="primary_qa.backbones",
    )
    small_models = [selected_small_model] if selected_small_model else allowed_small
    gate3_executable = official_adapter_config is not None and selected_small_model is not None
    gate3_policy = "automatic" if gate3_executable else "plan_only"
    gate3_blockers: list[str] = []
    if official_adapter_config is None:
        gate3_blockers.append("supply --official-adapter-config under the campaign /data root")
    if selected_small_model is None:
        gate3_blockers.append(
            "select exactly one primary small-backbone reference with --gate3-small-reference-model"
        )
    gate3_methods = _require_list(gate3.get("methods"), label="gate3.methods")
    for dataset in _require_list(gate3.get("datasets"), label="gate3.datasets"):
        large_context = ModelContext(
            dataset, str(gate3["selection"]), str(gate3["retriever"]), large_model
        )
        large_tasks, _, _, large_statistics = _baseline_gate_tasks(
            config=config,
            paths=paths,
            gate_name="gate3_large",
            context=large_context,
            methods=gate3_methods,
            comparison_family="gate3",
            official_adapter_config=official_adapter_config,
            workers=workers,
            resume=resume,
            execution_policy=gate3_policy,
            blockers=gate3_blockers,
        )
        tasks.extend(large_tasks)
        for small_model in small_models:
            small_context = ModelContext(
                dataset,
                str(gate3["selection"]),
                str(gate3["retriever"]),
                str(small_model),
            )
            alternative_group = f"gate3_small_reference:{dataset}"
            small_tasks, _, _, small_statistics = _baseline_gate_tasks(
                config=config,
                paths=paths,
                gate_name="gate3_small_reference",
                context=small_context,
                methods=gate3_methods,
                comparison_family="gate3",
                official_adapter_config=official_adapter_config,
                workers=workers,
                resume=resume,
                execution_policy=gate3_policy,
                blockers=gate3_blockers,
                alternative_group=alternative_group,
            )
            # The statistics runner must explicitly enter the permitted small-reference mode.
            small_tasks[-1].argv.insert(
                small_tasks[-1].argv.index("--output"), "--gate3-small-reference"
            )
            tasks.extend(small_tasks)
            gate3_output = (
                paths.results_root
                / "gates"
                / "gate3"
                / dataset
                / f"decision_small_reference_{small_model}.json"
            )
            tasks.append(
                _task(
                    task_id=f"c90_gate3_decision_{dataset}_small_{small_model}",
                    phase="C",
                    category="gate3_evaluation",
                    argv=[
                        str(paths.python),
                        _script(paths, "evaluate_gates.py"),
                        "--config",
                        str(paths.config),
                        "--matrix-config",
                        str(paths.matrix),
                        "--output",
                        str(gate3_output),
                        "gate3",
                        "--statistics",
                        str(large_statistics),
                        "--small-backbone-statistics",
                        str(small_statistics),
                        "--small-backbone-model-id",
                        str(small_model),
                        "--selection-ids",
                        str(_ids_path(paths, dataset, str(gate3["selection"]))),
                    ],
                    outputs=[OutputSpec(str(gate3_output), "evaluate_gate_decision")],
                    dependencies=[large_tasks[-1].task_id, small_tasks[-1].task_id],
                    required_inputs=[
                        OutputSpec(str(paths.config)),
                        OutputSpec(str(paths.matrix)),
                        OutputSpec(str(_ids_path(paths, dataset, str(gate3["selection"])))),
                        OutputSpec(str(large_statistics), "run_statistics"),
                        OutputSpec(str(small_statistics), "run_statistics"),
                    ],
                    execution_policy=gate3_policy,
                    blockers=gate3_blockers,
                    context={
                        **asdict(large_context),
                        "small_backbone_model": small_model,
                    },
                    alternative_group=alternative_group,
                )
            )
    return tasks


def build_campaign(
    *,
    config_path: Path,
    matrix_path: Path,
    dag_path: Path,
    python: Path,
    workers: int,
    resume: bool,
    gate3_small_reference_model: str | None = None,
    official_adapter_config: Path | None = None,
) -> Campaign:
    config_path = config_path.expanduser().resolve()
    matrix_path = matrix_path.expanduser().resolve()
    dag_path = dag_path.expanduser().resolve()
    project_root = Path(__file__).resolve().parents[1]
    config = ExperimentConfig.from_files(config_path)
    if config.require("kg.extractor_model") != "qwen2.5-7b-instruct":
        raise ValueError("Phase A--C requires the frozen Qwen2.5-7B graph extractor")
    matrix_root = _load_yaml(matrix_path)
    if matrix_root.get("schema_version") != config.require("schema_version"):
        raise ValueError("Experiment matrix schema does not match base.yaml")
    matrix = matrix_root.get("experiment_matrix")
    if not isinstance(matrix, dict):
        raise ValueError("experiment_matrix.yaml lacks experiment_matrix object")

    artifact_root = Path(config.require("paths.artifact_root")).expanduser().resolve()
    run_root = Path(config.require("paths.run_root")).expanduser().resolve()
    expected_artifact_root = (CAMPAIGN_ROOT / "artifacts").resolve()
    expected_run_root = (CAMPAIGN_ROOT / "runs").resolve()
    if artifact_root != expected_artifact_root or run_root != expected_run_root:
        raise ValueError(
            "base.yaml must bind this formal campaign to the dedicated /data root: "
            f"artifact_root={artifact_root}, run_root={run_root}"
        )
    if official_adapter_config is not None:
        official_adapter_config = official_adapter_config.expanduser().resolve()
        if not _inside(official_adapter_config, CAMPAIGN_ROOT):
            raise ValueError("Official adapter config must live inside the campaign /data root")
        gate3_methods = _require_list(
            _matrix_block(matrix, "gate3_large_backbone").get("methods"),
            label="gate3.methods",
        )
        _validate_official_adapter_config(
            official_adapter_config,
            required_methods=[
                method for method in gate3_methods if method.startswith(("graphrag_", "lightrag_"))
            ],
            workers=workers,
        )
    paths = CampaignPaths(
        root=CAMPAIGN_ROOT.resolve(),
        artifact_root=artifact_root,
        run_root=run_root,
        results_root=(CAMPAIGN_ROOT / "results").resolve(),
        evidence_root=(CAMPAIGN_ROOT / "evidence").resolve(),
        log_root=(CAMPAIGN_ROOT / "logs" / "campaign").resolve(),
        ledger=(CAMPAIGN_ROOT / "evidence" / "execution_receipts.jsonl").resolve(),
        project_root=project_root,
        config=config_path,
        matrix=matrix_path,
        dag=dag_path,
        # Resolving a venv's python symlink bypasses pyvenv.cfg and loses its
        # installed gcro package. Keep the executable's logical environment path.
        python=python.expanduser().absolute(),
    )
    for output_root in (
        paths.artifact_root,
        paths.run_root,
        paths.results_root,
        paths.evidence_root,
        paths.log_root,
        paths.ledger,
    ):
        if not _inside(output_root, paths.root):
            raise ValueError(f"Campaign output escapes dedicated /data root: {output_root}")

    graph, no_graph, no_path = _frozen_contexts(config, matrix, gate3_small_reference_model)
    graph_pairs = sorted({(context.dataset, context.selection) for context in graph | no_path})
    retrieval_pairs = sorted(
        {(context.dataset, context.selection) for context in graph | no_graph | no_path}
    )
    selection_pairs = _discover_selection_pairs(config, matrix)
    # Tune contexts are an execution prerequisite even though scorer_validity is
    # reported on test; publish their root selections in campaign coverage.
    selection_pairs = sorted(set(selection_pairs) | set(retrieval_pairs))

    tasks = _phase_a_tasks(config, matrix, paths, selection_pairs, retrieval_pairs)
    tasks.extend(
        _phase_b_tasks(
            config,
            matrix,
            paths,
            sorted(graph),
            sorted(no_graph),
            sorted(no_path),
            graph_pairs,
            workers,
        )
    )
    tasks.extend(
        _phase_c_tasks(
            config,
            matrix,
            paths,
            workers,
            resume,
            official_adapter_config,
            gate3_small_reference_model,
        )
    )
    _validate_pre_gate_scope(matrix, tasks)
    ids = [task.task_id for task in tasks]
    if len(ids) != len(set(ids)):
        duplicates = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
        raise RuntimeError(f"Campaign task IDs collide: {duplicates}")
    _attach_official_run_namespaces(
        tasks,
        campaign_identity=stable_hash(
            {
                "config": config.hash,
                "matrix": file_sha256(matrix_path),
                "dag": file_sha256(dag_path),
            }
        ),
    )
    output_owners: dict[Path, str] = {}
    for task in tasks:
        if "--limit" in task.argv:
            raise ValueError(f"Formal campaign task cannot use --limit: {task.task_id}")
        for output in task.outputs:
            path = output.resolved.resolve()
            if not _inside(path, paths.root):
                raise ValueError(f"Task output escapes campaign /data root: {path}")
            previous = output_owners.setdefault(path, task.task_id)
            if previous != task.task_id:
                raise RuntimeError(
                    f"Campaign tasks collide on output {path}: {previous}, {task.task_id}"
                )
    _validate_campaign_dependencies(tasks)
    return Campaign(
        campaign_kind="pre_gate",
        config=config,
        matrix=matrix,
        paths=paths,
        tasks=tasks,
        selection_pairs=selection_pairs,
        retrieval_pairs=retrieval_pairs,
        graph_contexts=sorted(graph),
        no_graph_contexts=sorted(no_graph),
        no_path_contexts=sorted(no_path),
        graph_pairs=graph_pairs,
        gate3_small_reference_models=(
            [gate3_small_reference_model]
            if gate3_small_reference_model
            else _require_list(
                _matrix_block(matrix, "primary_qa").get("backbones"),
                label="primary_qa.backbones",
            )
        ),
        gate_trigger_provenance=None,
        workers=workers,
        resume=resume,
    )


def _gate_expansion_configuration(
    config: ExperimentConfig,
    matrix: Mapping[str, Any],
    matrix_key: GateMatrixKey,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fail closed unless a Gate declares the common one-shot dev-1000 policy."""

    gate = _matrix_block(matrix, matrix_key)
    if gate.get("datasets") != ["hotpotqa"] or gate.get("selection") != "gate_hotpotqa":
        raise ValueError(f"{matrix_key} expansion requires the HotpotQA tune-prefix-300 Gate")
    if gate.get("retriever") != "bm25":
        raise ValueError(f"{matrix_key} expansion must use the frozen BM25 retriever")
    expansion = gate.get("inconclusive_expansion")
    if not isinstance(expansion, dict):
        raise ValueError(f"{matrix_key} lacks its sealed inconclusive expansion")
    expected = {
        "trigger_status": "inconclusive",
        "selection": "gate_expanded",
        "root_split": "gate_dev",
        "total_questions": int(config.require("splits.subsets.gate_expanded.size")),
        "reuse_frozen_methods_and_thresholds": True,
        "allow_interim_method_changes": False,
        "allow_held_out_test_decision": False,
    }
    if expansion != expected or expected["total_questions"] != 1000:
        raise ValueError(
            f"{matrix_key} follow-up must be one unchanged-method expansion to full dev-1000"
        )
    return gate, expansion


def _gate3_expansion_configuration(
    config: ExperimentConfig, matrix: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fail closed unless the matrix declares the sealed dev-1000 follow-up."""

    gate3, expansion = _gate_expansion_configuration(
        config,
        matrix,
        "gate3_large_backbone",
    )
    if gate3.get("primary_comparison") != ["gcro", "lightrag_controlled"]:
        raise ValueError("Gate 3 expansion must retain GCRO vs controlled LightRAG as primary")
    if gate3.get("mechanism_diagnostic_comparison") != [
        "gcro",
        "multi_prompt_no_graph",
    ]:
        raise ValueError("Gate 3 expansion must retain no-graph as a mechanism diagnostic")
    if set(_require_list(gate3.get("methods"), label="gate3.methods")) != {
        "gcro",
        "lightrag_controlled",
        "multi_prompt_no_graph",
    }:
        raise ValueError("Gate 3 expansion method set has drifted")
    return gate3, expansion


def _validate_trigger_input_artifact(
    *,
    payload: Mapping[str, Any],
    decision_manifest: Any,
    paths: CampaignPaths,
    name: str,
    expected_stage: str,
) -> Any:
    artifacts = payload.get("input_artifacts")
    summary = artifacts.get(name) if isinstance(artifacts, Mapping) else None
    if not isinstance(summary, Mapping):
        raise ValueError(f"Initial Gate decision lacks {name} artifact provenance")
    raw_path = summary.get("path")
    raw_manifest_path = summary.get("manifest_path")
    if not isinstance(raw_path, str) or not isinstance(raw_manifest_path, str):
        raise ValueError(f"Initial Gate decision has malformed {name} paths")
    artifact = Path(raw_path).expanduser().resolve()
    sidecar = Path(raw_manifest_path).expanduser().resolve()
    if not _inside(artifact, paths.root) or sidecar != _manifest_path(artifact):
        raise ValueError(f"Initial Gate decision has unsafe {name} provenance paths")
    upstream = validate_artifact(artifact)
    if upstream.stage != expected_stage:
        raise ValueError(
            f"Initial Gate {name} stage differs: {upstream.stage!r} != {expected_stage!r}"
        )
    artifact_sha = file_sha256(artifact)
    sidecar_sha = file_sha256(sidecar)
    expected_summary = {
        "path": str(artifact),
        "sha256": artifact_sha,
        "manifest_path": str(sidecar),
        "manifest_sha256": sidecar_sha,
        "stage": expected_stage,
        "record_count": upstream.record_count,
        "config_hash": upstream.config_hash,
        "input_hashes": dict(upstream.input_hashes),
        "metadata": dict(upstream.metadata or {}),
    }
    if any(summary.get(key) != value for key, value in expected_summary.items()):
        raise ValueError(f"Initial Gate {name} artifact summary or SHA chain has drifted")
    if (
        decision_manifest.input_hashes.get(name) != artifact_sha
        or decision_manifest.input_hashes.get(f"{name}_manifest") != sidecar_sha
    ):
        raise ValueError(f"Initial Gate decision sidecar does not bind {name} SHA chain")
    return upstream


def _validate_gate12_expansion_trigger(
    *,
    config: ExperimentConfig,
    matrix: Mapping[str, Any],
    paths: CampaignPaths,
    decision_path: Path,
    matrix_key: GateMatrixKey,
) -> dict[str, str]:
    """Validate a Gate-1/2 initial decision and every bound upstream sidecar."""

    if matrix_key not in {"gate1_constraint_validity", "gate2_graph_contribution"}:
        raise ValueError(f"Unsupported Gate-1/2 expansion key: {matrix_key}")
    gate, expansion = _gate_expansion_configuration(config, matrix, matrix_key)
    expected_protocol = {
        "gate1_constraint_validity": {
            "backbones": ["llama3-8b-instruct"],
            "methods": ["gcro"],
        },
        "gate2_graph_contribution": {
            "backbones": ["llama3-8b-instruct"],
            "methods": ["self_consistency", "multi_prompt_no_graph", "gcro"],
        },
    }[matrix_key]
    if any(gate.get(key) != value for key, value in expected_protocol.items()):
        raise ValueError(f"{matrix_key} model/method protocol has drifted")

    decision_path = decision_path.expanduser().resolve()
    if not _inside(decision_path, paths.root):
        raise ValueError("Initial Gate decision must live inside the campaign /data root")
    expected_decision_path = paths.results_root / "gates" / {
        "gate1_constraint_validity": "gate1_hotpotqa.json",
        "gate2_graph_contribution": "gate2_hotpotqa.json",
    }[matrix_key]
    if decision_path != expected_decision_path.resolve():
        raise ValueError(
            f"Gate expansion requires the canonical initial decision: "
            f"{expected_decision_path.resolve()}"
        )
    merged = ExperimentConfig.from_files(paths.config, paths.matrix)
    protocol = frozen_gate_protocol(merged, matrix_key, dataset="hotpotqa")
    initial_ids_path = _ids_path(paths, "hotpotqa", str(gate["selection"]))
    tune_ids_path = _ids_path(paths, "hotpotqa", str(expansion["selection"]))
    initial = load_id_selection(initial_ids_path)
    tune = load_id_selection(tune_ids_path)
    ordered_hash = stable_hash(initial.question_ids)
    set_hash = stable_hash(sorted(initial.question_ids))
    manifest = validate_artifact(
        decision_path,
        expected_config={
            "config_hash": merged.hash,
            "gate": matrix_key,
            "frozen_protocol": protocol.to_dict(),
            "selection_ids_sha256": ordered_hash,
            "selection_id_set_sha256": set_hash,
            "interpretation_policy": "frozen_configured_thresholds_v1",
            "analysis_phase": "initial_300",
        },
    )
    if manifest.stage != "evaluate_gate_decision" or manifest.record_count != 1:
        raise ValueError("Gate expansion trigger is not one complete decision artifact")
    expected_config_hash = file_sha256(paths.config)
    expected_matrix_hash = file_sha256(paths.matrix)
    if (
        manifest.input_hashes.get("config") != expected_config_hash
        or manifest.input_hashes.get("matrix_config") != expected_matrix_hash
        or manifest.input_hashes.get("selection_ids") != file_sha256(initial_ids_path)
    ):
        raise ValueError("Initial Gate decision was produced by different frozen inputs")
    expected_metadata = {
        "gate": matrix_key,
        "dataset": "hotpotqa",
        "selection": "gate_hotpotqa",
        "model_id": protocol.model_id,
        "retriever": "bm25",
        "methods": list(protocol.methods),
        "question_count": 300,
        "question_ids_hash": ordered_hash,
        "selection_id_set_sha256": set_hash,
        "analysis_phase": "initial_300",
    }
    metadata = manifest.metadata or {}
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError("Initial Gate decision sidecar protocol metadata has drifted")

    payload = read_json(decision_path)
    if not isinstance(payload, dict) or payload.get("input_hashes") != dict(
        manifest.input_hashes
    ):
        raise ValueError("Initial Gate decision payload/sidecar hashes differ")
    if (
        payload.get("gate") != matrix_key
        or payload.get("config_hash") != merged.hash
        or payload.get("frozen_protocol") != protocol.to_dict()
        or payload.get("analysis_phase") != "initial_300"
    ):
        raise ValueError("Initial Gate decision protocol does not match the sealed Gate")
    configured_policy = payload.get("inconclusive_expansion_policy")
    expected_policy = {
        "initial_selection": "gate_hotpotqa",
        "initial_questions": 300,
        "expansion": expansion,
        "maximum_expansions": 1,
    }
    if configured_policy != expected_policy:
        raise ValueError("Initial Gate decision has a different expansion policy")
    configuration = payload.get("configuration")
    if not isinstance(configuration, Mapping) or any(
        configuration.get(key) != value
        for key, value in {
            "config_path": str(paths.config.resolve()),
            "config_sha256": expected_config_hash,
            "matrix_config_path": str(paths.matrix.resolve()),
            "matrix_config_sha256": expected_matrix_hash,
        }.items()
    ):
        raise ValueError("Initial Gate decision configuration provenance has drifted")
    decision = payload.get("decision")
    decision_metadata = decision.get("metadata") if isinstance(decision, Mapping) else None
    if not isinstance(decision, Mapping) or decision.get("status") != "inconclusive":
        raise ValueError("Gate expansion is permitted only after status=inconclusive")
    expansion_metadata = (
        decision_metadata.get("inconclusive_expansion")
        if isinstance(decision_metadata, Mapping)
        else None
    )
    if (
        not isinstance(decision_metadata, Mapping)
        or decision_metadata.get("analysis_phase") != "initial_300"
        or not isinstance(expansion_metadata, Mapping)
        or expansion_metadata.get("selection") != "gate_expanded"
        or expansion_metadata.get("total_questions") != 1000
        or expansion_metadata.get("maximum_expansions") != 1
        or expansion_metadata.get("allow_interim_method_changes") is not False
        or expansion_metadata.get("allow_held_out_test_decision") is not False
    ):
        raise ValueError("Initial Gate decision lacks the frozen one-shot expansion metadata")

    selection_record = payload.get("selection")
    if not isinstance(selection_record, Mapping) or any(
        selection_record.get(key) != value
        for key, value in {
            "path": str(initial_ids_path.resolve()),
            "dataset": "hotpotqa",
            "name": "gate_hotpotqa",
            "root_split": "tune",
            "question_count": 300,
            "ordered_question_ids_sha256": ordered_hash,
            "question_id_set_sha256": set_hash,
        }.items()
    ):
        raise ValueError("Initial Gate decision does not bind canonical tune-prefix 300")
    if (
        initial.parent != "tune"
        or initial.root_split != "tune"
        or len(initial.question_ids) != 300
        or tune.parent != "source_unused_plus_tune"
        or tune.root_split != "gate_dev"
        or len(tune.question_ids) != 1000
        or tune.question_ids[:300] != initial.question_ids
    ):
        raise ValueError("Gate expansion IDs are not the frozen tune 300-to-1000 prefix")

    inputs = payload.get("inputs")
    if matrix_key == "gate1_constraint_validity":
        if not isinstance(inputs, Mapping) or not all(
            isinstance(inputs.get(name), Mapping)
            for name in ("enrichment_bootstrap", "oracle_retention_bootstrap")
        ):
            raise ValueError("Initial Gate 1 decision lacks frozen bootstrap inputs")
        upstream = {"examples": "materialize_selection", "question_results": "run_gcro"}
    else:
        primary = inputs.get("primary_no_graph") if isinstance(inputs, Mapping) else None
        primary_context = primary.get("context") if isinstance(primary, Mapping) else None
        if not isinstance(primary_context, Mapping) or (
            primary_context.get("method_a"),
            primary_context.get("method_b"),
        ) != ("gcro", "multi_prompt_no_graph"):
            raise ValueError("Initial Gate 2 decision did not use GCRO vs no-graph")
        upstream = {
            "statistics": "run_statistics",
            "diversity": "evaluate_candidate_diversity",
        }
    upstream_manifests = {}
    for name, stage in upstream.items():
        upstream_manifests[name] = _validate_trigger_input_artifact(
            payload=payload,
            decision_manifest=manifest,
            paths=paths,
            name=name,
            expected_stage=stage,
        )
    weights_path = _weights_path(paths)
    weights_sha256 = file_sha256(weights_path)
    if matrix_key == "gate1_constraint_validity":
        initial_weights = upstream_manifests["question_results"].input_hashes.get("weights")
    else:
        initial_candidates = (
            paths.run_root
            / "campaign"
            / "gates"
            / "gate2"
            / protocol.model_id
            / protocol.retriever
            / protocol.dataset
            / protocol.selection
            / "baseline_candidates.jsonl"
        )
        diversity_manifest = upstream_manifests["diversity"]
        candidates_manifest_path = _manifest_path(initial_candidates)
        if (
            diversity_manifest.input_hashes.get("candidates")
            != file_sha256(initial_candidates)
            or diversity_manifest.input_hashes.get("candidates_manifest:0")
            != file_sha256(candidates_manifest_path)
        ):
            raise ValueError("Initial Gate 2 diversity does not bind canonical candidates")
        candidates_manifest = validate_artifact(initial_candidates)
        if candidates_manifest.stage != "run_baselines_candidates":
            raise ValueError("Initial Gate 2 candidates have the wrong artifact stage")
        initial_weights = candidates_manifest.input_hashes.get("gcro_executor_weights")
    if initial_weights != weights_sha256:
        raise ValueError("Gate expansion scorer weights differ from the initial Gate run")
    return {
        "gate": matrix_key,
        "path": str(decision_path),
        "sha256": file_sha256(decision_path),
        "manifest_path": str(_manifest_path(decision_path)),
        "manifest_sha256": file_sha256(_manifest_path(decision_path)),
        "status": "inconclusive",
        "initial_selection": "gate_hotpotqa",
        "expansion_selection": "gate_expanded",
        "initial_ids_sha256": stable_hash(initial.question_ids),
        "expansion_ids_sha256": stable_hash(tune.question_ids),
        "weights_sha256": weights_sha256,
    }


def _validate_gate3_expansion_trigger(
    *,
    config: ExperimentConfig,
    matrix: Mapping[str, Any],
    paths: CampaignPaths,
    decision_path: Path,
    small_model: str,
) -> dict[str, str]:
    """Validate the initial decision and exact 300-to-1000 development prefix."""

    gate3, expansion = _gate3_expansion_configuration(config, matrix)
    decision_path = decision_path.expanduser().resolve()
    if not _inside(decision_path, paths.root):
        raise ValueError("Initial Gate 3 decision must live inside the campaign /data root")
    manifest = validate_artifact(decision_path)
    if manifest.stage != "evaluate_gate_decision" or manifest.record_count != 1:
        raise ValueError("Gate 3 expansion trigger is not one complete decision artifact")
    payload = read_json(decision_path)
    if not isinstance(payload, dict):
        raise ValueError("Initial Gate 3 decision payload must be an object")
    if payload.get("input_hashes") != dict(manifest.input_hashes):
        raise ValueError("Initial Gate 3 decision payload/sidecar hashes differ")

    merged = ExperimentConfig.from_files(paths.config, paths.matrix)
    protocol = frozen_gate_protocol(merged, "gate3_large_backbone", dataset="hotpotqa")
    expected_config_hash = file_sha256(paths.config)
    expected_matrix_hash = file_sha256(paths.matrix)
    if (
        manifest.input_hashes.get("config") != expected_config_hash
        or manifest.input_hashes.get("matrix_config") != expected_matrix_hash
    ):
        raise ValueError("Initial Gate 3 decision was produced by different frozen configs")
    if (
        payload.get("gate") != "gate3_large_backbone"
        or payload.get("config_hash") != merged.hash
        or payload.get("frozen_protocol") != protocol.to_dict()
        or payload.get("analysis_phase") != "initial_300"
    ):
        raise ValueError("Initial Gate 3 decision protocol does not match the sealed Gate")
    decision = payload.get("decision")
    if not isinstance(decision, Mapping) or decision.get("status") != "inconclusive":
        raise ValueError("Gate 3 expansion is permitted only after status=inconclusive")
    decision_metadata = decision.get("metadata")
    if not isinstance(decision_metadata, Mapping) or decision_metadata.get(
        "primary_comparison"
    ) != ["gcro", "lightrag_controlled"]:
        raise ValueError("Initial Gate 3 decision did not use the frozen primary comparison")
    configured_policy = payload.get("gate3_policy")
    if (
        not isinstance(configured_policy, Mapping)
        or configured_policy.get("expansion") != expansion
    ):
        raise ValueError("Initial Gate 3 decision has a different expansion policy")

    initial_ids_path = _ids_path(paths, "hotpotqa", str(gate3["selection"]))
    tune_ids_path = _ids_path(paths, "hotpotqa", str(expansion["selection"]))
    initial = load_id_selection(initial_ids_path)
    tune = load_id_selection(tune_ids_path)
    selection_record = payload.get("selection")
    if not isinstance(selection_record, Mapping) or any(
        selection_record.get(key) != value
        for key, value in {
            "path": str(initial_ids_path.resolve()),
            "dataset": "hotpotqa",
            "name": "gate_hotpotqa",
            "root_split": "tune",
            "question_count": 300,
        }.items()
    ):
        raise ValueError("Initial Gate 3 decision does not bind the canonical tune-prefix 300")
    if (
        initial.parent != "tune"
        or initial.root_split != "tune"
        or len(initial.question_ids) != 300
        or tune.parent != "source_unused_plus_tune"
        or tune.root_split != "gate_dev"
        or len(tune.question_ids) != 1000
        or tune.question_ids[:300] != initial.question_ids
        or manifest.input_hashes.get("selection_ids") != file_sha256(initial_ids_path)
    ):
        raise ValueError("Gate 3 expansion IDs are not the frozen tune 300-to-1000 prefix")

    inputs = payload.get("inputs")
    primary = inputs.get("primary_controlled_lightrag") if isinstance(inputs, Mapping) else None
    primary_context = primary.get("context") if isinstance(primary, Mapping) else None
    small = inputs.get("small_backbone_primary_reference") if isinstance(inputs, Mapping) else None
    small_context = small.get("context") if isinstance(small, Mapping) else None
    if not isinstance(primary_context, Mapping) or (
        primary_context.get("method_a"),
        primary_context.get("method_b"),
    ) != ("gcro", "lightrag_controlled"):
        raise ValueError("Initial Gate 3 status was not driven by GCRO vs controlled LightRAG")
    if (
        not isinstance(small_context, Mapping)
        or small_context.get("model_id") != small_model
        or (small_context.get("method_a"), small_context.get("method_b"))
        != ("gcro", "lightrag_controlled")
    ):
        raise ValueError("Selected small reference differs from the initial Gate 3 decision")
    return {
        "path": str(decision_path),
        "sha256": file_sha256(decision_path),
        "manifest_path": str(_manifest_path(decision_path)),
        "manifest_sha256": file_sha256(_manifest_path(decision_path)),
        "status": "inconclusive",
        "small_reference_model": small_model,
        "initial_selection": "gate_hotpotqa",
        "expansion_selection": "gate_expanded",
        "initial_ids_sha256": stable_hash(initial.question_ids),
        "expansion_ids_sha256": stable_hash(tune.question_ids),
    }


def build_gate3_expansion_campaign(
    *,
    config_path: Path,
    matrix_path: Path,
    dag_path: Path,
    python: Path,
    workers: int,
    resume: bool,
    gate3_small_reference_model: str,
    official_adapter_config: Path,
    initial_gate3_decision: Path,
) -> Campaign:
    """Build the isolated, trigger-gated HotpotQA dev-1000 Gate-3 follow-up."""

    base = build_campaign(
        config_path=config_path,
        matrix_path=matrix_path,
        dag_path=dag_path,
        python=python,
        workers=workers,
        resume=resume,
        gate3_small_reference_model=gate3_small_reference_model,
        official_adapter_config=official_adapter_config,
    )
    gate3, expansion = _gate3_expansion_configuration(base.config, base.matrix)
    large_model = _require_list(gate3.get("backbones"), label="gate3.backbones")[0]
    allowed_small = _require_list(
        _matrix_block(base.matrix, "primary_qa").get("backbones"),
        label="primary_qa.backbones",
    )
    if (
        gate3_small_reference_model not in allowed_small
        or gate3_small_reference_model == large_model
    ):
        raise ValueError(
            "Gate 3 expansion requires the same explicit configured small reference as initial"
        )
    trigger = _validate_gate3_expansion_trigger(
        config=base.config,
        matrix=base.matrix,
        paths=base.paths,
        decision_path=initial_gate3_decision,
        small_model=gate3_small_reference_model,
    )
    dataset = "hotpotqa"
    selection = str(expansion["selection"])
    retriever = "bm25"
    large_context = ModelContext(dataset, selection, retriever, large_model)
    small_context = ModelContext(
        dataset,
        selection,
        retriever,
        gate3_small_reference_model,
    )
    contexts = [large_context, small_context]
    tasks = [_gate_expansion_retrieval_task(base.config, base.paths)]
    tasks.extend(
        _phase_b_tasks(
            base.config,
            base.matrix,
            base.paths,
            contexts,
            contexts,
            [],
            [(dataset, selection)],
            workers,
            include_global_tuning=False,
        )
    )
    methods = _require_list(gate3.get("methods"), label="gate3.methods")
    large_tasks, _, _, large_statistics = _baseline_gate_tasks(
        config=base.config,
        paths=base.paths,
        gate_name="gate3_expansion_large",
        context=large_context,
        methods=methods,
        comparison_family="gate3",
        official_adapter_config=official_adapter_config.expanduser().resolve(),
        workers=workers,
        resume=resume,
        weights_dependency=None,
    )
    small_tasks, _, _, small_statistics = _baseline_gate_tasks(
        config=base.config,
        paths=base.paths,
        gate_name="gate3_expansion_small_reference",
        context=small_context,
        methods=methods,
        comparison_family="gate3",
        official_adapter_config=official_adapter_config.expanduser().resolve(),
        workers=workers,
        resume=resume,
        weights_dependency=None,
    )
    for stats_task in (large_tasks[-1], small_tasks[-1]):
        stats_task.argv.insert(
            stats_task.argv.index("--output"),
            "--gate3-inconclusive-expansion",
        )
    small_tasks[-1].argv.insert(
        small_tasks[-1].argv.index("--output"),
        "--gate3-small-reference",
    )
    tasks.extend(large_tasks)
    tasks.extend(small_tasks)
    expansion_output = (
        base.paths.results_root
        / "gates"
        / "gate3"
        / dataset
        / f"decision_dev1000_small_reference_{gate3_small_reference_model}.json"
    )
    tasks.append(
        _task(
            task_id=(f"c90_gate3_expansion_decision_hotpotqa_small_{gate3_small_reference_model}"),
            phase="C",
            category="gate3_expansion_evaluation",
            argv=[
                str(base.paths.python),
                _script(base.paths, "evaluate_gates.py"),
                "--config",
                str(base.paths.config),
                "--matrix-config",
                str(base.paths.matrix),
                "--output",
                str(expansion_output),
                "gate3",
                "--statistics",
                str(large_statistics),
                "--small-backbone-statistics",
                str(small_statistics),
                "--small-backbone-model-id",
                gate3_small_reference_model,
                "--selection-ids",
                str(_ids_path(base.paths, dataset, selection)),
                "--inconclusive-expansion",
                "--initial-decision",
                str(initial_gate3_decision.expanduser().resolve()),
            ],
            outputs=[OutputSpec(str(expansion_output), "evaluate_gate_decision")],
            dependencies=[large_tasks[-1].task_id, small_tasks[-1].task_id],
            required_inputs=[
                OutputSpec(str(base.paths.config)),
                OutputSpec(str(base.paths.matrix)),
                OutputSpec(str(_ids_path(base.paths, dataset, selection))),
                OutputSpec(str(large_statistics), "run_statistics"),
                OutputSpec(str(small_statistics), "run_statistics"),
                OutputSpec(
                    str(initial_gate3_decision.expanduser().resolve()),
                    "evaluate_gate_decision",
                ),
            ],
            context={
                **asdict(large_context),
                "small_backbone_model": gate3_small_reference_model,
                "analysis_phase": "inconclusive_expansion_1000",
                "initial_gate3_decision": str(initial_gate3_decision.expanduser().resolve()),
            },
        )
    )
    _validate_pre_gate_scope(base.matrix, tasks)
    task_ids = [task.task_id for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise RuntimeError("Gate 3 expansion task IDs collide")
    output_owners: dict[Path, str] = {}
    for task in tasks:
        if "--limit" in task.argv:
            raise ValueError(f"Formal Gate 3 expansion cannot use --limit: {task.task_id}")
        for output in task.outputs:
            resolved = output.resolved.resolve()
            if not _inside(resolved, base.paths.root):
                raise ValueError(f"Gate 3 expansion output escapes campaign root: {resolved}")
            owner = output_owners.setdefault(resolved, task.task_id)
            if owner != task.task_id:
                raise RuntimeError(
                    f"Gate 3 expansion tasks collide on output {resolved}: {owner}, {task.task_id}"
                )
    _validate_campaign_dependencies(tasks)
    identity = stable_hash(
        {
            "campaign_kind": "gate3_inconclusive_expansion",
            "config": base.config.hash,
            "matrix": file_sha256(base.paths.matrix),
            "dag": file_sha256(base.paths.dag),
            "trigger": trigger,
        }
    )
    _attach_official_run_namespaces(
        tasks,
        campaign_identity=identity,
        namespace_prefix="gate3-expansion",
    )
    return Campaign(
        campaign_kind="gate3_inconclusive_expansion",
        config=base.config,
        matrix=base.matrix,
        paths=base.paths,
        tasks=tasks,
        selection_pairs=[(dataset, selection)],
        retrieval_pairs=[(dataset, selection)],
        graph_contexts=sorted(contexts),
        no_graph_contexts=sorted(contexts),
        no_path_contexts=[],
        graph_pairs=[(dataset, selection)],
        gate3_small_reference_models=[gate3_small_reference_model],
        gate_trigger_provenance=trigger,
        workers=workers,
        resume=resume,
    )


def _finalize_gate12_expansion_campaign(
    *,
    base: Campaign,
    tasks: list[CampaignTask],
    campaign_kind: str,
    trigger: dict[str, str],
    context: ModelContext,
    no_graph: bool,
    workers: int,
    resume: bool,
) -> Campaign:
    _validate_pre_gate_scope(base.matrix, tasks)
    task_ids = [task.task_id for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise RuntimeError(f"{campaign_kind} task IDs collide")
    output_owners: dict[Path, str] = {}
    for task in tasks:
        if "--limit" in task.argv:
            raise ValueError(f"Formal Gate expansion cannot use --limit: {task.task_id}")
        if task.context.get("selection") in {"test", "backbone_32b"}:
            raise ValueError(f"Formal Gate expansion escaped tune: {task.task_id}")
        for output in task.outputs:
            resolved = output.resolved.resolve()
            if not _inside(resolved, base.paths.root):
                raise ValueError(f"Gate expansion output escapes campaign root: {resolved}")
            owner = output_owners.setdefault(resolved, task.task_id)
            if owner != task.task_id:
                raise RuntimeError(
                    f"Gate expansion tasks collide on output {resolved}: {owner}, "
                    f"{task.task_id}"
                )
    _validate_campaign_dependencies(tasks)
    identity = stable_hash(
        {
            "campaign_kind": campaign_kind,
            "config": base.config.hash,
            "matrix": file_sha256(base.paths.matrix),
            "dag": file_sha256(base.paths.dag),
            "trigger": trigger,
        }
    )
    _attach_official_run_namespaces(
        tasks,
        campaign_identity=identity,
        namespace_prefix=campaign_kind.replace("_", "-"),
    )
    contexts = [context]
    return Campaign(
        campaign_kind=campaign_kind,
        config=base.config,
        matrix=base.matrix,
        paths=base.paths,
        tasks=tasks,
        selection_pairs=[("hotpotqa", "gate_expanded")],
        retrieval_pairs=[("hotpotqa", "gate_expanded")],
        graph_contexts=contexts,
        no_graph_contexts=contexts if no_graph else [],
        no_path_contexts=[],
        graph_pairs=[("hotpotqa", "gate_expanded")],
        gate3_small_reference_models=[],
        gate_trigger_provenance=trigger,
        workers=workers,
        resume=resume,
    )


def build_gate1_expansion_campaign(
    *,
    config_path: Path,
    matrix_path: Path,
    dag_path: Path,
    python: Path,
    workers: int,
    resume: bool,
    initial_gate1_decision: Path,
) -> Campaign:
    """Build the isolated, one-shot Gate-1 HotpotQA dev-1000 follow-up."""

    base = build_campaign(
        config_path=config_path,
        matrix_path=matrix_path,
        dag_path=dag_path,
        python=python,
        workers=workers,
        resume=resume,
    )
    gate, expansion = _gate_expansion_configuration(
        base.config,
        base.matrix,
        "gate1_constraint_validity",
    )
    trigger = _validate_gate12_expansion_trigger(
        config=base.config,
        matrix=base.matrix,
        paths=base.paths,
        decision_path=initial_gate1_decision,
        matrix_key="gate1_constraint_validity",
    )
    context = ModelContext(
        "hotpotqa",
        str(expansion["selection"]),
        str(gate["retriever"]),
        _require_list(gate.get("backbones"), label="gate1.backbones")[0],
    )
    tasks = [_gate_expansion_retrieval_task(base.config, base.paths)]
    tasks.extend(
        _phase_b_tasks(
            base.config,
            base.matrix,
            base.paths,
            [context],
            [],
            [],
            [("hotpotqa", "gate_expanded")],
            workers,
            include_global_tuning=False,
        )
    )
    gcro_root = (
        base.paths.artifact_root
        / "method_runs"
        / "gcro"
        / context.model
        / context.retriever
        / context.dataset
        / context.selection
    )
    gcro_task = _task(
        task_id="c01_gate1_expansion_run_gcro",
        phase="C",
        category="gate1_expansion_gcro",
        argv=[
            str(base.paths.python),
            _script(base.paths, "run_gcro.py"),
            "--config",
            str(base.paths.config),
            "--dataset",
            context.dataset,
            "--selection",
            context.selection,
            "--retriever",
            context.retriever,
            "--model",
            context.model,
            "--weights",
            str(_weights_path(base.paths)),
            "--artifact-root",
            str(base.paths.artifact_root),
            "--output-root",
            str(base.paths.artifact_root / "method_runs" / "gcro"),
            "--workers",
            str(workers),
        ],
        outputs=[
            OutputSpec(str(gcro_root / "question_results.jsonl"), "run_gcro"),
            OutputSpec(str(gcro_root / "predictions.jsonl"), "gcro_predictions"),
            OutputSpec(str(gcro_root / "runtime_usage.jsonl"), "gcro_runtime_usage"),
        ],
        dependencies=[
            f"b30_regeneration_standard_{context.model}_{context.retriever}_"
            f"{context.dataset}_{context.selection}"
        ],
        required_inputs=[
            OutputSpec(str(base.paths.config)),
            OutputSpec(
                str(_prepared_path(base.paths, base.config, context.dataset, context.selection)),
                "prepare_dataset",
            ),
            OutputSpec(str(_ids_path(base.paths, context.dataset, context.selection))),
            OutputSpec(
                str(
                    _retrieval_path(
                        base.paths,
                        context.dataset,
                        context.selection,
                        context.retriever,
                    )
                ),
                "retrieval_bm25",
            ),
            OutputSpec(
                str(
                    _graph_path(
                        base.paths,
                        base.config,
                        context.dataset,
                        context.selection,
                        context.retriever,
                    )
                ),
                "extract_kg",
            ),
            OutputSpec(str(_candidate_path(base.paths, context, "graph")), "generate_candidates"),
            OutputSpec(
                str(_regeneration_path(base.paths, context)),
                "generate_restricted_regeneration_candidates",
            ),
            OutputSpec(str(_weights_path(base.paths)), "scorer_weights"),
        ],
        checkpoint_roots=[str(gcro_root / "items"), str(gcro_root / "usage" / "items")],
        context=asdict(context),
    )
    tasks.append(gcro_task)
    output = base.paths.results_root / "gates" / "gate1_hotpotqa_dev1000.json"
    tasks.append(
        _task(
            task_id="c02_gate1_expansion_decision",
            phase="C",
            category="gate1_expansion_evaluation",
            argv=[
                str(base.paths.python),
                _script(base.paths, "evaluate_gates.py"),
                "--config",
                str(base.paths.config),
                "--matrix-config",
                str(base.paths.matrix),
                "--output",
                str(output),
                "gate1",
                "--examples",
                str(_materialized_path(base.paths, "hotpotqa", "gate_expanded")),
                "--question-results",
                str(gcro_root / "question_results.jsonl"),
                "--selection-ids",
                str(_ids_path(base.paths, "hotpotqa", "gate_expanded")),
                "--inconclusive-expansion",
                "--initial-decision",
                str(initial_gate1_decision.expanduser().resolve()),
            ],
            outputs=[OutputSpec(str(output), "evaluate_gate_decision")],
            dependencies=[gcro_task.task_id],
            required_inputs=[
                OutputSpec(str(base.paths.config)),
                OutputSpec(str(base.paths.matrix)),
                OutputSpec(
                    str(_materialized_path(base.paths, "hotpotqa", "gate_expanded")),
                    "materialize_selection",
                ),
                OutputSpec(str(_ids_path(base.paths, "hotpotqa", "gate_expanded"))),
                OutputSpec(str(gcro_root / "question_results.jsonl"), "run_gcro"),
                OutputSpec(
                    str(initial_gate1_decision.expanduser().resolve()),
                    "evaluate_gate_decision",
                ),
            ],
            context={**asdict(context), "analysis_phase": "inconclusive_expansion_1000"},
        )
    )
    return _finalize_gate12_expansion_campaign(
        base=base,
        tasks=tasks,
        campaign_kind="gate1_inconclusive_expansion",
        trigger=trigger,
        context=context,
        no_graph=False,
        workers=workers,
        resume=resume,
    )


def build_gate2_expansion_campaign(
    *,
    config_path: Path,
    matrix_path: Path,
    dag_path: Path,
    python: Path,
    workers: int,
    resume: bool,
    initial_gate2_decision: Path,
) -> Campaign:
    """Build the isolated, one-shot Gate-2 HotpotQA dev-1000 follow-up."""

    base = build_campaign(
        config_path=config_path,
        matrix_path=matrix_path,
        dag_path=dag_path,
        python=python,
        workers=workers,
        resume=resume,
    )
    gate, expansion = _gate_expansion_configuration(
        base.config,
        base.matrix,
        "gate2_graph_contribution",
    )
    trigger = _validate_gate12_expansion_trigger(
        config=base.config,
        matrix=base.matrix,
        paths=base.paths,
        decision_path=initial_gate2_decision,
        matrix_key="gate2_graph_contribution",
    )
    context = ModelContext(
        "hotpotqa",
        str(expansion["selection"]),
        str(gate["retriever"]),
        _require_list(gate.get("backbones"), label="gate2.backbones")[0],
    )
    tasks = [_gate_expansion_retrieval_task(base.config, base.paths)]
    tasks.extend(
        _phase_b_tasks(
            base.config,
            base.matrix,
            base.paths,
            [context],
            [context],
            [],
            [("hotpotqa", "gate_expanded")],
            workers,
            include_global_tuning=False,
        )
    )
    gate_tasks, candidates, _, statistics = _baseline_gate_tasks(
        config=base.config,
        paths=base.paths,
        gate_name="gate2_expansion",
        context=context,
        methods=_require_list(gate.get("methods"), label="gate2.methods"),
        comparison_family="gate2",
        official_adapter_config=None,
        workers=workers,
        resume=resume,
        weights_dependency=None,
    )
    gate_tasks[-1].argv.insert(
        gate_tasks[-1].argv.index("--output"),
        "--gate2-inconclusive-expansion",
    )
    tasks.extend(gate_tasks)
    diversity = base.paths.results_root / "gates" / "gate2" / "diversity_dev1000.json"
    diversity_task = _task(
        task_id="c35_gate2_expansion_diversity",
        phase="C",
        category="gate2_expansion_candidate_evaluation",
        argv=[
            str(base.paths.python),
            _script(base.paths, "evaluate_candidates.py"),
            "--config",
            str(base.paths.config),
            "--matrix-config",
            str(base.paths.matrix),
            "--candidates",
            str(candidates),
            "--selection-ids",
            str(_ids_path(base.paths, "hotpotqa", "gate_expanded")),
            "--comparison-family",
            "gate2",
            "--gate2-inconclusive-expansion",
            "--output",
            str(diversity),
        ],
        outputs=[OutputSpec(str(diversity), "evaluate_candidate_diversity")],
        dependencies=[gate_tasks[0].task_id],
        required_inputs=[
            OutputSpec(str(base.paths.config)),
            OutputSpec(str(base.paths.matrix)),
            OutputSpec(str(_ids_path(base.paths, "hotpotqa", "gate_expanded"))),
            OutputSpec(str(candidates), "run_baselines_candidates"),
        ],
        context={**asdict(context), "comparison_family": "gate2"},
    )
    tasks.append(diversity_task)
    output = base.paths.results_root / "gates" / "gate2_hotpotqa_dev1000.json"
    tasks.append(
        _task(
            task_id="c40_gate2_expansion_decision",
            phase="C",
            category="gate2_expansion_evaluation",
            argv=[
                str(base.paths.python),
                _script(base.paths, "evaluate_gates.py"),
                "--config",
                str(base.paths.config),
                "--matrix-config",
                str(base.paths.matrix),
                "--output",
                str(output),
                "gate2",
                "--statistics",
                str(statistics),
                "--diversity",
                str(diversity),
                "--selection-ids",
                str(_ids_path(base.paths, "hotpotqa", "gate_expanded")),
                "--inconclusive-expansion",
                "--initial-decision",
                str(initial_gate2_decision.expanduser().resolve()),
            ],
            outputs=[OutputSpec(str(output), "evaluate_gate_decision")],
            dependencies=[gate_tasks[-1].task_id, diversity_task.task_id],
            required_inputs=[
                OutputSpec(str(base.paths.config)),
                OutputSpec(str(base.paths.matrix)),
                OutputSpec(str(_ids_path(base.paths, "hotpotqa", "gate_expanded"))),
                OutputSpec(str(statistics), "run_statistics"),
                OutputSpec(str(diversity), "evaluate_candidate_diversity"),
                OutputSpec(
                    str(initial_gate2_decision.expanduser().resolve()),
                    "evaluate_gate_decision",
                ),
            ],
            context={**asdict(context), "analysis_phase": "inconclusive_expansion_1000"},
        )
    )
    return _finalize_gate12_expansion_campaign(
        base=base,
        tasks=tasks,
        campaign_kind="gate2_inconclusive_expansion",
        trigger=trigger,
        context=context,
        no_graph=True,
        workers=workers,
        resume=resume,
    )


def _artifact_state(spec: OutputSpec) -> str:
    path = spec.resolved
    if spec.stage is None:
        return "present" if path.is_file() else "missing"
    manifest = path.with_suffix(path.suffix + ".manifest.json")
    if path.is_file() and manifest.is_file():
        return "present"
    if path.exists() or manifest.exists():
        return "partial"
    return "missing"


def _validate_spec(spec: OutputSpec) -> None:
    path = spec.resolved
    if spec.stage is None:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix == ".json":
            read_json(path)
        return
    manifest = validate_artifact(path)
    if manifest.stage != spec.stage:
        raise ValueError(f"Unexpected artifact stage for {path}: {manifest.stage} != {spec.stage}")


def _question_order(path: Path) -> list[str]:
    order: list[str] = []
    for row in iter_jsonl(path):
        question_id = str(row.get("question_id", ""))
        if not question_id:
            raise ValueError(f"Missing question_id in {path}")
        if not order or order[-1] != question_id:
            order.append(question_id)
    return order


def _validate_prepare_task(campaign: Campaign, task: CampaignTask) -> None:
    config = campaign.config
    data_root = campaign.paths.artifact_root / "data"
    root = read_json(data_root / "preparation_manifest.json")
    if (
        root.get("artifact_kind") != "gcro_prepared_data_index"
        or root.get("config_hash") != config.hash
    ):
        raise ValueError("Prepared-data root index does not match the frozen config")
    for dataset in task.context["datasets"]:
        source_sha256 = file_sha256(config.require(f"datasets.{dataset}.source"))
        selections: dict[str, list[str]] = {}
        expected_names = ["tune", "test", *config.require("splits.subsets")]
        for name in expected_names:
            if not _dataset_supports_selection(config, dataset, name):
                continue
            ids_path = _ids_path(campaign.paths, dataset, name)
            selection = load_id_selection(ids_path)
            selection_payload = read_json(ids_path)
            if (
                selection.dataset != dataset
                or selection.name != name
                or selection.parent != _selection_parent(config, name)
                or selection.root_split != _root_split(config, name)
                or len(selection.question_ids) != _selection_size(config, name)
                or selection_payload.get("source_sha256") != source_sha256
            ):
                raise ValueError(f"Frozen selection mismatch: {dataset}/{name}")
            selections[name] = selection.question_ids
        if set(selections["tune"]) & set(selections["test"]):
            raise ValueError(f"Tune/test overlap for {dataset}")
        for name, ids in selections.items():
            parent = _selection_parent(config, name)
            if parent == "source_unused_plus_tune":
                if ids[:500] != selections["tune"] or set(ids) & set(selections["test"]):
                    raise ValueError(
                        f"Gate expansion overlaps test or loses tune prefix: {dataset}"
                    )
            elif parent != "source" and ids != selections[parent][: len(ids)]:
                raise ValueError(
                    f"Nested selection is not an exact frozen prefix: {dataset}/{name}"
                )
        prepared_selections = ["tune", "test"] + [
            name for name in selections if _root_split(config, name) == "gate_dev"
        ]
        for selection_name in prepared_selections:
            prepared = _prepared_path(campaign.paths, config, dataset, selection_name)
            manifest = validate_artifact(prepared)
            if manifest.stage != "prepare_dataset" or manifest.record_count != len(
                selections[selection_name]
            ):
                raise ValueError(f"Prepared split is incomplete: {dataset}/{selection_name}")
            if _question_order(prepared) != selections[selection_name]:
                raise ValueError(
                    f"Prepared split order differs from IDs: {dataset}/{selection_name}"
                )


def _validate_materialized_task(campaign: Campaign, task: CampaignTask) -> None:
    dataset = str(task.context["dataset"])
    selection_name = str(task.context["selection"])
    output = task.outputs[0].resolved
    manifest = validate_artifact(output)
    ids_path = _ids_path(campaign.paths, dataset, selection_name)
    prepared = _prepared_path(campaign.paths, campaign.config, dataset, selection_name)
    selection = load_id_selection(ids_path)
    if manifest.stage != "materialize_selection" or manifest.record_count != len(
        selection.question_ids
    ):
        raise ValueError(f"Materialized selection incomplete: {dataset}/{selection_name}")
    if manifest.input_hashes != {"prepared": file_sha256(prepared), "ids": file_sha256(ids_path)}:
        raise ValueError(f"Materialized selection provenance mismatch: {dataset}/{selection_name}")
    if _question_order(output) != selection.question_ids:
        raise ValueError(f"Materialized selection order mismatch: {dataset}/{selection_name}")


def _validate_retrieval_task(campaign: Campaign, task: CampaignTask) -> None:
    dataset = str(task.context["dataset"])
    selection_name = str(task.context["selection"])
    output = task.outputs[0].resolved
    ids_path = _ids_path(campaign.paths, dataset, selection_name)
    prepared = _prepared_path(campaign.paths, campaign.config, dataset, selection_name)
    selection = load_id_selection(ids_path)
    stage_config = {
        "config_hash": campaign.config.hash,
        "retriever": campaign.config.require("retrieval.primary"),
        "dataset": dataset,
        "selection": selection_name,
    }
    manifest = validate_artifact(output, expected_config=stage_config)
    expected_inputs = {
        "prepared_examples": file_sha256(prepared),
        "id_selection": file_sha256(ids_path),
    }
    metadata = manifest.metadata or {}
    if manifest.stage != "retrieval_bm25" or manifest.input_hashes != expected_inputs:
        raise ValueError(f"BM25 provenance mismatch: {dataset}/{selection_name}")
    if (
        metadata.get("question_count") != len(selection.question_ids)
        or metadata.get("question_ids_hash") != stable_hash(selection.question_ids)
        or metadata.get("scope") != "per_question_distractor_pool"
    ):
        raise ValueError(f"BM25 completeness metadata mismatch: {dataset}/{selection_name}")
    if _question_order(output) != selection.question_ids:
        raise ValueError(f"BM25 question order mismatch: {dataset}/{selection_name}")


def _expected_stage_inputs(campaign: Campaign, task: CampaignTask) -> dict[str, str]:
    context = task.context
    dataset = str(context["dataset"])
    selection = str(context["selection"])
    retriever = str(context.get("retriever", "bm25"))
    prepared = _prepared_path(campaign.paths, campaign.config, dataset, selection)
    ids = _ids_path(campaign.paths, dataset, selection)
    values = {
        "prepared": file_sha256(prepared),
        "id_selection": file_sha256(ids),
        "retrieval": file_sha256(_retrieval_path(campaign.paths, dataset, selection, retriever)),
    }
    if task.category == "extract_fixed_7b_graph":
        return values
    if task.category.startswith("generate_candidates_"):
        if str(context["mode"]) != "no_graph":
            values["graphs"] = file_sha256(
                _graph_path(campaign.paths, campaign.config, dataset, selection, retriever)
            )
        return values
    if task.category.startswith("restricted_regeneration_"):
        values["graphs"] = file_sha256(
            _graph_path(campaign.paths, campaign.config, dataset, selection, retriever)
        )
        candidate_context = ModelContext(dataset, selection, retriever, str(context["model"]))
        values["initial_candidates"] = file_sha256(
            _candidate_path(campaign.paths, candidate_context, str(context["candidate_mode"]))
        )
        return values
    return values


def _validate_model_stage_task(campaign: Campaign, task: CampaignTask) -> None:
    primary = task.outputs[0].resolved
    expected_inputs = _expected_stage_inputs(campaign, task)
    context = task.context
    if task.category == "extract_fixed_7b_graph":
        expected_config = {
            "config_hash": campaign.config.hash,
            "dataset": context["dataset"],
            "selection": context["selection"],
            "retriever": context["retriever"],
            "kg": campaign.config.require("kg"),
            "query_graph": campaign.config.require("query_graph"),
            "input_hashes": expected_inputs,
        }
        usage_input_key = "graphs"
    elif task.category.startswith("generate_candidates_"):
        expected_config = {
            "config_hash": campaign.config.hash,
            "dataset": context["dataset"],
            "selection": context["selection"],
            "retriever": context["retriever"],
            "model": context["model"],
            "mode": context["mode"],
            "generation": campaign.config.require("generation"),
            "input_hashes": expected_inputs,
        }
        usage_input_key = "candidates"
    else:
        expected_config = {
            "config_hash": campaign.config.hash,
            "dataset": context["dataset"],
            "selection": context["selection"],
            "retriever": context["retriever"],
            "model": context["model"],
            "candidate_mode": context["candidate_mode"],
            "policy_mode": context["policy_mode"],
            "constraints": campaign.config.require("constraints"),
            "input_hashes": expected_inputs,
        }
        usage_input_key = "regeneration_records"
    manifest = validate_artifact(primary, expected_config=expected_config)
    if manifest.input_hashes != expected_inputs:
        raise ValueError(f"Upstream hash mismatch for completed task {task.task_id}")
    selection = load_id_selection(
        _ids_path(campaign.paths, str(task.context["dataset"]), str(task.context["selection"]))
    )
    metadata = manifest.metadata or {}
    if manifest.record_count <= 0 or metadata.get("question_ids_hash") not in {
        None,
        stable_hash(selection.question_ids),
    }:
        raise ValueError(f"Question identity mismatch for completed task {task.task_id}")
    if task.category == "extract_fixed_7b_graph" and manifest.record_count != len(
        selection.question_ids
    ):
        raise ValueError(f"Incomplete graph artifact: {task.task_id}")
    if task.category.startswith("generate_candidates_"):
        expected = len(selection.question_ids) * int(
            campaign.config.require("generation.candidates_per_question")
        )
        if manifest.record_count != expected:
            raise ValueError(f"Incomplete five-candidate artifact: {task.task_id}")
    if task.category.startswith("restricted_regeneration_") and manifest.record_count != len(
        selection.question_ids
    ):
        raise ValueError(f"Incomplete regeneration artifact: {task.task_id}")
    usage = task.outputs[1].resolved
    usage_manifest = validate_artifact(usage, expected_config=expected_config)
    if usage_manifest.input_hashes != {usage_input_key: file_sha256(primary)}:
        raise ValueError(f"Usage ledger is not bound to {primary}: {usage}")


def _validate_tuning_task(campaign: Campaign, task: CampaignTask) -> None:
    weights = task.outputs[0].resolved
    trials = task.outputs[1].resolved
    payload = read_json(weights)
    expected = task.context
    frozen = payload.get("frozen_context")
    if not isinstance(frozen, dict):
        raise ValueError("Tuned weights lack frozen_context")
    common_config = {
        "config_hash": campaign.config.hash,
        "tuning": campaign.config.require("scoring.tuning"),
        "frozen_context": frozen,
    }
    weights_manifest = validate_artifact(
        weights,
        expected_config={**common_config, "artifact": "scorer_weights"},
    )
    trials_manifest = validate_artifact(
        trials,
        expected_config={**common_config, "artifact": "weight_trials"},
    )
    if (
        weights_manifest.stage != "scorer_weights"
        or trials_manifest.stage != "scorer_weight_tuning"
        or payload.get("test_data_used") is not False
        or payload.get("datasets") != expected["datasets"]
        or payload.get("models") != expected["models"]
        or payload.get("retriever") != expected["retriever"]
        or payload.get("selection") != "tune"
        or frozen.get("config_hash") != campaign.config.hash
        or frozen.get("datasets") != expected["datasets"]
        or frozen.get("models") != expected["models"]
        or frozen.get("retriever") != expected["retriever"]
        or frozen.get("selection") != "tune"
    ):
        raise ValueError("Completed scorer tuning does not match the frozen pooled tune grid")
    trials_manifest_path = trials.with_suffix(trials.suffix + ".manifest.json")
    if weights_manifest.input_hashes.get("weight_trials") != file_sha256(trials) or (
        weights_manifest.input_hashes.get("weight_trials_manifest")
        != file_sha256(trials_manifest_path)
    ):
        raise ValueError("Scorer weights are not bound to the validated weight-trial artifact")


def _validate_gcro_task(campaign: Campaign, task: CampaignTask) -> None:
    context = task.context
    dataset = str(context["dataset"])
    selection_name = str(context["selection"])
    retriever = str(context["retriever"])
    model = str(context["model"])
    ids_path = _ids_path(campaign.paths, dataset, selection_name)
    prepared = _prepared_path(campaign.paths, campaign.config, dataset, selection_name)
    retrieval = _retrieval_path(campaign.paths, dataset, selection_name, retriever)
    graphs = _graph_path(campaign.paths, campaign.config, dataset, selection_name, retriever)
    model_context = ModelContext(dataset, selection_name, retriever, model)
    candidates = _candidate_path(campaign.paths, model_context, "graph")
    regeneration = _regeneration_path(campaign.paths, model_context)
    weights = _weights_path(campaign.paths)
    input_hashes = {
        "prepared": file_sha256(prepared),
        "id_selection": file_sha256(ids_path),
        "retrieval": file_sha256(retrieval),
        "graphs": file_sha256(graphs),
        "candidates": file_sha256(candidates),
        "regeneration_candidates": file_sha256(regeneration),
        "weights": file_sha256(weights),
    }
    stage_config = {
        "config_hash": campaign.config.hash,
        "dataset": dataset,
        "selection": selection_name,
        "retriever": retriever,
        "model": model,
        "weights_sha256": input_hashes["weights"],
        "regeneration_candidates_sha256": input_hashes["regeneration_candidates"],
        "constraints": campaign.config.require("constraints"),
        "scoring": campaign.config.require("scoring"),
        "input_hashes": input_hashes,
    }
    question_results = task.outputs[0].resolved
    result_manifest = validate_artifact(question_results, expected_config=stage_config)
    selection = load_id_selection(ids_path)
    metadata = result_manifest.metadata or {}
    if (
        result_manifest.stage != "run_gcro"
        or result_manifest.input_hashes != input_hashes
        or result_manifest.record_count != len(selection.question_ids)
        or metadata.get("question_ids_hash") != stable_hash(selection.question_ids)
    ):
        raise ValueError(f"Completed GCRO output is not the frozen Gate context: {task.task_id}")
    for spec, stage in zip(
        task.outputs[1:], ("gcro_predictions", "gcro_runtime_usage"), strict=True
    ):
        manifest = validate_artifact(spec.resolved, expected_config=stage_config)
        if manifest.stage != stage or manifest.input_hashes != {
            "question_results": file_sha256(question_results)
        }:
            raise ValueError(f"GCRO derived artifact is not bound to question results: {spec.path}")


def _validate_baseline_task(campaign: Campaign, task: CampaignTask) -> None:
    context = task.context
    dataset = str(context["dataset"])
    selection_name = str(context["selection"])
    model = str(context["model"])
    retriever = str(context["retriever"])
    methods = {str(value) for value in context["methods"]}
    selection = load_id_selection(_ids_path(campaign.paths, dataset, selection_name))
    manifest = validate_artifact(task.outputs[0].resolved)
    examples = _examples_path(campaign.paths, campaign.config, dataset, selection_name)
    ids_path = _ids_path(campaign.paths, dataset, selection_name)
    retrieval_path = _retrieval_path(campaign.paths, dataset, selection_name, retriever)
    expected_input_hashes = {
        "questions": file_sha256(examples),
        "selection_ids": file_sha256(ids_path),
        "retrieval": file_sha256(retrieval_path),
    }
    executor_path = Path(str(context["executor_config_path"]))
    executor_payload = context["executor_config_payload"]
    if not isinstance(executor_payload, dict):
        raise ValueError(f"Baseline executor payload is malformed: {task.task_id}")
    executor_manifest = validate_artifact(
        executor_path,
        expected_config={
            "task_id": task.task_id,
            "payload_sha256": stable_hash(executor_payload),
        },
    )
    if (
        executor_manifest.stage != "campaign_executor_config"
        or read_json(executor_path) != executor_payload
    ):
        raise ValueError(f"Baseline executor config is not reproducible: {task.task_id}")
    executor_hashes = {
        "executor_config": file_sha256(executor_path),
        "experiment_config": file_sha256(str(executor_payload["experiment_config"])),
        "retrieval": file_sha256(str(executor_payload["retrieval"])),
        "graphs": file_sha256(str(executor_payload["graphs"])),
        "candidates": file_sha256(str(executor_payload["candidates"])),
        "regeneration_candidates": file_sha256(str(executor_payload["regeneration_candidates"])),
        "weights": file_sha256(str(executor_payload["weights"])),
    }
    expected_input_hashes.update(
        {f"gcro_executor_{key}": value for key, value in executor_hashes.items()}
    )
    official_flags = [
        task.argv[index + 1]
        for index, value in enumerate(task.argv)
        if value == "--official-adapter-config"
    ]
    if official_flags:
        expected_input_hashes["official_adapter_config"] = file_sha256(official_flags[0])
    metadata = manifest.metadata or {}
    if (
        manifest.stage != "run_baselines"
        or manifest.input_hashes != expected_input_hashes
        or metadata.get("dataset") != dataset
        or metadata.get("selection") != selection_name
        or metadata.get("model_id") != model
        or metadata.get("retriever") != retriever
        or metadata.get("question_ids_hash") != stable_hash(selection.question_ids)
    ):
        raise ValueError(f"Completed baseline context mismatch: {task.task_id}")
    rows = list(iter_jsonl(task.outputs[0].resolved))
    observed_methods = {str(row.get("method", "")) for row in rows}
    if observed_methods != methods:
        raise ValueError(
            f"Completed baseline method set mismatch for {task.task_id}: "
            f"{sorted(observed_methods)} != {sorted(methods)}"
        )
    expected_ids = set(selection.question_ids)
    identities: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        if (
            str(row.get("dataset", "")) != dataset
            or str(row.get("selection", "")) != selection_name
            or str(row.get("model_id", "")) != model
            or str(row.get("retriever", "")) != retriever
        ):
            raise ValueError(f"Baseline row context mismatch for {task.task_id}")
        key = (str(row["method"]), str(row["replicate_id"]))
        identities.setdefault(key, set()).add(str(row["question_id"]))
    if any(question_ids != expected_ids for question_ids in identities.values()):
        raise ValueError(f"Baseline replicate does not cover exact selection: {task.task_id}")
    sc_replicates = {replicate for method, replicate in identities if method == "self_consistency"}
    expected_sc = {
        f"generation_seed_{seed}"
        for seed in campaign.config.require("baselines.self_consistency.generation_seeds")
    }
    if "self_consistency" in methods and sc_replicates != expected_sc:
        raise ValueError(f"Self-consistency seed coverage mismatch: {task.task_id}")
    deterministic_methods = methods - {"self_consistency", "tot_5_request"}
    if any((method, "deterministic") not in identities for method in deterministic_methods):
        raise ValueError(f"Deterministic baseline replicate is missing: {task.task_id}")
    usage_manifest = validate_artifact(task.outputs[1].resolved)
    candidate_manifest = validate_artifact(task.outputs[2].resolved)
    if usage_manifest.input_hashes.get("baseline_results") != file_sha256(task.outputs[0].resolved):
        raise ValueError(f"Baseline usage is not bound to results: {task.task_id}")
    if candidate_manifest.input_hashes != expected_input_hashes:
        raise ValueError(f"Baseline candidates have stale provenance: {task.task_id}")


def _single_argv_value(task: CampaignTask, flag: str) -> Path:
    values = [task.argv[index + 1] for index, value in enumerate(task.argv[:-1]) if value == flag]
    if len(values) != 1:
        raise ValueError(f"Task {task.task_id} must declare exactly one {flag}")
    return Path(values[0]).resolve()


def _manifest_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def _expected_gate_analysis_inputs(task: CampaignTask) -> dict[str, str]:
    """Reconstruct the exact SHA-256 map written by each formal Gate analysis."""

    if task.category.endswith("_qa_evaluation"):
        examples = _single_argv_value(task, "--examples")
        predictions = _single_argv_value(task, "--predictions")
        selection_ids = _single_argv_value(task, "--selection-ids")
        source_manifest = validate_artifact(predictions)
        if source_manifest.stage != "run_baselines":
            raise ValueError(f"Gate QA source is not a baseline artifact: {task.task_id}")
        return {
            "examples": file_sha256(examples),
            "predictions": file_sha256(predictions),
            "generation_source": source_manifest.output_sha256,
            "selection_ids": file_sha256(selection_ids),
        }
    if task.category.endswith("_statistics"):
        return {
            "scores": file_sha256(_single_argv_value(task, "--scores")),
            "config": file_sha256(_single_argv_value(task, "--config")),
            "matrix_config": file_sha256(_single_argv_value(task, "--matrix-config")),
        }
    if task.category in {
        "gate2_candidate_evaluation",
        "gate2_expansion_candidate_evaluation",
    }:
        return {
            "candidates": file_sha256(_single_argv_value(task, "--candidates")),
            "candidates_manifest:0": file_sha256(
                _manifest_path(_single_argv_value(task, "--candidates"))
            ),
            "selection_ids": file_sha256(_single_argv_value(task, "--selection-ids")),
            "config": file_sha256(_single_argv_value(task, "--config")),
            "matrix_config": file_sha256(_single_argv_value(task, "--matrix-config")),
        }

    base = {
        "config": file_sha256(_single_argv_value(task, "--config")),
        "matrix_config": file_sha256(_single_argv_value(task, "--matrix-config")),
        "selection_ids": file_sha256(_single_argv_value(task, "--selection-ids")),
    }
    if task.category in {"gate1_evaluation", "gate1_expansion_evaluation"}:
        examples = _single_argv_value(task, "--examples")
        question_results = _single_argv_value(task, "--question-results")
        expected = {
            **base,
            "examples": file_sha256(examples),
            "examples_manifest": file_sha256(_manifest_path(examples)),
            "question_results": file_sha256(question_results),
            "question_results_manifest": file_sha256(_manifest_path(question_results)),
        }
        if task.category == "gate1_expansion_evaluation":
            initial = _single_argv_value(task, "--initial-decision")
            expected.update(
                {
                    "initial_gate1_decision": file_sha256(initial),
                    "initial_gate1_decision_manifest": file_sha256(
                        _manifest_path(initial)
                    ),
                }
            )
        return expected
    statistics = _single_argv_value(task, "--statistics")
    if task.category in {"gate2_evaluation", "gate2_expansion_evaluation"}:
        diversity = _single_argv_value(task, "--diversity")
        expected = {
            **base,
            "statistics": file_sha256(statistics),
            "statistics_manifest": file_sha256(_manifest_path(statistics)),
            "diversity": file_sha256(diversity),
            "diversity_manifest": file_sha256(_manifest_path(diversity)),
        }
        if task.category == "gate2_expansion_evaluation":
            initial = _single_argv_value(task, "--initial-decision")
            expected.update(
                {
                    "initial_gate2_decision": file_sha256(initial),
                    "initial_gate2_decision_manifest": file_sha256(
                        _manifest_path(initial)
                    ),
                }
            )
        return expected
    if task.category in {"gate3_evaluation", "gate3_expansion_evaluation"}:
        small = _single_argv_value(task, "--small-backbone-statistics")
        expected = {
            **base,
            "statistics": file_sha256(statistics),
            "statistics_manifest": file_sha256(_manifest_path(statistics)),
            "small_backbone_statistics": file_sha256(small),
            "small_backbone_statistics_manifest": file_sha256(_manifest_path(small)),
        }
        if task.category == "gate3_expansion_evaluation":
            initial = _single_argv_value(task, "--initial-decision")
            expected.update(
                {
                    "initial_gate3_decision": file_sha256(initial),
                    "initial_gate3_decision_manifest": file_sha256(_manifest_path(initial)),
                }
            )
        return expected
    raise ValueError(f"Unsupported formal Gate analysis task: {task.task_id}")


def _validate_gate_analysis_task(campaign: Campaign, task: CampaignTask) -> None:
    expected_inputs = _expected_gate_analysis_inputs(task)
    for spec in task.outputs:
        manifest = validate_artifact(spec.resolved)
        if manifest.input_hashes != expected_inputs:
            raise ValueError(f"Formal Gate output has stale input hashes: {task.task_id}")

    if task.category.endswith("_qa_evaluation"):
        selection = load_id_selection(_single_argv_value(task, "--selection-ids"))
        ordered_hash = stable_hash(selection.question_ids)
        set_hash = stable_hash(sorted(selection.question_ids))
        report_manifest = validate_artifact(
            task.outputs[0].resolved,
            expected_config={
                "metric_protocol": "squad_hotpot_explicit_native_abstention_zero_v1",
                "selection": selection.name,
                "selection_ids_sha256": ordered_hash,
            },
        )
        score_manifest = validate_artifact(
            task.outputs[1].resolved,
            expected_config={
                "metric_protocol": "squad_hotpot_explicit_native_abstention_zero_v1",
                "output": str(task.outputs[0].resolved.resolve()),
                "selection": selection.name,
                "selection_ids_sha256": ordered_hash,
                "selection_id_set_sha256": set_hash,
            },
        )
        if report_manifest.record_count != 1:
            raise ValueError(f"Gate QA report must contain one record: {task.task_id}")
        score_metadata = score_manifest.metadata or {}
        if score_metadata.get("models") != [str(task.context["model"])] or score_metadata.get(
            "retrievers"
        ) != [str(task.context["retriever"])]:
            raise ValueError(f"Gate QA score context mismatch: {task.task_id}")
    elif task.category.endswith("_statistics"):
        merged_config = ExperimentConfig.from_files(campaign.paths.config, campaign.paths.matrix)
        family = str(task.context["comparison_family"])
        family_key = {
            "gate2": "gate2_graph_contribution",
            "gate3": "gate3_large_backbone",
        }[family]
        family_methods = {
            str(value) for value in merged_config.require(f"experiment_matrix.{family_key}.methods")
        }
        comparisons = [
            (str(pair[0]), str(pair[1]))
            for pair in merged_config.require("statistics.primary_comparisons")
            if str(pair[0]) in family_methods and str(pair[1]) in family_methods
        ]
        matrix_stochastic = sorted(
            set(merged_config.require("experiment_matrix.statistical_inference.stochastic_methods"))
        )
        gate2_expansion = "--gate2-inconclusive-expansion" in task.argv
        gate3_expansion = "--gate3-inconclusive-expansion" in task.argv
        if gate2_expansion and gate3_expansion:
            raise ValueError(f"Gate statistics expansion flags conflict: {task.task_id}")
        expected_statistics_config = {
            "config_hash": merged_config.hash,
            "metric": "exact_match",
            "stratify_by": [
                "dataset",
                "selection",
                "selection_id_set_sha256",
                "model_id",
                "retriever",
            ],
            "comparisons": comparisons,
            "resamples": int(merged_config.require("statistics.paired_bootstrap_resamples")),
            "confidence": float(merged_config.require("statistics.confidence_level")),
            "seed": int(merged_config.require("seed")),
            "alpha": float(merged_config.get("statistics.alpha", 0.05)),
            "comparison_family": family,
            "gate3_small_reference": "--gate3-small-reference" in task.argv,
            "deterministic_repetitions": int(
                merged_config.require(
                    "experiment_matrix.statistical_inference.deterministic_repetitions"
                )
            ),
            "stochastic_methods": matrix_stochastic,
        }
        if gate2_expansion:
            expected_statistics_config["gate2_inconclusive_expansion"] = True
        if gate3_expansion:
            expected_statistics_config["gate3_inconclusive_expansion"] = True
        statistics_manifest = validate_artifact(
            task.outputs[0].resolved,
            expected_config=expected_statistics_config,
        )
        if statistics_manifest.record_count != 1:
            raise ValueError(f"Gate statistics must contain one report: {task.task_id}")
        report = read_json(task.outputs[0].resolved)
        strata = report.get("strata") if isinstance(report, dict) else None
        small_reference = "--gate3-small-reference" in task.argv
        if (
            not isinstance(strata, list)
            or not strata
            or report.get("comparison_family") != task.context["comparison_family"]
            or bool(report.get("gate3_small_reference")) != small_reference
            or bool(report.get("gate2_inconclusive_expansion")) != gate2_expansion
            or bool(report.get("gate3_inconclusive_expansion")) != gate3_expansion
        ):
            raise ValueError(f"Gate statistics protocol mismatch: {task.task_id}")
        expected_context = {
            "dataset": task.context["dataset"],
            "selection": task.context["selection"],
            "model_id": task.context["model"],
            "retriever": task.context["retriever"],
        }
        if any(
            not isinstance(stratum, dict)
            or any(stratum.get(key) != value for key, value in expected_context.items())
            for stratum in strata
        ):
            raise ValueError(f"Gate statistics stratum mismatch: {task.task_id}")
    elif task.category in {
        "gate2_candidate_evaluation",
        "gate2_expansion_candidate_evaluation",
    }:
        selection = load_id_selection(_single_argv_value(task, "--selection-ids"))
        expansion = task.category == "gate2_expansion_candidate_evaluation"
        expected_config: dict[str, object] = {
            "method_override": None,
            "resolved_method": None,
            "include_regeneration": False,
            "selection": selection.name,
            "selection_ids_sha256": stable_hash(selection.question_ids),
            "comparison_family": "gate2",
        }
        if expansion:
            expected_config["gate2_inconclusive_expansion"] = True
        manifest = validate_artifact(
            task.outputs[0].resolved,
            expected_config=expected_config,
        )
        if manifest.record_count != 1:
            raise ValueError("Gate-2 diversity output must contain one report record")
    else:
        payload = read_json(task.outputs[0].resolved)
        if not isinstance(payload, dict) or payload.get("input_hashes") != expected_inputs:
            raise ValueError(f"Gate decision payload/hash mismatch: {task.task_id}")
        merged_config = ExperimentConfig.from_files(campaign.paths.config, campaign.paths.matrix)
        matrix_key = cast(
            GateMatrixKey,
            {
                "gate1_evaluation": "gate1_constraint_validity",
                "gate1_expansion_evaluation": "gate1_constraint_validity",
                "gate2_evaluation": "gate2_graph_contribution",
                "gate2_expansion_evaluation": "gate2_graph_contribution",
                "gate3_evaluation": "gate3_large_backbone",
                "gate3_expansion_evaluation": "gate3_large_backbone",
            }[task.category],
        )
        selection = load_id_selection(_single_argv_value(task, "--selection-ids"))
        protocol = frozen_gate_protocol(
            merged_config,
            matrix_key,
            dataset=selection.dataset,
        )
        ordered_hash = stable_hash(selection.question_ids)
        set_hash = stable_hash(sorted(selection.question_ids))
        expansion_evaluation = task.category in {
            "gate1_expansion_evaluation",
            "gate2_expansion_evaluation",
            "gate3_expansion_evaluation",
        }
        analysis_phase = (
            "inconclusive_expansion_1000" if expansion_evaluation else "initial_300"
        )
        decision_manifest = validate_artifact(
            task.outputs[0].resolved,
            expected_config={
                "config_hash": merged_config.hash,
                "gate": matrix_key,
                "frozen_protocol": protocol.to_dict(),
                "selection_ids_sha256": ordered_hash,
                "selection_id_set_sha256": set_hash,
                "interpretation_policy": "frozen_configured_thresholds_v1",
                "analysis_phase": analysis_phase,
            },
        )
        expected_metadata = {
            "gate": matrix_key,
            "dataset": protocol.dataset,
            "selection": selection.name,
            "model_id": protocol.model_id,
            "retriever": protocol.retriever,
            "methods": list(protocol.methods),
            "question_count": len(selection.question_ids),
            "question_ids_hash": ordered_hash,
            "selection_id_set_sha256": set_hash,
            "analysis_phase": analysis_phase,
        }
        metadata = decision_manifest.metadata or {}
        if decision_manifest.record_count != 1 or any(
            metadata.get(key) != value for key, value in expected_metadata.items()
        ):
            raise ValueError(f"Gate decision protocol metadata mismatch: {task.task_id}")
        if (
            payload.get("gate") != matrix_key
            or payload.get("config_hash") != merged_config.hash
            or payload.get("frozen_protocol") != protocol.to_dict()
            or payload.get("analysis_phase") != analysis_phase
        ):
            raise ValueError(f"Gate decision payload protocol mismatch: {task.task_id}")
        if expansion_evaluation:
            decision = payload.get("decision")
            if not isinstance(decision, dict):
                raise ValueError(f"Gate expansion phase mismatch: {task.task_id}")
            if decision.get("status") == "inconclusive" and not str(
                decision.get("required_action", "")
            ).startswith("Stop the Gate analysis"):
                raise ValueError(
                    f"Repeated Gate inconclusive result must terminate: {task.task_id}"
                )


def _validate_preflight_task(campaign: Campaign, task: CampaignTask) -> None:
    payload = read_json(task.outputs[0].resolved)
    if (
        payload.get("mode") != "dry_run_readiness_plan_only"
        or payload.get("config_hash") != campaign.config.hash
    ):
        raise ValueError(f"Stale readiness report: {task.outputs[0].path}")
    if (
        task.context.get("require_selections")
        and int(payload.get("missing_selection_count", -1)) != 0
    ):
        raise ValueError("Selection readiness report still records missing frozen IDs")


def _validate_completed_task(campaign: Campaign, task: CampaignTask) -> None:
    for spec in task.outputs:
        if spec.stage is None:
            _validate_spec(spec)
            continue
        manifest = validate_artifact(spec.resolved)
        if manifest.stage != spec.stage:
            raise ValueError(
                f"Unexpected artifact stage for {spec.path}: {manifest.stage} != {spec.stage}"
            )
        metadata = manifest.metadata or {}
        for context_key, metadata_key in (
            ("dataset", "dataset"),
            ("selection", "selection"),
            ("retriever", "retriever"),
            ("model", "model_id"),
        ):
            if metadata_key in metadata and context_key in task.context:
                if str(metadata[metadata_key]) != str(task.context[context_key]):
                    raise ValueError(
                        f"Completed {task.task_id} has mismatched {metadata_key}: "
                        f"{metadata[metadata_key]!r} != {task.context[context_key]!r}"
                    )
    if task.category == "prepare_data":
        _validate_prepare_task(campaign, task)
    elif task.category == "materialize_selection":
        _validate_materialized_task(campaign, task)
    elif task.category == "retrieval_bm25":
        _validate_retrieval_task(campaign, task)
    elif task.category in {
        "extract_fixed_7b_graph",
        "generate_candidates_graph",
        "generate_candidates_no_graph",
        "generate_candidates_graph_no_path",
        "restricted_regeneration_standard",
        "restricted_regeneration_no_path_information",
    }:
        _validate_model_stage_task(campaign, task)
    elif task.category == "global_scorer_tuning":
        _validate_tuning_task(campaign, task)
    elif task.category == "preflight":
        _validate_preflight_task(campaign, task)
    elif task.category in {"gate1_gcro", "gate1_expansion_gcro"}:
        _validate_gcro_task(campaign, task)
    elif task.category.endswith("_baselines"):
        _validate_baseline_task(campaign, task)
    elif task.category in {
        "gate1_evaluation",
        "gate1_expansion_evaluation",
        "gate2_qa_evaluation",
        "gate2_expansion_qa_evaluation",
        "gate2_statistics",
        "gate2_expansion_statistics",
        "gate2_candidate_evaluation",
        "gate2_expansion_candidate_evaluation",
        "gate2_evaluation",
        "gate2_expansion_evaluation",
        "gate3_large_qa_evaluation",
        "gate3_large_statistics",
        "gate3_small_reference_qa_evaluation",
        "gate3_small_reference_statistics",
        "gate3_evaluation",
        "gate3_expansion_large_qa_evaluation",
        "gate3_expansion_large_statistics",
        "gate3_expansion_small_reference_qa_evaluation",
        "gate3_expansion_small_reference_statistics",
        "gate3_expansion_evaluation",
    }:
        _validate_gate_analysis_task(campaign, task)


def _checkpoint_present(task: CampaignTask) -> bool:
    return any(
        root.exists() and any(path.is_file() for path in root.rglob("*"))
        for raw in task.checkpoint_roots
        for root in [Path(raw)]
    )


def observe_task(campaign: Campaign, task: CampaignTask) -> str:
    if not task.argv:
        return "unresolved_plan"
    states = [_artifact_state(spec) for spec in task.outputs]
    if states and all(state == "present" for state in states):
        _validate_completed_task(campaign, task)
        return "validated_reusable"
    if any(state in {"present", "partial"} for state in states):
        return "invalid_partial_output"
    if _checkpoint_present(task):
        return "resumable_checkpoint" if campaign.resume else "checkpoint_requires_resume"
    return "planned_not_executed" if task.execution_policy == "plan_only" else "pending"


def _validate_required_inputs(task: CampaignTask) -> None:
    for spec in task.required_inputs:
        _validate_spec(spec)


def _ensure_executor_config(task: CampaignTask) -> None:
    """Publish the exact gold-free executor binding without overwriting it."""

    raw_path = task.context.get("executor_config_path")
    payload = task.context.get("executor_config_payload")
    if raw_path is None and payload is None:
        return
    if not isinstance(raw_path, str) or not isinstance(payload, dict):
        raise ValueError(f"Malformed executor-config declaration for {task.task_id}")
    path = Path(raw_path).resolve()
    if not _inside(path, CAMPAIGN_ROOT):
        raise ValueError(f"Executor config escapes campaign root: {path}")
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    expected_config = {
        "task_id": task.task_id,
        "payload_sha256": stable_hash(payload),
    }
    state = (path.exists(), manifest_path.exists())
    if state == (True, True):
        manifest = validate_artifact(path, expected_config=expected_config)
        if manifest.stage != "campaign_executor_config" or read_json(path) != payload:
            raise ValueError(f"Existing executor config differs from frozen task: {path}")
        return
    if state != (False, False):
        raise ValueError(f"Partial executor-config artifact exists: {path}")
    input_hashes = {
        key: file_sha256(value)
        for key, value in payload.items()
        if key
        in {
            "experiment_config",
            "retrieval",
            "graphs",
            "candidates",
            "regeneration_candidates",
            "weights",
        }
        and isinstance(value, str)
    }
    write_json_artifact(
        path,
        payload,
        stage="campaign_executor_config",
        config=expected_config,
        input_hashes=input_hashes,
        metadata={
            "gold_fields_loaded": False,
            "dataset": payload["dataset"],
            "model_id": payload["model_id"],
            "retriever": payload["retriever"],
        },
    )


def _wrapped_argv(campaign: Campaign, task: CampaignTask) -> list[str]:
    return [
        str(campaign.paths.python),
        _script(campaign.paths, "run_with_evidence.py"),
        "--ledger",
        str(campaign.paths.ledger),
        "--log-dir",
        str(campaign.paths.log_root),
        "--name",
        task.task_id,
        "--",
        *task.argv,
    ]


def _selected_tasks(campaign: Campaign, phase: str) -> list[CampaignTask]:
    return [task for task in campaign.tasks if phase == "all" or task.phase == phase]


def _task_snapshot(
    campaign: Campaign, task: CampaignTask, *, inspect_state: bool
) -> dict[str, Any]:
    status = observe_task(campaign, task) if inspect_state else "not_inspected"
    entrypoint = Path(task.argv[1]).resolve() if len(task.argv) > 1 else None
    return {
        "task_id": task.task_id,
        "phase": task.phase,
        "category": task.category,
        "execution_policy": task.execution_policy,
        "status": status,
        "argv": list(task.argv),
        "entrypoint_sha256": (
            file_sha256(entrypoint) if entrypoint is not None and entrypoint.is_file() else None
        ),
        "wrapped_argv": _wrapped_argv(campaign, task) if task.argv else [],
        "cwd": str(campaign.paths.project_root),
        "environment": dict(task.environment),
        "outputs": [asdict(output) for output in task.outputs],
        "required_inputs": [asdict(value) for value in task.required_inputs],
        "checkpoint_roots": list(task.checkpoint_roots),
        "dependencies": list(task.dependencies),
        "blockers": list(task.blockers),
        "alternative_group": task.alternative_group,
        "context": task.context,
    }


def campaign_snapshot(
    campaign: Campaign,
    *,
    phase: str,
    dry_run: bool,
    inspect_state: bool = True,
) -> dict[str, Any]:
    selected = _selected_tasks(campaign, phase)
    orchestrator_path = Path(__file__).resolve()
    wrapper_path = campaign.paths.project_root / "scripts" / "run_with_evidence.py"
    official_adapter_paths = sorted(
        {
            task.argv[index + 1]
            for task in selected
            for index, value in enumerate(task.argv[:-1])
            if value == "--official-adapter-config"
        }
    )
    official_adapter_hashes = {
        raw_path: file_sha256(raw_path) if Path(raw_path).is_file() else None
        for raw_path in official_adapter_paths
    }
    command_core = [
        {
            "task_id": task.task_id,
            "phase": task.phase,
            "category": task.category,
            "argv": task.argv,
            "entrypoint_sha256": (
                file_sha256(task.argv[1])
                if len(task.argv) > 1 and Path(task.argv[1]).is_file()
                else None
            ),
            "environment": task.environment,
            "outputs": [asdict(output) for output in task.outputs],
            "required_inputs": [asdict(value) for value in task.required_inputs],
            "checkpoint_roots": task.checkpoint_roots,
            "dependencies": task.dependencies,
            "execution_policy": task.execution_policy,
            "blockers": task.blockers,
            "alternative_group": task.alternative_group,
            "context": task.context,
        }
        for task in selected
    ]
    fingerprint = stable_hash(
        {
            "campaign_kind": campaign.campaign_kind,
            "config_hash": campaign.config.hash,
            "base_sha256": file_sha256(campaign.paths.config),
            "matrix_sha256": file_sha256(campaign.paths.matrix),
            "dag_sha256": file_sha256(campaign.paths.dag),
            "orchestrator_sha256": file_sha256(orchestrator_path),
            "evidence_wrapper_sha256": file_sha256(wrapper_path),
            "official_adapter_hashes": official_adapter_hashes,
            "phase": phase,
            "mode": "dry_run" if dry_run else "execution",
            "workers": campaign.workers,
            "resume": campaign.resume,
            "gate_trigger_provenance": campaign.gate_trigger_provenance,
            "commands": command_core,
        }
    )
    task_rows = [_task_snapshot(campaign, task, inspect_state=inspect_state) for task in selected]
    return {
        "schema_version": "gcro-formal-campaign-v1",
        "artifact_kind": "gcro_campaign_command_plan",
        "campaign_kind": campaign.campaign_kind,
        "mode": "dry_run_no_child_commands" if dry_run else "pre_execution_plan",
        "plan_fingerprint": fingerprint,
        "phase": phase,
        "workers": campaign.workers,
        "resume": campaign.resume,
        "subprocess_protocol": "argv_list_shell_false_via_run_with_evidence",
        "failure_policy": "stop_on_first_nonzero_or_invalid_artifact",
        "reuse_policy": (
            "validate_complete_artifact_never_overwrite; partial_checkpoints_require_resume"
        ),
        "phase_c_policy": (
            "initial_inconclusive_verified;single_hotpot_dev1000_followup;"
            "frozen_methods_thresholds;second_inconclusive_stops"
            if campaign.campaign_kind in GATE_EXPANSION_KINDS
            else (
                "gate1_gate2_automatic;gate3_automatic_only_with_official_adapter_and_"
                "explicit_small_reference"
            )
        ),
        "paths": {key: str(value) for key, value in asdict(campaign.paths).items()},
        "configuration": {
            "base_path": str(campaign.paths.config),
            "base_sha256": file_sha256(campaign.paths.config),
            "base_config_hash": campaign.config.hash,
            "matrix_path": str(campaign.paths.matrix),
            "matrix_sha256": file_sha256(campaign.paths.matrix),
            "dag_path": str(campaign.paths.dag),
            "dag_sha256": file_sha256(campaign.paths.dag),
            "orchestrator_path": str(orchestrator_path),
            "orchestrator_sha256": file_sha256(orchestrator_path),
            "evidence_wrapper_path": str(wrapper_path),
            "evidence_wrapper_sha256": file_sha256(wrapper_path),
            "official_adapter_configs": official_adapter_hashes,
            "gate_trigger_provenance": campaign.gate_trigger_provenance,
        },
        "coverage": {
            "selection_pairs": [list(pair) for pair in campaign.selection_pairs],
            "retrieval_pairs": [list(pair) for pair in campaign.retrieval_pairs],
            "fixed_7b_graph_pairs": [list(pair) for pair in campaign.graph_pairs],
            "graph_candidate_contexts": [asdict(value) for value in campaign.graph_contexts],
            "no_graph_candidate_contexts": [asdict(value) for value in campaign.no_graph_contexts],
            "graph_no_path_candidate_contexts": [
                asdict(value) for value in campaign.no_path_contexts
            ],
            "restricted_regeneration_standard_contexts": [
                asdict(value) for value in campaign.graph_contexts
            ],
            "restricted_regeneration_no_path_contexts": [
                asdict(value) for value in campaign.no_path_contexts
            ],
            "global_tuning": (
                {
                    "scheduled": False,
                    "weights": "validated_external_frozen_input",
                }
                if campaign.campaign_kind in GATE_EXPANSION_KINDS
                else {
                    "scheduled": True,
                    "datasets": list(_matrix_block(campaign.matrix, "primary_qa")["datasets"]),
                    "models": list(_matrix_block(campaign.matrix, "primary_qa")["backbones"]),
                    "retriever": campaign.config.require("retrieval.primary.name"),
                    "selection": "tune",
                }
            ),
            "gate3_small_reference_branches": campaign.gate3_small_reference_models,
            "gate1_inconclusive_expansion": (
                {
                    "dataset": "hotpotqa",
                    "selection": "gate_expanded",
                    "question_count": 1000,
                    "held_out_test_used": False,
                    "stronger_backbone_test_used": False,
                }
                if campaign.campaign_kind == "gate1_inconclusive_expansion"
                else None
            ),
            "gate2_inconclusive_expansion": (
                {
                    "dataset": "hotpotqa",
                    "selection": "gate_expanded",
                    "question_count": 1000,
                    "held_out_test_used": False,
                    "stronger_backbone_test_used": False,
                }
                if campaign.campaign_kind == "gate2_inconclusive_expansion"
                else None
            ),
            "gate3_inconclusive_expansion": (
                {
                    "dataset": "hotpotqa",
                    "selection": "gate_expanded",
                    "question_count": 1000,
                    "held_out_test_used": False,
                    "stronger_backbone_test_used": False,
                }
                if campaign.campaign_kind == "gate3_inconclusive_expansion"
                else None
            ),
        },
        "task_counts": {
            "total": len(task_rows),
            "automatic": sum(row["execution_policy"] == "automatic" for row in task_rows),
            "plan_only": sum(row["execution_policy"] == "plan_only" for row in task_rows),
            "by_phase": {
                name: sum(row["phase"] == name for row in task_rows) for name in PHASE_ORDER
            },
        },
        "commands": task_rows,
        "unexecuted_plan": [row for row in task_rows if row["execution_policy"] == "plan_only"],
    }


def _publish_plan(path: Path, snapshot: Mapping[str, Any], *, resume: bool) -> str:
    path = path.expanduser().resolve()
    if not _inside(path, CAMPAIGN_ROOT):
        raise ValueError("--plan-output must live inside the dedicated campaign /data root")
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    state = (path.exists(), manifest_path.exists())
    artifact_config = {
        "campaign_kind": snapshot["campaign_kind"],
        "plan_fingerprint": snapshot["plan_fingerprint"],
        "phase": snapshot["phase"],
        "mode": snapshot["mode"],
    }
    if state == (True, True):
        validate_artifact(path, expected_config=artifact_config)
        existing = read_json(path)
        if existing.get("plan_fingerprint") != snapshot["plan_fingerprint"]:
            raise ValueError(f"Existing plan fingerprint differs: {path}")
        if not resume:
            raise FileExistsError(f"Campaign plan already exists; pass --resume to reuse: {path}")
        return "validated_reusable"
    if state != (False, False):
        raise ValueError(f"Partial campaign plan artifact exists: {path}")
    official_hashes = snapshot["configuration"].get("official_adapter_configs", {})
    if not isinstance(official_hashes, Mapping):
        raise ValueError("Campaign plan has malformed official-adapter provenance")
    published_input_hashes = {
        "base_config": str(snapshot["configuration"]["base_sha256"]),
        "experiment_matrix": str(snapshot["configuration"]["matrix_sha256"]),
        "artifact_dag": str(snapshot["configuration"]["dag_sha256"]),
        "orchestrator": str(snapshot["configuration"]["orchestrator_sha256"]),
        "evidence_wrapper": str(snapshot["configuration"]["evidence_wrapper_sha256"]),
    }
    published_input_hashes.update(
        {
            f"official_adapter_config_{index}": str(digest)
            for index, (_, digest) in enumerate(sorted(official_hashes.items()))
            if digest is not None
        }
    )
    trigger = snapshot["configuration"].get("gate_trigger_provenance")
    if trigger is not None:
        if not isinstance(trigger, Mapping):
            raise ValueError("Campaign plan has malformed Gate trigger provenance")
        decision_sha = trigger.get("sha256")
        manifest_sha = trigger.get("manifest_sha256")
        if not isinstance(decision_sha, str) or not isinstance(manifest_sha, str):
            raise ValueError("Campaign plan lacks Gate trigger artifact hashes")
        gate_name = {
            "gate1_inconclusive_expansion": "gate1",
            "gate2_inconclusive_expansion": "gate2",
            "gate3_inconclusive_expansion": "gate3",
        }.get(str(snapshot["campaign_kind"]))
        if gate_name is None:
            raise ValueError("Only isolated Gate-expansion plans may bind a trigger")
        published_input_hashes.update(
            {
                f"initial_{gate_name}_decision": decision_sha,
                f"initial_{gate_name}_decision_manifest": manifest_sha,
            }
        )
    write_json_artifact(
        path,
        dict(snapshot),
        stage="campaign_plan",
        config=artifact_config,
        input_hashes=published_input_hashes,
        metadata={
            "campaign_kind": snapshot["campaign_kind"],
            "executes_children": snapshot["mode"] != "dry_run_no_child_commands",
            "task_count": snapshot["task_counts"]["total"],
            "plan_only_count": snapshot["task_counts"]["plan_only"],
        },
    )
    return "written"


def _execute_campaign_locked(campaign: Campaign, *, phase: str) -> dict[str, int]:
    counts = {"executed": 0, "reused": 0, "plan_only": 0}
    selected_ids = {task.task_id for task in _selected_tasks(campaign, phase)}
    completed: set[str] = set()
    for task in _selected_tasks(campaign, phase):
        if task.execution_policy == "plan_only":
            counts["plan_only"] += 1
            continue
        missing_dependencies = [
            dependency
            for dependency in task.dependencies
            if dependency in selected_ids and dependency not in completed
        ]
        if missing_dependencies:
            raise RuntimeError(
                f"Task {task.task_id} has unfinished campaign dependencies: {missing_dependencies}"
            )
        state = observe_task(campaign, task)
        if state == "validated_reusable":
            counts["reused"] += 1
            completed.add(task.task_id)
            continue
        if state == "invalid_partial_output":
            raise RuntimeError(f"Refusing to overwrite partial canonical output for {task.task_id}")
        if state == "checkpoint_requires_resume":
            raise RuntimeError(
                f"Task {task.task_id} has checkpoints; pass --resume to validate and reuse them"
            )
        _validate_required_inputs(task)
        _ensure_executor_config(task)
        environment = os.environ.copy()
        environment.update(task.environment)
        completed_process = subprocess.run(
            _wrapped_argv(campaign, task),
            cwd=campaign.paths.project_root,
            env=environment,
            shell=False,
            check=False,
        )
        if completed_process.returncode != 0:
            raise RuntimeError(
                f"Campaign stopped: {task.task_id} exited {completed_process.returncode}"
            )
        post_state = observe_task(campaign, task)
        if post_state != "validated_reusable":
            raise RuntimeError(
                f"Campaign stopped: {task.task_id} did not publish a complete validated artifact"
            )
        counts["executed"] += 1
        completed.add(task.task_id)
    return counts


def execute_campaign(campaign: Campaign, *, phase: str) -> dict[str, int]:
    lock_path = campaign.paths.root / "environment" / EXECUTION_LOCK_NAME
    with _single_writer_execution_lock(
        lock_path,
        campaign_kind=campaign.campaign_kind,
        phase=phase,
    ):
        return _execute_campaign_locked(campaign, phase=phase)


def _arguments() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix",
        type=Path,
        default=project_root / "configs" / "experiment_matrix.yaml",
    )
    parser.add_argument("--dag", type=Path, default=project_root / "configs" / "artifact_dag.yaml")
    parser.add_argument("--phase", choices=("A", "B", "C", "all"), default="all")
    parser.add_argument(
        "--mode",
        choices=(
            "standard",
            "gate1-inconclusive-expansion",
            "gate2-inconclusive-expansion",
            "gate3-inconclusive-expansion",
        ),
        default="standard",
        help=(
            "Use an isolated Gate dev-1000 follow-up only after that Gate's validated "
            "initial inconclusive decision; standard never schedules any expansion."
        ),
    )
    parser.add_argument("--workers", type=_positive_int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write only the auditable JSON command plan; execute no child command.",
    )
    parser.add_argument("--plan-output", type=Path)
    parser.add_argument(
        "--gate3-small-reference-model",
        help=(
            "Explicitly select one primary-QA small backbone; omitted means plan both alternatives."
        ),
    )
    parser.add_argument(
        "--official-adapter-config",
        type=Path,
        help="Planned Gate-3 official worker config; it must live under the campaign /data root.",
    )
    parser.add_argument(
        "--initial-gate1-decision",
        type=Path,
        help=(
            "Required only in gate1-inconclusive-expansion mode; the artifact and "
            "sidecar must be the canonical initial HotpotQA tune-prefix-300 decision."
        ),
    )
    parser.add_argument(
        "--initial-gate2-decision",
        type=Path,
        help=(
            "Required only in gate2-inconclusive-expansion mode; the artifact and "
            "sidecar must be the canonical initial HotpotQA tune-prefix-300 decision."
        ),
    )
    parser.add_argument(
        "--initial-gate3-decision",
        type=Path,
        help=(
            "Required only in gate3-inconclusive-expansion mode; the artifact and "
            "sidecar must be the canonical initial HotpotQA tune-prefix-300 decision."
        ),
    )
    return parser.parse_args()


def _campaign_from_arguments(args: argparse.Namespace) -> Campaign:
    common = {
        "config_path": args.config,
        "matrix_path": args.matrix,
        "dag_path": args.dag,
        "python": Path(sys.executable),
        "workers": args.workers,
        "resume": args.resume,
    }
    initial_decisions = {
        "gate1": args.initial_gate1_decision,
        "gate2": args.initial_gate2_decision,
        "gate3": args.initial_gate3_decision,
    }
    if args.mode == "gate1-inconclusive-expansion":
        if initial_decisions["gate1"] is None:
            raise ValueError(
                "Gate 1 inconclusive expansion is fail-closed; missing "
                "--initial-gate1-decision"
            )
        forbidden = [
            f"--initial-{gate}-decision"
            for gate in ("gate2", "gate3")
            if initial_decisions[gate] is not None
        ]
        if args.gate3_small_reference_model is not None:
            forbidden.append("--gate3-small-reference-model")
        if args.official_adapter_config is not None:
            forbidden.append("--official-adapter-config")
        if forbidden:
            raise ValueError(
                "Gate 1 expansion accepts only its own trigger; unexpected "
                + ", ".join(forbidden)
            )
        return build_gate1_expansion_campaign(
            **common,
            initial_gate1_decision=Path(initial_decisions["gate1"]),
        )
    if args.mode == "gate2-inconclusive-expansion":
        if initial_decisions["gate2"] is None:
            raise ValueError(
                "Gate 2 inconclusive expansion is fail-closed; missing "
                "--initial-gate2-decision"
            )
        forbidden = [
            f"--initial-{gate}-decision"
            for gate in ("gate1", "gate3")
            if initial_decisions[gate] is not None
        ]
        if args.gate3_small_reference_model is not None:
            forbidden.append("--gate3-small-reference-model")
        if args.official_adapter_config is not None:
            forbidden.append("--official-adapter-config")
        if forbidden:
            raise ValueError(
                "Gate 2 expansion accepts only its own trigger; unexpected "
                + ", ".join(forbidden)
            )
        return build_gate2_expansion_campaign(
            **common,
            initial_gate2_decision=Path(initial_decisions["gate2"]),
        )
    if args.mode == "gate3-inconclusive-expansion":
        unexpected = [
            f"--initial-{gate}-decision"
            for gate in ("gate1", "gate2")
            if initial_decisions[gate] is not None
        ]
        if unexpected:
            raise ValueError(
                "Gate 3 expansion accepts only its own trigger; unexpected "
                + ", ".join(unexpected)
            )
        missing = [
            flag
            for flag, value in (
                ("--gate3-small-reference-model", args.gate3_small_reference_model),
                ("--official-adapter-config", args.official_adapter_config),
                ("--initial-gate3-decision", args.initial_gate3_decision),
            )
            if value is None
        ]
        if missing:
            raise ValueError(
                "Gate 3 inconclusive expansion is fail-closed; missing " + ", ".join(missing)
            )
        return build_gate3_expansion_campaign(
            **common,
            gate3_small_reference_model=str(args.gate3_small_reference_model),
            official_adapter_config=Path(args.official_adapter_config),
            initial_gate3_decision=Path(args.initial_gate3_decision),
        )
    unexpected_initial = [
        f"--initial-{gate}-decision"
        for gate, value in initial_decisions.items()
        if value is not None
    ]
    if unexpected_initial:
        raise ValueError(
            "Initial Gate decisions are valid only with their matching expansion mode: "
            + ", ".join(unexpected_initial)
        )
    return build_campaign(
        **common,
        gate3_small_reference_model=args.gate3_small_reference_model,
        official_adapter_config=args.official_adapter_config,
    )


def main() -> None:
    args = _arguments()
    campaign = _campaign_from_arguments(args)
    snapshot = campaign_snapshot(
        campaign,
        phase=args.phase,
        dry_run=args.dry_run,
        inspect_state=True,
    )
    plan_output = args.plan_output or campaign.paths.evidence_root / "campaign_plans" / (
        f"{campaign.campaign_kind}.{'dry_run' if args.dry_run else 'execution'}."
        f"phase_{args.phase.lower()}.{snapshot['plan_fingerprint'][:16]}.json"
    )
    plan_status = _publish_plan(plan_output, snapshot, resume=args.resume)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run_no_child_commands",
                    "campaign_kind": campaign.campaign_kind,
                    "plan": str(plan_output.resolve()),
                    "plan_status": plan_status,
                    "plan_fingerprint": snapshot["plan_fingerprint"],
                    "task_counts": snapshot["task_counts"],
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return
    counts = execute_campaign(campaign, phase=args.phase)
    print(
        json.dumps(
            {
                "mode": "campaign_execution",
                "campaign_kind": campaign.campaign_kind,
                "phase": args.phase,
                "plan": str(plan_output.resolve()),
                "plan_status": plan_status,
                **counts,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
