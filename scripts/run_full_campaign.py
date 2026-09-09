#!/usr/bin/env python3
"""Plan and execute the frozen post-gate TCSS revision campaign.

This file is deliberately independent from ``scripts/run_campaign.py``.  The
latter owns preparation, tuning, and Gates 1--3; this orchestrator first
validates those immutable gate artifacts and then expands every P0 and P1
block in ``experiment_matrix.yaml``.  Every executable experiment is launched
as an argv list through ``run_with_evidence.py`` with ``shell=False``.

Human judgements are never synthesized.  Router, triple-quality, and
reliability audit exporters publish blinded packets plus separately located
sealed keys.  Their label-dependent evaluators remain visible in the plan as
``human_blocked`` tasks until the corresponding annotation file is supplied.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection
from gcro.evaluation.reliability_audit_global import (
    GLOBAL_RELIABILITY_REPORT_POINTS,
    GLOBAL_RELIABILITY_SAMPLING_PROTOCOL,
)
from gcro.experiments.gates import frozen_gate_protocol
from gcro.io import (
    file_sha256,
    read_json,
    stable_hash,
    validate_artifact,
    write_json_artifact,
)

CAMPAIGN_ROOT = Path("/data/gaiyiming/gcro_tcss_revision_20260905")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASES = ("D", "E", "F")
ROOT_SELECTIONS = {"tune", "test"}
SMALL_REFERENCE_MODEL = "qwen2.5-7b-instruct"
FIXED_NOISE_MODEL = "llama3-8b-instruct"
FIXED_EXTRACTOR_NAMESPACE = "fixed_qwen25_7b"
DIAGNOSTIC_NAMESPACE = "diagnostic_qwen25_32b_self_extraction"
COST_METRICS = (
    "requests_per_question",
    "input_tokens_per_question",
    "output_tokens_per_question",
    "pipeline_wall_clock_seconds_per_question",
)
OFFICIAL_RUN_NAMESPACE_ENV = "GCRO_OFFICIAL_RUN_NAMESPACE"
EXECUTION_LOCK_NAME = "formal_campaign.execution.lock"
GATE_KEYS = (
    "gate1_constraint_validity",
    "gate2_graph_contribution",
    "gate3_large_backbone",
)
GATE_STATUS_KEYS = {
    "gate1_constraint_validity": "gate1_constraint_validity:hotpotqa",
    "gate2_graph_contribution": "gate2_graph_contribution:hotpotqa",
    "gate3_large_backbone": "gate3_large_backbone:hotpotqa",
}
GATE_CLI_NAMES = {
    "gate1_constraint_validity": "gate1",
    "gate2_graph_contribution": "gate2",
    "gate3_large_backbone": "gate3",
}


@dataclass(frozen=True, order=True)
class Context:
    dataset: str
    selection: str
    retriever: str
    model: str


@dataclass(frozen=True)
class InputSpec:
    path: str
    stage: str | None = None
    bind_to_output: bool = True

    @property
    def resolved(self) -> Path:
        return Path(self.path).expanduser().resolve()


@dataclass(frozen=True)
class OutputSpec:
    path: str
    stage: str | None = None

    @property
    def resolved(self) -> Path:
        return Path(self.path).expanduser().resolve()


@dataclass(frozen=True)
class ConditionalArg:
    """Append ``argv`` only when a completed artifact contains at least one row."""

    source: str
    argv: tuple[str, ...]


@dataclass
class CampaignTask:
    task_id: str
    phase: str
    dag_stage: str | None
    category: str
    argv: list[str]
    outputs: list[OutputSpec]
    dependencies: list[str] = field(default_factory=list)
    required_inputs: list[InputSpec] = field(default_factory=list)
    experiment_blocks: list[str] = field(default_factory=list)
    checkpoint_roots: list[str] = field(default_factory=list)
    environment: dict[str, str] = field(default_factory=dict)
    execution_policy: str = "automatic"
    blockers: list[str] = field(default_factory=list)
    condition: dict[str, str] | None = None
    conditional_args: list[ConditionalArg] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    executor_config_path: str | None = None
    executor_config_payload: dict[str, Any] | None = None
    private_outputs: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CampaignPaths:
    root: Path
    artifacts: Path
    runs: Path
    results: Path
    audits: Path
    evidence: Path
    logs: Path
    ledger: Path
    environment: Path
    tables: Path
    figures: Path
    project: Path
    config: Path
    matrix: Path
    dag: Path
    python: Path
    minicheck_python: Path
    minicheck_cache: Path
    official_config: Path


@dataclass
class FullCampaign:
    config: ExperimentConfig
    matrix: dict[str, Any]
    dag: dict[str, Any]
    paths: CampaignPaths
    tasks: list[CampaignTask]
    gate_inputs: list[InputSpec]
    gate1_expansion_decision: InputSpec | None
    gate2_expansion_decision: InputSpec | None
    gate3_expansion_decision: InputSpec | None
    workers: int
    resume: bool
    annotations: dict[str, Path]
    coverage: dict[str, Any]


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


def _inside(path: Path, root: Path = CAMPAIGN_ROOT) -> bool:
    try:
        path.expanduser().resolve().relative_to(root.expanduser().resolve())
    except ValueError:
        return False
    return True


@contextmanager
def _single_writer_execution_lock(
    lock_path: Path, *, campaign_kind: str, phase: str
) -> Iterator[None]:
    """Hold the shared non-blocking writer lock for all formal campaign execution."""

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
    tasks: Sequence[CampaignTask], *, campaign_identity: str
) -> None:
    """Freeze one unique official-worker namespace per baseline task."""

    observed: set[str] = set()
    for task in tasks:
        if "--official-adapter-config" not in task.argv:
            continue
        namespace = f"full-{campaign_identity[:16]}-{task.phase}-{task.task_id}"
        if namespace in observed:
            raise RuntimeError(f"Official run namespace collision: {namespace}")
        observed.add(namespace)
        existing = task.environment.get(OFFICIAL_RUN_NAMESPACE_ENV)
        if existing is not None and existing != namespace:
            raise ValueError(f"Task {task.task_id} overrides reserved {OFFICIAL_RUN_NAMESPACE_ENV}")
        task.environment[OFFICIAL_RUN_NAMESPACE_ENV] = namespace


def _required_official_methods(campaign: FullCampaign) -> list[str]:
    """Return every official method referenced by an executable baseline task."""

    required: set[str] = set()
    for task in campaign.tasks:
        if "--official-adapter-config" not in task.argv:
            continue
        for index, argument in enumerate(task.argv[:-1]):
            if argument != "--method":
                continue
            method = task.argv[index + 1]
            if method.startswith(("graphrag_", "lightrag_")):
                required.add(method)
    return sorted(required)


def _validate_official_adapter_config(campaign: FullCampaign) -> None:
    """Reject a malformed official-worker configuration before any child runs."""

    path = campaign.paths.official_config
    if not path.is_file():
        raise FileNotFoundError(f"Official adapter config does not exist: {path}")
    raw = read_json(path)
    if not isinstance(raw, dict):
        raise ValueError("Official adapter config must be a JSON object keyed by method")
    required_methods = _required_official_methods(campaign)
    missing = sorted(set(required_methods) - set(raw))
    if missing:
        raise ValueError(f"Official adapter config is missing required methods: {missing}")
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
        if campaign.workers > 1 and method in required_methods:
            roots: list[str] = []
            for index, argument in enumerate(command):
                if argument == "--workspace-root" and index + 1 < len(command):
                    roots.append(command[index + 1])
                elif argument.startswith("--workspace-root="):
                    roots.append(argument.partition("=")[2])
            if len(roots) != 1 or not roots[0]:
                raise ValueError(
                    f"Parallel official adapter {method} requires exactly one --workspace-root"
                )
            if not _inside(Path(roots[0])):
                raise ValueError(
                    f"Official adapter {method} workspace must stay inside campaign root"
                )


def _strings(value: object, *, label: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item.strip() for item in value)
    ):
        raise ValueError(f"{label} must be a non-empty string list")
    output = [str(item).strip() for item in value]
    if len(output) != len(set(output)):
        raise ValueError(f"{label} contains duplicates: {output}")
    return output


def _block(matrix: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = matrix.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"Missing experiment matrix block: {name}")
    return value


def _slug(*values: object) -> str:
    text = "_".join(str(value) for value in values)
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def _script(name: str) -> str:
    path = PROJECT_ROOT / "scripts" / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)


def _root_split(config: ExperimentConfig, selection: str) -> str:
    if selection in ROOT_SELECTIONS:
        return selection
    subsets = config.require("splits.subsets")
    cursor = selection
    seen: set[str] = set()
    while cursor not in ROOT_SELECTIONS:
        if cursor in seen or cursor not in subsets:
            raise ValueError(f"Unknown or cyclic frozen selection: {selection}")
        seen.add(cursor)
        cursor = str(subsets[cursor]["parent"])
    return cursor


def _ids(paths: CampaignPaths, dataset: str, selection: str) -> Path:
    return paths.artifacts / "data" / dataset / "ids" / f"{selection}.json"


def _examples(paths: CampaignPaths, config: ExperimentConfig, dataset: str, selection: str) -> Path:
    if selection in ROOT_SELECTIONS:
        return paths.artifacts / "data" / dataset / "prepared" / f"{selection}.jsonl"
    return paths.artifacts / "data" / dataset / "materialized" / f"{selection}.jsonl"


def _prepared(paths: CampaignPaths, config: ExperimentConfig, dataset: str, selection: str) -> Path:
    return (
        paths.artifacts / "data" / dataset / "prepared" / f"{_root_split(config, selection)}.jsonl"
    )


def _retrieval(paths: CampaignPaths, context: Context) -> Path:
    return (
        paths.artifacts
        / "retrieval"
        / context.retriever
        / context.dataset
        / f"{context.selection}.jsonl"
    )


def _retrieval_usage(paths: CampaignPaths, context: Context) -> Path:
    path = _retrieval(paths, context)
    return path.with_name(f"{path.stem}.usage.jsonl")


def _graph(
    paths: CampaignPaths,
    context: Context,
    *,
    namespace: str = FIXED_EXTRACTOR_NAMESPACE,
) -> Path:
    return (
        paths.artifacts
        / "graphs"
        / namespace
        / context.retriever
        / context.dataset
        / context.selection
        / "records.jsonl"
    )


def _graph_usage(
    paths: CampaignPaths,
    context: Context,
    *,
    namespace: str = FIXED_EXTRACTOR_NAMESPACE,
) -> Path:
    return _graph(paths, context, namespace=namespace).with_name("usage.jsonl")


def _candidate(
    paths: CampaignPaths,
    context: Context,
    mode: str = "graph",
    *,
    output_root: Path | None = None,
) -> Path:
    root = output_root or paths.artifacts / "candidates"
    return (
        root
        / mode
        / context.model
        / context.retriever
        / context.dataset
        / context.selection
        / "candidates.jsonl"
    )


def _candidate_usage(
    paths: CampaignPaths,
    context: Context,
    mode: str = "graph",
    *,
    output_root: Path | None = None,
) -> Path:
    return _candidate(paths, context, mode, output_root=output_root).with_name("usage.jsonl")


def _regeneration(
    paths: CampaignPaths,
    context: Context,
    *,
    candidate_mode: str = "graph",
    policy_mode: str = "standard",
    output_root: Path | None = None,
) -> Path:
    root = output_root or paths.artifacts / "candidates" / "restricted"
    return (
        root
        / policy_mode
        / candidate_mode
        / context.model
        / context.retriever
        / context.dataset
        / context.selection
        / "records.jsonl"
    )


def _regeneration_usage(
    paths: CampaignPaths,
    context: Context,
    *,
    candidate_mode: str = "graph",
    policy_mode: str = "standard",
    output_root: Path | None = None,
) -> Path:
    return _regeneration(
        paths,
        context,
        candidate_mode=candidate_mode,
        policy_mode=policy_mode,
        output_root=output_root,
    ).with_name("usage.jsonl")


def _gcro_root(paths: CampaignPaths, context: Context) -> Path:
    return (
        paths.artifacts
        / "method_runs"
        / "gcro"
        / context.model
        / context.retriever
        / context.dataset
        / context.selection
    )


def _weights(paths: CampaignPaths) -> Path:
    return paths.artifacts / "scoring" / "global_pooled_tune" / "weights.json"


def _task(
    *,
    task_id: str,
    phase: str,
    dag_stage: str | None,
    category: str,
    argv: Sequence[str],
    outputs: Sequence[OutputSpec],
    **kwargs: Any,
) -> CampaignTask:
    if phase not in PHASES:
        raise ValueError(f"Unknown phase: {phase}")
    if not task_id or any(character in task_id for character in "/\\"):
        raise ValueError(f"Unsafe task id: {task_id!r}")
    return CampaignTask(
        task_id=task_id,
        phase=phase,
        dag_stage=dag_stage,
        category=category,
        argv=list(argv),
        outputs=list(outputs),
        **kwargs,
    )


class FullCampaignBuilder:
    def __init__(
        self,
        *,
        config: ExperimentConfig,
        matrix: dict[str, Any],
        dag: dict[str, Any],
        paths: CampaignPaths,
        workers: int,
        resume: bool,
        annotations: Mapping[str, Path],
        gate3_expansion_decision: InputSpec | None,
    ) -> None:
        self.config = config
        self.matrix = matrix
        self.dag = dag
        self.paths = paths
        self.workers = workers
        self.resume = resume
        self.annotations = dict(annotations)
        self.gate3_expansion_decision = gate3_expansion_decision
        self.tasks: list[CampaignTask] = []
        self.task_ids: set[str] = set()
        self.retrieval_tasks: dict[tuple[str, str, str], str] = {}
        self.graph_tasks: dict[tuple[str, str, str, str], str] = {}
        self.candidate_tasks: dict[tuple[Context, str, str], str] = {}
        self.regeneration_tasks: dict[tuple[Context, str, str, str], str] = {}
        self.gcro_tasks: dict[Context, str] = {}
        self.baseline_tasks: dict[tuple[str, Context, tuple[str, ...]], str] = {}
        self.qa_score_tasks: dict[tuple[str, Context, str], tuple[str, Path]] = {}
        self.family_ledgers: dict[str, list[Path]] = {}
        self.family_scores: dict[str, list[Path]] = {}
        self.family_contexts: dict[str, list[Context]] = {}
        self.coverage: dict[str, Any] = {
            "matrix_blocks": {},
            "standard_contexts": [],
            "paired_statistics_metrics": {},
            "fixed_main_noise_backbone": FIXED_NOISE_MODEL,
            "gate3_small_reference": SMALL_REFERENCE_MODEL,
        }

    @property
    def python(self) -> str:
        return str(self.paths.python)

    def add(self, task: CampaignTask) -> str:
        if task.task_id in self.task_ids:
            raise RuntimeError(f"Task ID collision: {task.task_id}")
        if task.dag_stage is not None:
            stages = self.dag.get("stages")
            if not isinstance(stages, dict) or task.dag_stage not in stages:
                raise ValueError(
                    f"Task {task.task_id} uses unknown artifact-DAG stage {task.dag_stage!r}"
                )
        unknown_dependencies = [
            dependency for dependency in task.dependencies if dependency not in self.task_ids
        ]
        if unknown_dependencies:
            raise ValueError(
                f"Task {task.task_id} has forward/unknown dependencies: {unknown_dependencies}"
            )
        if task.condition and task.condition.get("kind") == "gate_status":
            gate_path = Path(str(task.condition["path"])).expanduser().resolve()
            if all(required.resolved != gate_path for required in task.required_inputs):
                task.required_inputs.append(
                    InputSpec(
                        str(gate_path),
                        "evaluate_gate_decision",
                        bind_to_output=False,
                    )
                )
        self.tasks.append(task)
        self.task_ids.add(task.task_id)
        for block in task.experiment_blocks:
            self.coverage["matrix_blocks"].setdefault(block, []).append(task.task_id)
        return task.task_id

    def ensure_retrieval(self, context: Context) -> str:
        key = (context.dataset, context.selection, context.retriever)
        if key in self.retrieval_tasks:
            return self.retrieval_tasks[key]
        output = _retrieval(self.paths, context)
        argv = [
            self.python,
            _script("build_retrieval_cache.py"),
            "--config",
            str(self.paths.config),
            "--data-root",
            str(self.paths.artifacts / "data"),
            "--output-root",
            str(self.paths.artifacts / "retrieval"),
            "--dataset",
            context.dataset,
            "--selection",
            context.selection,
            "--retriever",
            context.retriever,
            "--workers",
            str(self.workers if context.retriever == "bge_rerank" else 1),
        ]
        checkpoint_roots: list[str] = []
        outputs = [OutputSpec(str(output), f"retrieval_{context.retriever}")]
        if context.retriever == "bge_rerank":
            checkpoint = self.paths.runs / "checkpoints" / "retrieval"
            argv.extend(["--checkpoint-dir", str(checkpoint)])
            if self.resume:
                argv.append("--resume-checkpoints")
            checkpoint_roots.append(
                str(checkpoint / context.retriever / context.dataset / context.selection)
            )
            outputs.append(
                OutputSpec(str(_retrieval_usage(self.paths, context)), "retrieval_bge_rerank_usage")
            )
        task_id = _slug("d10_retrieval", context.retriever, context.dataset, context.selection)
        task = _task(
            task_id=task_id,
            phase="D",
            dag_stage="retrieval",
            category=f"retrieval_{context.retriever}",
            argv=argv,
            outputs=outputs,
            required_inputs=[
                InputSpec(
                    str(_prepared(self.paths, self.config, context.dataset, context.selection)),
                    "prepare_dataset",
                ),
                InputSpec(str(_ids(self.paths, context.dataset, context.selection))),
            ],
            checkpoint_roots=checkpoint_roots,
            experiment_blocks=(
                ["retrieval_robustness", "incremental_signal_e2"]
                if context.retriever == "bge_rerank"
                else []
            ),
            context=asdict(context),
        )
        self.retrieval_tasks[key] = self.add(task)
        return task_id

    def ensure_graph(
        self,
        context: Context,
        *,
        namespace: str = FIXED_EXTRACTOR_NAMESPACE,
        config_override: Path | None = None,
        output_root: Path | None = None,
        condition: dict[str, str] | None = None,
        experiment_blocks: Sequence[str] = (),
    ) -> str:
        root = output_root or self.paths.artifacts / "graphs"
        key = (context.dataset, context.selection, context.retriever, namespace)
        if key in self.graph_tasks:
            return self.graph_tasks[key]
        retrieval_task = self.ensure_retrieval(context)
        output = (
            root
            / namespace
            / context.retriever
            / context.dataset
            / context.selection
            / "records.jsonl"
        )
        argv = [
            self.python,
            _script("extract_kg.py"),
            "--config",
            str(self.paths.config),
        ]
        if config_override is not None:
            argv.extend(["--config-override", str(config_override)])
        argv.extend(
            [
                "--dataset",
                context.dataset,
                "--selection",
                context.selection,
                "--retriever",
                context.retriever,
                "--data-root",
                str(self.paths.artifacts / "data"),
                "--retrieval-root",
                str(self.paths.artifacts / "retrieval"),
                "--output-root",
                str(root),
                "--workers",
                str(self.workers),
            ]
        )
        task_id = _slug(
            "d20_graph", namespace, context.retriever, context.dataset, context.selection
        )
        task = _task(
            task_id=task_id,
            phase="D",
            dag_stage="graph_extraction",
            category="graph_extraction",
            argv=argv,
            outputs=[
                OutputSpec(str(output), "extract_kg"),
                OutputSpec(str(output.with_name("usage.jsonl")), "extract_kg_usage"),
            ],
            dependencies=[retrieval_task],
            required_inputs=[
                InputSpec(
                    str(_prepared(self.paths, self.config, context.dataset, context.selection)),
                    "prepare_dataset",
                ),
                InputSpec(str(_ids(self.paths, context.dataset, context.selection))),
                InputSpec(str(_retrieval(self.paths, context)), f"retrieval_{context.retriever}"),
            ],
            checkpoint_roots=[str(output.parent / "items"), str(output.parent / "usage" / "items")],
            condition=condition,
            experiment_blocks=list(experiment_blocks),
            context={**asdict(context), "kg_cache_namespace": namespace},
        )
        if config_override is not None:
            task.required_inputs.append(InputSpec(str(config_override), bind_to_output=False))
        self.graph_tasks[key] = self.add(task)
        return task_id

    def ensure_candidates(
        self,
        context: Context,
        mode: str,
        *,
        namespace: str = FIXED_EXTRACTOR_NAMESPACE,
        config_override: Path | None = None,
        output_root: Path | None = None,
        graph_root: Path | None = None,
        condition: dict[str, str] | None = None,
        experiment_blocks: Sequence[str] = (),
    ) -> str:
        cache_label = str((output_root or self.paths.artifacts / "candidates").resolve())
        key = (context, mode, cache_label)
        if key in self.candidate_tasks:
            return self.candidate_tasks[key]
        retrieval_task = self.ensure_retrieval(context)
        dependencies = [retrieval_task]
        required = [
            InputSpec(
                str(_prepared(self.paths, self.config, context.dataset, context.selection)),
                "prepare_dataset",
            ),
            InputSpec(str(_ids(self.paths, context.dataset, context.selection))),
            InputSpec(str(_retrieval(self.paths, context)), f"retrieval_{context.retriever}"),
        ]
        if mode != "no_graph":
            graph_task = self.ensure_graph(
                context,
                namespace=namespace,
                config_override=config_override,
                output_root=graph_root,
                condition=condition,
                experiment_blocks=experiment_blocks,
            )
            dependencies.append(graph_task)
            graph_path = (
                (graph_root or self.paths.artifacts / "graphs")
                / namespace
                / context.retriever
                / context.dataset
                / context.selection
                / "records.jsonl"
            )
            required.append(InputSpec(str(graph_path), "extract_kg"))
        if config_override is not None:
            required.append(InputSpec(str(config_override), bind_to_output=False))
        output = _candidate(self.paths, context, mode, output_root=output_root)
        argv = [
            self.python,
            _script("generate_candidates.py"),
            "--config",
            str(self.paths.config),
        ]
        if config_override is not None:
            argv.extend(["--config-override", str(config_override)])
        argv.extend(
            [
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
                str(self.paths.artifacts / "data"),
                "--retrieval-root",
                str(self.paths.artifacts / "retrieval"),
                "--graph-root",
                str(graph_root or self.paths.artifacts / "graphs"),
                "--output-root",
                str(output_root or self.paths.artifacts / "candidates"),
                "--workers",
                str(self.workers),
            ]
        )
        task_id = _slug(
            "d30_candidates",
            mode,
            context.model,
            context.retriever,
            context.dataset,
            context.selection,
            stable_hash(cache_label)[:8],
        )
        task = _task(
            task_id=task_id,
            phase="D",
            dag_stage=(
                "no_graph_candidates"
                if mode == "no_graph"
                else "no_path_candidates"
                if mode == "graph_no_path"
                else "graph_candidates"
            ),
            category=f"candidates_{mode}",
            argv=argv,
            outputs=[
                OutputSpec(str(output), "generate_candidates"),
                OutputSpec(str(output.with_name("usage.jsonl")), "generate_candidates_usage"),
            ],
            dependencies=dependencies,
            required_inputs=required,
            checkpoint_roots=[str(output.parent / "items"), str(output.parent / "usage" / "items")],
            condition=condition,
            experiment_blocks=list(experiment_blocks),
            context={**asdict(context), "candidate_mode": mode, "kg_cache_namespace": namespace},
        )
        self.candidate_tasks[key] = self.add(task)
        return task_id

    def ensure_regeneration(
        self,
        context: Context,
        *,
        candidate_mode: str = "graph",
        policy_mode: str = "standard",
        namespace: str = FIXED_EXTRACTOR_NAMESPACE,
        config_override: Path | None = None,
        output_root: Path | None = None,
        candidate_output_root: Path | None = None,
        graph_root: Path | None = None,
        condition: dict[str, str] | None = None,
        experiment_blocks: Sequence[str] = (),
    ) -> str:
        cache_label = str(
            (output_root or self.paths.artifacts / "candidates" / "restricted").resolve()
        )
        key = (context, candidate_mode, policy_mode, cache_label)
        if key in self.regeneration_tasks:
            return self.regeneration_tasks[key]
        candidate_task = self.ensure_candidates(
            context,
            candidate_mode,
            namespace=namespace,
            config_override=config_override,
            output_root=candidate_output_root,
            graph_root=graph_root,
            condition=condition,
            experiment_blocks=experiment_blocks,
        )
        output = _regeneration(
            self.paths,
            context,
            candidate_mode=candidate_mode,
            policy_mode=policy_mode,
            output_root=output_root,
        )
        argv = [
            self.python,
            _script("generate_regeneration_candidates.py"),
            "--config",
            str(self.paths.config),
        ]
        if config_override is not None:
            argv.extend(["--config-override", str(config_override)])
        argv.extend(
            [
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
                str(self.paths.artifacts),
                "--output-root",
                str(output_root or self.paths.artifacts / "candidates" / "restricted"),
                "--workers",
                str(self.workers),
            ]
        )
        # The regeneration CLI reads candidates and graphs from artifact_root.
        # Custom diagnostic roots are exposed through a temporary config tree;
        # standard tasks always use canonical roots.
        if candidate_output_root is not None or graph_root is not None:
            argv = []
        required = [
            InputSpec(
                str(_prepared(self.paths, self.config, context.dataset, context.selection)),
                "prepare_dataset",
            ),
            InputSpec(str(_ids(self.paths, context.dataset, context.selection))),
            InputSpec(str(_retrieval(self.paths, context)), f"retrieval_{context.retriever}"),
            InputSpec(
                str(
                    _candidate(
                        self.paths,
                        context,
                        candidate_mode,
                        output_root=candidate_output_root,
                    )
                ),
                "generate_candidates",
            ),
        ]
        graph_path = (
            (graph_root or self.paths.artifacts / "graphs")
            / namespace
            / context.retriever
            / context.dataset
            / context.selection
            / "records.jsonl"
        )
        required.append(InputSpec(str(graph_path), "extract_kg"))
        if config_override is not None:
            required.append(InputSpec(str(config_override), bind_to_output=False))
        blockers: list[str] = []
        policy = "automatic"
        if not argv:
            # Existing CLIs intentionally do not permit arbitrary graph/candidate
            # input roots.  Keep the conditional diagnostic visible and fail
            # closed instead of copying or relabelling artifacts.
            policy = "plan_only"
            blockers.append(
                "diagnostic regeneration requires an explicit CLI input-root feature; "
                "canonical artifacts are never overwritten"
            )
        task_id = _slug(
            "d40_regeneration",
            policy_mode,
            candidate_mode,
            context.model,
            context.retriever,
            context.dataset,
            context.selection,
            stable_hash(cache_label)[:8],
        )
        task = _task(
            task_id=task_id,
            phase="D",
            dag_stage="restricted_regeneration",
            category=f"regeneration_{policy_mode}_{candidate_mode}",
            argv=argv,
            outputs=[
                OutputSpec(str(output), "generate_restricted_regeneration_candidates"),
                OutputSpec(
                    str(output.with_name("usage.jsonl")),
                    "generate_restricted_regeneration_candidates_usage",
                ),
            ],
            dependencies=[candidate_task],
            required_inputs=required,
            checkpoint_roots=[str(output.parent / "items"), str(output.parent / "usage" / "items")],
            condition=condition,
            execution_policy=policy,
            blockers=blockers,
            experiment_blocks=list(experiment_blocks),
            context={
                **asdict(context),
                "candidate_mode": candidate_mode,
                "policy_mode": policy_mode,
                "kg_cache_namespace": namespace,
            },
        )
        self.regeneration_tasks[key] = self.add(task)
        return task_id

    def ensure_gcro(
        self,
        context: Context,
        *,
        config_override: Path | None = None,
        output_root: Path | None = None,
        condition: dict[str, str] | None = None,
        experiment_blocks: Sequence[str] = (),
    ) -> str:
        if output_root is None and config_override is None and context in self.gcro_tasks:
            return self.gcro_tasks[context]
        regeneration_task = self.ensure_regeneration(
            context,
            config_override=config_override,
            condition=condition,
            experiment_blocks=experiment_blocks,
        )
        root = output_root or self.paths.artifacts / "method_runs" / "gcro"
        stage_root = root / context.model / context.retriever / context.dataset / context.selection
        argv = [
            self.python,
            _script("run_gcro.py"),
            "--config",
            str(self.paths.config),
        ]
        if config_override is not None:
            argv.extend(["--config-override", str(config_override)])
        argv.extend(
            [
                "--dataset",
                context.dataset,
                "--selection",
                context.selection,
                "--retriever",
                context.retriever,
                "--model",
                context.model,
                "--weights",
                str(_weights(self.paths)),
                "--artifact-root",
                str(self.paths.artifacts),
                "--output-root",
                str(root),
                "--workers",
                str(self.workers),
            ]
        )
        task_id = _slug(
            "e10_gcro",
            context.model,
            context.retriever,
            context.dataset,
            context.selection,
            stable_hash(str(root.resolve()))[:8],
        )
        task = _task(
            task_id=task_id,
            phase="E",
            dag_stage="gcro_run",
            category="gcro",
            argv=argv,
            outputs=[
                OutputSpec(str(stage_root / "question_results.jsonl"), "run_gcro"),
                OutputSpec(str(stage_root / "predictions.jsonl"), "gcro_predictions"),
                OutputSpec(str(stage_root / "runtime_usage.jsonl"), "gcro_runtime_usage"),
            ],
            dependencies=[regeneration_task],
            required_inputs=[
                InputSpec(
                    str(_prepared(self.paths, self.config, context.dataset, context.selection)),
                    "prepare_dataset",
                ),
                InputSpec(str(_ids(self.paths, context.dataset, context.selection))),
                InputSpec(str(_retrieval(self.paths, context)), f"retrieval_{context.retriever}"),
                InputSpec(
                    str(
                        _graph(
                            self.paths,
                            context,
                            namespace=(
                                DIAGNOSTIC_NAMESPACE
                                if config_override is not None
                                else FIXED_EXTRACTOR_NAMESPACE
                            ),
                        )
                    ),
                    "extract_kg",
                ),
                InputSpec(str(_candidate(self.paths, context)), "generate_candidates"),
                InputSpec(
                    str(_regeneration(self.paths, context)),
                    "generate_restricted_regeneration_candidates",
                ),
                InputSpec(str(_weights(self.paths)), "scorer_weights"),
            ],
            checkpoint_roots=[str(stage_root / "items"), str(stage_root / "usage" / "items")],
            condition=condition,
            experiment_blocks=list(experiment_blocks),
            context={
                **asdict(context),
                "kg_cache_namespace": (
                    DIAGNOSTIC_NAMESPACE
                    if config_override is not None
                    else FIXED_EXTRACTOR_NAMESPACE
                ),
            },
        )
        if config_override is not None:
            task.required_inputs.append(InputSpec(str(config_override), bind_to_output=False))
        added = self.add(task)
        if output_root is None and config_override is None:
            self.gcro_tasks[context] = added
        return added

    def ensure_candidate_controls(
        self,
        context: Context,
        *,
        modes: Sequence[str],
        experiment_blocks: Sequence[str],
    ) -> list[str]:
        requested = list(modes)
        allowed = {"multi_prompt_no_graph", "graph_score_no_filter"}
        if not requested or len(requested) != len(set(requested)) or not set(requested) <= allowed:
            raise ValueError(f"Invalid candidate-control modes: {requested}")
        no_graph_task = self.ensure_candidates(
            context,
            "no_graph",
            experiment_blocks=experiment_blocks,
        )
        gcro_task = self.ensure_gcro(context, experiment_blocks=experiment_blocks)
        examples = _examples(self.paths, self.config, context.dataset, context.selection)
        ids = _ids(self.paths, context.dataset, context.selection)
        outputs: list[str] = []
        for mode, source, dependency in (
            (
                "multi_prompt_no_graph",
                _candidate(self.paths, context, "no_graph"),
                no_graph_task,
            ),
            (
                "graph_score_no_filter",
                _gcro_root(self.paths, context) / "question_results.jsonl",
                gcro_task,
            ),
        ):
            if mode not in requested:
                continue
            output = (
                self.paths.artifacts
                / "method_runs"
                / mode
                / context.model
                / context.retriever
                / context.dataset
                / context.selection
                / "predictions.jsonl"
            )
            argv = [
                self.python,
                _script("materialize_candidate_control_predictions.py"),
                "--config",
                str(self.paths.config),
                "--mode",
                mode,
                "--examples",
                str(examples),
                "--selection-ids",
                str(ids),
                "--model-id",
                context.model,
                "--retriever",
                context.retriever,
                "--output",
                str(output),
            ]
            argv.extend(
                ["--candidates", str(source)]
                if mode == "multi_prompt_no_graph"
                else ["--question-results", str(source)]
            )
            task_id = _slug(
                "e15_control",
                mode,
                context.model,
                context.retriever,
                context.dataset,
                context.selection,
            )
            outputs.append(
                self.add(
                    _task(
                        task_id=task_id,
                        phase="E",
                        dag_stage="candidate_controls",
                        category=f"candidate_control_{mode}",
                        argv=argv,
                        outputs=[
                            OutputSpec(
                                str(output),
                                "materialize_candidate_control_predictions",
                            )
                        ],
                        dependencies=[dependency],
                        required_inputs=[
                            InputSpec(
                                str(examples),
                                "prepare_dataset"
                                if context.selection in ROOT_SELECTIONS
                                else "materialize_selection",
                            ),
                            InputSpec(str(ids)),
                            InputSpec(
                                str(source),
                                "generate_candidates"
                                if mode == "multi_prompt_no_graph"
                                else "run_gcro",
                            ),
                        ],
                        experiment_blocks=list(experiment_blocks),
                        context={**asdict(context), "mode": mode},
                    )
                )
            )
        return outputs

    def _executor_config(self, context: Context) -> tuple[Path, dict[str, Any]]:
        path = (
            self.paths.environment
            / "full_campaign_executor_configs"
            / context.model
            / context.retriever
            / context.dataset
            / f"{context.selection}.json"
        )
        payload = {
            "experiment_config": str(self.paths.config),
            "config_override": None,
            "dataset": context.dataset,
            "split": _root_split(self.config, context.selection),
            "retriever": context.retriever,
            "model_id": context.model,
            "retrieval": str(_retrieval(self.paths, context)),
            "graphs": str(_graph(self.paths, context)),
            "candidates": str(_candidate(self.paths, context)),
            "regeneration_candidates": str(_regeneration(self.paths, context)),
            "weights": str(_weights(self.paths)),
        }
        return path, payload

    def ensure_baseline(
        self,
        family: str,
        context: Context,
        methods: Sequence[str],
        *,
        purpose: str = "formal",
        condition: dict[str, str] | None = None,
        experiment_blocks: Sequence[str] = (),
    ) -> tuple[str, Path, Path, Path]:
        canonical_methods = tuple(methods)
        key = (f"{family}:{purpose}", context, canonical_methods)
        if key in self.baseline_tasks:
            task_id = self.baseline_tasks[key]
            task = next(value for value in self.tasks if value.task_id == task_id)
            return (
                task_id,
                Path(task.outputs[0].path),
                Path(task.outputs[1].path),
                Path(task.outputs[2].path),
            )
        run_dir = (
            self.paths.runs
            / "formal"
            / family
            / purpose
            / context.model
            / context.retriever
            / context.dataset
            / context.selection
        )
        results = run_dir / "results.jsonl"
        usage = run_dir / "usage.jsonl"
        candidates = run_dir / "candidates.jsonl"
        checkpoint = run_dir / "checkpoints"
        argv = [
            self.python,
            _script("run_baselines.py"),
            "--input",
            str(_examples(self.paths, self.config, context.dataset, context.selection)),
            "--selection-ids",
            str(_ids(self.paths, context.dataset, context.selection)),
            "--retrieval",
            str(_retrieval(self.paths, context)),
            "--output",
            str(results),
            "--usage-output",
            str(usage),
            "--candidates-output",
            str(candidates),
            "--checkpoint-dir",
            str(checkpoint),
            "--model-id",
            context.model,
            "--deterministic-seed",
            str(self.config.require("seed")),
            "--self-consistency-seeds",
            ",".join(
                str(value)
                for value in self.config.require("baselines.self_consistency.generation_seeds")
            ),
            "--tot-seeds",
            ",".join(
                str(value)
                for value in self.config.require("baselines.tree_of_thoughts.generation_seeds")
            ),
            "--max-output-tokens",
            str(self.config.require("generation.max_output_tokens")),
            "--max-json-repairs",
            str(self.config.require("generation.max_json_repair_attempts")),
            "--retrieval-top-k",
            str(self.config.require("retrieval.primary.top_k")),
            "--tot-depth",
            str(self.config.require("baselines.tree_of_thoughts.depth")),
            "--tot-beam-width",
            str(self.config.require("baselines.tree_of_thoughts.breadth")),
            "--tot-maximum-http-requests",
            str(self.config.require("baselines.tree_of_thoughts.maximum_reasoning_calls")),
            "--workers",
            str(self.workers),
        ]
        if self.resume:
            argv.append("--resume-checkpoints")
        for method in canonical_methods:
            argv.extend(["--method", method])
        dependencies = [self.ensure_retrieval(context)]
        required = [
            InputSpec(
                str(_examples(self.paths, self.config, context.dataset, context.selection)),
                "prepare_dataset"
                if context.selection in ROOT_SELECTIONS
                else "materialize_selection",
            ),
            InputSpec(str(_ids(self.paths, context.dataset, context.selection))),
            InputSpec(str(_retrieval(self.paths, context)), f"retrieval_{context.retriever}"),
        ]
        if any(
            method.startswith("graphrag_") or method.startswith("lightrag_")
            for method in canonical_methods
        ):
            argv.extend(["--official-adapter-config", str(self.paths.official_config)])
            required.append(InputSpec(str(self.paths.official_config)))
        executor_path: Path | None = None
        executor_payload: dict[str, Any] | None = None
        if any(method in {"gcro", "graph_score_no_filter"} for method in canonical_methods):
            dependencies.append(self.ensure_gcro(context, experiment_blocks=experiment_blocks))
            argv.extend(
                [
                    "--gcro-executor-factory",
                    "gcro.baselines.artifact_executor:artifact_executor_from_env",
                ]
            )
            executor_path, executor_payload = self._executor_config(context)
            required.extend(
                [
                    InputSpec(str(_graph(self.paths, context)), "extract_kg"),
                    InputSpec(str(_candidate(self.paths, context)), "generate_candidates"),
                    InputSpec(
                        str(_regeneration(self.paths, context)),
                        "generate_restricted_regeneration_candidates",
                    ),
                    InputSpec(str(_weights(self.paths)), "scorer_weights"),
                ]
            )
        task_id = _slug(
            "e20_baseline",
            family,
            purpose,
            context.model,
            context.retriever,
            context.dataset,
            context.selection,
        )
        task = _task(
            task_id=task_id,
            phase="E",
            dag_stage="baselines",
            category=f"baselines_{purpose}",
            argv=argv,
            outputs=[
                OutputSpec(str(results), "run_baselines"),
                OutputSpec(str(usage), "run_baselines_usage_ledger"),
                OutputSpec(str(candidates), "run_baselines_candidates"),
            ],
            dependencies=list(dict.fromkeys(dependencies)),
            required_inputs=required,
            checkpoint_roots=[str(checkpoint)],
            environment=(
                {"GCRO_EXECUTOR_CONFIG": str(executor_path)} if executor_path is not None else {}
            ),
            condition=condition,
            experiment_blocks=list(experiment_blocks),
            context={
                **asdict(context),
                "family": family,
                "purpose": purpose,
                "methods": list(canonical_methods),
            },
            executor_config_path=(str(executor_path) if executor_path else None),
            executor_config_payload=executor_payload,
        )
        added = self.add(task)
        self.baseline_tasks[key] = added
        return added, results, usage, candidates

    def add_qa_evaluation(
        self,
        family: str,
        context: Context,
        source_label: str,
        predictions: Path,
        prediction_stage: str,
        dependency: str,
        *,
        condition: dict[str, str] | None = None,
        experiment_blocks: Sequence[str] = (),
    ) -> tuple[str, Path, Path]:
        key = (family, context, source_label)
        if key in self.qa_score_tasks:
            task_id, scores = self.qa_score_tasks[key]
            task = next(value for value in self.tasks if value.task_id == task_id)
            return task_id, Path(task.outputs[0].path), scores
        result_dir = (
            self.paths.results
            / "qa"
            / family
            / context.model
            / context.retriever
            / context.dataset
            / context.selection
        )
        output = result_dir / f"{source_label}.json"
        scores = result_dir / f"{source_label}.scores.jsonl"
        task_id = _slug(
            "e30_qa",
            family,
            source_label,
            context.model,
            context.retriever,
            context.dataset,
            context.selection,
        )
        task = _task(
            task_id=task_id,
            phase="E",
            dag_stage="qa_evaluation",
            category="qa_evaluation",
            argv=[
                self.python,
                _script("evaluate_predictions.py"),
                "--examples",
                str(_examples(self.paths, self.config, context.dataset, context.selection)),
                "--predictions",
                str(predictions),
                "--selection-ids",
                str(_ids(self.paths, context.dataset, context.selection)),
                "--output",
                str(output),
                "--scores-output",
                str(scores),
            ],
            outputs=[
                OutputSpec(str(output), "evaluate_predictions"),
                OutputSpec(str(scores), "evaluate_predictions_question_scores"),
            ],
            dependencies=[dependency],
            required_inputs=[
                InputSpec(
                    str(_examples(self.paths, self.config, context.dataset, context.selection)),
                    "prepare_dataset"
                    if context.selection in ROOT_SELECTIONS
                    else "materialize_selection",
                ),
                InputSpec(str(_ids(self.paths, context.dataset, context.selection))),
                InputSpec(str(predictions), prediction_stage),
            ],
            condition=condition,
            experiment_blocks=list(experiment_blocks),
            context={**asdict(context), "family": family, "source": source_label},
        )
        added = self.add(task)
        self.qa_score_tasks[key] = (added, scores)
        return added, output, scores

    def ensure_formal_context(
        self,
        context: Context,
        *,
        need_no_graph_cache: bool,
        experiment_blocks: Sequence[str],
    ) -> None:
        self.ensure_retrieval(context)
        self.ensure_graph(context, experiment_blocks=experiment_blocks)
        self.ensure_candidates(context, "graph", experiment_blocks=experiment_blocks)
        self.ensure_regeneration(context, experiment_blocks=experiment_blocks)
        if need_no_graph_cache:
            self.ensure_candidates(context, "no_graph", experiment_blocks=experiment_blocks)

    def add_fresh_graph_score(
        self,
        family: str,
        context: Context,
        *,
        experiment_blocks: Sequence[str],
    ) -> tuple[str, Path, Path, Path]:
        return self.ensure_baseline(
            family,
            context,
            ["graph_score_no_filter"],
            purpose="fresh_graph_score",
            experiment_blocks=experiment_blocks,
        )

    def add_composed_cost(
        self,
        family: str,
        context: Context,
        method: str,
        *,
        question_results: Path,
        selection_usage: Path,
        dependency: str,
        experiment_blocks: Sequence[str],
    ) -> tuple[str, Path]:
        if method not in {"gcro", "graph_score_no_filter"}:
            raise ValueError(f"Unsupported composed method: {method}")
        output = (
            self.paths.results
            / "cost"
            / "ledgers"
            / family
            / method
            / context.model
            / context.retriever
            / context.dataset
            / f"{context.selection}.jsonl"
        )
        candidate_usage = _candidate_usage(self.paths, context)
        graph_usage = _graph_usage(self.paths, context)
        argv = [
            self.python,
            _script("compose_usage_ledger.py"),
            "--config",
            str(self.paths.config),
            "--source",
            f"kg={graph_usage}",
            "--source",
            f"candidates={candidate_usage}",
        ]
        required = [
            InputSpec(str(graph_usage), "extract_kg_usage"),
            InputSpec(str(candidate_usage), "generate_candidates_usage"),
        ]
        if method == "gcro":
            regeneration_usage = _regeneration_usage(self.paths, context)
            argv.extend(["--source", f"regeneration={regeneration_usage}"])
            required.append(
                InputSpec(
                    str(regeneration_usage),
                    "generate_restricted_regeneration_candidates_usage",
                )
            )
        if context.retriever == "bge_rerank":
            retrieval_usage = _retrieval_usage(self.paths, context)
            argv.extend(["--source", f"retrieval={retrieval_usage}"])
            required.append(InputSpec(str(retrieval_usage), "retrieval_bge_rerank_usage"))
        argv.extend(
            [
                "--source",
                f"selection={selection_usage}",
                "--selection-ids",
                str(_ids(self.paths, context.dataset, context.selection)),
                "--question-results",
                str(question_results),
                "--method",
                method,
                "--dataset",
                context.dataset,
                "--reasoning-model-id",
                context.model,
                "--retriever",
                context.retriever,
                "--replicate-id",
                "deterministic",
                "--kg-cost-policy",
                "charge_full_per_backbone",
                "--output",
                str(output),
            ]
        )
        required.extend(
            [
                InputSpec(
                    str(selection_usage),
                    "gcro_runtime_usage" if method == "gcro" else "run_baselines_usage_ledger",
                ),
                InputSpec(
                    str(question_results),
                    "run_gcro" if method == "gcro" else "run_baselines",
                ),
                InputSpec(str(_ids(self.paths, context.dataset, context.selection))),
            ]
        )
        task_id = _slug(
            "f10_compose_cost",
            family,
            method,
            context.model,
            context.retriever,
            context.dataset,
            context.selection,
        )
        added = self.add(
            _task(
                task_id=task_id,
                phase="F",
                dag_stage="cost_composition",
                category="cost_composition",
                argv=argv,
                outputs=[OutputSpec(str(output), "compose_usage_ledger")],
                dependencies=[dependency],
                required_inputs=required,
                experiment_blocks=list(experiment_blocks),
                context={**asdict(context), "family": family, "method": method},
            )
        )
        return added, output

    def add_baseline_retrieval_cost(
        self,
        family: str,
        context: Context,
        methods: Sequence[str],
        *,
        baseline_results: Path,
        baseline_usage: Path,
        dependency: str,
        experiment_blocks: Sequence[str],
    ) -> tuple[str, Path]:
        """Charge one shared BGE retrieval trace to every ordinary method/replicate."""

        if context.retriever != "bge_rerank":
            raise ValueError("Baseline retrieval composition is required only for BGE+reranker")
        if not methods or set(methods) & {"gcro", "graph_score_no_filter"}:
            raise ValueError("Baseline retrieval composition accepts ordinary methods only")
        retrieval_task = self.ensure_retrieval(context)
        retrieval_usage = _retrieval_usage(self.paths, context)
        output = (
            self.paths.results
            / "cost"
            / "ledgers"
            / family
            / "ordinary_baselines"
            / context.model
            / context.retriever
            / context.dataset
            / f"{context.selection}.jsonl"
        )
        argv = [
            self.python,
            _script("compose_baseline_retrieval_usage.py"),
            "--baseline-results",
            str(baseline_results),
            "--baseline-usage",
            str(baseline_usage),
            "--retrieval-usage",
            str(retrieval_usage),
            "--selection-ids",
            str(_ids(self.paths, context.dataset, context.selection)),
            "--dataset",
            context.dataset,
            "--reasoning-model-id",
            context.model,
            "--retriever",
            context.retriever,
            "--config",
            str(self.paths.config),
            "--output",
            str(output),
        ]
        for method in methods:
            argv.extend(["--method", method])
        task_id = _slug(
            "f10_compose_baseline_retrieval_cost",
            family,
            context.model,
            context.dataset,
            context.selection,
        )
        added = self.add(
            _task(
                task_id=task_id,
                phase="F",
                dag_stage="cost_composition",
                category="cost_composition_baseline_retrieval",
                argv=argv,
                outputs=[OutputSpec(str(output), "compose_usage_ledger")],
                dependencies=[dependency, retrieval_task],
                required_inputs=[
                    InputSpec(str(baseline_results), "run_baselines"),
                    InputSpec(str(baseline_usage), "run_baselines_usage_ledger"),
                    InputSpec(str(retrieval_usage), "retrieval_bge_rerank_usage"),
                    InputSpec(str(_ids(self.paths, context.dataset, context.selection))),
                    InputSpec(str(self.paths.config)),
                ],
                experiment_blocks=list(experiment_blocks),
                context={
                    **asdict(context),
                    "family": family,
                    "methods": list(methods),
                    "retrieval_cost_policy": "charge_once_per_method_replicate",
                },
            )
        )
        return added, output

    def add_family(
        self,
        matrix_key: str,
        *,
        statistics_family: str,
        cost_families: Sequence[str] | None = None,
        build_prompt_diversity: bool = False,
    ) -> None:
        block = _block(self.matrix, matrix_key)
        datasets = _strings(block.get("datasets"), label=f"{matrix_key}.datasets")
        backbones = _strings(block.get("backbones"), label=f"{matrix_key}.backbones")
        methods = _strings(block.get("methods"), label=f"{matrix_key}.methods")
        selection = str(block.get("selection", ""))
        retriever = str(block.get("retriever", ""))
        if not selection or not retriever:
            raise ValueError(f"{matrix_key} lacks selection/retriever")
        contexts = [
            Context(dataset, selection, retriever, model)
            for dataset in datasets
            for model in backbones
        ]
        self.family_contexts[matrix_key] = contexts
        self.coverage["standard_contexts"].extend(
            {**asdict(context), "experiment": matrix_key} for context in contexts
        )

        ordinary_methods = [
            method for method in methods if method not in {"gcro", "graph_score_no_filter"}
        ]
        for context in contexts:
            self.ensure_formal_context(
                context,
                need_no_graph_cache="multi_prompt_no_graph" in methods,
                experiment_blocks=[matrix_key],
            )

        family_scores: list[Path] = []
        family_ledgers: list[Path] = []
        score_dependencies: list[str] = []
        ledger_dependencies: list[str] = []
        for context in contexts:
            baseline_task: str | None = None
            baseline_candidates: Path | None = None
            if ordinary_methods:
                (
                    baseline_task,
                    baseline_results,
                    baseline_usage,
                    baseline_candidates,
                ) = self.ensure_baseline(
                    matrix_key,
                    context,
                    ordinary_methods,
                    purpose="formal_ordinary",
                    experiment_blocks=[matrix_key],
                )
                qa_task, _, scores = self.add_qa_evaluation(
                    matrix_key,
                    context,
                    "ordinary_baselines",
                    baseline_results,
                    "run_baselines",
                    baseline_task,
                    experiment_blocks=[matrix_key],
                )
                score_dependencies.append(qa_task)
                family_scores.append(scores)
                if context.retriever == "bge_rerank":
                    ordinary_cost_task, ordinary_cost = self.add_baseline_retrieval_cost(
                        matrix_key,
                        context,
                        ordinary_methods,
                        baseline_results=baseline_results,
                        baseline_usage=baseline_usage,
                        dependency=baseline_task,
                        experiment_blocks=[matrix_key, "cost"],
                    )
                    family_ledgers.append(ordinary_cost)
                    ledger_dependencies.append(ordinary_cost_task)
                else:
                    family_ledgers.append(baseline_usage)
                    ledger_dependencies.append(baseline_task)

            gcro_task = self.ensure_gcro(context, experiment_blocks=[matrix_key])
            gcro_root = _gcro_root(self.paths, context)
            gcro_qa, _, gcro_scores = self.add_qa_evaluation(
                matrix_key,
                context,
                "gcro",
                gcro_root / "predictions.jsonl",
                "gcro_predictions",
                gcro_task,
                experiment_blocks=[matrix_key],
            )
            score_dependencies.append(gcro_qa)
            family_scores.append(gcro_scores)
            gcro_cost_task, gcro_cost = self.add_composed_cost(
                matrix_key,
                context,
                "gcro",
                question_results=gcro_root / "question_results.jsonl",
                selection_usage=gcro_root / "runtime_usage.jsonl",
                dependency=gcro_task,
                experiment_blocks=[matrix_key, "cost"],
            )
            ledger_dependencies.append(gcro_cost_task)
            family_ledgers.append(gcro_cost)

            graph_task: str | None = None
            graph_candidates: Path | None = None
            if "graph_score_no_filter" in methods:
                (
                    graph_task,
                    graph_results,
                    graph_usage,
                    graph_candidates,
                ) = self.add_fresh_graph_score(
                    matrix_key,
                    context,
                    experiment_blocks=[matrix_key],
                )
                graph_qa, _, graph_scores = self.add_qa_evaluation(
                    matrix_key,
                    context,
                    "graph_score_fresh",
                    graph_results,
                    "run_baselines",
                    graph_task,
                    experiment_blocks=[matrix_key],
                )
                score_dependencies.append(graph_qa)
                family_scores.append(graph_scores)
                graph_cost_task, graph_cost = self.add_composed_cost(
                    matrix_key,
                    context,
                    "graph_score_no_filter",
                    question_results=graph_results,
                    selection_usage=graph_usage,
                    dependency=graph_task,
                    experiment_blocks=[matrix_key, "cost"],
                )
                ledger_dependencies.append(graph_cost_task)
                family_ledgers.append(graph_cost)

            control_modes = [
                method
                for method in ("multi_prompt_no_graph", "graph_score_no_filter")
                if method in methods
            ]
            if control_modes:
                self.ensure_candidate_controls(
                    context,
                    modes=control_modes,
                    experiment_blocks=[matrix_key],
                )

            if build_prompt_diversity:
                if (
                    baseline_task is None
                    or baseline_candidates is None
                    or graph_task is None
                    or graph_candidates is None
                    or "gcro" not in methods
                    or "graph_score_no_filter" not in methods
                ):
                    raise RuntimeError(
                        "Prompt diversity requires ordinary, graph-score, and GCRO candidate "
                        "sources from the already-generated formal context"
                    )
                gcro_candidate_task = self.ensure_candidates(
                    context,
                    "graph",
                    experiment_blocks=[matrix_key],
                )
                gcro_candidates = _candidate(self.paths, context, "graph")
                candidate_sources = [
                    baseline_candidates,
                    graph_candidates,
                    gcro_candidates,
                ]
                diversity_output = (
                    self.paths.results
                    / "diversity"
                    / matrix_key
                    / context.model
                    / context.retriever
                    / context.dataset
                    / f"{context.selection}.json"
                )
                self.add(
                    _task(
                        task_id=_slug(
                            "f12_diversity",
                            matrix_key,
                            context.model,
                            context.dataset,
                            context.selection,
                        ),
                        phase="F",
                        dag_stage="candidate_diversity",
                        category="candidate_diversity",
                        argv=[
                            self.python,
                            _script("evaluate_candidates.py"),
                            "--config",
                            str(self.paths.config),
                            "--matrix-config",
                            str(self.paths.matrix),
                            *[
                                argument
                                for candidate_source in candidate_sources
                                for argument in ("--candidates", str(candidate_source))
                            ],
                            "--selection-ids",
                            str(_ids(self.paths, context.dataset, context.selection)),
                            "--comparison-family",
                            "prompt_baselines",
                            "--output",
                            str(diversity_output),
                        ],
                        outputs=[
                            OutputSpec(
                                str(diversity_output),
                                "evaluate_candidate_diversity",
                            )
                        ],
                        dependencies=[baseline_task, graph_task, gcro_candidate_task],
                        required_inputs=[
                            InputSpec(
                                str(baseline_candidates),
                                "run_baselines_candidates",
                            ),
                            InputSpec(
                                str(graph_candidates),
                                "run_baselines_candidates",
                            ),
                            InputSpec(str(gcro_candidates), "generate_candidates"),
                            InputSpec(str(_ids(self.paths, context.dataset, context.selection))),
                        ],
                        experiment_blocks=[matrix_key],
                        context={
                            **asdict(context),
                            "candidate_sources": [
                                "formal_ordinary",
                                "fresh_graph_score_artifact_replay",
                                "cached_gcro_initial_candidates",
                            ],
                            "duplicate_model_calls": False,
                        },
                    )
                )

        merge_output = self.paths.results / "qa" / matrix_key / "merged_question_scores.jsonl"
        merge_argv = [self.python, _script("merge_jsonl_artifacts.py")]
        for path in family_scores:
            merge_argv.extend(["--input", str(path)])
        merge_argv.extend(
            [
                "--identity-fields",
                "dataset,method,model_id,retriever,replicate_id,question_id",
                "--stage",
                "merge_qa_question_scores",
                "--output",
                str(merge_output),
            ]
        )
        merge_task = self.add(
            _task(
                task_id=_slug("f20_merge_qa", matrix_key),
                phase="F",
                dag_stage="qa_evaluation",
                category="merge_qa_scores",
                argv=merge_argv,
                outputs=[OutputSpec(str(merge_output), "merge_qa_question_scores")],
                dependencies=list(dict.fromkeys(score_dependencies)),
                required_inputs=[
                    InputSpec(str(path), "evaluate_predictions_question_scores")
                    for path in family_scores
                ],
                experiment_blocks=[matrix_key, "statistical_inference"],
                context={"family": matrix_key, "context_count": len(contexts)},
            )
        )
        statistics_artifacts: list[tuple[str, Path, str]] = []
        for metric in ("exact_match", "token_f1"):
            statistics_output = self.paths.results / "statistics" / f"{matrix_key}.{metric}.json"
            statistics_task = self.add(
                _task(
                    task_id=_slug("f30_statistics", matrix_key, metric),
                    phase="F",
                    dag_stage="statistics",
                    category="statistics",
                    argv=[
                        self.python,
                        _script("run_statistics.py"),
                        "--scores",
                        str(merge_output),
                        "--metric",
                        metric,
                        "--comparison-family",
                        statistics_family,
                        "--config",
                        str(self.paths.config),
                        "--matrix-config",
                        str(self.paths.matrix),
                        "--output",
                        str(statistics_output),
                    ],
                    outputs=[OutputSpec(str(statistics_output), "run_statistics")],
                    dependencies=[merge_task],
                    required_inputs=[InputSpec(str(merge_output), "merge_qa_question_scores")],
                    experiment_blocks=[matrix_key, "statistical_inference"],
                    context={
                        "matrix_family": matrix_key,
                        "statistics_family": statistics_family,
                        "metric": metric,
                        "paired_unit": "question_id",
                        "multiple_testing_correction": "holm_bonferroni",
                        "holm_family": self.config.require("statistics.primary_comparisons"),
                    },
                )
            )
            statistics_artifacts.append((metric, statistics_output, statistics_task))
        self.coverage["paired_statistics_metrics"][matrix_key] = [
            metric for metric, _output, _task_id in statistics_artifacts
        ]
        self.family_scores[matrix_key] = family_scores
        self.family_ledgers[matrix_key] = family_ledgers

        for cost_family in cost_families or [matrix_key]:
            cost_output = self.paths.results / "cost" / "formal" / cost_family / "summary.json"
            cost_argv = [
                self.python,
                _script("evaluate_costs.py"),
                "--config",
                str(self.paths.config),
                "--matrix-config",
                str(self.paths.matrix),
                "--comparison-family",
                cost_family,
            ]
            for dataset in datasets:
                cost_argv.extend(["--selection-ids", str(_ids(self.paths, dataset, selection))])
            for ledger in family_ledgers:
                cost_argv.extend(["--usage", str(ledger)])
            cost_argv.extend(["--output", str(cost_output)])
            cost_task = self.add(
                _task(
                    task_id=_slug("f40_cost", cost_family),
                    phase="F",
                    dag_stage="cost_evaluation",
                    category="formal_cost_evaluation",
                    argv=cost_argv,
                    outputs=[OutputSpec(str(cost_output), "evaluate_costs")],
                    dependencies=list(dict.fromkeys(ledger_dependencies)),
                    required_inputs=[
                        *[
                            InputSpec(str(_ids(self.paths, dataset, selection)))
                            for dataset in datasets
                        ],
                        *[
                            InputSpec(
                                str(path),
                                "compose_usage_ledger"
                                if "cost/ledgers" in str(path)
                                else "run_baselines_usage_ledger",
                            )
                            for path in family_ledgers
                        ],
                    ],
                    experiment_blocks=[matrix_key, "cost"],
                    context={
                        "comparison_family": cost_family,
                        "expected_contexts": self._expected_cost_context_count(block),
                    },
                )
            )
            self._add_accuracy_cost(
                matrix_key=matrix_key,
                cost_family=cost_family,
                datasets=datasets,
                selection=selection,
                scores=family_scores,
                ledgers=family_ledgers,
                dependencies=[merge_task, cost_task],
            )
            self._add_table(
                name=f"cost_{cost_family}",
                kind="cost",
                source=cost_output,
                dependency=cost_task,
                experiment_blocks=[matrix_key, "cost"],
            )
        for metric, statistics_output, statistics_task in statistics_artifacts:
            self._add_table(
                name=f"statistics_{matrix_key}_{metric}",
                kind="statistics",
                source=statistics_output,
                dependency=statistics_task,
                experiment_blocks=[matrix_key, "statistical_inference"],
            )

    def _expected_cost_context_count(self, block: Mapping[str, Any]) -> int:
        datasets = len(_strings(block.get("datasets"), label="cost.datasets"))
        backbones = len(_strings(block.get("backbones"), label="cost.backbones"))
        methods = _strings(block.get("methods"), label="cost.methods")
        stochastic = {"self_consistency", "tot_5_request"}
        replicates = sum(3 if method in stochastic else 1 for method in methods)
        return datasets * backbones * replicates

    def _add_accuracy_cost(
        self,
        *,
        matrix_key: str,
        cost_family: str,
        datasets: Sequence[str],
        selection: str,
        scores: Sequence[Path],
        ledgers: Sequence[Path],
        dependencies: Sequence[str],
    ) -> None:
        output_root = self.paths.results / "cost" / "formal" / cost_family

        def argv_for(output: Path, metrics: Sequence[str]) -> list[str]:
            argv = [
                self.python,
                _script("build_accuracy_cost_tidy.py"),
                "--config",
                str(self.paths.config),
                "--matrix-config",
                str(self.paths.matrix),
                "--comparison-family",
                cost_family,
            ]
            for dataset in datasets:
                argv.extend(["--selection-ids", str(_ids(self.paths, dataset, selection))])
            for path in scores:
                argv.extend(["--qa-scores", str(path)])
            for path in ledgers:
                argv.extend(["--usage", str(path)])
            for metric in metrics:
                argv.extend(["--cost-metric", metric])
            argv.extend(["--output", str(output)])
            return argv

        required = [
            *[InputSpec(str(_ids(self.paths, dataset, selection))) for dataset in datasets],
            *[InputSpec(str(path), "evaluate_predictions_question_scores") for path in scores],
            *[
                InputSpec(
                    str(path),
                    "compose_usage_ledger"
                    if "cost/ledgers" in str(path)
                    else "run_baselines_usage_ledger",
                )
                for path in ledgers
            ],
        ]
        full_output = output_root / "accuracy_cost.jsonl"
        full_task = self.add(
            _task(
                task_id=_slug("f50_accuracy_cost", cost_family),
                phase="F",
                dag_stage="accuracy_cost_reporting",
                category="accuracy_cost_tidy",
                argv=argv_for(full_output, COST_METRICS),
                outputs=[OutputSpec(str(full_output), "build_accuracy_cost_tidy")],
                dependencies=list(dict.fromkeys(dependencies)),
                required_inputs=required,
                experiment_blocks=[matrix_key, "cost"],
                context={"comparison_family": cost_family, "cost_metrics": list(COST_METRICS)},
            )
        )
        plot_source = output_root / "accuracy_cost.requests.jsonl"
        plot_source_task = self.add(
            _task(
                task_id=_slug("f51_accuracy_cost_plot_source", cost_family),
                phase="F",
                dag_stage="accuracy_cost_reporting",
                category="accuracy_cost_plot_source",
                argv=argv_for(plot_source, ["requests_per_question"]),
                outputs=[OutputSpec(str(plot_source), "build_accuracy_cost_tidy")],
                dependencies=list(dict.fromkeys(dependencies)),
                required_inputs=required,
                experiment_blocks=[matrix_key, "cost"],
                context={"comparison_family": cost_family, "cost_metric": "requests_per_question"},
            )
        )
        figure = self.paths.figures / "accuracy_cost" / f"{cost_family}.png"
        self.add(
            _task(
                task_id=_slug("f52_plot_accuracy_cost", cost_family),
                phase="F",
                dag_stage=None,
                category="plot_accuracy_cost",
                argv=[
                    self.python,
                    _script("plot_tidy_results.py"),
                    "accuracy_cost",
                    "--input",
                    str(plot_source),
                    "--output",
                    str(figure),
                ],
                outputs=[OutputSpec(str(figure)), OutputSpec(str(figure.with_suffix(".pdf")))],
                dependencies=[plot_source_task],
                required_inputs=[InputSpec(str(plot_source), "build_accuracy_cost_tidy")],
                experiment_blocks=[matrix_key, "cost"],
                context={"comparison_family": cost_family},
            )
        )
        # Keep a direct dependency reference in the plan even though plotting
        # uses the one-metric sibling rather than the multi-metric table.
        _ = full_task

    def _add_table(
        self,
        *,
        name: str,
        kind: str,
        source: Path,
        dependency: str,
        experiment_blocks: Sequence[str],
        execution_policy: str = "automatic",
        blockers: Sequence[str] = (),
    ) -> str:
        # ``write_table_bundle`` uses ``Path.with_suffix``.  Model identifiers
        # such as ``qwen2.5-*`` would therefore be mistaken for an extension
        # and collapse several dataset-specific tables onto ``*_qwen2.json``.
        safe_name = name.replace(".", "_")
        stem = self.paths.tables / safe_name
        task_id = _slug("f90_table", safe_name)
        return self.add(
            _task(
                task_id=task_id,
                phase="F",
                dag_stage=None,
                category="table_export",
                argv=(
                    [
                        self.python,
                        _script("export_table.py"),
                        "--kind",
                        kind,
                        "--input",
                        str(source),
                        "--output-stem",
                        str(stem),
                    ]
                    if execution_policy == "automatic"
                    else []
                ),
                outputs=[
                    OutputSpec(str(stem.with_suffix(".json"))),
                    OutputSpec(str(stem.with_suffix(".csv"))),
                    OutputSpec(str(stem.with_suffix(".tex"))),
                ],
                dependencies=[dependency],
                required_inputs=[InputSpec(str(source))],
                execution_policy=execution_policy,
                blockers=list(blockers),
                experiment_blocks=list(experiment_blocks),
                context={"kind": kind, "source": str(source)},
            )
        )

    def add_constraints(self) -> None:
        block = _block(self.matrix, "constraint_behavior")
        for dataset in _strings(block.get("datasets"), label="constraint_behavior.datasets"):
            for model in _strings(block.get("backbones"), label="constraint_behavior.backbones"):
                context = Context(
                    dataset,
                    str(block["selection"]),
                    str(block["retriever"]),
                    model,
                )
                gcro_task = self.ensure_gcro(context, experiment_blocks=["constraint_behavior"])
                output = (
                    self.paths.results
                    / "constraints"
                    / context.model
                    / context.retriever
                    / context.dataset
                    / f"{context.selection}.json"
                )
                task_id = self.add(
                    _task(
                        task_id=_slug(
                            "f60_constraints",
                            model,
                            context.retriever,
                            dataset,
                            context.selection,
                        ),
                        phase="F",
                        dag_stage="constraint_evaluation",
                        category="constraint_evaluation",
                        argv=[
                            self.python,
                            _script("evaluate_constraints.py"),
                            "--config",
                            str(self.paths.config),
                            "--matrix-config",
                            str(self.paths.matrix),
                            "--examples",
                            str(_examples(self.paths, self.config, dataset, context.selection)),
                            "--question-results",
                            str(_gcro_root(self.paths, context) / "question_results.jsonl"),
                            "--selection-ids",
                            str(_ids(self.paths, dataset, context.selection)),
                            "--model-id",
                            model,
                            "--retriever",
                            context.retriever,
                            "--output",
                            str(output),
                        ],
                        outputs=[OutputSpec(str(output), "evaluate_constraints")],
                        dependencies=[gcro_task],
                        required_inputs=[
                            InputSpec(
                                str(_examples(self.paths, self.config, dataset, context.selection)),
                                "prepare_dataset",
                            ),
                            InputSpec(str(_ids(self.paths, dataset, context.selection))),
                            InputSpec(
                                str(_gcro_root(self.paths, context) / "question_results.jsonl"),
                                "run_gcro",
                            ),
                        ],
                        experiment_blocks=["constraint_behavior"],
                        context=asdict(context),
                    )
                )
                self._add_table(
                    name=_slug("constraints", model, dataset),
                    kind="constraint",
                    source=output,
                    dependency=task_id,
                    experiment_blocks=["constraint_behavior"],
                )

    def add_weight_setting_generation(self) -> tuple[str, list[tuple[str, Path]]]:
        output_dir = self.paths.artifacts / "scoring" / "global_pooled_tune" / "sensitivity"
        weights = _weights(self.paths)
        reward_names = sorted(str(name) for name in self.config.require("scoring.rewards"))
        penalty_names = sorted(str(name) for name in self.config.require("scoring.penalties"))
        factors = [float(value) for value in self.config.require("scoring.sensitivity.multipliers")]
        settings: list[tuple[str, Path]] = [("tuned", output_dir / "tuned.json")]
        for family, names in (("reward", reward_names), ("penalty", penalty_names)):
            for name in names:
                for factor in factors:
                    label = f"{family}_{name}_x{str(factor).replace('.', 'p')}"
                    settings.append((label, output_dir / f"{label}.json"))
        outputs = [OutputSpec(str(path)) for _, path in settings]
        outputs.append(
            OutputSpec(
                str(output_dir / "index.json"),
                "generate_weight_sensitivity_index",
            )
        )
        task_id = self.add(
            _task(
                task_id="f61_generate_weight_sensitivity",
                phase="F",
                dag_stage="scorer_tuning",
                category="generate_weight_sensitivity",
                argv=[
                    self.python,
                    _script("generate_weight_sensitivity.py"),
                    "--config",
                    str(self.paths.config),
                    "--weights",
                    str(weights),
                    "--output-dir",
                    str(output_dir),
                ],
                outputs=outputs,
                required_inputs=[
                    InputSpec(str(weights), "scorer_weights"),
                    InputSpec(str(self.paths.config)),
                ],
                experiment_blocks=["scorer_validity"],
                context={
                    "mode": "one_weight_at_a_time_no_renormalization",
                    "setting_count": len(settings),
                    "test_data_used": False,
                },
            )
        )
        return task_id, settings

    def add_scorer_and_e2(self) -> None:
        sensitivity_task, settings = self.add_weight_setting_generation()
        scorer = _block(self.matrix, "scorer_validity")
        candidate_tasks: dict[tuple[str, str, str], tuple[str, Path]] = {}
        for dataset in _strings(scorer.get("datasets"), label="scorer_validity.datasets"):
            for model in _strings(scorer.get("backbones"), label="scorer_validity.backbones"):
                context = Context(
                    dataset,
                    str(scorer["selection"]),
                    str(scorer["retriever"]),
                    model,
                )
                gcro_task = self.ensure_gcro(context, experiment_blocks=["scorer_validity"])
                root = (
                    self.paths.results
                    / "scorer"
                    / model
                    / context.retriever
                    / dataset
                    / context.selection
                )
                candidate_output = root / "candidate_analysis.jsonl"
                sensitivity_output = root / "candidate_weight_sensitivity.jsonl"
                argv = [
                    self.python,
                    _script("build_candidate_analysis.py"),
                    "--examples",
                    str(_examples(self.paths, self.config, dataset, context.selection)),
                    "--question-results",
                    str(_gcro_root(self.paths, context) / "question_results.jsonl"),
                    "--selection-ids",
                    str(_ids(self.paths, dataset, context.selection)),
                    "--model-id",
                    model,
                    "--retriever",
                    context.retriever,
                    "--output",
                    str(candidate_output),
                    "--sensitivity-output",
                    str(sensitivity_output),
                ]
                for label, path in settings:
                    argv.extend(["--weight-setting", f"{label}={path}"])
                analysis_task = self.add(
                    _task(
                        task_id=_slug(
                            "f62_candidate_analysis",
                            model,
                            context.retriever,
                            dataset,
                            context.selection,
                        ),
                        phase="F",
                        dag_stage="scorer_analysis",
                        category="candidate_analysis",
                        argv=argv,
                        outputs=[
                            OutputSpec(str(candidate_output), "build_candidate_analysis"),
                            OutputSpec(
                                str(sensitivity_output),
                                "build_weight_sensitivity_analysis",
                            ),
                        ],
                        dependencies=[gcro_task, sensitivity_task],
                        required_inputs=[
                            InputSpec(
                                str(_examples(self.paths, self.config, dataset, context.selection)),
                                "prepare_dataset",
                            ),
                            InputSpec(str(_ids(self.paths, dataset, context.selection))),
                            InputSpec(
                                str(_gcro_root(self.paths, context) / "question_results.jsonl"),
                                "run_gcro",
                            ),
                            *[InputSpec(str(path)) for _, path in settings],
                        ],
                        experiment_blocks=["scorer_validity"],
                        context=asdict(context),
                    )
                )
                candidate_tasks[(dataset, model, context.retriever)] = (
                    analysis_task,
                    candidate_output,
                )

                scorer_output = root / "validity.json"
                scorer_artifact = root / "validity.artifact.jsonl"
                scorer_task = self.add(
                    _task(
                        task_id=_slug("f63_scorer", model, dataset),
                        phase="F",
                        dag_stage="scorer_evaluation",
                        category="scorer_evaluation",
                        argv=[
                            self.python,
                            _script("evaluate_scorer.py"),
                            "--candidate-scores",
                            str(candidate_output),
                            "--weight-sensitivity",
                            str(sensitivity_output),
                            "--selection-ids",
                            str(_ids(self.paths, dataset, context.selection)),
                            "--resamples",
                            str(self.config.require("statistics.clustered_bootstrap_resamples")),
                            "--confidence",
                            str(self.config.require("statistics.confidence_level")),
                            "--seed",
                            str(self.config.require("seed")),
                            "--output",
                            str(scorer_output),
                            "--artifact-output",
                            str(scorer_artifact),
                        ],
                        outputs=[
                            OutputSpec(str(scorer_output)),
                            OutputSpec(str(scorer_artifact), "evaluate_scorer_report"),
                        ],
                        dependencies=[analysis_task],
                        required_inputs=[
                            InputSpec(str(candidate_output), "build_candidate_analysis"),
                            InputSpec(
                                str(sensitivity_output),
                                "build_weight_sensitivity_analysis",
                            ),
                            InputSpec(str(_ids(self.paths, dataset, context.selection))),
                        ],
                        experiment_blocks=["scorer_validity"],
                        context=asdict(context),
                    )
                )
                self._add_table(
                    name=_slug("scorer", model, dataset),
                    kind="scorer",
                    source=scorer_output,
                    dependency=scorer_task,
                    experiment_blocks=["scorer_validity"],
                )

                system_output = root / "weight_sensitivity_system.json"
                system_scores = root / "weight_sensitivity_system.scores.jsonl"
                system_artifact = root / "weight_sensitivity_system.artifact.jsonl"
                system_argv = [
                    self.python,
                    _script("evaluate_weight_sensitivity_system.py"),
                    "--config",
                    str(self.paths.config),
                    "--examples",
                    str(_examples(self.paths, self.config, dataset, context.selection)),
                    "--question-results",
                    str(_gcro_root(self.paths, context) / "question_results.jsonl"),
                    "--selection-ids",
                    str(_ids(self.paths, dataset, context.selection)),
                    "--model-id",
                    model,
                    "--retriever",
                    context.retriever,
                ]
                for label, path in settings:
                    system_argv.extend(["--weight-setting", f"{label}={path}"])
                system_argv.extend(
                    [
                        "--output",
                        str(system_output),
                        "--scores-output",
                        str(system_scores),
                        "--artifact-output",
                        str(system_artifact),
                    ]
                )
                self.add(
                    _task(
                        task_id=_slug("f64_system_weight_sensitivity", model, dataset),
                        phase="F",
                        dag_stage="weight_sensitivity",
                        category="system_weight_sensitivity",
                        argv=system_argv,
                        outputs=[
                            OutputSpec(str(system_output)),
                            OutputSpec(
                                str(system_scores),
                                "evaluate_weight_sensitivity_system_scores",
                            ),
                            OutputSpec(
                                str(system_artifact),
                                "evaluate_weight_sensitivity_system_report",
                            ),
                        ],
                        dependencies=[gcro_task, sensitivity_task],
                        required_inputs=[
                            InputSpec(
                                str(_examples(self.paths, self.config, dataset, context.selection)),
                                "prepare_dataset",
                            ),
                            InputSpec(str(_ids(self.paths, dataset, context.selection))),
                            InputSpec(
                                str(_gcro_root(self.paths, context) / "question_results.jsonl"),
                                "run_gcro",
                            ),
                            *[InputSpec(str(path)) for _, path in settings],
                        ],
                        experiment_blocks=["scorer_validity"],
                        context=asdict(context),
                    )
                )

        e2 = _block(self.matrix, "incremental_signal_e2")
        e2_datasets = _strings(e2.get("datasets"), label="incremental_signal_e2.datasets")
        e2_models = _strings(e2.get("backbones"), label="incremental_signal_e2.backbones")
        e2_retrievers = _strings(e2.get("retrievers"), label="incremental_signal_e2.retrievers")
        if set(e2_retrievers) != {"bm25", "bge_rerank"} or e2.get("all_or_nothing") is not True:
            raise ValueError("E2 must remain an all-or-nothing BM25+BGE analysis")
        for dataset in e2_datasets:
            for model in e2_models:
                feature_inputs: list[Path] = []
                feature_dependencies: list[str] = []
                for retriever in e2_retrievers:
                    key = (dataset, model, retriever)
                    if key not in candidate_tasks:
                        context = Context(dataset, str(e2["selection"]), retriever, model)
                        self.ensure_formal_context(
                            context,
                            need_no_graph_cache=False,
                            experiment_blocks=["incremental_signal_e2"],
                        )
                        gcro_task = self.ensure_gcro(
                            context, experiment_blocks=["incremental_signal_e2"]
                        )
                        output = (
                            self.paths.results
                            / "scorer"
                            / model
                            / retriever
                            / dataset
                            / context.selection
                            / "candidate_analysis.jsonl"
                        )
                        analysis_task = self.add(
                            _task(
                                task_id=_slug(
                                    "f65_e2_candidate_analysis",
                                    model,
                                    retriever,
                                    dataset,
                                ),
                                phase="F",
                                dag_stage="scorer_analysis",
                                category="e2_candidate_analysis",
                                argv=[
                                    self.python,
                                    _script("build_candidate_analysis.py"),
                                    "--examples",
                                    str(
                                        _examples(
                                            self.paths, self.config, dataset, context.selection
                                        )
                                    ),
                                    "--question-results",
                                    str(_gcro_root(self.paths, context) / "question_results.jsonl"),
                                    "--selection-ids",
                                    str(_ids(self.paths, dataset, context.selection)),
                                    "--model-id",
                                    model,
                                    "--retriever",
                                    retriever,
                                    "--output",
                                    str(output),
                                ],
                                outputs=[OutputSpec(str(output), "build_candidate_analysis")],
                                dependencies=[gcro_task],
                                required_inputs=[
                                    InputSpec(
                                        str(
                                            _examples(
                                                self.paths, self.config, dataset, context.selection
                                            )
                                        ),
                                        "prepare_dataset",
                                    ),
                                    InputSpec(str(_ids(self.paths, dataset, context.selection))),
                                    InputSpec(
                                        str(
                                            _gcro_root(self.paths, context)
                                            / "question_results.jsonl"
                                        ),
                                        "run_gcro",
                                    ),
                                ],
                                experiment_blocks=["incremental_signal_e2"],
                                context={
                                    **asdict(context),
                                    "backbones_source": "incremental_signal_e2.backbones",
                                },
                            )
                        )
                        candidate_tasks[key] = (analysis_task, output)
                    feature_dependencies.append(candidate_tasks[key][0])
                    feature_inputs.append(candidate_tasks[key][1])
                merged = self.paths.results / "e2" / model / dataset / "features.jsonl"
                merge_argv = [self.python, _script("merge_jsonl_artifacts.py")]
                for path in feature_inputs:
                    merge_argv.extend(["--input", str(path)])
                merge_argv.extend(
                    [
                        "--identity-fields",
                        "dataset,model_id,retriever,question_id,candidate_index",
                        "--stage",
                        "merge_e2_candidate_analysis",
                        "--output",
                        str(merged),
                    ]
                )
                merge_task = self.add(
                    _task(
                        task_id=_slug("f66_merge_e2", model, dataset),
                        phase="F",
                        dag_stage="e2_features",
                        category="e2_feature_merge",
                        argv=merge_argv,
                        outputs=[OutputSpec(str(merged), "merge_e2_candidate_analysis")],
                        dependencies=feature_dependencies,
                        required_inputs=[
                            InputSpec(str(path), "build_candidate_analysis")
                            for path in feature_inputs
                        ],
                        experiment_blocks=["incremental_signal_e2"],
                        context={
                            "dataset": dataset,
                            "model": model,
                            "retrievers": e2_retrievers,
                            "all_or_nothing": True,
                        },
                    )
                )
                e2_output = self.paths.results / "e2" / model / dataset / "report.json"
                e2_artifact = self.paths.results / "e2" / model / dataset / "report.artifact.jsonl"
                e2_task = self.add(
                    _task(
                        task_id=_slug("f67_e2", model, dataset),
                        phase="F",
                        dag_stage="e2",
                        category="e2_evaluation",
                        argv=[
                            self.python,
                            _script("evaluate_e2.py"),
                            "--features",
                            str(merged),
                            "--selection-ids",
                            str(_ids(self.paths, dataset, str(e2["selection"]))),
                            "--model-id",
                            model,
                            "--folds",
                            str(self.config.require("statistics.e2.folds")),
                            "--cluster-resamples",
                            str(self.config.require("statistics.clustered_bootstrap_resamples")),
                            "--permutation-repeats",
                            str(self.config.require("statistics.e2.permutation_repeats")),
                            "--seed",
                            str(self.config.require("seed")),
                            "--output",
                            str(e2_output),
                            "--artifact-output",
                            str(e2_artifact),
                        ],
                        outputs=[
                            OutputSpec(str(e2_output)),
                            OutputSpec(str(e2_artifact), "evaluate_e2_report"),
                        ],
                        dependencies=[merge_task],
                        required_inputs=[
                            InputSpec(str(merged), "merge_e2_candidate_analysis"),
                            InputSpec(
                                str(_ids(self.paths, dataset, str(e2["selection"]))),
                            ),
                        ],
                        experiment_blocks=["incremental_signal_e2"],
                        context={"dataset": dataset, "model": model, "all_or_nothing": True},
                    )
                )
                self._add_table(
                    name=_slug("e2", model, dataset),
                    kind="e2",
                    source=e2_output,
                    dependency=e2_task,
                    experiment_blocks=["incremental_signal_e2"],
                )

    def _reliability_environment(self) -> dict[str, str]:
        site_package_candidates = sorted(
            (self.paths.python.parent.parent / "lib").glob("python*/site-packages")
        )
        if len(site_package_candidates) != 1:
            raise ValueError(
                "The campaign interpreter must expose exactly one site-packages directory "
                "for the isolated MiniCheck process"
            )
        return {
            "CUDA_VISIBLE_DEVICES": "4",
            "HF_HUB_OFFLINE": "1",
            "NLTK_DATA": "/data/gaiyiming/nltk_data",
            # MiniCheck lives in the qwen3next environment while the formal
            # pipeline dependencies live in the campaign venv.  Both use the
            # same Python ABI; expose only the latter's packages plus GCRO's
            # source tree to the isolated verifier process.
            "PYTHONPATH": os.pathsep.join(
                [
                    str(PROJECT_ROOT / "src"),
                    str(site_package_candidates[0]),
                ]
            ),
        }

    def _add_minicheck(
        self,
        *,
        task_suffix: str,
        context: Context,
        predictions: Path,
        report_point: str,
        answer_source: str,
        response_output: Path,
        sentence_output: Path,
        checkpoint: Path,
        dependency: str,
        run_mode: str = "standard",
        condition: dict[str, str] | None = None,
        experiment_blocks: Sequence[str],
    ) -> str:
        argv = [
            str(self.paths.minicheck_python),
            _script("run_reliability.py"),
            "--predictions",
            str(predictions),
            "--selection-ids",
            str(_ids(self.paths, context.dataset, context.selection)),
            "--examples",
            str(_prepared(self.paths, self.config, context.dataset, context.selection)),
            "--retrieval",
            str(_retrieval(self.paths, context)),
            "--retrieval-top-k",
            str(self.config.require("retrieval.primary.top_k")),
            "--response-output",
            str(response_output),
            "--sentence-output",
            str(sentence_output),
            "--checkpoint-dir",
            str(checkpoint),
            "--report-point",
            report_point,
            "--run-mode",
            run_mode,
            "--answer-source",
            answer_source,
            "--evidence-scope",
            "retrieved",
            "--entailment-threshold",
            str(self.config.require("reliability.entailment_threshold")),
            "--model-name",
            str(self.config.require("reliability.model_name")),
            "--cache-dir",
            str(self.paths.minicheck_cache),
            "--batch-size",
            "16",
            "--observation-batch-size",
            "128",
        ]
        if self.resume:
            argv.append("--resume")
        return self.add(
            _task(
                task_id=_slug("e70_minicheck", task_suffix),
                phase="E",
                dag_stage=(
                    "noise_reliability_verification"
                    if run_mode == "graph_noise"
                    else "reliability_verification"
                ),
                category=f"minicheck_{run_mode}",
                argv=argv,
                outputs=[
                    OutputSpec(str(response_output), "run_reliability_response_level"),
                    OutputSpec(str(sentence_output), "run_reliability_sentence_level"),
                ],
                dependencies=[dependency],
                required_inputs=[
                    InputSpec(str(predictions), "prepare_reliability_inputs"),
                    InputSpec(str(_ids(self.paths, context.dataset, context.selection))),
                    InputSpec(
                        str(_prepared(self.paths, self.config, context.dataset, context.selection)),
                        "prepare_dataset",
                    ),
                    InputSpec(
                        str(_retrieval(self.paths, context)), f"retrieval_{context.retriever}"
                    ),
                ],
                checkpoint_roots=[str(checkpoint)],
                environment=self._reliability_environment(),
                condition=condition,
                experiment_blocks=list(experiment_blocks),
                context={
                    **asdict(context),
                    "report_point": report_point,
                    "answer_source": answer_source,
                    "run_mode": run_mode,
                    "external_evaluator": "minicheck",
                },
            )
        )

    def add_reliability(self) -> None:
        block = _block(self.matrix, "reliability")
        if str(block.get("evaluator")) != "minicheck":
            raise ValueError("The frozen reliability evaluator must be MiniCheck")
        report_points = _strings(block.get("report_points"), label="reliability.report_points")
        if report_points != [
            "baseline_final",
            "gcro_pre_filter",
            "gcro_final_non_fallback",
            "gcro_final_all",
        ]:
            raise ValueError("Reliability report points differ from the frozen four-point design")
        primary = _block(self.matrix, "primary_qa")
        primary_methods = _strings(primary.get("methods"), label="primary_qa.methods")
        baseline_methods = [
            method for method in primary_methods if method not in {"gcro", "graph_score_no_filter"}
        ]
        selection = str(block["selection"])
        retriever = str(primary["retriever"])
        datasets = _strings(block.get("datasets"), label="reliability.datasets")
        models = _strings(block.get("backbones"), label="reliability.backbones")
        merged_artifacts: dict[tuple[str, str], tuple[Path, str]] = {}
        for dataset in datasets:
            for model in models:
                context = Context(dataset, selection, retriever, model)
                baseline_task, baseline_results, _, _ = self.ensure_baseline(
                    "primary_qa",
                    context,
                    baseline_methods,
                    purpose="formal_ordinary",
                    experiment_blocks=["primary_qa", "reliability"],
                )
                graph_score_task, graph_score_results, _, _ = self.ensure_baseline(
                    "primary_qa",
                    context,
                    ["graph_score_no_filter"],
                    purpose="fresh_graph_score",
                    experiment_blocks=["primary_qa", "reliability"],
                )
                gcro_task = self.ensure_gcro(
                    context, experiment_blocks=["primary_qa", "reliability"]
                )
                graph_task = self.ensure_graph(
                    context,
                    experiment_blocks=["primary_qa", "reliability"],
                )
                input_root = (
                    self.paths.runs / "reliability_inputs" / model / retriever / dataset / selection
                )
                graph = _graph(self.paths, context)
                common_prepare = [
                    self.python,
                    _script("prepare_reliability_inputs.py"),
                    "--config",
                    str(self.paths.config),
                    "--selection-ids",
                    str(_ids(self.paths, dataset, selection)),
                    "--examples",
                    str(_prepared(self.paths, self.config, dataset, selection)),
                    "--graphs",
                    str(graph),
                    "--retriever",
                    retriever,
                ]
                prepare_tasks: dict[str, str] = {}
                for label, source, kind, dependency in (
                    (
                        "baseline_ordinary",
                        baseline_results,
                        "baseline_results",
                        baseline_task,
                    ),
                    (
                        "baseline_graph_score",
                        graph_score_results,
                        "baseline_results",
                        graph_score_task,
                    ),
                    (
                        "gcro",
                        _gcro_root(self.paths, context) / "question_results.jsonl",
                        "gcro_question_results",
                        gcro_task,
                    ),
                ):
                    output_root = input_root / label
                    task_id = self.add(
                        _task(
                            task_id=_slug("e71_prepare_reliability", label, model, dataset),
                            phase="E",
                            dag_stage="reliability_inputs",
                            category="prepare_reliability_inputs",
                            argv=[
                                *common_prepare,
                                "--input",
                                str(source),
                                "--input-kind",
                                kind,
                                "--output-root",
                                str(output_root),
                            ],
                            outputs=[
                                OutputSpec(
                                    str(output_root / "all.jsonl"), "prepare_reliability_inputs"
                                ),
                                OutputSpec(
                                    str(output_root / "non_fallback.jsonl"),
                                    "prepare_reliability_inputs",
                                ),
                                OutputSpec(
                                    str(output_root / "fallback.jsonl"),
                                    "prepare_reliability_inputs",
                                ),
                            ],
                            dependencies=list(dict.fromkeys([dependency, graph_task])),
                            required_inputs=[
                                InputSpec(str(_ids(self.paths, dataset, selection))),
                                InputSpec(
                                    str(_prepared(self.paths, self.config, dataset, selection)),
                                    "prepare_dataset",
                                ),
                                InputSpec(str(graph), "extract_kg"),
                                InputSpec(
                                    str(source),
                                    "run_baselines" if kind == "baseline_results" else "run_gcro",
                                ),
                            ],
                            experiment_blocks=["reliability"],
                            context={**asdict(context), "source_kind": kind},
                        )
                    )
                    prepare_tasks[label] = task_id

                reliability_root = (
                    self.paths.runs / "reliability" / model / retriever / dataset / selection
                )
                point_specs = [
                    (
                        "baseline_final_ordinary",
                        "baseline_final",
                        input_root / "baseline_ordinary" / "all.jsonl",
                        "final",
                        prepare_tasks["baseline_ordinary"],
                    ),
                    (
                        "baseline_final_graph_score",
                        "baseline_final",
                        input_root / "baseline_graph_score" / "all.jsonl",
                        "final",
                        prepare_tasks["baseline_graph_score"],
                    ),
                    (
                        "gcro_pre_filter",
                        "gcro_pre_filter",
                        input_root / "gcro" / "all.jsonl",
                        "candidates",
                        prepare_tasks["gcro"],
                    ),
                    (
                        "gcro_final_non_fallback",
                        "gcro_final_non_fallback",
                        input_root / "gcro" / "non_fallback.jsonl",
                        "final",
                        prepare_tasks["gcro"],
                    ),
                    (
                        "gcro_final_all",
                        "gcro_final_all",
                        input_root / "gcro" / "all.jsonl",
                        "final",
                        prepare_tasks["gcro"],
                    ),
                ]
                response_paths: list[Path] = []
                verifier_tasks: list[str] = []
                for label, point, predictions, answer_source, dependency in point_specs:
                    response = reliability_root / f"{label}.responses.jsonl"
                    sentence = reliability_root / f"{label}.sentences.jsonl"
                    task = self._add_minicheck(
                        task_suffix=_slug(label, model, dataset),
                        context=context,
                        predictions=predictions,
                        report_point=point,
                        answer_source=answer_source,
                        response_output=response,
                        sentence_output=sentence,
                        checkpoint=(
                            self.paths.runs
                            / "checkpoints"
                            / "reliability"
                            / model
                            / retriever
                            / dataset
                            / label
                        ),
                        dependency=dependency,
                        experiment_blocks=["reliability"],
                    )
                    verifier_tasks.append(task)
                    response_paths.append(response)

                fallback_source = input_root / "gcro" / "fallback.jsonl"
                fallback_response = reliability_root / "gcro_fallback.responses.jsonl"
                fallback_sentence = reliability_root / "gcro_fallback.sentences.jsonl"
                fallback_task = self._add_minicheck(
                    task_suffix=_slug("gcro_fallback", model, dataset),
                    context=context,
                    predictions=fallback_source,
                    report_point="gcro_fallback",
                    answer_source="final",
                    response_output=fallback_response,
                    sentence_output=fallback_sentence,
                    checkpoint=(
                        self.paths.runs
                        / "checkpoints"
                        / "reliability"
                        / model
                        / retriever
                        / dataset
                        / "gcro_fallback"
                    ),
                    dependency=prepare_tasks["gcro"],
                    condition={"kind": "artifact_nonempty", "path": str(fallback_source)},
                    experiment_blocks=["reliability"],
                )
                combined = reliability_root / "combined.responses.jsonl"
                merge_argv = [self.python, _script("merge_jsonl_artifacts.py")]
                for response in response_paths:
                    merge_argv.extend(["--input", str(response)])
                merge_argv.extend(
                    [
                        "--identity-fields",
                        "report_point,observation_id",
                        "--stage",
                        "merge_reliability_response_points",
                        "--output",
                        str(combined),
                    ]
                )
                merge_task = self.add(
                    _task(
                        task_id=_slug("f70_merge_reliability", model, dataset),
                        phase="F",
                        dag_stage="reliability_merge",
                        category="reliability_merge",
                        argv=merge_argv,
                        outputs=[
                            OutputSpec(
                                str(combined),
                                "merge_reliability_response_points",
                            )
                        ],
                        dependencies=[*verifier_tasks, fallback_task],
                        required_inputs=[
                            InputSpec(str(path), "run_reliability_response_level")
                            for path in response_paths
                        ]
                        + [
                            # This is the condition/control artifact, not a byte-level
                            # input to merge_jsonl_artifacts.py.  When it is non-empty,
                            # _effective_inputs instead binds the corresponding MiniCheck
                            # response artifact that is actually passed on the CLI.
                            InputSpec(
                                str(fallback_source),
                                "prepare_reliability_inputs",
                                bind_to_output=False,
                            )
                        ],
                        conditional_args=[
                            ConditionalArg(
                                source=str(fallback_source),
                                argv=("--input", str(fallback_response)),
                            )
                        ],
                        experiment_blocks=["reliability"],
                        context={
                            **asdict(context),
                            "report_points": report_points,
                            "fallback_is_separate_and_conditional": True,
                        },
                    )
                )
                merged_artifacts[(dataset, model)] = (combined, merge_task)
                auto_output = (
                    self.paths.results
                    / "reliability"
                    / model
                    / retriever
                    / dataset
                    / "four_point.json"
                )
                auto_task = self.add(
                    _task(
                        task_id=_slug("f71_evaluate_reliability", model, dataset),
                        phase="F",
                        dag_stage="reliability_evaluation",
                        category="reliability_evaluation",
                        argv=[
                            self.python,
                            _script("evaluate_reliability.py"),
                            "--external-scores",
                            str(combined),
                            "--selection-ids",
                            str(_ids(self.paths, dataset, selection)),
                            "--config",
                            str(self.paths.config),
                            "--matrix-config",
                            str(self.paths.matrix),
                            "--output",
                            str(auto_output),
                        ],
                        outputs=[OutputSpec(str(auto_output), "evaluate_reliability")],
                        dependencies=[merge_task],
                        required_inputs=[
                            InputSpec(str(combined), "merge_reliability_response_points"),
                            InputSpec(str(_ids(self.paths, dataset, selection))),
                        ],
                        experiment_blocks=["reliability"],
                        context={**asdict(context), "human_labels_used": False},
                    )
                )
                self._add_table(
                    name=_slug("reliability", model, dataset),
                    kind="reliability",
                    source=auto_output,
                    dependency=auto_task,
                    experiment_blocks=["reliability"],
                )

        self._add_global_reliability_audit(
            block=block,
            datasets=datasets,
            models=models,
            merged_artifacts=merged_artifacts,
        )

    def _add_global_reliability_audit(
        self,
        *,
        block: Mapping[str, Any],
        datasets: Sequence[str],
        models: Sequence[str],
        merged_artifacts: Mapping[tuple[str, str], tuple[Path, str]],
    ) -> None:
        expected_contexts = [(dataset, model) for dataset in datasets for model in models]
        if set(merged_artifacts) != set(expected_contexts):
            raise RuntimeError("Global reliability audit lacks a complete dataset/model grid")
        if int(block.get("manual_audit_total", 0)) != 100:
            raise ValueError("Global reliability human audit must contain exactly 100 rows")
        if list(block.get("manual_audit_report_points", [])) != list(
            GLOBAL_RELIABILITY_REPORT_POINTS
        ):
            raise ValueError("Global reliability audit report points changed")
        if block.get("manual_audit_protocol") != GLOBAL_RELIABILITY_SAMPLING_PROTOCOL:
            raise ValueError("Global reliability audit protocol changed")

        packet = self.paths.audits / "reliability" / "global_100.packet.jsonl"
        key = self.paths.audits / "private" / "reliability" / "global_100.key.jsonl"
        argv = [self.python, _script("export_global_reliability_audit.py")]
        required_inputs: list[InputSpec] = []
        dependencies: list[str] = []
        for dataset, model in expected_contexts:
            scores, dependency = merged_artifacts[(dataset, model)]
            argv.extend(["--external-scores", f"{dataset}:{model}={scores}"])
            required_inputs.append(InputSpec(str(scores), "merge_reliability_response_points"))
            dependencies.append(dependency)
        audit_selection = str(block["manual_audit_selection"])
        for dataset in datasets:
            selection_ids = _ids(self.paths, dataset, audit_selection)
            argv.extend(["--audit-selection-ids", f"{dataset}={selection_ids}"])
            required_inputs.append(InputSpec(str(selection_ids)))
        argv.extend(
            [
                "--packet",
                str(packet),
                "--key",
                str(key),
                "--config",
                str(self.paths.config),
                "--matrix-config",
                str(self.paths.matrix),
            ]
        )
        audit_task = self.add(
            _task(
                task_id="f72_export_global_reliability_audit",
                phase="F",
                dag_stage="global_reliability_audit",
                category="global_reliability_blind_packet",
                argv=argv,
                outputs=[
                    OutputSpec(str(packet), "export_global_reliability_audit_packet"),
                    OutputSpec(str(key), "export_global_reliability_audit_key"),
                ],
                dependencies=dependencies,
                required_inputs=required_inputs,
                experiment_blocks=["reliability"],
                context={
                    "datasets": list(datasets),
                    "models": list(models),
                    "audit_selection": audit_selection,
                    "audit_report_points": list(block["manual_audit_report_points"]),
                    "sample_size_total": 100,
                    "human_labels_created": False,
                },
                private_outputs=[str(key)],
            )
        )

        annotation = self.annotations.get("reliability_global")
        human_output = self.paths.results / "reliability" / "global_human_alignment.json"
        blockers = (
            []
            if annotation
            else [
                "complete all 100 rows in the global blinded reliability packet with "
                "two annotations and adjudication",
                "resume with --global-reliability-annotations PATH",
            ]
        )
        human_task = self.add(
            _task(
                task_id="f73_evaluate_global_reliability_human_labels",
                phase="F",
                dag_stage="global_reliability_human_evaluation",
                category="global_reliability_human_evaluation",
                argv=(
                    [
                        self.python,
                        _script("evaluate_global_reliability_audit.py"),
                        "--packet",
                        str(packet),
                        "--key",
                        str(key),
                        "--annotations",
                        str(annotation),
                        "--config",
                        str(self.paths.config),
                        "--matrix-config",
                        str(self.paths.matrix),
                        "--output",
                        str(human_output),
                    ]
                    if annotation
                    else []
                ),
                outputs=[OutputSpec(str(human_output), "evaluate_global_reliability_alignment")],
                dependencies=[audit_task],
                required_inputs=[
                    InputSpec(str(packet), "export_global_reliability_audit_packet"),
                    InputSpec(str(key), "export_global_reliability_audit_key"),
                    *([InputSpec(str(annotation))] if annotation else []),
                ],
                execution_policy="automatic" if annotation else "human_blocked",
                blockers=blockers,
                experiment_blocks=["reliability"],
                context={
                    "datasets": list(datasets),
                    "models": list(models),
                    "sample_size_total": 100,
                    "human_labels_required": True,
                },
            )
        )
        self._add_table(
            name="reliability_global_human",
            kind="global_reliability",
            source=human_output,
            dependency=human_task,
            experiment_blocks=["reliability"],
            execution_policy="automatic" if annotation else "human_blocked",
            blockers=blockers,
        )

    def add_noise(self) -> None:
        block = _block(self.matrix, "graph_noise")
        models = _strings(block.get("backbones"), label="graph_noise.backbones")
        if models != [FIXED_NOISE_MODEL]:
            raise ValueError(
                "Graph-noise main-backbone scope must remain exactly llama3-8b-instruct"
            )
        kinds = _strings(block.get("kinds"), label="graph_noise.kinds")
        rates = [float(value) for value in block.get("rates", [])]
        if kinds != ["deletion", "injection"] or rates != [0.0, 0.1, 0.2, 0.3]:
            raise ValueError("Graph-noise must retain deletion/injection at 0/10/20/30%")
        retriever = str(self.config.require("retrieval.primary.name"))
        selection = str(block["selection"])
        for dataset in _strings(block.get("datasets"), label="graph_noise.datasets"):
            context = Context(dataset, selection, retriever, FIXED_NOISE_MODEL)
            self.ensure_formal_context(
                context,
                need_no_graph_cache=False,
                experiment_blocks=["graph_noise"],
            )
            noise_tasks: dict[str, str] = {}
            for kind in kinds:
                output_paths: list[OutputSpec] = []
                for rate in rates:
                    rate_slug = f"{int(round(rate * 100)):02d}pct"
                    root = (
                        self.paths.artifacts
                        / "noise"
                        / kind
                        / rate_slug
                        / context.model
                        / context.retriever
                        / context.dataset
                        / context.selection
                    )
                    output_paths.extend(
                        [
                            OutputSpec(str(root / "question_results.jsonl"), "run_graph_noise"),
                            OutputSpec(str(root / "predictions.jsonl"), "noise_predictions"),
                            OutputSpec(str(root / "graphs.jsonl"), "noise_graphs"),
                            OutputSpec(str(root / "usage.jsonl"), "noise_usage"),
                        ]
                    )
                graph_task = self.graph_tasks[
                    (dataset, selection, retriever, FIXED_EXTRACTOR_NAMESPACE)
                ]
                task_id = self.add(
                    _task(
                        task_id=_slug("e80_noise", kind, dataset),
                        phase="E",
                        dag_stage="graph_noise",
                        category=f"graph_noise_{kind}",
                        argv=[
                            self.python,
                            _script("run_noise.py"),
                            "--config",
                            str(self.paths.config),
                            "--dataset",
                            dataset,
                            "--selection",
                            selection,
                            "--retriever",
                            retriever,
                            "--model",
                            FIXED_NOISE_MODEL,
                            "--kind",
                            kind,
                            "--weights",
                            str(_weights(self.paths)),
                            "--artifact-root",
                            str(self.paths.artifacts),
                            "--output-root",
                            str(self.paths.artifacts / "noise"),
                            "--workers",
                            str(self.workers),
                        ],
                        outputs=output_paths,
                        dependencies=[graph_task],
                        required_inputs=[
                            InputSpec(
                                str(_prepared(self.paths, self.config, dataset, selection)),
                                "prepare_dataset",
                            ),
                            InputSpec(str(_ids(self.paths, dataset, selection))),
                            InputSpec(str(_retrieval(self.paths, context)), "retrieval_bm25"),
                            InputSpec(str(_graph(self.paths, context)), "extract_kg"),
                            InputSpec(str(_weights(self.paths)), "scorer_weights"),
                        ],
                        checkpoint_roots=[
                            str(
                                self.paths.artifacts
                                / "noise"
                                / kind
                                / f"{int(round(rate * 100)):02d}pct"
                                / context.model
                                / context.retriever
                                / context.dataset
                                / context.selection
                                / suffix
                            )
                            for rate in rates
                            for suffix in ("items", "usage/items")
                        ],
                        experiment_blocks=["graph_noise"],
                        context={
                            **asdict(context),
                            "kind": kind,
                            "rates": rates,
                            "backbone_scope": "frozen_main_backbone_only",
                        },
                    )
                )
                noise_tasks[kind] = task_id

            question_results: list[tuple[str, float, Path]] = []
            graph_paths: list[tuple[str, float, Path]] = []
            score_paths: list[tuple[str, float, Path]] = []
            reliability_paths: list[tuple[str, float, Path]] = []
            reporting_dependencies: list[str] = []
            for kind in kinds:
                for rate in rates:
                    rate_slug = f"{int(round(rate * 100)):02d}pct"
                    root = (
                        self.paths.artifacts
                        / "noise"
                        / kind
                        / rate_slug
                        / context.model
                        / context.retriever
                        / context.dataset
                        / context.selection
                    )
                    reliability_input_root = (
                        self.paths.runs
                        / "reliability_inputs"
                        / "noise"
                        / kind
                        / rate_slug
                        / context.model
                        / context.retriever
                        / context.dataset
                    )
                    prep_task = self.add(
                        _task(
                            task_id=_slug(
                                "e81_prepare_noise_reliability",
                                kind,
                                rate_slug,
                                dataset,
                            ),
                            phase="E",
                            dag_stage="noise_reliability_inputs",
                            category="noise_reliability_inputs",
                            argv=[
                                self.python,
                                _script("prepare_reliability_inputs.py"),
                                "--config",
                                str(self.paths.config),
                                "--selection-ids",
                                str(_ids(self.paths, dataset, selection)),
                                "--examples",
                                str(_prepared(self.paths, self.config, dataset, selection)),
                                "--graphs",
                                str(root / "graphs.jsonl"),
                                "--input",
                                str(root / "question_results.jsonl"),
                                "--retriever",
                                retriever,
                                "--input-kind",
                                "gcro_question_results",
                                "--output-root",
                                str(reliability_input_root),
                            ],
                            outputs=[
                                OutputSpec(
                                    str(reliability_input_root / "all.jsonl"),
                                    "prepare_reliability_inputs",
                                ),
                                OutputSpec(
                                    str(reliability_input_root / "non_fallback.jsonl"),
                                    "prepare_reliability_inputs",
                                ),
                                OutputSpec(
                                    str(reliability_input_root / "fallback.jsonl"),
                                    "prepare_reliability_inputs",
                                ),
                            ],
                            dependencies=[noise_tasks[kind]],
                            required_inputs=[
                                InputSpec(str(_ids(self.paths, dataset, selection))),
                                InputSpec(
                                    str(_prepared(self.paths, self.config, dataset, selection)),
                                    "prepare_dataset",
                                ),
                                InputSpec(str(root / "graphs.jsonl"), "noise_graphs"),
                                InputSpec(
                                    str(root / "question_results.jsonl"),
                                    "run_graph_noise",
                                ),
                            ],
                            experiment_blocks=["graph_noise"],
                            context={
                                **asdict(context),
                                "kind": kind,
                                "rate": rate,
                            },
                        )
                    )
                    response = (
                        self.paths.runs
                        / "reliability"
                        / "noise"
                        / kind
                        / rate_slug
                        / context.model
                        / context.retriever
                        / f"{dataset}.responses.jsonl"
                    )
                    sentence = response.with_name(f"{dataset}.sentences.jsonl")
                    verifier = self._add_minicheck(
                        task_suffix=_slug("noise", kind, rate_slug, dataset),
                        context=context,
                        predictions=reliability_input_root / "all.jsonl",
                        report_point="gcro_final_all",
                        answer_source="final",
                        response_output=response,
                        sentence_output=sentence,
                        checkpoint=(
                            self.paths.runs
                            / "checkpoints"
                            / "reliability"
                            / "noise"
                            / kind
                            / rate_slug
                            / context.model
                            / dataset
                        ),
                        dependency=prep_task,
                        run_mode="graph_noise",
                        experiment_blocks=["graph_noise"],
                    )
                    qa_output = (
                        self.paths.results
                        / "noise"
                        / kind
                        / rate_slug
                        / context.model
                        / context.retriever
                        / f"{dataset}.qa.json"
                    )
                    qa_scores = qa_output.with_name(f"{dataset}.scores.jsonl")
                    qa_task = self.add(
                        _task(
                            task_id=_slug("f80_noise_qa", kind, rate_slug, dataset),
                            phase="F",
                            dag_stage="noise_qa_evaluation",
                            category="noise_qa_evaluation",
                            argv=[
                                self.python,
                                _script("evaluate_predictions.py"),
                                "--examples",
                                str(_prepared(self.paths, self.config, dataset, selection)),
                                "--predictions",
                                str(root / "predictions.jsonl"),
                                "--selection-ids",
                                str(_ids(self.paths, dataset, selection)),
                                "--output",
                                str(qa_output),
                                "--scores-output",
                                str(qa_scores),
                            ],
                            outputs=[
                                OutputSpec(str(qa_output), "evaluate_predictions"),
                                OutputSpec(
                                    str(qa_scores),
                                    "evaluate_predictions_question_scores",
                                ),
                            ],
                            dependencies=[noise_tasks[kind]],
                            required_inputs=[
                                InputSpec(
                                    str(_prepared(self.paths, self.config, dataset, selection)),
                                    "prepare_dataset",
                                ),
                                InputSpec(str(_ids(self.paths, dataset, selection))),
                                InputSpec(str(root / "predictions.jsonl"), "noise_predictions"),
                            ],
                            experiment_blocks=["graph_noise"],
                            context={
                                **asdict(context),
                                "kind": kind,
                                "rate": rate,
                            },
                        )
                    )
                    question_results.append((kind, rate, root / "question_results.jsonl"))
                    graph_paths.append((kind, rate, root / "graphs.jsonl"))
                    score_paths.append((kind, rate, qa_scores))
                    reliability_paths.append((kind, rate, response))
                    reporting_dependencies.extend([verifier, qa_task])

            tidy = (
                self.paths.results / "noise" / f"{dataset}.{context.model}.{retriever}.tidy.jsonl"
            )
            tidy_argv = [
                self.python,
                _script("build_noise_tidy.py"),
                "--config",
                str(self.paths.config),
                "--matrix-config",
                str(self.paths.matrix),
                "--selection-ids",
                str(_ids(self.paths, dataset, selection)),
                "--examples",
                str(_prepared(self.paths, self.config, dataset, selection)),
            ]
            for kind, rate, path in question_results:
                tidy_argv.extend(["--question-results", f"{kind}:{rate}={path}"])
            for kind, rate, path in graph_paths:
                tidy_argv.extend(["--graphs", f"{kind}:{rate}={path}"])
            for kind, rate, path in score_paths:
                tidy_argv.extend(["--qa-scores", f"{kind}:{rate}={path}"])
            for kind, rate, path in reliability_paths:
                tidy_argv.extend(["--reliability-responses", f"{kind}:{rate}={path}"])
            tidy_argv.extend(["--output", str(tidy)])
            tidy_task = self.add(
                _task(
                    task_id=_slug("f81_noise_tidy", dataset),
                    phase="F",
                    dag_stage="noise_reporting",
                    category="noise_reporting",
                    argv=tidy_argv,
                    outputs=[OutputSpec(str(tidy), "build_noise_tidy")],
                    dependencies=list(dict.fromkeys(reporting_dependencies)),
                    required_inputs=[
                        InputSpec(str(_ids(self.paths, dataset, selection))),
                        InputSpec(
                            str(_prepared(self.paths, self.config, dataset, selection)),
                            "prepare_dataset",
                        ),
                        *[
                            InputSpec(str(path), "run_graph_noise")
                            for _, _, path in question_results
                        ],
                        *[InputSpec(str(path), "noise_graphs") for _, _, path in graph_paths],
                        *[
                            InputSpec(str(path), "evaluate_predictions_question_scores")
                            for _, _, path in score_paths
                        ],
                        *[
                            InputSpec(str(path), "run_reliability_response_level")
                            for _, _, path in reliability_paths
                        ],
                    ],
                    experiment_blocks=["graph_noise"],
                    context={
                        **asdict(context),
                        "kinds": kinds,
                        "rates": rates,
                        "backbone_scope": "frozen_main_backbone_only",
                    },
                )
            )
            figure = self.paths.figures / "noise" / f"{dataset}.png"
            self.add(
                _task(
                    task_id=_slug("f82_plot_noise", dataset),
                    phase="F",
                    dag_stage=None,
                    category="plot_noise",
                    argv=[
                        self.python,
                        _script("plot_tidy_results.py"),
                        "noise",
                        "--input",
                        str(tidy),
                        "--output",
                        str(figure),
                    ],
                    outputs=[
                        OutputSpec(str(figure)),
                        OutputSpec(str(figure.with_suffix(".pdf"))),
                    ],
                    dependencies=[tidy_task],
                    required_inputs=[InputSpec(str(tidy), "build_noise_tidy")],
                    experiment_blocks=["graph_noise"],
                    context={"dataset": dataset, "model": context.model},
                )
            )

    def add_ablations(self) -> None:
        block = _block(self.matrix, "ablations")
        variants = _strings(block.get("variants"), label="ablations.variants")
        expected = [
            "full",
            "no_hard_filter",
            "no_path_information",
            "no_graph_scoring",
            "no_candidate_aggregation",
        ]
        if variants != expected:
            raise ValueError(f"Frozen ablation set changed: {variants}")
        datasets = _strings(block.get("datasets"), label="ablations.datasets")
        models = _strings(block.get("backbones"), label="ablations.backbones")
        merged_artifacts: dict[tuple[str, str], tuple[Path, str]] = {}
        for dataset in datasets:
            for model in models:
                context = Context(
                    dataset,
                    str(block["selection"]),
                    str(block["retriever"]),
                    model,
                )
                self.ensure_formal_context(
                    context,
                    need_no_graph_cache=False,
                    experiment_blocks=["ablations"],
                )
                no_path_candidate_task = self.ensure_candidates(
                    context,
                    "graph_no_path",
                    experiment_blocks=["ablations"],
                )
                no_path_regen_task = self.ensure_regeneration(
                    context,
                    candidate_mode="graph_no_path",
                    policy_mode="no_path_information",
                    experiment_blocks=["ablations"],
                )
                output_root = self.paths.artifacts / "ablations"
                argv = [
                    self.python,
                    _script("run_ablation.py"),
                    "--config",
                    str(self.paths.config),
                    "--dataset",
                    dataset,
                    "--selection",
                    context.selection,
                    "--retriever",
                    context.retriever,
                    "--model",
                    model,
                    "--weights",
                    str(_weights(self.paths)),
                    "--regeneration-root",
                    str(self.paths.artifacts / "candidates" / "restricted"),
                    "--artifact-root",
                    str(self.paths.artifacts),
                    "--output-root",
                    str(output_root),
                ]
                for variant in variants:
                    argv.extend(["--variant", variant])
                outputs: list[OutputSpec] = []
                for variant in variants:
                    root = (
                        output_root
                        / variant
                        / model
                        / context.retriever
                        / dataset
                        / context.selection
                    )
                    outputs.extend(
                        [
                            OutputSpec(str(root / "question_results.jsonl"), "run_ablation"),
                            OutputSpec(str(root / "predictions.jsonl"), "ablation_predictions"),
                            OutputSpec(str(root / "usage.jsonl"), "ablation_usage"),
                        ]
                    )
                ablation_task = self.add(
                    _task(
                        task_id=_slug("e90_ablation", model, dataset),
                        phase="E",
                        dag_stage="ablations",
                        category="ablation_run",
                        argv=argv,
                        outputs=outputs,
                        dependencies=[
                            self.ensure_candidates(
                                context,
                                "graph",
                                experiment_blocks=["ablations"],
                            ),
                            self.ensure_regeneration(
                                context,
                                experiment_blocks=["ablations"],
                            ),
                            no_path_candidate_task,
                            no_path_regen_task,
                        ],
                        required_inputs=[
                            InputSpec(
                                str(_prepared(self.paths, self.config, dataset, context.selection)),
                                "prepare_dataset",
                            ),
                            InputSpec(str(_ids(self.paths, dataset, context.selection))),
                            InputSpec(str(_retrieval(self.paths, context)), "retrieval_bm25"),
                            InputSpec(str(_graph(self.paths, context)), "extract_kg"),
                            InputSpec(str(_candidate(self.paths, context)), "generate_candidates"),
                            InputSpec(
                                str(_candidate(self.paths, context, "graph_no_path")),
                                "generate_candidates",
                            ),
                            InputSpec(
                                str(_regeneration(self.paths, context)),
                                "generate_restricted_regeneration_candidates",
                            ),
                            InputSpec(
                                str(
                                    _regeneration(
                                        self.paths,
                                        context,
                                        candidate_mode="graph_no_path",
                                        policy_mode="no_path_information",
                                    )
                                ),
                                "generate_restricted_regeneration_candidates",
                            ),
                            InputSpec(str(_weights(self.paths)), "scorer_weights"),
                        ],
                        checkpoint_roots=[
                            str(
                                output_root
                                / variant
                                / model
                                / context.retriever
                                / dataset
                                / context.selection
                                / suffix
                            )
                            for variant in variants
                            for suffix in ("items", "usage/items")
                        ],
                        experiment_blocks=["ablations"],
                        context={**asdict(context), "variants": variants},
                    )
                )
                score_tasks: list[str] = []
                score_paths: list[Path] = []
                for variant in variants:
                    root = (
                        output_root
                        / variant
                        / model
                        / context.retriever
                        / dataset
                        / context.selection
                    )
                    result = (
                        self.paths.results
                        / "ablations"
                        / model
                        / context.retriever
                        / dataset
                        / f"{variant}.json"
                    )
                    scores = result.with_name(f"{variant}.scores.jsonl")
                    task_id = self.add(
                        _task(
                            task_id=_slug("f83_ablation_qa", variant, model, dataset),
                            phase="F",
                            dag_stage="qa_evaluation",
                            category="ablation_qa_evaluation",
                            argv=[
                                self.python,
                                _script("evaluate_predictions.py"),
                                "--examples",
                                str(_prepared(self.paths, self.config, dataset, context.selection)),
                                "--predictions",
                                str(root / "predictions.jsonl"),
                                "--selection-ids",
                                str(_ids(self.paths, dataset, context.selection)),
                                "--output",
                                str(result),
                                "--scores-output",
                                str(scores),
                            ],
                            outputs=[
                                OutputSpec(str(result), "evaluate_predictions"),
                                OutputSpec(
                                    str(scores),
                                    "evaluate_predictions_question_scores",
                                ),
                            ],
                            dependencies=[ablation_task],
                            required_inputs=[
                                InputSpec(
                                    str(
                                        _prepared(
                                            self.paths, self.config, dataset, context.selection
                                        )
                                    ),
                                    "prepare_dataset",
                                ),
                                InputSpec(str(_ids(self.paths, dataset, context.selection))),
                                InputSpec(str(root / "predictions.jsonl"), "ablation_predictions"),
                            ],
                            experiment_blocks=["ablations"],
                            context={**asdict(context), "variant": variant},
                        )
                    )
                    score_tasks.append(task_id)
                    score_paths.append(scores)
                    self._add_table(
                        name=_slug("ablation", model, dataset, variant),
                        kind="qa",
                        source=result,
                        dependency=task_id,
                        experiment_blocks=["ablations"],
                    )
                merged = (
                    self.paths.results
                    / "ablations"
                    / model
                    / context.retriever
                    / dataset
                    / "all_variant_scores.jsonl"
                )
                merge_argv = [self.python, _script("merge_jsonl_artifacts.py")]
                for path in score_paths:
                    merge_argv.extend(["--input", str(path)])
                merge_argv.extend(
                    [
                        "--identity-fields",
                        "dataset,method,model_id,retriever,replicate_id,question_id",
                        "--stage",
                        "merge_qa_question_scores",
                        "--output",
                        str(merged),
                    ]
                )
                merge_task = self.add(
                    _task(
                        task_id=_slug("f84_merge_ablation", model, dataset),
                        phase="F",
                        dag_stage="qa_evaluation",
                        category="merge_ablation_scores",
                        argv=merge_argv,
                        outputs=[OutputSpec(str(merged), "merge_qa_question_scores")],
                        dependencies=score_tasks,
                        required_inputs=[
                            InputSpec(str(path), "evaluate_predictions_question_scores")
                            for path in score_paths
                        ],
                        experiment_blocks=["ablations"],
                        context=asdict(context),
                    )
                )
                merged_artifacts[(dataset, model)] = (merged, merge_task)

        expected_contexts = [(dataset, model) for dataset in datasets for model in models]
        if set(merged_artifacts) != set(expected_contexts):
            raise RuntimeError("Ablation grid validation lacks a complete merged-score grid")
        output = self.paths.results / "ablations" / "full_vs_ablation.paired.json"
        argv = [
            self.python,
            _script("validate_ablation_grid.py"),
            "--config",
            str(self.paths.config),
            "--matrix-config",
            str(self.paths.matrix),
        ]
        dependencies: list[str] = []
        required_inputs: list[InputSpec] = []
        for dataset, model in expected_contexts:
            scores, dependency = merged_artifacts[(dataset, model)]
            argv.extend(["--scores", str(scores)])
            dependencies.append(dependency)
            required_inputs.append(InputSpec(str(scores), "merge_qa_question_scores"))
        for dataset in datasets:
            selection_ids = _ids(self.paths, dataset, str(block["selection"]))
            argv.extend(["--selection-ids", str(selection_ids)])
            required_inputs.append(InputSpec(str(selection_ids)))
        argv.extend(["--output", str(output)])
        self.add(
            _task(
                task_id="f85_validate_ablation_grid",
                phase="F",
                dag_stage="ablation_grid_validation",
                category="ablation_grid_validation",
                argv=argv,
                outputs=[OutputSpec(str(output), "validate_ablation_grid")],
                dependencies=dependencies,
                required_inputs=required_inputs,
                experiment_blocks=["ablations"],
                context={
                    "datasets": datasets,
                    "models": models,
                    "selection": str(block["selection"]),
                    "retriever": str(block["retriever"]),
                    "variants": variants,
                    "paired_unit": "question_id",
                },
            )
        )

    def add_router_audit(self) -> None:
        block = _block(self.matrix, "router_validation")
        datasets = _strings(block.get("datasets"), label="router_validation.datasets")
        selection = str(block["selection"])
        packet = self.paths.audits / "router" / "router.packet.jsonl"
        key = self.paths.audits / "private" / "router" / "router.key.jsonl"
        argv = [self.python, _script("export_router_audit.py")]
        required: list[InputSpec] = []
        for dataset in datasets:
            examples = _prepared(self.paths, self.config, dataset, selection)
            argv.extend(["--examples", str(examples)])
            required.append(InputSpec(str(examples), "prepare_dataset"))
        argv.extend(["--packet", str(packet), "--key", str(key)])
        export_task = self.add(
            _task(
                task_id="f01_export_router_blind_packet",
                phase="F",
                dag_stage="router_audit",
                category="router_blind_packet",
                argv=argv,
                outputs=[
                    OutputSpec(str(packet), "export_router_audit_packet"),
                    OutputSpec(str(key), "export_router_audit_key"),
                ],
                required_inputs=required,
                experiment_blocks=["router_validation"],
                context={
                    "datasets": datasets,
                    "selection": selection,
                    "human_labels_created": False,
                },
                private_outputs=[str(key)],
            )
        )
        annotation = self.annotations.get("router")
        output = self.paths.results / "router" / "validation.json"
        blockers = (
            []
            if annotation
            else [
                "complete the blinded router packet independently",
                "resume with --router-annotations PATH",
            ]
        )
        self.add(
            _task(
                task_id="f02_evaluate_router_human_labels",
                phase="F",
                dag_stage="router_evaluation",
                category="router_human_evaluation",
                argv=(
                    [
                        self.python,
                        _script("evaluate_router.py"),
                        *[
                            value
                            for dataset in datasets
                            for value in (
                                "--examples",
                                str(_prepared(self.paths, self.config, dataset, selection)),
                            )
                        ],
                        "--packet",
                        str(packet),
                        "--key",
                        str(key),
                        "--annotations",
                        str(annotation),
                        "--output",
                        str(output),
                    ]
                    if annotation
                    else []
                ),
                outputs=[OutputSpec(str(output), "evaluate_router")],
                dependencies=[export_task],
                required_inputs=[
                    *required,
                    InputSpec(str(packet), "export_router_audit_packet"),
                    InputSpec(str(key), "export_router_audit_key"),
                    *([InputSpec(str(annotation))] if annotation else []),
                ],
                execution_policy="automatic" if annotation else "human_blocked",
                blockers=blockers,
                experiment_blocks=["router_validation"],
                context={
                    "datasets": datasets,
                    "selection": selection,
                    "human_labels_required": True,
                },
            )
        )

    def add_kg_quality(self) -> None:
        block = _block(self.matrix, "kg_quality")
        datasets = _strings(block.get("datasets"), label="kg_quality.datasets")
        if datasets != ["2wikimultihopqa"]:
            raise ValueError("KG quality must remain the frozen 2WikiMultihopQA analysis")
        dataset = datasets[0]
        selection = str(block["selection"])
        context = Context(
            dataset,
            selection,
            str(self.config.require("retrieval.primary.name")),
            FIXED_NOISE_MODEL,
        )
        graph_task = self.ensure_graph(context, experiment_blocks=["kg_quality"])
        packet = self.paths.audits / "kg" / "triples.packet.jsonl"
        key = self.paths.audits / "private" / "kg" / "triples.key.jsonl"
        audit_size = int(block["manual_triples"])
        export_task = self.add(
            _task(
                task_id="f03_export_kg_blind_packet",
                phase="F",
                dag_stage="triple_audit",
                category="kg_blind_packet",
                argv=[
                    self.python,
                    _script("export_triple_audit.py"),
                    "--graphs",
                    str(_graph(self.paths, context)),
                    "--retrieval",
                    str(_retrieval(self.paths, context)),
                    "--selection-ids",
                    str(_ids(self.paths, dataset, selection)),
                    "--packet",
                    str(packet),
                    "--key",
                    str(key),
                    "--dataset",
                    dataset,
                    "--config",
                    str(self.paths.config),
                    "--matrix-config",
                    str(self.paths.matrix),
                    "--size",
                    str(audit_size),
                    "--seed",
                    str(self.config.require("seed")),
                ],
                outputs=[
                    OutputSpec(str(packet), "export_triple_audit_packet"),
                    OutputSpec(str(key), "export_triple_audit_key"),
                ],
                dependencies=[graph_task],
                required_inputs=[
                    InputSpec(str(_graph(self.paths, context)), "extract_kg"),
                    InputSpec(str(_retrieval(self.paths, context)), "retrieval_bm25"),
                    InputSpec(str(_ids(self.paths, dataset, selection))),
                ],
                experiment_blocks=["kg_quality"],
                context={
                    "dataset": dataset,
                    "selection": selection,
                    "audit_size": audit_size,
                    "human_labels_created": False,
                },
                private_outputs=[str(key)],
            )
        )
        auto_output = self.paths.results / "kg_quality" / dataset / "automatic.json"
        auto_task = self.add(
            _task(
                task_id="f04_evaluate_kg_automatic",
                phase="F",
                dag_stage="kg_quality",
                category="kg_quality_automatic",
                argv=[
                    self.python,
                    _script("evaluate_kg_quality.py"),
                    "--examples",
                    str(_prepared(self.paths, self.config, dataset, selection)),
                    "--graphs",
                    str(_graph(self.paths, context)),
                    "--audit-key",
                    str(key),
                    "--selection-ids",
                    str(_ids(self.paths, dataset, selection)),
                    "--dataset",
                    dataset,
                    "--config",
                    str(self.paths.config),
                    "--matrix-config",
                    str(self.paths.matrix),
                    "--expected-audit-size",
                    str(audit_size),
                    "--output",
                    str(auto_output),
                ],
                outputs=[OutputSpec(str(auto_output), "evaluate_kg_quality_automatic")],
                dependencies=[export_task],
                required_inputs=[
                    InputSpec(
                        str(_prepared(self.paths, self.config, dataset, selection)),
                        "prepare_dataset",
                    ),
                    InputSpec(str(_graph(self.paths, context)), "extract_kg"),
                    InputSpec(str(key), "export_triple_audit_key"),
                    InputSpec(str(_ids(self.paths, dataset, selection))),
                ],
                experiment_blocks=["kg_quality"],
                context={"dataset": dataset, "automatic_precision_reported": False},
            )
        )
        self._add_table(
            name="kg_quality_automatic",
            kind="kg_quality",
            source=auto_output,
            dependency=auto_task,
            experiment_blocks=["kg_quality"],
        )
        annotation = self.annotations.get("kg")
        human_output = self.paths.results / "kg_quality" / dataset / "with_human_precision.json"
        blockers = (
            []
            if annotation
            else [
                "two annotators must label the 500-triple blind packet and adjudicate "
                "disagreements",
                "resume with --kg-annotations PATH",
            ]
        )
        human_task = self.add(
            _task(
                task_id="f05_evaluate_kg_human_labels",
                phase="F",
                dag_stage="kg_human_evaluation",
                category="kg_quality_human_evaluation",
                argv=(
                    [
                        self.python,
                        _script("evaluate_kg_quality.py"),
                        "--examples",
                        str(_prepared(self.paths, self.config, dataset, selection)),
                        "--graphs",
                        str(_graph(self.paths, context)),
                        "--audit-key",
                        str(key),
                        "--annotations",
                        str(annotation),
                        "--selection-ids",
                        str(_ids(self.paths, dataset, selection)),
                        "--dataset",
                        dataset,
                        "--config",
                        str(self.paths.config),
                        "--matrix-config",
                        str(self.paths.matrix),
                        "--expected-audit-size",
                        str(audit_size),
                        "--output",
                        str(human_output),
                    ]
                    if annotation
                    else []
                ),
                outputs=[OutputSpec(str(human_output), "evaluate_kg_human_precision")],
                dependencies=[export_task, auto_task],
                required_inputs=[
                    InputSpec(
                        str(_prepared(self.paths, self.config, dataset, selection)),
                        "prepare_dataset",
                    ),
                    InputSpec(str(_graph(self.paths, context)), "extract_kg"),
                    InputSpec(str(key), "export_triple_audit_key"),
                    InputSpec(str(_ids(self.paths, dataset, selection))),
                    *([InputSpec(str(annotation))] if annotation else []),
                ],
                execution_policy="automatic" if annotation else "human_blocked",
                blockers=blockers,
                experiment_blocks=["kg_quality"],
                context={"dataset": dataset, "human_labels_required": True},
            )
        )
        self._add_table(
            name="kg_quality_human",
            kind="kg_quality",
            source=human_output,
            dependency=human_task,
            experiment_blocks=["kg_quality"],
            execution_policy="automatic" if annotation else "human_blocked",
            blockers=blockers,
        )

    def add_gate3_diagnostic(self, gate_inputs: Sequence[InputSpec]) -> None:
        block = _block(self.matrix, "gate3_large_backbone")
        diagnostic = block.get("conditional_diagnostic")
        if not isinstance(diagnostic, Mapping):
            raise ValueError("Gate 3 lacks its frozen conditional diagnostic")
        selection = str(diagnostic.get("selection", ""))
        extractor = str(diagnostic.get("extractor", ""))
        if selection != "self_extraction_diagnostic" or extractor != "qwen2.5-32b-instruct":
            raise ValueError("Gate-3 self-extraction diagnostic configuration changed")
        override = PROJECT_ROOT / "configs" / "self_extraction_32b.override.yaml"
        if not override.is_file():
            raise FileNotFoundError(override)
        diagnostic_config = ExperimentConfig.from_files(self.paths.config, override)
        if (
            diagnostic_config.require("kg.extractor_model") != extractor
            or diagnostic_config.require("kg.cache_namespace") != DIAGNOSTIC_NAMESPACE
        ):
            raise ValueError("Gate-3 override is not the frozen 32B self-extraction setup")
        methods = _strings(block.get("methods"), label="gate3_large_backbone.methods")
        ordinary = [method for method in methods if method != "gcro"]
        for dataset in _strings(block.get("datasets"), label="gate3_large_backbone.datasets"):
            initial_gate_path = next(
                spec.resolved
                for spec in gate_inputs
                if spec.resolved.name == f"decision_small_reference_{SMALL_REFERENCE_MODEL}.json"
                and spec.resolved.parent.name == dataset
            )
            effective_gate_path = (
                self.gate3_expansion_decision.resolved
                if self.gate3_expansion_decision is not None
                else initial_gate_path
            )
            condition = {
                "kind": "gate_status",
                "path": str(effective_gate_path),
                "status": "diagnose",
            }
            context = Context(
                dataset,
                selection,
                str(block["retriever"]),
                extractor,
            )
            self.ensure_retrieval(context)
            self.ensure_graph(
                context,
                namespace=DIAGNOSTIC_NAMESPACE,
                config_override=override,
                condition=condition,
                experiment_blocks=["gate3_large_backbone"],
            )
            self.ensure_candidates(
                context,
                "graph",
                namespace=DIAGNOSTIC_NAMESPACE,
                config_override=override,
                condition=condition,
                experiment_blocks=["gate3_large_backbone"],
            )
            self.ensure_regeneration(
                context,
                namespace=DIAGNOSTIC_NAMESPACE,
                config_override=override,
                condition=condition,
                experiment_blocks=["gate3_large_backbone"],
            )
            gcro_task = self.ensure_gcro(
                context,
                config_override=override,
                condition=condition,
                experiment_blocks=["gate3_large_backbone"],
            )
            baseline_task, baseline_results, _, _ = self.ensure_baseline(
                "gate3_self_extraction_diagnostic",
                context,
                ordinary,
                purpose="conditional",
                condition=condition,
                experiment_blocks=["gate3_large_backbone"],
            )
            control_qa_task, _, control_scores = self.add_qa_evaluation(
                "gate3_self_extraction_diagnostic",
                context,
                "controlled_baselines",
                baseline_results,
                "run_baselines",
                baseline_task,
                condition=condition,
                experiment_blocks=["gate3_large_backbone"],
            )
            self_qa_task, _, self_scores = self.add_qa_evaluation(
                "gate3_self_extraction_diagnostic",
                context,
                "gcro_self_extracted",
                _gcro_root(self.paths, context) / "predictions.jsonl",
                "gcro_predictions",
                gcro_task,
                condition=condition,
                experiment_blocks=["gate3_large_backbone"],
            )
            fixed_selection = str(block["selection"])
            fixed_context = Context(
                dataset,
                fixed_selection,
                str(block["retriever"]),
                extractor,
            )
            fixed_scores = (
                self.paths.results
                / "gates"
                / "gate3_large"
                / extractor
                / fixed_context.retriever
                / dataset
                / fixed_selection
                / "question_scores.jsonl"
            )
            fixed_predictions = (
                self.paths.runs
                / "campaign"
                / "gates"
                / "gate3_large"
                / extractor
                / fixed_context.retriever
                / dataset
                / fixed_selection
                / "baseline_results.jsonl"
            )
            fixed_graphs = _graph(self.paths, fixed_context)
            self_root = _gcro_root(self.paths, context)
            self_predictions = self_root / "predictions.jsonl"
            self_question_results = self_root / "question_results.jsonl"
            self_graphs = _graph(
                self.paths,
                context,
                namespace=DIAGNOSTIC_NAMESPACE,
            )
            report = (
                self.paths.results
                / "diagnostics"
                / "gate3_self_extraction"
                / dataset
                / "paired_effects.json"
            )
            question_effects = report.with_name("paired_effects.question_effects.jsonl")
            evaluation_task = self.add(
                _task(
                    task_id=_slug("f88_gate3_self_extraction_effect", dataset),
                    phase="F",
                    dag_stage="self_extraction_diagnostic_evaluation",
                    category="gate3_self_extraction_effect_evaluation",
                    argv=[
                        self.python,
                        _script("evaluate_self_extraction_diagnostic.py"),
                        "--gate-decision",
                        str(effective_gate_path),
                        *(
                            [
                                "--initial-gate-decision",
                                str(initial_gate_path),
                                "--expansion-selection-ids",
                                str(_ids(self.paths, dataset, "tune")),
                            ]
                            if self.gate3_expansion_decision is not None
                            else []
                        ),
                        "--fixed-selection-ids",
                        str(_ids(self.paths, dataset, fixed_selection)),
                        "--self-selection-ids",
                        str(_ids(self.paths, dataset, selection)),
                        "--fixed-scores",
                        str(fixed_scores),
                        "--fixed-prediction-source",
                        str(fixed_predictions),
                        "--fixed-graphs",
                        str(fixed_graphs),
                        "--self-scores",
                        str(self_scores),
                        "--self-prediction-source",
                        str(self_predictions),
                        "--self-question-results",
                        str(self_question_results),
                        "--self-graphs",
                        str(self_graphs),
                        "--fixed-control-scores",
                        str(fixed_scores),
                        "--fixed-control-prediction-source",
                        str(fixed_predictions),
                        "--self-control-scores",
                        str(control_scores),
                        "--self-control-prediction-source",
                        str(baseline_results),
                        "--config",
                        str(self.paths.config),
                        "--matrix-config",
                        str(self.paths.matrix),
                        "--diagnostic-config-override",
                        str(override),
                        "--output",
                        str(report),
                        "--question-effects-output",
                        str(question_effects),
                    ],
                    outputs=[
                        OutputSpec(str(report), "evaluate_self_extraction_diagnostic"),
                        OutputSpec(
                            str(question_effects),
                            "evaluate_self_extraction_diagnostic_question_effects",
                        ),
                    ],
                    dependencies=[control_qa_task, self_qa_task],
                    required_inputs=[
                        InputSpec(str(effective_gate_path), "evaluate_gate_decision"),
                        *(
                            [
                                InputSpec(
                                    str(initial_gate_path),
                                    "evaluate_gate_decision",
                                ),
                                InputSpec(str(_ids(self.paths, dataset, "tune"))),
                            ]
                            if self.gate3_expansion_decision is not None
                            else []
                        ),
                        InputSpec(str(_ids(self.paths, dataset, fixed_selection))),
                        InputSpec(str(_ids(self.paths, dataset, selection))),
                        InputSpec(str(fixed_scores), "evaluate_predictions_question_scores"),
                        InputSpec(str(fixed_predictions), "run_baselines"),
                        InputSpec(str(fixed_graphs), "extract_kg"),
                        InputSpec(str(self_scores), "evaluate_predictions_question_scores"),
                        InputSpec(str(self_predictions), "gcro_predictions"),
                        InputSpec(str(self_question_results), "run_gcro"),
                        InputSpec(str(self_graphs), "extract_kg"),
                        InputSpec(str(control_scores), "evaluate_predictions_question_scores"),
                        InputSpec(str(baseline_results), "run_baselines"),
                        InputSpec(str(self.paths.config)),
                        InputSpec(str(self.paths.matrix)),
                        InputSpec(str(override)),
                    ],
                    condition=condition,
                    experiment_blocks=["gate3_large_backbone"],
                    context={
                        **asdict(context),
                        "fixed_selection": fixed_selection,
                        "fixed_extractor": str(self.config.require("kg.extractor_model")),
                        "self_extractor": extractor,
                        "dual_no_graph_controls": True,
                        "gate_trigger_selection": (
                            "gate_expanded"
                            if self.gate3_expansion_decision is not None
                            else fixed_selection
                        ),
                        "diagnostic_question_scope": "frozen_gate_hotpotqa_300",
                    },
                )
            )
            _ = evaluation_task
        self.coverage["gate3_conditional_diagnostic"] = {
            "selection": selection,
            "extractor": extractor,
            "trigger": "effective-final gate3 decision.status == diagnose",
            "effective_decision": (
                "dev1000_expansion" if self.gate3_expansion_decision is not None else "initial_300"
            ),
            "diagnostic_question_scope": "frozen_gate_hotpotqa_300",
            "config_override": str(override),
            "methods": methods,
            "no_untriggered_model_calls": True,
        }

    def build(self, gate_inputs: Sequence[InputSpec]) -> list[CampaignTask]:
        # Machine-only audit exporters may run after the gates and never create labels.
        self.add_router_audit()

        self.add_family(
            "primary_qa",
            statistics_family="primary",
        )
        self.add_family(
            "prompt_baselines",
            statistics_family="prompt_baselines",
            build_prompt_diversity=True,
        )
        self.add_family(
            "stronger_backbone",
            statistics_family="stronger_backbone",
        )
        self.coverage["matrix_blocks"].setdefault("gate3_large_backbone", []).append(
            "external_gate3_decisions_and_stronger_backbone_artifacts"
        )
        optional = _block(self.matrix, "stronger_backbone_full_optional")
        if optional.get("run_only_if_resources_allow") is not True:
            raise ValueError("The optional full-32B resource guard changed")
        self.add_family(
            "stronger_backbone_full_optional",
            statistics_family="stronger_backbone_full_optional",
        )
        self.coverage["optional_full_32b"] = {
            "included": True,
            "resource_authorization": "user explicitly authorized all available deployed models",
        }
        self.add_family(
            "retrieval_robustness",
            statistics_family="retrieval_robustness",
        )

        self.add_constraints()
        self.add_ablations()
        self.add_kg_quality()
        self.add_noise()
        self.add_reliability()
        self.add_scorer_and_e2()
        self.add_gate3_diagnostic(gate_inputs)

        self.coverage["matrix_blocks"].setdefault("gate1_constraint_validity", []).append(
            "external_validated_gate1_decision"
        )
        self.coverage["matrix_blocks"].setdefault("gate2_graph_contribution", []).append(
            "external_validated_gate2_decision"
        )
        self._validate_coverage()
        return self.tasks

    def _validate_coverage(self) -> None:
        required = {
            name
            for name, raw in self.matrix.items()
            if isinstance(raw, Mapping) and str(raw.get("priority", "")) in {"P0", "P1"}
        }
        covered = set(self.coverage["matrix_blocks"])
        missing = sorted(required - covered)
        if missing:
            raise RuntimeError(f"Formal full-campaign coverage is incomplete: {missing}")
        dual_metric_families = {
            "primary_qa",
            "prompt_baselines",
            "stronger_backbone",
            "stronger_backbone_full_optional",
            "retrieval_robustness",
        }
        metric_coverage = self.coverage.get("paired_statistics_metrics")
        if not isinstance(metric_coverage, Mapping) or {
            family: metric_coverage.get(family) for family in sorted(dual_metric_families)
        } != {family: ["exact_match", "token_f1"] for family in sorted(dual_metric_families)}:
            raise RuntimeError(
                "Every formal QA family must publish paired-bootstrap/Holm results for "
                "exact_match and token_f1"
            )
        ids = [task.task_id for task in self.tasks]
        if len(ids) != len(set(ids)):
            raise RuntimeError("Full-campaign task IDs are not unique")


def _campaign_paths(
    *,
    config_path: Path,
    matrix_path: Path,
    dag_path: Path,
    python: Path,
    minicheck_python: Path,
    minicheck_cache: Path,
    official_config: Path,
) -> CampaignPaths:
    return CampaignPaths(
        root=CAMPAIGN_ROOT.resolve(),
        artifacts=(CAMPAIGN_ROOT / "artifacts").resolve(),
        runs=(CAMPAIGN_ROOT / "runs").resolve(),
        results=(CAMPAIGN_ROOT / "results").resolve(),
        audits=(CAMPAIGN_ROOT / "audits").resolve(),
        evidence=(CAMPAIGN_ROOT / "evidence").resolve(),
        logs=(CAMPAIGN_ROOT / "logs" / "campaign").resolve(),
        ledger=(CAMPAIGN_ROOT / "evidence" / "execution_receipts.jsonl").resolve(),
        environment=(CAMPAIGN_ROOT / "environment").resolve(),
        tables=(CAMPAIGN_ROOT / "results" / "tables").resolve(),
        figures=(CAMPAIGN_ROOT / "results" / "figures").resolve(),
        project=PROJECT_ROOT.resolve(),
        config=config_path.expanduser().resolve(),
        matrix=matrix_path.expanduser().resolve(),
        dag=dag_path.expanduser().resolve(),
        # Preserve virtual-environment launcher symlinks.  Resolving them can
        # silently switch ``sys.prefix`` to the base conda environment and
        # drop the campaign's pinned dependencies.
        python=python.expanduser().absolute(),
        minicheck_python=minicheck_python.expanduser().absolute(),
        minicheck_cache=minicheck_cache.expanduser().resolve(),
        official_config=official_config.expanduser().resolve(),
    )


def _gate_inputs(paths: CampaignPaths, matrix: Mapping[str, Any]) -> list[InputSpec]:
    gate3 = _block(matrix, "gate3_large_backbone")
    values = [
        InputSpec(
            str(paths.results / "gates" / "gate1_hotpotqa.json"),
            "evaluate_gate_decision",
            bind_to_output=False,
        ),
        InputSpec(
            str(paths.results / "gates" / "gate2_hotpotqa.json"),
            "evaluate_gate_decision",
            bind_to_output=False,
        ),
    ]
    values.extend(
        InputSpec(
            str(
                paths.results
                / "gates"
                / "gate3"
                / dataset
                / f"decision_small_reference_{SMALL_REFERENCE_MODEL}.json"
            ),
            "evaluate_gate_decision",
            bind_to_output=False,
        )
        for dataset in _strings(gate3.get("datasets"), label="gate3_large_backbone.datasets")
    )
    return values


def build_campaign(
    *,
    config_path: Path,
    matrix_path: Path,
    dag_path: Path,
    python: Path,
    minicheck_python: Path,
    minicheck_cache: Path,
    official_config: Path,
    workers: int,
    resume: bool,
    router_annotations: Path | None = None,
    kg_annotations: Path | None = None,
    global_reliability_annotations: Path | None = None,
    gate1_expansion_decision: Path | None = None,
    gate2_expansion_decision: Path | None = None,
    gate3_expansion_decision: Path | None = None,
) -> FullCampaign:
    paths = _campaign_paths(
        config_path=config_path,
        matrix_path=matrix_path,
        dag_path=dag_path,
        python=python,
        minicheck_python=minicheck_python,
        minicheck_cache=minicheck_cache,
        official_config=official_config,
    )
    config = ExperimentConfig.from_files(paths.config)
    matrix_root = _load_yaml(paths.matrix)
    dag = _load_yaml(paths.dag)
    schema = str(config.require("schema_version"))
    if matrix_root.get("schema_version") != schema or dag.get("schema_version") != schema:
        raise ValueError("base, experiment matrix, and artifact DAG schemas differ")
    matrix = matrix_root.get("experiment_matrix")
    if not isinstance(matrix, dict):
        raise ValueError("experiment_matrix.yaml lacks experiment_matrix")
    if not isinstance(dag.get("stages"), dict) or not isinstance(
        dag.get("experiment_pipelines"), dict
    ):
        raise ValueError("artifact_dag.yaml lacks stages/experiment_pipelines")
    if Path(config.require("paths.artifact_root")).resolve() != paths.artifacts:
        raise ValueError("base.yaml artifact_root is not the fixed formal /data root")
    if Path(config.require("paths.run_root")).resolve() != paths.runs:
        raise ValueError("base.yaml run_root is not the fixed formal /data root")
    for output in (
        paths.artifacts,
        paths.runs,
        paths.results,
        paths.audits,
        paths.evidence,
        paths.logs,
        paths.ledger,
        paths.environment,
        paths.tables,
        paths.figures,
    ):
        if not _inside(output):
            raise ValueError(f"Campaign output escapes the fixed /data root: {output}")
    if not _inside(paths.official_config):
        raise ValueError("--official-config must live inside the fixed campaign /data root")

    annotations: dict[str, Path] = {}
    if router_annotations is not None:
        annotations["router"] = router_annotations.expanduser().resolve()
    if kg_annotations is not None:
        annotations["kg"] = kg_annotations.expanduser().resolve()
    if global_reliability_annotations is not None:
        annotations["reliability_global"] = global_reliability_annotations.expanduser().resolve()
    for key, path in annotations.items():
        if not _inside(path):
            raise ValueError(
                f"Human annotation input must remain under the campaign /data root: {key}={path}"
            )

    gate1_expansion_input: InputSpec | None = None
    if gate1_expansion_decision is not None:
        resolved_expansion = gate1_expansion_decision.expanduser().resolve()
        expected_expansion = (paths.results / "gates" / "gate1_hotpotqa_dev1000.json").resolve()
        if resolved_expansion != expected_expansion:
            raise ValueError(
                "--gate1-expansion-decision must be the canonical "
                f"manifest-backed artifact: {expected_expansion}"
            )
        gate1_expansion_input = InputSpec(
            str(resolved_expansion),
            "evaluate_gate_decision",
            bind_to_output=False,
        )

    gate2_expansion_input: InputSpec | None = None
    if gate2_expansion_decision is not None:
        resolved_expansion = gate2_expansion_decision.expanduser().resolve()
        expected_expansion = (paths.results / "gates" / "gate2_hotpotqa_dev1000.json").resolve()
        if resolved_expansion != expected_expansion:
            raise ValueError(
                "--gate2-expansion-decision must be the canonical "
                f"manifest-backed artifact: {expected_expansion}"
            )
        gate2_expansion_input = InputSpec(
            str(resolved_expansion),
            "evaluate_gate_decision",
            bind_to_output=False,
        )

    expansion_input: InputSpec | None = None
    if gate3_expansion_decision is not None:
        resolved_expansion = gate3_expansion_decision.expanduser().resolve()
        if not _inside(resolved_expansion):
            raise ValueError(
                "--gate3-expansion-decision must live inside the fixed campaign /data root"
            )
        expansion_input = InputSpec(
            str(resolved_expansion),
            "evaluate_gate_decision",
            bind_to_output=False,
        )

    gate_inputs = _gate_inputs(paths, matrix)
    builder = FullCampaignBuilder(
        config=config,
        matrix=matrix,
        dag=dag,
        paths=paths,
        workers=workers,
        resume=resume,
        annotations=annotations,
        gate3_expansion_decision=expansion_input,
    )
    tasks = builder.build(gate_inputs)
    _attach_official_run_namespaces(
        tasks,
        campaign_identity=stable_hash(
            {
                "config": config.hash,
                "matrix": file_sha256(paths.matrix),
                "dag": file_sha256(paths.dag),
            }
        ),
    )
    _validate_task_dag(tasks, dag)
    return FullCampaign(
        config=config,
        matrix=matrix,
        dag=dag,
        paths=paths,
        tasks=tasks,
        gate_inputs=gate_inputs,
        gate1_expansion_decision=gate1_expansion_input,
        gate2_expansion_decision=gate2_expansion_input,
        gate3_expansion_decision=expansion_input,
        workers=workers,
        resume=resume,
        annotations=annotations,
        coverage=builder.coverage,
    )


def _validate_task_dag(tasks: Sequence[CampaignTask], dag: Mapping[str, Any]) -> None:
    task_by_id = {task.task_id: task for task in tasks}
    if len(task_by_id) != len(tasks):
        raise ValueError("Task DAG contains duplicate identifiers")
    position = {task.task_id: index for index, task in enumerate(tasks)}
    output_owners: dict[Path, str] = {}
    stages = dag.get("stages")
    assert isinstance(stages, dict)
    for task in tasks:
        if task.execution_policy == "automatic" and not task.argv:
            raise ValueError(f"Automatic task {task.task_id} has no argv")
        if not task.outputs:
            raise ValueError(f"Task {task.task_id} declares no canonical output")
        for output in task.outputs:
            path = output.resolved
            if not _inside(path):
                raise ValueError(f"Task output escapes the campaign root: {path}")
            previous = output_owners.get(path)
            if previous is not None:
                raise ValueError(
                    f"Canonical output has multiple owners: {path} ({previous}, {task.task_id})"
                )
            output_owners[path] = task.task_id
        if task.dag_stage is not None and task.dag_stage not in stages:
            raise ValueError(f"Unknown artifact DAG stage on {task.task_id}: {task.dag_stage}")
        if task.dag_stage is not None:
            stage_definition = stages[task.dag_stage]
            declared_artifact_stages = stage_definition.get("artifact_stages")
            if not isinstance(declared_artifact_stages, list) or not all(
                isinstance(value, str) and value for value in declared_artifact_stages
            ):
                raise ValueError(
                    f"Artifact DAG stage {task.dag_stage} has no valid artifact_stages list"
                )
            undeclared_outputs = sorted(
                {
                    output.stage
                    for output in task.outputs
                    if output.stage is not None and output.stage not in declared_artifact_stages
                }
            )
            if undeclared_outputs:
                raise ValueError(
                    f"Task {task.task_id} outputs stages not declared by DAG stage "
                    f"{task.dag_stage}: {undeclared_outputs}"
                )
        for dependency in task.dependencies:
            if dependency not in task_by_id:
                raise ValueError(f"Unknown dependency {dependency} on {task.task_id}")
            if position[dependency] >= position[task.task_id]:
                raise ValueError(f"Task DAG is not topological at {dependency} -> {task.task_id}")
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(task_id: str) -> None:
        if task_id in visiting:
            raise ValueError(f"Cycle in full campaign at {task_id}")
        if task_id in visited:
            return
        visiting.add(task_id)
        for dependency in task_by_id[task_id].dependencies:
            visit(dependency)
        visiting.remove(task_id)
        visited.add(task_id)

    for task_id in task_by_id:
        visit(task_id)

    ancestors: dict[str, set[str]] = {}
    for task in tasks:
        inherited = set(task.dependencies)
        for dependency in task.dependencies:
            inherited.update(ancestors[dependency])
        ancestors[task.task_id] = inherited
        for required in task.required_inputs:
            owner = output_owners.get(required.resolved)
            if owner is not None and owner not in inherited:
                raise ValueError(
                    f"Task {task.task_id} consumes {required.path} without depending on "
                    f"its owner {owner}"
                )


def _manifest_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def _validate_input(spec: InputSpec) -> None:
    path = spec.resolved
    if spec.stage is None:
        if not path.is_file():
            raise FileNotFoundError(path)
        return
    state = (path.is_file(), _manifest_path(path).is_file())
    if state == (False, False):
        raise FileNotFoundError(path)
    if state != (True, True):
        raise ValueError(f"Required input is a partial artifact pair: {path}")
    manifest = validate_artifact(path)
    if manifest.stage != spec.stage:
        raise ValueError(
            f"Unexpected required-input stage for {path}: {manifest.stage} != {spec.stage}"
        )


def _validate_output(spec: OutputSpec) -> None:
    path = spec.resolved
    if spec.stage is None:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix == ".json":
            read_json(path)
        return
    manifest = validate_artifact(path)
    if manifest.stage != spec.stage:
        raise ValueError(
            f"Unexpected completed-output stage for {path}: {manifest.stage} != {spec.stage}"
        )


def _output_state(spec: OutputSpec) -> str:
    path = spec.resolved
    if spec.stage is None:
        return "present" if path.is_file() else "missing"
    manifest = _manifest_path(path)
    if path.is_file() and manifest.is_file():
        return "present"
    if path.exists() or manifest.exists():
        return "partial"
    return "missing"


def _condition_state(task: CampaignTask) -> str:
    if task.condition is None:
        return "true"
    kind = task.condition.get("kind")
    path = Path(str(task.condition.get("path", ""))).expanduser().resolve()
    if kind == "artifact_nonempty":
        if not path.is_file() or not _manifest_path(path).is_file():
            return "unknown"
        return "true" if validate_artifact(path).record_count > 0 else "false"
    if kind == "gate_status":
        if not path.is_file() or not _manifest_path(path).is_file():
            return "unknown"
        manifest = validate_artifact(path)
        if manifest.stage != "evaluate_gate_decision":
            raise ValueError(f"Gate condition points to a non-gate artifact: {path}")
        payload = read_json(path)
        decision = payload.get("decision") if isinstance(payload, Mapping) else None
        if not isinstance(decision, Mapping):
            raise ValueError(f"Gate decision payload is malformed: {path}")
        return (
            "true" if str(decision.get("status")) == str(task.condition.get("status")) else "false"
        )
    raise ValueError(f"Unknown task condition: {task.condition}")


def _checkpoint_present(task: CampaignTask) -> bool:
    for raw in task.checkpoint_roots:
        root = Path(raw)
        if root.is_file():
            return True
        if root.is_dir() and any(path.is_file() for path in root.rglob("*")):
            return True
    return False


def _effective_argv(task: CampaignTask) -> list[str]:
    argv = list(task.argv)
    for conditional in task.conditional_args:
        source = Path(conditional.source).expanduser().resolve()
        state = (source.is_file(), _manifest_path(source).is_file())
        if state not in {(True, True), (False, False)}:
            raise ValueError(f"Conditional source is a partial artifact pair: {source}")
        if state == (True, True):
            if validate_artifact(source).record_count > 0:
                argv.extend(conditional.argv)
    return argv


def _effective_inputs(task: CampaignTask) -> list[InputSpec]:
    values = list(task.required_inputs)
    for conditional in task.conditional_args:
        source = Path(conditional.source).expanduser().resolve()
        state = (source.is_file(), _manifest_path(source).is_file())
        if state not in {(True, True), (False, False)}:
            raise ValueError(f"Conditional source is a partial artifact pair: {source}")
        if state == (True, True):
            if validate_artifact(source).record_count > 0:
                raw = list(conditional.argv)
                for index, value in enumerate(raw[:-1]):
                    if value == "--input":
                        values.append(InputSpec(raw[index + 1], "run_reliability_response_level"))
    return values


def _validate_completed_task(task: CampaignTask) -> None:
    effective_inputs = _effective_inputs(task)
    for required in effective_inputs:
        _validate_input(required)
    for output in task.outputs:
        _validate_output(output)
    manifests = [
        validate_artifact(output.resolved) for output in task.outputs if output.stage is not None
    ]
    if not manifests:
        return
    observed_hashes = {
        value
        for manifest in manifests
        for value in manifest.input_hashes.values()
        if isinstance(value, str)
    }
    missing_bindings: list[str] = []
    for required in effective_inputs:
        if not required.bind_to_output:
            continue
        path = required.resolved
        if file_sha256(path) not in observed_hashes:
            missing_bindings.append(str(path))
    if missing_bindings:
        raise ValueError(
            f"Completed task {task.task_id} is not hash-bound to required inputs: "
            f"{missing_bindings}"
        )


def observe_task(campaign: FullCampaign, task: CampaignTask) -> str:
    states = [_output_state(output) for output in task.outputs]
    if any(state in {"present", "partial"} for state in states):
        if not all(state == "present" for state in states):
            return "invalid_partial_output"
    condition = _condition_state(task)
    if condition == "false":
        return "condition_not_met"
    if condition == "unknown":
        return "conditional_pending"
    if task.execution_policy == "human_blocked":
        # A prior human-labelled output is not authorization to reuse it in a
        # run where the corresponding annotation input was not supplied.
        return "human_labels_required"
    if states and all(state == "present" for state in states):
        _validate_completed_task(task)
        return "validated_reusable"
    if task.execution_policy == "plan_only":
        return "plan_only"
    if _checkpoint_present(task):
        return "resumable_checkpoint" if campaign.resume else "checkpoint_requires_resume"
    return "pending"


def _ensure_executor_config(task: CampaignTask) -> None:
    if task.executor_config_path is None and task.executor_config_payload is None:
        return
    if task.executor_config_path is None or task.executor_config_payload is None:
        raise ValueError(f"Malformed executor config on {task.task_id}")
    path = Path(task.executor_config_path).resolve()
    payload = task.executor_config_payload
    if not _inside(path):
        raise ValueError(f"Executor config escapes campaign root: {path}")
    config = {
        "task_id": task.task_id,
        "payload_sha256": stable_hash(payload),
    }
    state = (path.is_file(), _manifest_path(path).is_file())
    if state == (True, True):
        manifest = validate_artifact(path, expected_config=config)
        if manifest.stage != "full_campaign_executor_config" or read_json(path) != payload:
            raise ValueError(f"Executor config differs from the frozen plan: {path}")
        return
    if state != (False, False):
        raise ValueError(f"Partial executor config exists: {path}")
    input_hashes = {
        key: file_sha256(value)
        for key, value in payload.items()
        if key
        in {
            "experiment_config",
            "config_override",
            "retrieval",
            "graphs",
            "candidates",
            "regeneration_candidates",
            "weights",
        }
        and isinstance(value, str)
        and value
    }
    write_json_artifact(
        path,
        payload,
        stage="full_campaign_executor_config",
        config=config,
        input_hashes=input_hashes,
        metadata={
            "gold_fields_loaded": False,
            "dataset": payload["dataset"],
            "model_id": payload["model_id"],
            "retriever": payload["retriever"],
        },
    )


def _wrapped_argv(
    campaign: FullCampaign,
    task: CampaignTask,
    *,
    effective_argv: Sequence[str] | None = None,
) -> list[str]:
    return [
        str(campaign.paths.python),
        _script("run_with_evidence.py"),
        "--ledger",
        str(campaign.paths.ledger),
        "--log-dir",
        str(campaign.paths.logs),
        "--name",
        task.task_id,
        "--",
        *(list(effective_argv) if effective_argv is not None else _effective_argv(task)),
    ]


def _validate_gate_inputs(campaign: FullCampaign) -> dict[str, str]:
    expected_protocols: dict[str, dict[str, Any]] = {}
    for gate_name in (
        "gate1_constraint_validity",
        "gate2_graph_contribution",
        "gate3_large_backbone",
    ):
        block = _block(campaign.matrix, gate_name)
        datasets = _strings(block.get("datasets"), label=f"{gate_name}.datasets")
        backbones = _strings(block.get("backbones"), label=f"{gate_name}.backbones")
        methods = _strings(block.get("methods"), label=f"{gate_name}.methods")
        if len(backbones) != 1:
            raise ValueError(f"{gate_name} must have exactly one frozen backbone")
        for dataset in datasets:
            expected_protocols[f"{gate_name}:{dataset}"] = {
                "matrix_key": gate_name,
                "dataset": dataset,
                "selection": str(block["selection"]),
                "retriever": str(block["retriever"]),
                "model_id": backbones[0],
                "methods": methods,
            }
    combined_config_hash = ExperimentConfig.from_files(
        campaign.paths.config,
        campaign.paths.matrix,
    ).hash
    statuses: dict[str, str] = {}
    for spec in campaign.gate_inputs:
        _validate_input(spec)
        payload = read_json(spec.resolved)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Gate result must be a JSON object: {spec.path}")
        decision = payload.get("decision")
        selection = payload.get("selection")
        if not isinstance(decision, Mapping) or not isinstance(selection, Mapping):
            raise ValueError(f"Malformed gate decision: {spec.path}")
        status = str(decision.get("status", ""))
        if status not in {"continue", "pivot", "inconclusive", "diagnose"}:
            raise ValueError(f"Unknown frozen gate status in {spec.path}: {status!r}")
        gate = str(payload.get("gate", ""))
        dataset = str(selection.get("dataset", ""))
        key = f"{gate}:{dataset}"
        if key in statuses:
            raise ValueError(f"Duplicate gate result stratum: {key}")
        expected = expected_protocols.get(key)
        if expected is None:
            raise ValueError(f"Gate result is outside the matrix-defined frozen strata: {key}")
        if payload.get("config_hash") != combined_config_hash:
            raise ValueError(f"Gate result uses a different frozen configuration: {spec.path}")
        protocol = payload.get("frozen_protocol")
        if not isinstance(protocol, Mapping):
            raise ValueError(f"Gate result lacks its frozen protocol: {spec.path}")
        mismatches = {
            field: {"observed": protocol.get(field), "expected": value}
            for field, value in expected.items()
            if protocol.get(field) != value
        }
        if mismatches:
            raise ValueError(f"Gate protocol mismatch in {spec.path}: {mismatches}")
        if selection.get("name") != expected["selection"]:
            raise ValueError(f"Gate selection mismatch in {spec.path}")
        if gate == "gate3_large_backbone":
            inputs = payload.get("inputs")
            small = (
                inputs.get("small_backbone_primary_reference")
                if isinstance(inputs, Mapping)
                else None
            )
            small_context = small.get("context") if isinstance(small, Mapping) else None
            if not isinstance(small_context, Mapping):
                raise ValueError(f"Gate 3 lacks its small-reference context: {spec.path}")
            # The filename is part of the frozen hand-off contract and prevents
            # silently switching the reference to Llama after seeing results.
            if (
                SMALL_REFERENCE_MODEL not in spec.resolved.name
                or small_context.get("model_id") != SMALL_REFERENCE_MODEL
                or small_context.get("dataset") != dataset
                or small_context.get("selection") != expected["selection"]
                or small_context.get("retriever") != expected["retriever"]
            ):
                raise ValueError("Gate 3 hand-off is not the qwen2.5-7b reference")
        statuses[key] = status
    if set(statuses) != set(expected_protocols):
        missing = sorted(set(expected_protocols) - set(statuses))
        extra = sorted(set(statuses) - set(expected_protocols))
        raise ValueError(
            "Gate hand-off does not match the matrix-defined frozen strata: "
            f"missing={missing}, extra={extra}"
        )
    return statuses


def _gate12_expansion_configuration(
    campaign: FullCampaign,
    gate: str,
) -> tuple[Mapping[str, Any], Mapping[str, Any], dict[str, Any]]:
    """Return one sealed Gate-1/2 protocol and its one-shot tune expansion."""

    expected_protocols = {
        "gate1_constraint_validity": {
            "matrix_key": "gate1_constraint_validity",
            "dataset": "hotpotqa",
            "selection": "gate_hotpotqa",
            "retriever": "bm25",
            "model_id": "llama3-8b-instruct",
            "methods": ["gcro"],
        },
        "gate2_graph_contribution": {
            "matrix_key": "gate2_graph_contribution",
            "dataset": "hotpotqa",
            "selection": "gate_hotpotqa",
            "retriever": "bm25",
            "model_id": "llama3-8b-instruct",
            "methods": ["self_consistency", "multi_prompt_no_graph", "gcro"],
        },
    }
    if gate not in expected_protocols:
        raise ValueError(f"Gate-1/2 handoff received unsupported gate: {gate!r}")
    block = _block(campaign.matrix, gate)
    experiment = ExperimentConfig.from_files(campaign.paths.config, campaign.paths.matrix)
    protocol = frozen_gate_protocol(experiment, gate, dataset="hotpotqa").to_dict()
    if protocol != expected_protocols[gate]:
        raise ValueError(f"{gate} no longer matches its sealed HotpotQA protocol")
    expansion = block.get("inconclusive_expansion")
    if not isinstance(expansion, Mapping):
        raise ValueError(f"{gate} lacks its sealed inconclusive expansion policy")
    expected_expansion = {
        "trigger_status": "inconclusive",
        "selection": "gate_expanded",
        "root_split": "gate_dev",
        "total_questions": 1000,
        "reuse_frozen_methods_and_thresholds": True,
        "allow_interim_method_changes": False,
        "allow_held_out_test_decision": False,
    }
    if dict(expansion) != expected_expansion or expected_expansion["total_questions"] != 1000:
        raise ValueError(f"{gate} permits exactly one unchanged-method expansion to dev-1000")
    if campaign.config.require("splits.subsets.gate_hotpotqa") != {
        "parent": "tune",
        "size": 300,
        "datasets": ["hotpotqa"],
    }:
        raise ValueError(f"{gate} initial selection must remain the tune-prefix 300")
    return block, expansion, protocol


def _gate12_policy(
    campaign: FullCampaign,
    gate: str,
) -> dict[str, Any]:
    _block_value, expansion, _protocol = _gate12_expansion_configuration(campaign, gate)
    return {
        "initial_selection": "gate_hotpotqa",
        "initial_questions": 300,
        "expansion": dict(expansion),
        "maximum_expansions": 1,
    }


def _gate12_initial_input(campaign: FullCampaign, gate: str) -> InputSpec:
    names = {
        "gate1_constraint_validity": "gate1_hotpotqa.json",
        "gate2_graph_contribution": "gate2_hotpotqa.json",
    }
    expected = (campaign.paths.results / "gates" / names[gate]).resolve()
    matches = [spec for spec in campaign.gate_inputs if spec.resolved == expected]
    if len(matches) != 1:
        raise ValueError(f"Full campaign lacks one canonical initial {gate} decision")
    return matches[0]


def _gate12_expansion_input(campaign: FullCampaign, gate: str) -> InputSpec | None:
    if gate == "gate1_constraint_validity":
        return campaign.gate1_expansion_decision
    if gate == "gate2_graph_contribution":
        return campaign.gate2_expansion_decision
    raise ValueError(f"Unsupported Gate-1/2 expansion lookup: {gate!r}")


def _validate_gate_selection_contract(
    campaign: FullCampaign,
    *,
    expanded: bool,
) -> tuple[Path, Any]:
    """Validate the raw, ordered HotpotQA selection used by every Gate."""

    name = "gate_expanded" if expanded else "gate_hotpotqa"
    path = _ids(campaign.paths, "hotpotqa", name)
    selection = load_id_selection(path)
    expected_count = 1000 if expanded else 300
    expected_parent = "source_unused_plus_tune" if expanded else "tune"
    expected_root_split = "gate_dev" if expanded else "tune"
    expected_rule = (
        "tune_plus_unused_source_permutation_slice"
        if expanded
        else "prefix_of_parent_selection"
    )
    raw = read_json(path)
    expected = {
        "dataset": "hotpotqa",
        "name": name,
        "parent": expected_parent,
        "root_split": expected_root_split,
        "count": expected_count,
        "seed": int(campaign.config.require("seed")),
        "selection_rule": expected_rule,
        "source_permutation_slice": None,
        "ids_sha256": stable_hash(selection.question_ids),
    }
    if (
        not isinstance(raw, Mapping)
        or any(raw.get(key) != value for key, value in expected.items())
        or selection.dataset != "hotpotqa"
        or selection.name != name
        or selection.parent != expected_parent
        or selection.root_split != expected_root_split
        or len(selection.question_ids) != expected_count
    ):
        scope = "dev-1000" if expanded else "tune-prefix 300"
        raise ValueError(f"Gate selection is not the frozen HotpotQA {scope}")
    if expanded:
        tune = load_id_selection(_ids(campaign.paths, "hotpotqa", "tune"))
        test = load_id_selection(_ids(campaign.paths, "hotpotqa", "test"))
        if (
            raw.get("source_unused_permutation_slice") != [1500, 2000]
            or len(tune.question_ids) != 500
            or len(test.question_ids) != 1000
            or selection.question_ids[:500] != tune.question_ids
            or set(selection.question_ids) & set(test.question_ids)
        ):
            raise ValueError(
                "Gate dev-1000 must preserve the initial 300-ID prefix and full tune-500 prefix, "
                "then append 500 unused development IDs without held-out test overlap"
            )
    return path, selection


def _gate_expected_manifest_config(
    experiment: ExperimentConfig,
    *,
    gate: str,
    question_ids: Sequence[str],
    analysis_phase: str,
) -> dict[str, Any]:
    protocol = frozen_gate_protocol(experiment, gate, dataset="hotpotqa")
    return {
        "config_hash": experiment.hash,
        "gate": gate,
        "frozen_protocol": protocol.to_dict(),
        "selection_ids_sha256": stable_hash(list(question_ids)),
        "selection_id_set_sha256": stable_hash(sorted(question_ids)),
        "interpretation_policy": "frozen_configured_thresholds_v1",
        "analysis_phase": analysis_phase,
    }


def _validate_gate_input_artifact_summary(
    *,
    payload: Mapping[str, Any],
    decision_manifest: Any,
    name: str,
    expected_stage: str,
    label: str,
) -> Any:
    artifacts = payload.get("input_artifacts")
    summary = artifacts.get(name) if isinstance(artifacts, Mapping) else None
    if not isinstance(summary, Mapping):
        raise ValueError(f"{label} lacks {name} artifact provenance")
    raw_path = summary.get("path")
    raw_manifest_path = summary.get("manifest_path")
    if not isinstance(raw_path, str) or not isinstance(raw_manifest_path, str):
        raise ValueError(f"{label} has malformed {name} artifact paths")
    path = Path(raw_path).expanduser().resolve()
    manifest_path = Path(raw_manifest_path).expanduser().resolve()
    if manifest_path != _manifest_path(path):
        raise ValueError(f"{label} has a noncanonical {name} manifest path")
    manifest = validate_artifact(path)
    if manifest.stage != expected_stage:
        raise ValueError(f"{label} {name} stage differs: {manifest.stage!r} != {expected_stage!r}")
    expected_summary = {
        "path": str(path),
        "sha256": file_sha256(path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "stage": expected_stage,
        "record_count": manifest.record_count,
        "config_hash": manifest.config_hash,
        "input_hashes": dict(manifest.input_hashes),
        "metadata": dict(manifest.metadata or {}),
    }
    if any(summary.get(key) != value for key, value in expected_summary.items()):
        raise ValueError(f"{label} {name} artifact summary is stale or malformed")
    if (
        decision_manifest.input_hashes.get(name) != expected_summary["sha256"]
        or decision_manifest.input_hashes.get(f"{name}_manifest")
        != expected_summary["manifest_sha256"]
    ):
        raise ValueError(f"{label} is not SHA-bound to its {name} artifact and manifest")
    return manifest


def _require_gate12_comparison_contexts(
    payload: Mapping[str, Any],
    *,
    gate: str,
    selection: str,
    question_ids: Sequence[str],
    protocol: Mapping[str, Any],
    label: str,
) -> None:
    if gate == "gate1_constraint_validity":
        return
    inputs = payload.get("inputs")
    expected_contexts = {
        "primary_no_graph": ("gcro", "multi_prompt_no_graph"),
        "secondary_self_consistency": ("gcro", "self_consistency"),
    }
    shared = {
        "dataset": "hotpotqa",
        "selection": selection,
        "selection_id_set_sha256": stable_hash(sorted(question_ids)),
        "observed_question_id_set_sha256": stable_hash(sorted(question_ids)),
        "model_id": protocol["model_id"],
        "retriever": protocol["retriever"],
        "n_questions": len(question_ids),
    }
    for name, pair in expected_contexts.items():
        record = inputs.get(name) if isinstance(inputs, Mapping) else None
        context = record.get("context") if isinstance(record, Mapping) else None
        expected = {**shared, "method_a": pair[0], "method_b": pair[1]}
        if not isinstance(context, Mapping) or any(
            context.get(key) != value for key, value in expected.items()
        ):
            raise ValueError(f"{label} {name} comparison context is invalid")


def _validate_gate12_source_context(
    *,
    gate: str,
    manifests: Mapping[str, Any],
    protocol: Mapping[str, Any],
    selection: str,
    label: str,
) -> None:
    if gate != "gate1_constraint_validity":
        return
    manifest = manifests["question_results"]
    metadata = manifest.metadata or {}
    expected = {
        "dataset": protocol["dataset"],
        "selection": selection,
        "retriever": protocol["retriever"],
        "model_id": protocol["model_id"],
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{label} Gate-1 result method/model/retriever context is invalid")


def _validate_initial_gate12_contract(
    campaign: FullCampaign,
    *,
    gate: str,
    expected_status: str,
) -> tuple[Mapping[str, Any], dict[str, Any]]:
    _block_value, expansion, protocol = _gate12_expansion_configuration(campaign, gate)
    policy = _gate12_policy(campaign, gate)
    spec = _gate12_initial_input(campaign, gate)
    selection_path, selection = _validate_gate_selection_contract(campaign, expanded=False)
    experiment = ExperimentConfig.from_files(campaign.paths.config, campaign.paths.matrix)
    expected_config = _gate_expected_manifest_config(
        experiment,
        gate=gate,
        question_ids=selection.question_ids,
        analysis_phase="initial_300",
    )
    manifest = validate_artifact(spec.resolved, expected_config=expected_config)
    label = f"Initial {GATE_CLI_NAMES[gate].title()}"
    if manifest.stage != "evaluate_gate_decision" or manifest.record_count != 1:
        raise ValueError(f"{label} must be one complete evaluate_gate_decision artifact")
    payload = read_json(spec.resolved)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} payload must be an object")
    if payload.get("input_hashes") != dict(manifest.input_hashes):
        raise ValueError(f"{label} payload and sidecar input hashes differ")
    _require_gate3_configuration_hashes(
        payload,
        manifest.input_hashes,
        campaign,
        label=label,
    )
    if (
        payload.get("gate") != gate
        or payload.get("config_hash") != experiment.hash
        or payload.get("frozen_protocol") != protocol
        or payload.get("analysis_phase") != "initial_300"
        or payload.get("interpretation_policy") != "frozen_configured_thresholds_v1"
    ):
        raise ValueError(f"{label} decision protocol is invalid")
    selection_record = payload.get("selection")
    expected_selection = {
        "path": str(selection_path.resolve()),
        "dataset": "hotpotqa",
        "name": "gate_hotpotqa",
        "root_split": "tune",
        "question_count": 300,
        "ordered_question_ids_sha256": stable_hash(selection.question_ids),
        "question_id_set_sha256": stable_hash(sorted(selection.question_ids)),
    }
    if not isinstance(selection_record, Mapping) or any(
        selection_record.get(key) != value for key, value in expected_selection.items()
    ):
        raise ValueError(f"{label} selection provenance is invalid")
    if manifest.input_hashes.get("selection_ids") != file_sha256(selection_path):
        raise ValueError(f"{label} sidecar is not SHA-bound to its exact selection IDs")
    decision = payload.get("decision")
    if (
        not isinstance(decision, Mapping)
        or decision.get("status") != expected_status
        or expected_status not in {"continue", "pivot", "inconclusive"}
    ):
        raise ValueError(f"{label} status differs from the validated handoff status")
    decision_metadata = decision.get("metadata")
    expected_audit_expansion = {
        "selection": "gate_expanded",
        "root_split": "gate_dev",
        "total_questions": 1000,
        "maximum_expansions": 1,
        "allow_interim_method_changes": False,
        "allow_held_out_test_decision": False,
    }
    if (
        not isinstance(decision_metadata, Mapping)
        or decision_metadata.get("analysis_phase") != "initial_300"
        or decision_metadata.get("inconclusive_expansion") != expected_audit_expansion
        or (
            gate == "gate2_graph_contribution"
            and decision_metadata.get("primary_comparison") != ["gcro", "multi_prompt_no_graph"]
        )
    ):
        raise ValueError(f"{label} decision metadata changed after preregistration")
    reported_policy = payload.get("inconclusive_expansion_policy")
    if not isinstance(reported_policy, Mapping) or dict(reported_policy) != policy:
        raise ValueError(f"{label} does not seal the one-expansion policy")
    if policy["expansion"] != dict(expansion) or policy["maximum_expansions"] != 1:
        raise ValueError(f"{label} expansion policy is inconsistent")
    _require_gate12_comparison_contexts(
        payload,
        gate=gate,
        selection="gate_hotpotqa",
        question_ids=selection.question_ids,
        protocol=protocol,
        label=label,
    )
    expected_artifacts = (
        {"examples": "materialize_selection", "question_results": "run_gcro"}
        if gate == "gate1_constraint_validity"
        else {"statistics": "run_statistics", "diversity": "evaluate_candidate_diversity"}
    )
    manifests = {
        name: _validate_gate_input_artifact_summary(
            payload=payload,
            decision_manifest=manifest,
            name=name,
            expected_stage=stage,
            label=label,
        )
        for name, stage in expected_artifacts.items()
    }
    _validate_gate12_source_context(
        gate=gate,
        manifests=manifests,
        protocol=protocol,
        selection="gate_hotpotqa",
        label=label,
    )
    metadata = manifest.metadata or {}
    expected_metadata = {
        "gate": gate,
        "dataset": "hotpotqa",
        "selection": "gate_hotpotqa",
        "model_id": protocol["model_id"],
        "retriever": protocol["retriever"],
        "methods": protocol["methods"],
        "question_count": 300,
        "question_ids_hash": stable_hash(selection.question_ids),
        "selection_id_set_sha256": stable_hash(sorted(selection.question_ids)),
        "analysis_phase": "initial_300",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError(f"{label} sidecar metadata is invalid")
    provenance = {
        "path": str(spec.resolved),
        "sha256": manifest.output_sha256,
        "manifest_path": str(_manifest_path(spec.resolved)),
        "manifest_sha256": file_sha256(_manifest_path(spec.resolved)),
        "analysis_phase": "initial_300",
        "selection": "gate_hotpotqa",
        "question_count": 300,
        "status": expected_status,
    }
    return payload, provenance


def _validate_gate12_expansion_contract(
    campaign: FullCampaign,
    *,
    gate: str,
    initial_provenance: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    spec = _gate12_expansion_input(campaign, gate)
    cli_name = GATE_CLI_NAMES[gate]
    if spec is None:
        raise ValueError(
            f"Initial {cli_name.title()} is inconclusive; supply --{cli_name}-expansion-decision "
            "before any Phase D/E/F execution"
        )
    initial_path = Path(str(initial_provenance["path"])).resolve()
    if spec.resolved == initial_path:
        raise ValueError(f"Initial and expanded {cli_name.title()} decisions must be distinct")
    _block_value, expansion, protocol = _gate12_expansion_configuration(campaign, gate)
    policy = _gate12_policy(campaign, gate)
    initial_selection_path, initial_selection = _validate_gate_selection_contract(
        campaign, expanded=False
    )
    selection_path, selection = _validate_gate_selection_contract(campaign, expanded=True)
    if selection.question_ids[:300] != initial_selection.question_ids:
        raise ValueError(
            f"{cli_name.title()} dev-1000 expansion must preserve the initial 300-ID prefix"
        )
    experiment = ExperimentConfig.from_files(campaign.paths.config, campaign.paths.matrix)
    expected_config = _gate_expected_manifest_config(
        experiment,
        gate=gate,
        question_ids=selection.question_ids,
        analysis_phase="inconclusive_expansion_1000",
    )
    manifest = validate_artifact(spec.resolved, expected_config=expected_config)
    label = f"{cli_name.title()} expansion"
    if manifest.stage != "evaluate_gate_decision" or manifest.record_count != 1:
        raise ValueError(f"{label} must be one complete evaluate_gate_decision artifact")
    payload = read_json(spec.resolved)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} payload must be an object")
    if payload.get("input_hashes") != dict(manifest.input_hashes):
        raise ValueError(f"{label} payload and sidecar input hashes differ")
    _require_gate3_configuration_hashes(
        payload,
        manifest.input_hashes,
        campaign,
        label=label,
    )
    if (
        payload.get("gate") != gate
        or payload.get("config_hash") != experiment.hash
        or payload.get("frozen_protocol") != protocol
        or payload.get("analysis_phase") != "inconclusive_expansion_1000"
        or payload.get("interpretation_policy") != "frozen_configured_thresholds_v1"
    ):
        raise ValueError(f"{label} decision protocol is invalid")
    expected_selection = {
        "path": str(selection_path.resolve()),
        "dataset": "hotpotqa",
        "name": "gate_expanded",
        "root_split": "gate_dev",
        "question_count": 1000,
        "ordered_question_ids_sha256": stable_hash(selection.question_ids),
        "question_id_set_sha256": stable_hash(sorted(selection.question_ids)),
    }
    selection_record = payload.get("selection")
    if not isinstance(selection_record, Mapping) or any(
        selection_record.get(key) != value for key, value in expected_selection.items()
    ):
        raise ValueError(f"{label} selection provenance is invalid")
    initial_key = f"initial_{cli_name}_decision"
    expected_initial_sha = str(initial_provenance["sha256"])
    expected_initial_manifest_sha = str(initial_provenance["manifest_sha256"])
    required_hashes = {
        "selection_ids": file_sha256(selection_path),
        initial_key: expected_initial_sha,
        f"{initial_key}_manifest": expected_initial_manifest_sha,
    }
    if any(manifest.input_hashes.get(key) != value for key, value in required_hashes.items()):
        raise ValueError(f"{label} is not SHA-bound to its selection and initial decision")
    expected_artifacts = (
        {
            "examples": "prepare_dataset",
            "question_results": "run_gcro",
            initial_key: "evaluate_gate_decision",
        }
        if gate == "gate1_constraint_validity"
        else {
            "statistics": "run_statistics",
            "diversity": "evaluate_candidate_diversity",
            initial_key: "evaluate_gate_decision",
        }
    )
    manifests = {
        name: _validate_gate_input_artifact_summary(
            payload=payload,
            decision_manifest=manifest,
            name=name,
            expected_stage=stage,
            label=label,
        )
        for name, stage in expected_artifacts.items()
    }
    _validate_gate12_source_context(
        gate=gate,
        manifests=manifests,
        protocol=protocol,
        selection="gate_expanded",
        label=label,
    )
    decision = payload.get("decision")
    if not isinstance(decision, Mapping):
        raise ValueError(f"{label} lacks its final decision")
    final_status = str(decision.get("status", ""))
    if final_status not in {"continue", "pivot", "inconclusive"}:
        raise ValueError(f"Unknown final {cli_name.title()} status: {final_status!r}")
    decision_metadata = decision.get("metadata")
    expected_audit_expansion = {
        "selection": "gate_expanded",
        "root_split": "gate_dev",
        "total_questions": 1000,
        "maximum_expansions": 1,
        "allow_interim_method_changes": False,
        "allow_held_out_test_decision": False,
    }
    if (
        not isinstance(decision_metadata, Mapping)
        or decision_metadata.get("analysis_phase") != "inconclusive_expansion_1000"
        or decision_metadata.get("inconclusive_expansion") != expected_audit_expansion
        or (
            gate == "gate2_graph_contribution"
            and decision_metadata.get("primary_comparison") != ["gcro", "multi_prompt_no_graph"]
        )
    ):
        raise ValueError(f"{label} decision metadata permits protocol drift")
    if final_status == "inconclusive":
        action = str(decision.get("required_action", ""))
        if "Stop the Gate analysis" not in action or "do not expand again" not in action:
            raise ValueError(f"A second inconclusive {cli_name.title()} must terminate")
    reported_policy = payload.get("inconclusive_expansion_policy")
    if (
        not isinstance(reported_policy, Mapping)
        or dict(reported_policy) != policy
        or policy["expansion"] != dict(expansion)
        or policy["maximum_expansions"] != 1
    ):
        raise ValueError(f"{label} does not preserve maximum_expansions=1")
    _require_gate12_comparison_contexts(
        payload,
        gate=gate,
        selection="gate_expanded",
        question_ids=selection.question_ids,
        protocol=protocol,
        label=label,
    )
    metadata = manifest.metadata or {}
    expected_metadata = {
        "gate": gate,
        "dataset": "hotpotqa",
        "selection": "gate_expanded",
        "model_id": protocol["model_id"],
        "retriever": protocol["retriever"],
        "methods": protocol["methods"],
        "question_count": 1000,
        "question_ids_hash": stable_hash(selection.question_ids),
        "selection_id_set_sha256": stable_hash(sorted(selection.question_ids)),
        "analysis_phase": "inconclusive_expansion_1000",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError(f"{label} sidecar metadata is invalid")
    provenance = {
        "path": str(spec.resolved),
        "sha256": manifest.output_sha256,
        "manifest_path": str(_manifest_path(spec.resolved)),
        "manifest_sha256": file_sha256(_manifest_path(spec.resolved)),
        "analysis_phase": "inconclusive_expansion_1000",
        "selection": "gate_expanded",
        "question_count": 1000,
        "status": final_status,
        f"initial_{cli_name}_decision_sha256": expected_initial_sha,
        f"initial_{cli_name}_decision_manifest_sha256": expected_initial_manifest_sha,
        "initial_selection_sha256": file_sha256(initial_selection_path),
    }
    return final_status, provenance


def _validate_gate12_handoff(
    campaign: FullCampaign,
    gate_statuses: Mapping[str, str],
    *,
    gate: str,
) -> dict[str, Any]:
    initial_key = GATE_STATUS_KEYS[gate]
    initial_status = gate_statuses.get(initial_key)
    if initial_status is None:
        raise ValueError(f"Validated gate statuses lack {initial_key}")
    _initial_payload, initial_provenance = _validate_initial_gate12_contract(
        campaign,
        gate=gate,
        expected_status=initial_status,
    )
    expansion = _gate12_expansion_input(campaign, gate)
    expansion_required = initial_status == "inconclusive"
    cli_name = GATE_CLI_NAMES[gate]
    if not expansion_required:
        if expansion is not None:
            raise ValueError(
                f"--{cli_name}-expansion-decision is forbidden unless initial "
                f"{cli_name.title()} is inconclusive"
            )
        final_status = initial_status
        expansion_provenance = None
    else:
        final_status, expansion_provenance = _validate_gate12_expansion_contract(
            campaign,
            gate=gate,
            initial_provenance=initial_provenance,
        )
    return {
        "validation_status": "validated",
        "initial_status": initial_status,
        "final_status": final_status,
        "expansion_required": expansion_required,
        "expansion_supplied": expansion is not None,
        "expansion_count": 1 if expansion_provenance is not None else 0,
        "maximum_expansions": 1,
        "second_expansion_allowed": False,
        "initial_decision": initial_provenance,
        "expansion_decision": expansion_provenance,
    }


def _gate3_expansion_configuration(
    campaign: FullCampaign,
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Return the one sealed Gate-3 expansion policy, rejecting matrix drift."""

    block = _block(campaign.matrix, "gate3_large_backbone")
    if (
        block.get("datasets") != ["hotpotqa"]
        or block.get("selection") != "gate_hotpotqa"
        or block.get("retriever") != "bm25"
        or block.get("primary_comparison") != ["gcro", "lightrag_controlled"]
        or block.get("mechanism_diagnostic_comparison") != ["gcro", "multi_prompt_no_graph"]
        or set(_strings(block.get("methods"), label="gate3_large_backbone.methods"))
        != {"gcro", "lightrag_controlled", "multi_prompt_no_graph"}
    ):
        raise ValueError("Gate 3 no longer matches the sealed HotpotQA primary protocol")
    expansion = block.get("inconclusive_expansion")
    if not isinstance(expansion, Mapping):
        raise ValueError("Gate 3 lacks its sealed inconclusive expansion policy")
    expected = {
        "trigger_status": "inconclusive",
        "selection": "gate_expanded",
        "root_split": "gate_dev",
        "total_questions": 1000,
        "reuse_frozen_methods_and_thresholds": True,
        "allow_interim_method_changes": False,
        "allow_held_out_test_decision": False,
    }
    if dict(expansion) != expected or expected["total_questions"] != 1000:
        raise ValueError("Gate 3 permits exactly one unchanged-method expansion to full dev-1000")
    return block, expansion


def _gate3_initial_input(campaign: FullCampaign) -> InputSpec:
    expected = (
        campaign.paths.results
        / "gates"
        / "gate3"
        / "hotpotqa"
        / f"decision_small_reference_{SMALL_REFERENCE_MODEL}.json"
    ).resolve()
    matches = [spec for spec in campaign.gate_inputs if spec.resolved == expected]
    if len(matches) != 1:
        raise ValueError("Full campaign lacks one canonical initial HotpotQA Gate-3 decision")
    return matches[0]


def _gate3_expected_manifest_config(
    experiment: ExperimentConfig,
    *,
    question_ids: Sequence[str],
    analysis_phase: str,
) -> dict[str, Any]:
    return _gate_expected_manifest_config(
        experiment,
        gate="gate3_large_backbone",
        question_ids=question_ids,
        analysis_phase=analysis_phase,
    )


def _require_gate3_configuration_hashes(
    payload: Mapping[str, Any],
    manifest_input_hashes: Mapping[str, str],
    campaign: FullCampaign,
    *,
    label: str,
) -> None:
    config_sha256 = file_sha256(campaign.paths.config)
    matrix_sha256 = file_sha256(campaign.paths.matrix)
    if (
        manifest_input_hashes.get("config") != config_sha256
        or manifest_input_hashes.get("matrix_config") != matrix_sha256
    ):
        raise ValueError(f"{label} was produced from different config/matrix bytes")
    configuration = payload.get("configuration")
    if not isinstance(configuration, Mapping) or any(
        configuration.get(key) != value
        for key, value in {
            "config_sha256": config_sha256,
            "matrix_config_sha256": matrix_sha256,
        }.items()
    ):
        raise ValueError(f"{label} configuration provenance is invalid")


def _require_gate3_comparison_contexts(
    payload: Mapping[str, Any],
    *,
    selection: str,
    large_model: str,
    label: str,
) -> None:
    inputs = payload.get("inputs")
    primary = inputs.get("primary_controlled_lightrag") if isinstance(inputs, Mapping) else None
    primary_context = primary.get("context") if isinstance(primary, Mapping) else None
    small = inputs.get("small_backbone_primary_reference") if isinstance(inputs, Mapping) else None
    small_context = small.get("context") if isinstance(small, Mapping) else None
    shared = {
        "dataset": "hotpotqa",
        "selection": selection,
        "retriever": "bm25",
        "method_a": "gcro",
        "method_b": "lightrag_controlled",
    }
    if not isinstance(primary_context, Mapping) or any(
        primary_context.get(key) != value
        for key, value in {**shared, "model_id": large_model}.items()
    ):
        raise ValueError(f"{label} primary comparison context is invalid")
    if not isinstance(small_context, Mapping) or any(
        small_context.get(key) != value
        for key, value in {**shared, "model_id": SMALL_REFERENCE_MODEL}.items()
    ):
        raise ValueError(f"{label} does not preserve the Qwen2.5-7B primary reference")


def _validate_initial_gate3_contract(
    campaign: FullCampaign,
    *,
    expected_status: str,
) -> tuple[Mapping[str, Any], dict[str, Any]]:
    block, expansion = _gate3_expansion_configuration(campaign)
    spec = _gate3_initial_input(campaign)
    initial_ids_path, selection = _validate_gate_selection_contract(campaign, expanded=False)
    experiment = ExperimentConfig.from_files(campaign.paths.config, campaign.paths.matrix)
    expected_config = _gate3_expected_manifest_config(
        experiment,
        question_ids=selection.question_ids,
        analysis_phase="initial_300",
    )
    manifest = validate_artifact(spec.resolved, expected_config=expected_config)
    if manifest.stage != "evaluate_gate_decision" or manifest.record_count != 1:
        raise ValueError("Initial Gate 3 must be one complete evaluate_gate_decision artifact")
    payload = read_json(spec.resolved)
    if not isinstance(payload, Mapping):
        raise ValueError("Initial Gate-3 decision payload must be an object")
    if payload.get("input_hashes") != dict(manifest.input_hashes):
        raise ValueError("Initial Gate-3 payload and sidecar input hashes differ")
    _require_gate3_configuration_hashes(
        payload,
        manifest.input_hashes,
        campaign,
        label="Initial Gate 3",
    )
    protocol = expected_config["frozen_protocol"]
    if (
        payload.get("gate") != "gate3_large_backbone"
        or payload.get("config_hash") != experiment.hash
        or payload.get("frozen_protocol") != protocol
        or payload.get("analysis_phase") != "initial_300"
        or payload.get("interpretation_policy") != "frozen_configured_thresholds_v1"
    ):
        raise ValueError("Initial Gate-3 decision protocol is invalid")
    selection_record = payload.get("selection")
    expected_selection = {
        "path": str(initial_ids_path.resolve()),
        "dataset": "hotpotqa",
        "name": "gate_hotpotqa",
        "root_split": "tune",
        "question_count": 300,
        "ordered_question_ids_sha256": stable_hash(selection.question_ids),
        "question_id_set_sha256": stable_hash(sorted(selection.question_ids)),
    }
    if not isinstance(selection_record, Mapping) or any(
        selection_record.get(key) != value for key, value in expected_selection.items()
    ):
        raise ValueError("Initial Gate-3 selection provenance is invalid")
    if manifest.input_hashes.get("selection_ids") != file_sha256(initial_ids_path):
        raise ValueError("Initial Gate-3 sidecar is not bound to its exact selection IDs")
    decision = payload.get("decision")
    if not isinstance(decision, Mapping) or decision.get("status") != expected_status:
        raise ValueError("Initial Gate-3 status differs from the validated handoff status")
    decision_metadata = decision.get("metadata")
    expected_audit_expansion = {
        "selection": "gate_expanded",
        "root_split": "gate_dev",
        "total_questions": 1000,
        "maximum_expansions": 1,
        "allow_interim_method_changes": False,
        "allow_held_out_test_decision": False,
    }
    if (
        not isinstance(decision_metadata, Mapping)
        or decision_metadata.get("analysis_phase") != "initial_300"
        or decision_metadata.get("primary_comparison") != ["gcro", "lightrag_controlled"]
        or decision_metadata.get("inconclusive_expansion") != expected_audit_expansion
    ):
        raise ValueError("Initial Gate-3 decision metadata changed after preregistration")
    gate3_policy = payload.get("gate3_policy")
    if (
        not isinstance(gate3_policy, Mapping)
        or gate3_policy.get("expansion") != expansion
        or gate3_policy.get("maximum_expansions") != 1
    ):
        raise ValueError("Initial Gate-3 decision does not seal the one-expansion policy")
    large_models = _strings(block.get("backbones"), label="gate3_large_backbone.backbones")
    if len(large_models) != 1:
        raise ValueError("Gate 3 must have one frozen large backbone")
    _require_gate3_comparison_contexts(
        payload,
        selection="gate_hotpotqa",
        large_model=large_models[0],
        label="Initial Gate 3",
    )
    metadata = manifest.metadata or {}
    if any(
        metadata.get(key) != value
        for key, value in {
            "gate": "gate3_large_backbone",
            "dataset": "hotpotqa",
            "selection": "gate_hotpotqa",
            "model_id": large_models[0],
            "retriever": "bm25",
            "methods": list(protocol["methods"]),
            "question_count": 300,
            "question_ids_hash": stable_hash(selection.question_ids),
            "selection_id_set_sha256": stable_hash(sorted(selection.question_ids)),
            "analysis_phase": "initial_300",
        }.items()
    ):
        raise ValueError("Initial Gate-3 sidecar metadata is invalid")
    provenance = {
        "path": str(spec.resolved),
        "sha256": manifest.output_sha256,
        "manifest_path": str(_manifest_path(spec.resolved)),
        "manifest_sha256": file_sha256(_manifest_path(spec.resolved)),
        "analysis_phase": "initial_300",
        "selection": "gate_hotpotqa",
        "question_count": 300,
        "status": expected_status,
    }
    return payload, provenance


def _validate_gate3_expansion_contract(
    campaign: FullCampaign,
    *,
    initial_payload: Mapping[str, Any],
    initial_provenance: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    spec = campaign.gate3_expansion_decision
    if spec is None:
        raise ValueError(
            "Initial Gate 3 is inconclusive; supply the completed dev-1000 decision with "
            "--gate3-expansion-decision before any Phase D/E/F execution"
        )
    if not _inside(spec.resolved, campaign.paths.root):
        raise ValueError("Gate-3 expansion decision escapes the campaign root")
    initial_path = Path(str(initial_provenance["path"])).resolve()
    if spec.resolved == initial_path:
        raise ValueError("Initial and expanded Gate-3 decisions must be distinct artifacts")

    block, expansion = _gate3_expansion_configuration(campaign)
    initial_ids_path, initial_selection = _validate_gate_selection_contract(
        campaign, expanded=False
    )
    expansion_ids_path, expanded_selection = _validate_gate_selection_contract(
        campaign, expanded=True
    )
    if expanded_selection.question_ids[:300] != initial_selection.question_ids:
        raise ValueError("Gate-3 expansion is not the frozen HotpotQA tune 300-to-1000 prefix")

    experiment = ExperimentConfig.from_files(campaign.paths.config, campaign.paths.matrix)
    expected_config = _gate3_expected_manifest_config(
        experiment,
        question_ids=expanded_selection.question_ids,
        analysis_phase="inconclusive_expansion_1000",
    )
    manifest = validate_artifact(spec.resolved, expected_config=expected_config)
    if manifest.stage != "evaluate_gate_decision" or manifest.record_count != 1:
        raise ValueError("Gate-3 expansion must be one complete evaluate_gate_decision artifact")
    payload = read_json(spec.resolved)
    if not isinstance(payload, Mapping):
        raise ValueError("Gate-3 expansion decision payload must be an object")
    if payload.get("input_hashes") != dict(manifest.input_hashes):
        raise ValueError("Gate-3 expansion payload and sidecar input hashes differ")
    _require_gate3_configuration_hashes(
        payload,
        manifest.input_hashes,
        campaign,
        label="Gate-3 expansion",
    )
    if (
        payload.get("gate") != "gate3_large_backbone"
        or payload.get("config_hash") != experiment.hash
        or payload.get("frozen_protocol") != expected_config["frozen_protocol"]
        or payload.get("analysis_phase") != "inconclusive_expansion_1000"
        or payload.get("interpretation_policy") != "frozen_configured_thresholds_v1"
    ):
        raise ValueError("Gate-3 expansion decision protocol is invalid")
    selection_record = payload.get("selection")
    expected_selection = {
        "path": str(expansion_ids_path.resolve()),
        "dataset": "hotpotqa",
        "name": "gate_expanded",
        "root_split": "gate_dev",
        "question_count": 1000,
        "ordered_question_ids_sha256": stable_hash(expanded_selection.question_ids),
        "question_id_set_sha256": stable_hash(sorted(expanded_selection.question_ids)),
    }
    if not isinstance(selection_record, Mapping) or any(
        selection_record.get(key) != value for key, value in expected_selection.items()
    ):
        raise ValueError("Gate-3 expansion selection provenance is invalid")
    expected_initial_sha = str(initial_provenance["sha256"])
    expected_initial_manifest_sha = str(initial_provenance["manifest_sha256"])
    required_input_hashes = {
        "selection_ids": file_sha256(expansion_ids_path),
        "initial_gate3_decision": expected_initial_sha,
        "initial_gate3_decision_manifest": expected_initial_manifest_sha,
    }
    if any(manifest.input_hashes.get(key) != value for key, value in required_input_hashes.items()):
        raise ValueError("Gate-3 expansion is not SHA-bound to its selection and initial decision")
    artifacts = payload.get("input_artifacts")
    initial_artifact = (
        artifacts.get("initial_gate3_decision") if isinstance(artifacts, Mapping) else None
    )
    if not isinstance(initial_artifact, Mapping) or any(
        initial_artifact.get(key) != value
        for key, value in {
            "path": str(initial_path),
            "sha256": expected_initial_sha,
            "manifest_path": str(_manifest_path(initial_path)),
            "manifest_sha256": expected_initial_manifest_sha,
            "stage": "evaluate_gate_decision",
            "record_count": 1,
        }.items()
    ):
        raise ValueError("Gate-3 expansion input-artifact provenance does not match initial Gate 3")
    decision = payload.get("decision")
    if not isinstance(decision, Mapping):
        raise ValueError("Gate-3 expansion lacks its final decision")
    final_status = str(decision.get("status", ""))
    if final_status not in {"continue", "pivot", "diagnose", "inconclusive"}:
        raise ValueError(f"Unknown final Gate-3 expansion status: {final_status!r}")
    decision_metadata = decision.get("metadata")
    expected_audit_expansion = {
        "selection": "gate_expanded",
        "root_split": "gate_dev",
        "total_questions": 1000,
        "maximum_expansions": 1,
        "allow_interim_method_changes": False,
        "allow_held_out_test_decision": False,
    }
    if (
        not isinstance(decision_metadata, Mapping)
        or decision_metadata.get("analysis_phase") != "inconclusive_expansion_1000"
        or decision_metadata.get("primary_comparison") != ["gcro", "lightrag_controlled"]
        or decision_metadata.get("inconclusive_expansion") != expected_audit_expansion
    ):
        raise ValueError("Gate-3 expansion decision metadata permits protocol drift")
    if final_status == "inconclusive":
        action = str(decision.get("required_action", ""))
        if "Stop the Gate analysis" not in action or "do not expand again" not in action:
            raise ValueError(
                "A second inconclusive Gate 3 must terminate without another expansion"
            )
    gate3_policy = payload.get("gate3_policy")
    if (
        not isinstance(gate3_policy, Mapping)
        or gate3_policy.get("expansion") != expansion
        or gate3_policy.get("maximum_expansions") != 1
    ):
        raise ValueError("Gate-3 expansion does not preserve the maximum-expansions=1 policy")
    large_models = _strings(block.get("backbones"), label="gate3_large_backbone.backbones")
    if len(large_models) != 1:
        raise ValueError("Gate 3 must have one frozen large backbone")
    _require_gate3_comparison_contexts(
        payload,
        selection="gate_expanded",
        large_model=large_models[0],
        label="Gate-3 expansion",
    )
    initial_inputs = initial_payload.get("inputs")
    initial_small = (
        initial_inputs.get("small_backbone_primary_reference")
        if isinstance(initial_inputs, Mapping)
        else None
    )
    initial_small_context = (
        initial_small.get("context") if isinstance(initial_small, Mapping) else None
    )
    if (
        not isinstance(initial_small_context, Mapping)
        or initial_small_context.get("model_id") != SMALL_REFERENCE_MODEL
    ):
        raise ValueError("Initial Gate 3 lacks the sealed Qwen2.5-7B reference")
    metadata = manifest.metadata or {}
    if any(
        metadata.get(key) != value
        for key, value in {
            "gate": "gate3_large_backbone",
            "dataset": "hotpotqa",
            "selection": "gate_expanded",
            "model_id": large_models[0],
            "retriever": "bm25",
            "methods": list(expected_config["frozen_protocol"]["methods"]),
            "question_count": 1000,
            "question_ids_hash": stable_hash(expanded_selection.question_ids),
            "selection_id_set_sha256": stable_hash(sorted(expanded_selection.question_ids)),
            "analysis_phase": "inconclusive_expansion_1000",
        }.items()
    ):
        raise ValueError("Gate-3 expansion sidecar metadata is invalid")
    provenance = {
        "path": str(spec.resolved),
        "sha256": manifest.output_sha256,
        "manifest_path": str(_manifest_path(spec.resolved)),
        "manifest_sha256": file_sha256(_manifest_path(spec.resolved)),
        "analysis_phase": "inconclusive_expansion_1000",
        "selection": "gate_expanded",
        "question_count": 1000,
        "status": final_status,
        "initial_gate3_decision_sha256": expected_initial_sha,
        "initial_gate3_decision_manifest_sha256": expected_initial_manifest_sha,
    }
    return final_status, provenance


def _validate_gate3_handoff(
    campaign: FullCampaign,
    gate_statuses: Mapping[str, str],
) -> dict[str, Any]:
    """Resolve initial Gate 3 through at most one preregistered dev-1000 expansion."""

    initial_key = "gate3_large_backbone:hotpotqa"
    initial_status = gate_statuses.get(initial_key)
    if initial_status is None:
        raise ValueError("Validated gate statuses lack the HotpotQA Gate-3 stratum")
    initial_payload, initial_provenance = _validate_initial_gate3_contract(
        campaign,
        expected_status=initial_status,
    )
    expansion_required = initial_status == "inconclusive"
    if not expansion_required:
        if campaign.gate3_expansion_decision is not None:
            raise ValueError(
                "--gate3-expansion-decision is forbidden unless initial Gate 3 is inconclusive"
            )
        final_status = initial_status
        expansion_provenance = None
    else:
        final_status, expansion_provenance = _validate_gate3_expansion_contract(
            campaign,
            initial_payload=initial_payload,
            initial_provenance=initial_provenance,
        )
    return {
        "validation_status": "validated",
        "initial_status": initial_status,
        "final_status": final_status,
        "expansion_required": expansion_required,
        "expansion_supplied": campaign.gate3_expansion_decision is not None,
        "expansion_count": 1 if expansion_provenance is not None else 0,
        "maximum_expansions": 1,
        "second_expansion_allowed": False,
        "initial_decision": initial_provenance,
        "expansion_decision": expansion_provenance,
    }


def _validate_gate_handoff(
    campaign: FullCampaign,
) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, Any]]]:
    """Return effective statuses, immutable initial statuses, and all handoffs."""

    initial_statuses = _validate_gate_inputs(campaign)
    handoffs = {
        "gate1": _validate_gate12_handoff(
            campaign,
            initial_statuses,
            gate="gate1_constraint_validity",
        ),
        "gate2": _validate_gate12_handoff(
            campaign,
            initial_statuses,
            gate="gate2_graph_contribution",
        ),
        "gate3": _validate_gate3_handoff(campaign, initial_statuses),
    }
    effective_statuses = dict(initial_statuses)
    for gate, handoff_name in (
        ("gate1_constraint_validity", "gate1"),
        ("gate2_graph_contribution", "gate2"),
        ("gate3_large_backbone", "gate3"),
    ):
        effective_statuses[GATE_STATUS_KEYS[gate]] = str(handoffs[handoff_name]["final_status"])
    return effective_statuses, initial_statuses, handoffs


def _artifact_pair_state(spec: InputSpec) -> str:
    states = (spec.resolved.is_file(), _manifest_path(spec.resolved).is_file())
    if states == (True, True):
        return "complete"
    if states == (False, False):
        return "missing"
    raise ValueError(f"Partial Gate handoff artifact exists: {spec.resolved}")


def _gate_handoffs_for_snapshot(
    campaign: FullCampaign,
    *,
    inspect_state: bool,
    dry_run: bool,
) -> tuple[
    dict[str, str | None],
    dict[str, str | None],
    dict[str, dict[str, Any]],
]:
    expansion_specs = {
        "gate1": campaign.gate1_expansion_decision,
        "gate2": campaign.gate2_expansion_decision,
        "gate3": campaign.gate3_expansion_decision,
    }

    def unresolved(validation_status: str) -> dict[str, dict[str, Any]]:
        return {
            gate: {
                "validation_status": validation_status,
                "initial_status": None,
                "final_status": None,
                "expansion_required": None,
                "expansion_supplied": spec is not None,
                "expansion_count": None,
                "maximum_expansions": 1,
                "second_expansion_allowed": False,
            }
            for gate, spec in expansion_specs.items()
        }

    empty_statuses = {value: None for value in GATE_STATUS_KEYS.values()}
    if not inspect_state:
        return dict(empty_statuses), dict(empty_statuses), unresolved("not_inspected")
    gate_states = [_artifact_pair_state(spec) for spec in campaign.gate_inputs]
    expansion_states = {
        gate: _artifact_pair_state(spec) if spec is not None else "not_supplied"
        for gate, spec in expansion_specs.items()
    }
    if all(state == "complete" for state in gate_states):
        effective, initial, handoffs = _validate_gate_handoff(campaign)
        return effective, initial, handoffs
    if not dry_run:
        # Reuse the strict validator for its precise missing/stale-artifact error.
        _validate_gate_handoff(campaign)
        raise AssertionError("Strict Gate handoff validation unexpectedly returned")
    handoffs = unresolved("pending_initial_gate_artifacts")
    for gate, state in expansion_states.items():
        handoffs[gate]["expansion_input_state"] = state
    return dict(empty_statuses), dict(empty_statuses), handoffs


def _selected_tasks(campaign: FullCampaign, phase: str) -> list[CampaignTask]:
    return [task for task in campaign.tasks if phase == "all" or task.phase == phase]


def _file_fingerprint(path: Path) -> str | None:
    return file_sha256(path) if path.is_file() else None


def campaign_snapshot(
    campaign: FullCampaign,
    *,
    phase: str,
    dry_run: bool,
    inspect_state: bool = True,
) -> dict[str, Any]:
    gate_statuses, initial_gate_statuses, gate_handoffs = _gate_handoffs_for_snapshot(
        campaign,
        inspect_state=inspect_state,
        dry_run=dry_run,
    )
    gate1_handoff = gate_handoffs["gate1"]
    gate2_handoff = gate_handoffs["gate2"]
    gate3_handoff = gate_handoffs["gate3"]
    selected = _selected_tasks(campaign, phase)
    commands: list[dict[str, Any]] = []
    for task in selected:
        condition_state = _condition_state(task) if inspect_state else "not_inspected"
        status = observe_task(campaign, task) if inspect_state else "not_inspected"
        argv = _effective_argv(task) if inspect_state else list(task.argv)
        entrypoint = Path(argv[1]) if len(argv) > 1 and argv[1].endswith(".py") else None
        dag_stage = (
            campaign.dag["stages"].get(task.dag_stage, {}) if task.dag_stage is not None else {}
        )
        commands.append(
            {
                "task_id": task.task_id,
                "phase": task.phase,
                "dag_stage": task.dag_stage,
                "dag_depends_on": list(dag_stage.get("depends_on", [])),
                "category": task.category,
                "status": status,
                "execution_policy": task.execution_policy,
                "condition": task.condition,
                "condition_state": condition_state,
                "argv": argv,
                "conditional_args": [asdict(value) for value in task.conditional_args],
                "wrapped_argv": (
                    _wrapped_argv(campaign, task, effective_argv=argv)
                    if task.argv and task.execution_policy == "automatic"
                    else []
                ),
                "cwd": str(campaign.paths.project),
                "environment": dict(task.environment),
                "entrypoint_sha256": (
                    _file_fingerprint(entrypoint) if entrypoint is not None else None
                ),
                "outputs": [asdict(value) for value in task.outputs],
                "required_inputs": [asdict(value) for value in task.required_inputs],
                "dependencies": list(task.dependencies),
                "checkpoint_roots": list(task.checkpoint_roots),
                "blockers": list(task.blockers),
                "experiment_blocks": list(task.experiment_blocks),
                "context": task.context,
            }
        )
    core = [
        {
            key: row[key]
            for key in (
                "task_id",
                "phase",
                "dag_stage",
                "argv",
                "conditional_args",
                "environment",
                "outputs",
                "required_inputs",
                "dependencies",
                "execution_policy",
                "condition",
                "experiment_blocks",
                "entrypoint_sha256",
            )
        }
        for row in commands
    ]
    annotation_hashes = {
        key: {"path": str(path), "sha256": _file_fingerprint(path)}
        for key, path in sorted(campaign.annotations.items())
    }
    gate_hashes = {
        spec.path: {
            "artifact_sha256": _file_fingerprint(spec.resolved),
            "manifest_sha256": _file_fingerprint(_manifest_path(spec.resolved)),
        }
        for spec in campaign.gate_inputs
    }
    expansion_specs = {
        "gate1": campaign.gate1_expansion_decision,
        "gate2": campaign.gate2_expansion_decision,
        "gate3": campaign.gate3_expansion_decision,
    }
    expansion_hashes = {
        gate: (
            {
                "path": spec.path,
                "artifact_sha256": _file_fingerprint(spec.resolved),
                "manifest_sha256": _file_fingerprint(_manifest_path(spec.resolved)),
            }
            if spec is not None
            else None
        )
        for gate, spec in expansion_specs.items()
    }
    diagnostic_override = PROJECT_ROOT / "configs" / "self_extraction_32b.override.yaml"
    fingerprint = stable_hash(
        {
            "config": file_sha256(campaign.paths.config),
            "matrix": file_sha256(campaign.paths.matrix),
            "dag": file_sha256(campaign.paths.dag),
            "official_config": _file_fingerprint(campaign.paths.official_config),
            "annotations": annotation_hashes,
            "gate_inputs": gate_hashes,
            "gate_expansion_decisions": expansion_hashes,
            "gate_handoffs": gate_handoffs,
            "diagnostic_override": file_sha256(diagnostic_override),
            "workers": campaign.workers,
            "resume": campaign.resume,
            "phase": phase,
            "mode": "dry_run" if dry_run else "execution",
            "commands": core,
        }
    )
    blocked = [row for row in commands if row["execution_policy"] == "human_blocked"]
    return {
        "schema_version": "gcro-full-formal-campaign-v1",
        "artifact_kind": "gcro_post_gate_full_campaign_plan",
        "mode": "dry_run_no_child_commands" if dry_run else "pre_execution_plan",
        "plan_fingerprint": fingerprint,
        "phase": phase,
        "subprocess_protocol": "argv_list_shell_false_via_run_with_evidence",
        "failure_policy": "stop_on_first_nonzero_or_invalid_or_stale_artifact",
        "reuse_policy": (
            "validate_manifest_and_sha256;never_overwrite_complete_or_partial_outputs;"
            "resume_only_exact_checkpoints"
        ),
        "gate_policy": (
            "validate_all_gate_artifacts_before_any_post_gate_execution;"
            "each_initial_inconclusive_requires_one_sha_bound_dev1000_decision;"
            "each_non_inconclusive_forbids_expansion;maximum_expansions_per_gate=1;"
            "effective_final_diagnose_triggers_only_the_registered_self_extraction_branch"
        ),
        "human_policy": (
            "export_blind_packet_and_sealed_key_only;never_create_labels;"
            "label_dependent_evaluation_is_human_blocked"
        ),
        "paths": {key: str(value) for key, value in asdict(campaign.paths).items()},
        "configuration": {
            "base_sha256": file_sha256(campaign.paths.config),
            "matrix_sha256": file_sha256(campaign.paths.matrix),
            "dag_sha256": file_sha256(campaign.paths.dag),
            "official_config_sha256": _file_fingerprint(campaign.paths.official_config),
            "annotations": annotation_hashes,
            "gate_input_hashes": gate_hashes,
            "gate_expansion_decision_hashes": expansion_hashes,
            "gate1_expansion_decision_hashes": expansion_hashes["gate1"],
            "gate2_expansion_decision_hashes": expansion_hashes["gate2"],
            "gate3_expansion_decision_hashes": expansion_hashes["gate3"],
            "gate_handoffs": gate_handoffs,
            "diagnostic_override": {
                "path": str(diagnostic_override),
                "sha256": file_sha256(diagnostic_override),
            },
        },
        "gate_inputs": [asdict(value) for value in campaign.gate_inputs],
        "gate1_expansion_decision": (
            asdict(campaign.gate1_expansion_decision)
            if campaign.gate1_expansion_decision is not None
            else None
        ),
        "gate2_expansion_decision": (
            asdict(campaign.gate2_expansion_decision)
            if campaign.gate2_expansion_decision is not None
            else None
        ),
        "gate3_expansion_decision": (
            asdict(campaign.gate3_expansion_decision)
            if campaign.gate3_expansion_decision is not None
            else None
        ),
        "initial_gate_statuses": initial_gate_statuses,
        "gate_statuses": gate_statuses,
        "gate_handoffs": gate_handoffs,
        "gate1_handoff": gate1_handoff,
        "gate2_handoff": gate2_handoff,
        "gate3_handoff": gate3_handoff,
        "gate1_final_status": gate1_handoff["final_status"],
        "gate2_final_status": gate2_handoff["final_status"],
        "gate3_final_status": gate3_handoff["final_status"],
        "coverage": campaign.coverage,
        "task_counts": {
            "total": len(commands),
            "automatic": sum(row["execution_policy"] == "automatic" for row in commands),
            "human_blocked": len(blocked),
            "conditional": sum(row["condition"] is not None for row in commands),
            "by_phase": {value: sum(row["phase"] == value for row in commands) for value in PHASES},
        },
        "commands": commands,
        "human_blocked_tasks": blocked,
    }


def _publish_plan(path: Path, snapshot: Mapping[str, Any]) -> str:
    path = path.expanduser().resolve()
    if not _inside(path):
        raise ValueError("--plan-output must live inside the fixed campaign /data root")
    config = {
        "plan_fingerprint": snapshot["plan_fingerprint"],
        "phase": snapshot["phase"],
        "mode": snapshot["mode"],
    }
    state = (path.is_file(), _manifest_path(path).is_file())
    if state == (True, True):
        manifest = validate_artifact(path, expected_config=config)
        if manifest.stage != "full_campaign_plan":
            raise ValueError(f"Existing plan has the wrong artifact stage: {path}")
        if read_json(path).get("plan_fingerprint") != snapshot["plan_fingerprint"]:
            raise ValueError(f"Existing plan fingerprint differs: {path}")
        return "validated_reusable"
    if state != (False, False):
        raise ValueError(f"Partial campaign-plan artifact exists: {path}")
    input_hashes = {
        "base_config": str(snapshot["configuration"]["base_sha256"]),
        "experiment_matrix": str(snapshot["configuration"]["matrix_sha256"]),
        "artifact_dag": str(snapshot["configuration"]["dag_sha256"]),
        "diagnostic_override": str(snapshot["configuration"]["diagnostic_override"]["sha256"]),
    }
    for index, hashes in enumerate(snapshot["configuration"]["gate_input_hashes"].values()):
        for label in ("artifact_sha256", "manifest_sha256"):
            value = hashes[label]
            if value is not None:
                input_hashes[f"gate_{index}:{label}"] = str(value)
    expansion_hashes = snapshot["configuration"].get("gate_expansion_decision_hashes")
    if not isinstance(expansion_hashes, Mapping):
        raise ValueError("Campaign plan has malformed Gate expansion provenance")
    for gate in ("gate1", "gate2", "gate3"):
        hashes = expansion_hashes.get(gate)
        if hashes is None:
            continue
        if not isinstance(hashes, Mapping):
            raise ValueError(f"Campaign plan has malformed {gate} expansion provenance")
        for label in ("artifact_sha256", "manifest_sha256"):
            value = hashes.get(label)
            if value is not None:
                input_hashes[f"{gate}_expansion:{label}"] = str(value)
    write_json_artifact(
        path,
        dict(snapshot),
        stage="full_campaign_plan",
        config=config,
        input_hashes=input_hashes,
        metadata={
            "executes_children": snapshot["mode"] != "dry_run_no_child_commands",
            "task_count": snapshot["task_counts"]["total"],
            "human_blocked_count": snapshot["task_counts"]["human_blocked"],
        },
    )
    return "written"


def _default_plan_output(
    campaign: FullCampaign,
    snapshot: Mapping[str, Any],
    *,
    phase: str,
    dry_run: bool,
) -> Path:
    mode = "dry_run" if dry_run else "execution"
    return (
        campaign.paths.evidence
        / "full_campaign_plans"
        / f"{mode}.phase_{phase}.{str(snapshot['plan_fingerprint'])[:16]}.json"
    )


def _execute_campaign_locked(campaign: FullCampaign, *, phase: str) -> dict[str, Any]:
    gate_statuses, initial_gate_statuses, gate_handoffs = _validate_gate_handoff(campaign)
    gate1_handoff = gate_handoffs["gate1"]
    gate2_handoff = gate_handoffs["gate2"]
    gate3_handoff = gate_handoffs["gate3"]
    _validate_official_adapter_config(campaign)
    if not campaign.paths.python.is_file() or not os.access(campaign.paths.python, os.X_OK):
        raise FileNotFoundError(campaign.paths.python)
    if not campaign.paths.minicheck_python.is_file() or not os.access(
        campaign.paths.minicheck_python, os.X_OK
    ):
        raise FileNotFoundError(campaign.paths.minicheck_python)
    selected = _selected_tasks(campaign, phase)
    selected_ids = {task.task_id for task in selected}
    settled: set[str] = set()
    result: dict[str, Any] = {
        "executed": 0,
        "reused": 0,
        "condition_skipped": 0,
        "human_blocked": 0,
        "plan_only": 0,
        "human_blocked_tasks": [],
        "initial_gate_statuses": initial_gate_statuses,
        "gate_statuses": gate_statuses,
        "gate_handoffs": gate_handoffs,
        "gate1_handoff": gate1_handoff,
        "gate2_handoff": gate2_handoff,
        "gate3_handoff": gate3_handoff,
        "gate1_final_status": gate1_handoff["final_status"],
        "gate2_final_status": gate2_handoff["final_status"],
        "gate3_final_status": gate3_handoff["final_status"],
    }
    for task in selected:
        missing = [
            dependency
            for dependency in task.dependencies
            if dependency in selected_ids and dependency not in settled
        ]
        if missing:
            raise RuntimeError(f"Task {task.task_id} has unsettled DAG dependencies: {missing}")
        state = observe_task(campaign, task)
        if state == "validated_reusable":
            for private in task.private_outputs:
                Path(private).chmod(0o600)
            result["reused"] += 1
            settled.add(task.task_id)
            continue
        if state == "condition_not_met":
            result["condition_skipped"] += 1
            settled.add(task.task_id)
            continue
        if state == "human_labels_required":
            result["human_blocked"] += 1
            result["human_blocked_tasks"].append(
                {"task_id": task.task_id, "blockers": task.blockers}
            )
            settled.add(task.task_id)
            continue
        if state == "plan_only":
            result["plan_only"] += 1
            settled.add(task.task_id)
            continue
        if state == "invalid_partial_output":
            raise RuntimeError(f"Refusing to overwrite partial canonical output for {task.task_id}")
        if state == "checkpoint_requires_resume":
            raise RuntimeError(
                f"Task {task.task_id} has checkpoints; pass --resume to validate/reuse them"
            )
        condition = _condition_state(task)
        if condition == "unknown":
            raise RuntimeError(f"Task {task.task_id} condition is unresolved after dependencies")
        for required in _effective_inputs(task):
            _validate_input(required)
        _ensure_executor_config(task)
        environment = os.environ.copy()
        environment.update(task.environment)
        completed = subprocess.run(
            _wrapped_argv(campaign, task),
            cwd=campaign.paths.project,
            env=environment,
            shell=False,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"Full campaign stopped: {task.task_id} exited {completed.returncode}"
            )
        if observe_task(campaign, task) != "validated_reusable":
            raise RuntimeError(
                f"Full campaign stopped: {task.task_id} did not publish complete validated outputs"
            )
        for private in task.private_outputs:
            Path(private).chmod(0o600)
        result["executed"] += 1
        settled.add(task.task_id)
    return result


def execute_campaign(campaign: FullCampaign, *, phase: str) -> dict[str, Any]:
    lock_path = campaign.paths.environment / EXECUTION_LOCK_NAME
    with _single_writer_execution_lock(lock_path, campaign_kind="post_gate_full", phase=phase):
        return _execute_campaign_locked(campaign, phase=phase)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix",
        type=Path,
        default=PROJECT_ROOT / "configs" / "experiment_matrix.yaml",
    )
    parser.add_argument(
        "--dag",
        type=Path,
        default=PROJECT_ROOT / "configs" / "artifact_dag.yaml",
    )
    parser.add_argument(
        "--official-config",
        type=Path,
        required=True,
        help="Pinned official GraphRAG/LightRAG adapter JSON under the campaign /data root.",
    )
    parser.add_argument(
        "--minicheck-python",
        type=Path,
        default=Path("/home/gaiyiming/miniconda3/envs/qwen3next/bin/python"),
    )
    parser.add_argument(
        "--minicheck-cache",
        type=Path,
        default=Path("/data/huggingface/hub"),
    )
    parser.add_argument("--workers", type=_positive_int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--phase", choices=(*PHASES, "all"), default="all")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Publish only the auditable command plan; execute no child command.",
    )
    parser.add_argument("--plan-output", type=Path)
    parser.add_argument("--router-annotations", type=Path)
    parser.add_argument("--kg-annotations", type=Path)
    parser.add_argument("--global-reliability-annotations", type=Path)
    parser.add_argument(
        "--gate1-expansion-decision",
        type=Path,
        help=(
            "Required exactly when the initial Gate-1 decision is inconclusive; must be "
            "the canonical manifest-backed one-time HotpotQA dev-1000 decision."
        ),
    )
    parser.add_argument(
        "--gate2-expansion-decision",
        type=Path,
        help=(
            "Required exactly when the initial Gate-2 decision is inconclusive; must be "
            "the canonical manifest-backed one-time HotpotQA dev-1000 decision."
        ),
    )
    parser.add_argument(
        "--gate3-expansion-decision",
        type=Path,
        help=(
            "Required exactly when the initial Gate-3 decision is inconclusive; must be "
            "the manifest-backed one-time HotpotQA dev-1000 decision."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    campaign = build_campaign(
        config_path=args.config,
        matrix_path=args.matrix,
        dag_path=args.dag,
        python=Path(sys.executable),
        minicheck_python=args.minicheck_python,
        minicheck_cache=args.minicheck_cache,
        official_config=args.official_config,
        workers=args.workers,
        resume=args.resume,
        router_annotations=args.router_annotations,
        kg_annotations=args.kg_annotations,
        global_reliability_annotations=args.global_reliability_annotations,
        gate1_expansion_decision=args.gate1_expansion_decision,
        gate2_expansion_decision=args.gate2_expansion_decision,
        gate3_expansion_decision=args.gate3_expansion_decision,
    )
    snapshot = campaign_snapshot(
        campaign,
        phase=args.phase,
        dry_run=args.dry_run,
        inspect_state=True,
    )
    plan_output = args.plan_output or _default_plan_output(
        campaign,
        snapshot,
        phase=args.phase,
        dry_run=args.dry_run,
    )
    plan_status = _publish_plan(plan_output, snapshot)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run_no_child_commands",
                    "plan": str(plan_output.resolve()),
                    "plan_status": plan_status,
                    "plan_fingerprint": snapshot["plan_fingerprint"],
                    "task_counts": snapshot["task_counts"],
                    "human_blocked_tasks": [
                        row["task_id"] for row in snapshot["human_blocked_tasks"]
                    ],
                    "initial_gate_statuses": snapshot["initial_gate_statuses"],
                    "gate_statuses": snapshot["gate_statuses"],
                    "gate_handoffs": snapshot["gate_handoffs"],
                    "gate1_handoff": snapshot["gate1_handoff"],
                    "gate2_handoff": snapshot["gate2_handoff"],
                    "gate3_handoff": snapshot["gate3_handoff"],
                    "gate1_final_status": snapshot["gate1_final_status"],
                    "gate2_final_status": snapshot["gate2_final_status"],
                    "gate3_final_status": snapshot["gate3_final_status"],
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return
    result = execute_campaign(campaign, phase=args.phase)
    print(
        json.dumps(
            {
                "mode": "campaign_execution",
                "phase": args.phase,
                "plan": str(plan_output.resolve()),
                "plan_status": plan_status,
                **result,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
