from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.run_campaign as campaign_module
from gcro.config import ExperimentConfig
from gcro.data import build_split_bundle, write_split_bundle
from gcro.exceptions import ArtifactError
from gcro.experiments.gates import frozen_gate_protocol
from gcro.io import file_sha256, stable_hash, write_json_artifact
from scripts.run_campaign import (
    CAMPAIGN_ROOT,
    CampaignPaths,
    CampaignTask,
    OutputSpec,
    build_campaign,
    build_gate3_expansion_campaign,
    campaign_snapshot,
    observe_task,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = CAMPAIGN_ROOT / "environment" / "venv" / "bin" / "python"
OFFICIAL_ADAPTER_CONFIG = (
    CAMPAIGN_ROOT / "environment" / "official-baselines" / "official_adapters.json"
)


def _campaign(
    *,
    workers: int = 4,
    small_reference: str | None = None,
    resume: bool = False,
    official_adapter_config: Path | None = None,
):
    return build_campaign(
        config_path=PROJECT_ROOT / "configs" / "base.yaml",
        matrix_path=PROJECT_ROOT / "configs" / "experiment_matrix.yaml",
        dag_path=PROJECT_ROOT / "configs" / "artifact_dag.yaml",
        python=PYTHON,
        workers=workers,
        resume=resume,
        gate3_small_reference_model=small_reference,
        official_adapter_config=official_adapter_config,
    )


def test_phase_ab_coverage_is_derived_from_the_frozen_matrix() -> None:
    campaign = _campaign()

    assert len(campaign.selection_pairs) == 18
    assert len(campaign.retrieval_pairs) == 4
    assert len(campaign.graph_pairs) == 4
    assert len(campaign.graph_contexts) == 8
    assert len(campaign.no_graph_contexts) == 2
    assert len(campaign.no_path_contexts) == 1
    assert ("hotpotqa", "gate_hotpotqa") in campaign.retrieval_pairs
    assert ("2wikimultihopqa", "gate_hotpotqa") not in campaign.selection_pairs
    assert all(
        context.selection in {"tune", "gate_hotpotqa", "backbone_32b"}
        for context in [
            *campaign.graph_contexts,
            *campaign.no_graph_contexts,
            *campaign.no_path_contexts,
        ]
    )
    assert not any(
        context.selection == "test"
        for context in [
            *campaign.graph_contexts,
            *campaign.no_graph_contexts,
            *campaign.no_path_contexts,
        ]
    )
    assert {
        (context.dataset, context.selection, context.model) for context in campaign.no_path_contexts
    } == {
        ("hotpotqa", "gate_hotpotqa", "llama3-8b-instruct"),
    }

    phase_counts = {
        phase: sum(task.phase == phase for task in campaign.tasks) for phase in ("A", "B", "C")
    }
    assert phase_counts == {"A": 19, "B": 25, "C": 18}
    assert len({task.task_id for task in campaign.tasks}) == len(campaign.tasks)


def test_every_automatic_command_is_evidenced_and_every_output_is_on_data() -> None:
    campaign = _campaign(workers=7)
    snapshot = campaign_snapshot(campaign, phase="all", dry_run=True, inspect_state=False)
    execution_snapshot = campaign_snapshot(
        campaign, phase="all", dry_run=False, inspect_state=False
    )

    assert snapshot["subprocess_protocol"] == "argv_list_shell_false_via_run_with_evidence"
    assert snapshot["plan_fingerprint"] != execution_snapshot["plan_fingerprint"]
    for command in snapshot["commands"]:
        assert "--limit" not in command["argv"]
        for output in command["outputs"]:
            assert Path(output["path"]).is_relative_to(CAMPAIGN_ROOT)
        if command["execution_policy"] == "automatic":
            wrapped = command["wrapped_argv"]
            assert wrapped[1].endswith("/scripts/run_with_evidence.py")
            assert "--ledger" in wrapped
            assert "--log-dir" in wrapped
            assert wrapped[wrapped.index("--") + 1 :] == command["argv"]

    worker_categories = {
        "extract_fixed_7b_graph",
        "generate_candidates_graph",
        "generate_candidates_no_graph",
        "generate_candidates_graph_no_path",
        "restricted_regeneration_standard",
        "restricted_regeneration_no_path_information",
    }
    for command in snapshot["commands"]:
        if command["category"] in worker_categories or command["category"].endswith("_baselines"):
            argv = command["argv"]
            assert argv[argv.index("--workers") + 1] == "7"


def test_global_tuner_command_is_the_exact_pooled_tune_grid() -> None:
    campaign = _campaign()
    task = next(task for task in campaign.tasks if task.task_id == "b90_tune_global_scorer")
    argv = task.argv

    assert [argv[index + 1] for index, value in enumerate(argv) if value == "--dataset"] == [
        "hotpotqa",
        "2wikimultihopqa",
        "musique",
    ]
    assert [argv[index + 1] for index, value in enumerate(argv) if value == "--model"] == [
        "llama3-8b-instruct",
        "qwen2.5-7b-instruct",
    ]
    assert argv[argv.index("--retriever") + 1] == "bm25"
    assert "--limit" not in argv
    assert task.context["selection"] == "tune"
    assert task.outputs[0].path == str(
        CAMPAIGN_ROOT / "artifacts" / "scoring" / "global_pooled_tune" / "weights.json"
    )


def test_worker_count_changes_scheduling_only_not_scientific_targets() -> None:
    serial = _campaign(workers=1)
    parallel = _campaign(workers=8)

    assert serial.config.hash == parallel.config.hash
    assert [task.task_id for task in serial.tasks] == [task.task_id for task in parallel.tasks]
    assert [[output.path for output in task.outputs] for task in serial.tasks] == [
        [output.path for output in task.outputs] for task in parallel.tasks
    ]
    assert serial.graph_contexts == parallel.graph_contexts
    assert serial.no_graph_contexts == parallel.no_graph_contexts
    assert serial.no_path_contexts == parallel.no_path_contexts


def test_gate_plan_executes_gate12_but_never_guesses_gate3_reference() -> None:
    campaign = _campaign()
    phase_c = [task for task in campaign.tasks if task.phase == "C"]

    assert phase_c
    assert sum(task.execution_policy == "automatic" for task in phase_c) == 7
    assert all(
        task.execution_policy == "automatic"
        for task in phase_c
        if task.category.startswith(("gate1_", "gate2_"))
    )
    decisions = [task for task in phase_c if task.category == "gate3_evaluation"]
    assert len(decisions) == 2
    assert {task.context["small_backbone_model"] for task in decisions} == {
        "llama3-8b-instruct",
        "qwen2.5-7b-instruct",
    }
    assert all(task.alternative_group for task in decisions)
    assert all(
        "select exactly one primary small-backbone reference" in " ".join(task.blockers)
        for task in decisions
    )

    selected = _campaign(small_reference="llama3-8b-instruct")
    selected_decisions = [task for task in selected.tasks if task.category == "gate3_evaluation"]
    assert len(selected_decisions) == 1
    assert {task.context["small_backbone_model"] for task in selected_decisions} == {
        "llama3-8b-instruct"
    }
    assert len(selected.graph_contexts) == 8
    assert len(selected.no_graph_contexts) == 2

    executable = build_campaign(
        config_path=PROJECT_ROOT / "configs" / "base.yaml",
        matrix_path=PROJECT_ROOT / "configs" / "experiment_matrix.yaml",
        dag_path=PROJECT_ROOT / "configs" / "artifact_dag.yaml",
        python=PYTHON,
        workers=4,
        resume=False,
        gate3_small_reference_model="qwen2.5-7b-instruct",
        official_adapter_config=OFFICIAL_ADAPTER_CONFIG,
    )
    assert all(
        task.execution_policy == "automatic" for task in executable.tasks if task.phase == "C"
    )


def test_gate2_command_uses_exact_matrix_methods_and_formal_evaluators() -> None:
    campaign = _campaign()
    baseline = next(task for task in campaign.tasks if task.category == "gate2_baselines")
    methods = [
        baseline.argv[index + 1] for index, value in enumerate(baseline.argv) if value == "--method"
    ]
    assert methods == ["self_consistency", "multi_prompt_no_graph", "gcro"]
    assert baseline.environment["GCRO_EXECUTOR_CONFIG"].startswith(str(CAMPAIGN_ROOT))

    diversity = next(
        task for task in campaign.tasks if task.category == "gate2_candidate_evaluation"
    )
    assert diversity.argv[diversity.argv.index("--comparison-family") + 1] == "gate2"
    assert "--include-regeneration" not in diversity.argv
    statistics = next(task for task in campaign.tasks if task.category == "gate2_statistics")
    assert statistics.argv[statistics.argv.index("--comparison-family") + 1] == "gate2"


def test_executable_gate3_has_complete_forward_dependencies_and_real_adapter() -> None:
    campaign = _campaign(
        small_reference="qwen2.5-7b-instruct",
        official_adapter_config=OFFICIAL_ADAPTER_CONFIG,
    )
    assert len(campaign.tasks) == 61
    assert {
        phase: sum(task.phase == phase for task in campaign.tasks) for phase in ("A", "B", "C")
    } == {"A": 19, "B": 28, "C": 14}
    assert all(task.execution_policy == "automatic" for task in campaign.tasks)

    by_id = {task.task_id: task for task in campaign.tasks}
    indices = {task.task_id: index for index, task in enumerate(campaign.tasks)}
    owners = {
        output.resolved.resolve(): task.task_id
        for task in campaign.tasks
        for output in task.outputs
    }
    ancestors: dict[str, set[str]] = {}
    for task in campaign.tasks:
        assert all(dependency in by_id for dependency in task.dependencies)
        assert all(indices[dependency] < indices[task.task_id] for dependency in task.dependencies)
        inherited = set(task.dependencies)
        for dependency in task.dependencies:
            inherited.update(ancestors[dependency])
        ancestors[task.task_id] = inherited
        for required in task.required_inputs:
            owner = owners.get(required.resolved.resolve())
            if owner is not None:
                assert owner in inherited, (task.task_id, owner, required.path)

    tuner = by_id["b90_tune_global_scorer"]
    assert len(tuner.dependencies) == 6
    assert all(dependency.endswith("_tune") for dependency in tuner.dependencies)
    gate3_baselines = [
        task
        for task in campaign.tasks
        if task.category in {"gate3_large_baselines", "gate3_small_reference_baselines"}
    ]
    assert len(gate3_baselines) == 2
    for task in gate3_baselines:
        index = task.argv.index("--official-adapter-config")
        assert Path(task.argv[index + 1]) == OFFICIAL_ADAPTER_CONFIG
        assert OutputSpec(str(OFFICIAL_ADAPTER_CONFIG)) in task.required_inputs

    snapshot = campaign_snapshot(campaign, phase="all", dry_run=True, inspect_state=False)
    assert snapshot["configuration"]["official_adapter_configs"] == {
        str(OFFICIAL_ADAPTER_CONFIG): file_sha256(OFFICIAL_ADAPTER_CONFIG)
    }


def test_every_gate_command_declares_each_direct_file_input() -> None:
    campaign = _campaign(
        small_reference="qwen2.5-7b-instruct",
        official_adapter_config=OFFICIAL_ADAPTER_CONFIG,
    )
    input_flags = {
        "--config",
        "--matrix-config",
        "--examples",
        "--predictions",
        "--question-results",
        "--selection-ids",
        "--statistics",
        "--diversity",
        "--small-backbone-statistics",
        "--input",
        "--retrieval",
        "--weights",
        "--official-adapter-config",
    }
    for task in (candidate for candidate in campaign.tasks if candidate.phase == "C"):
        required = {value.resolved.resolve() for value in task.required_inputs}
        for index, value in enumerate(task.argv[:-1]):
            if value in input_flags:
                assert Path(task.argv[index + 1]).resolve() in required, (task.task_id, value)
        assert task.outputs
        assert all(output.stage is not None for output in task.outputs)

    gate1 = next(task for task in campaign.tasks if task.category == "gate1_gcro")
    assert {value.stage for value in gate1.required_inputs} >= {
        None,
        "prepare_dataset",
        "retrieval_bm25",
        "extract_kg",
        "generate_candidates",
        "generate_restricted_regeneration_candidates",
        "scorer_weights",
    }


def test_pre_gate_plan_never_runs_full_test_or_full_campaign() -> None:
    campaign = _campaign(
        small_reference="qwen2.5-7b-instruct",
        official_adapter_config=OFFICIAL_ADAPTER_CONFIG,
    )
    allowed = {"tune", "gate_hotpotqa", "backbone_32b"}
    for task in campaign.tasks:
        if task.phase not in {"B", "C"}:
            continue
        assert task.context.get("selection") in allowed
        assert Path(task.argv[1]).name not in {"run_full_campaign.py", "run_ablation.py"}
        for index, value in enumerate(task.argv[:-1]):
            if value == "--selection":
                assert task.argv[index + 1] != "test"


def test_standard_campaign_never_schedules_gate3_inconclusive_expansion() -> None:
    campaign = _campaign(
        small_reference="qwen2.5-7b-instruct",
        official_adapter_config=OFFICIAL_ADAPTER_CONFIG,
    )

    assert campaign.campaign_kind == "pre_gate"
    assert campaign.gate_trigger_provenance is None
    assert not any("expansion" in task.category for task in campaign.tasks)
    assert not any("--gate3-inconclusive-expansion" in task.argv for task in campaign.tasks)
    assert not any("--inconclusive-expansion" in task.argv for task in campaign.tasks)


def test_gate3_expansion_is_an_isolated_triggered_dev1000_campaign(monkeypatch) -> None:
    initial = CAMPAIGN_ROOT / "results" / "gates" / "gate3" / "initial.json"
    trigger = {
        "path": str(initial),
        "sha256": "1" * 64,
        "manifest_path": str(initial) + ".manifest.json",
        "manifest_sha256": "2" * 64,
        "status": "inconclusive",
        "small_reference_model": "qwen2.5-7b-instruct",
        "initial_selection": "gate_hotpotqa",
        "expansion_selection": "gate_expanded",
        "initial_ids_sha256": "3" * 64,
        "expansion_ids_sha256": "4" * 64,
    }
    monkeypatch.setattr(
        campaign_module,
        "_validate_gate3_expansion_trigger",
        lambda **_kwargs: trigger,
    )

    campaign = build_gate3_expansion_campaign(
        config_path=PROJECT_ROOT / "configs" / "base.yaml",
        matrix_path=PROJECT_ROOT / "configs" / "experiment_matrix.yaml",
        dag_path=PROJECT_ROOT / "configs" / "artifact_dag.yaml",
        python=PYTHON,
        workers=4,
        resume=True,
        gate3_small_reference_model="qwen2.5-7b-instruct",
        official_adapter_config=OFFICIAL_ADAPTER_CONFIG,
        initial_gate3_decision=initial,
    )

    assert campaign.campaign_kind == "gate3_inconclusive_expansion"
    assert campaign.gate_trigger_provenance == trigger
    assert len(campaign.tasks) == 15
    assert {task.phase for task in campaign.tasks} == {"A", "B", "C"}
    assert all(task.execution_policy == "automatic" for task in campaign.tasks)
    assert not any(
        task.category in {"prepare_data", "global_scorer_tuning"} for task in campaign.tasks
    )
    assert all(
        task.context.get("dataset", "hotpotqa") == "hotpotqa"
        and task.context.get("selection", "gate_expanded") == "gate_expanded"
        for task in campaign.tasks
    )
    assert not any(
        task.context.get("selection") in {"test", "backbone_32b"} for task in campaign.tasks
    )
    assert {context.model for context in campaign.graph_contexts} == {
        "qwen2.5-32b-instruct",
        "qwen2.5-7b-instruct",
    }
    assert {context.model for context in campaign.no_graph_contexts} == {
        "qwen2.5-32b-instruct",
        "qwen2.5-7b-instruct",
    }
    statistics = [task for task in campaign.tasks if task.category.endswith("_statistics")]
    assert len(statistics) == 2
    assert all("--gate3-inconclusive-expansion" in task.argv for task in statistics)
    assert sum("--gate3-small-reference" in task.argv for task in statistics) == 1
    decision = next(
        task for task in campaign.tasks if task.category == "gate3_expansion_evaluation"
    )
    assert "--inconclusive-expansion" in decision.argv
    assert decision.argv[decision.argv.index("--initial-decision") + 1] == str(initial)
    baselines = [task for task in campaign.tasks if task.category.endswith("_baselines")]
    assert len(baselines) == 2
    assert all(
        task.environment["GCRO_OFFICIAL_RUN_NAMESPACE"].startswith("gate3-expansion-")
        for task in baselines
    )
    snapshot = campaign_snapshot(campaign, phase="all", dry_run=True, inspect_state=False)
    assert snapshot["campaign_kind"] == "gate3_inconclusive_expansion"
    assert snapshot["configuration"]["gate_trigger_provenance"] == trigger
    assert snapshot["coverage"]["gate3_inconclusive_expansion"] == {
        "dataset": "hotpotqa",
        "selection": "gate_expanded",
        "question_count": 1000,
        "held_out_test_used": False,
        "stronger_backbone_test_used": False,
    }


@pytest.mark.parametrize("gate", ["gate1", "gate2"])
def test_gate12_expansion_uses_isolated_dev1000_and_frozen_weights(monkeypatch, gate) -> None:
    initial = CAMPAIGN_ROOT / "results" / "gates" / f"{gate}_hotpotqa.json"
    monkeypatch.setattr(campaign_module, "_validate_gate12_expansion_trigger", lambda **_: {
        "path": str(initial), "sha256": "1" * 64, "manifest_sha256": "2" * 64,
    })
    builder = getattr(campaign_module, f"build_{gate}_expansion_campaign")
    campaign = builder(
        config_path=PROJECT_ROOT / "configs" / "base.yaml",
        matrix_path=PROJECT_ROOT / "configs" / "experiment_matrix.yaml",
        dag_path=PROJECT_ROOT / "configs" / "artifact_dag.yaml",
        python=PYTHON, workers=32, resume=True,
        **{f"initial_{gate}_decision": initial},
    )
    assert campaign.selection_pairs == [("hotpotqa", "gate_expanded")]
    assert all(task.context.get("selection", "gate_expanded") == "gate_expanded"
               for task in campaign.tasks)
    assert not any(task.category == "global_scorer_tuning" for task in campaign.tasks)
    decision = next(
        task for task in campaign.tasks if task.category == f"{gate}_expansion_evaluation"
    )
    assert decision.outputs[0].path.endswith(f"{gate}_hotpotqa_dev1000.json")
    if gate == "gate1":
        examples = decision.argv[decision.argv.index("--examples") + 1]
        assert examples.endswith("materialized/gate_expanded.jsonl")
        examples_spec = next(spec for spec in decision.required_inputs if spec.path == examples)
        assert examples_spec.stage == "materialize_selection"
    retrieval = campaign.tasks[0]
    assert any(spec.path.endswith("prepared/gate_dev.jsonl") for spec in retrieval.required_inputs)


def test_gate3_expansion_trigger_requires_manifest_backed_initial_inconclusive(
    tmp_path: Path,
) -> None:
    config_path = PROJECT_ROOT / "configs" / "base.yaml"
    matrix_path = PROJECT_ROOT / "configs" / "experiment_matrix.yaml"
    dag_path = PROJECT_ROOT / "configs" / "artifact_dag.yaml"
    config = ExperimentConfig.from_files(config_path)
    merged = ExperimentConfig.from_files(config_path, matrix_path)
    matrix = campaign_module._load_yaml(matrix_path)["experiment_matrix"]
    paths = CampaignPaths(
        root=tmp_path,
        artifact_root=tmp_path / "artifacts",
        run_root=tmp_path / "runs",
        results_root=tmp_path / "results",
        evidence_root=tmp_path / "evidence",
        log_root=tmp_path / "logs",
        ledger=tmp_path / "evidence" / "ledger.jsonl",
        project_root=PROJECT_ROOT,
        config=config_path,
        matrix=matrix_path,
        dag=dag_path,
        python=PYTHON,
    )
    source = tmp_path / "hotpotqa.source"
    source.write_bytes(b"frozen test source")
    bundle = build_split_bundle(
        dataset="hotpotqa",
        source_path=source,
        source_ids=[f"q-{index:04d}" for index in range(2400)],
        seed=int(config.require("seed")),
        tune_size=int(config.require("splits.tune_size")),
        test_size=int(config.require("splits.test_size")),
        subset_specs=config.require("splits.subsets"),
    )
    write_split_bundle(paths.artifact_root / "data", bundle)
    initial_ids = campaign_module._ids_path(paths, "hotpotqa", "gate_hotpotqa")
    input_hashes = {
        "config": file_sha256(config_path),
        "matrix_config": file_sha256(matrix_path),
        "selection_ids": file_sha256(initial_ids),
        "statistics": "a" * 64,
        "statistics_manifest": "b" * 64,
        "small_backbone_statistics": "c" * 64,
        "small_backbone_statistics_manifest": "d" * 64,
    }
    expansion = matrix["gate3_large_backbone"]["inconclusive_expansion"]
    payload = {
        "gate": "gate3_large_backbone",
        "config_hash": merged.hash,
        "frozen_protocol": frozen_gate_protocol(
            merged,
            "gate3_large_backbone",
            dataset="hotpotqa",
        ).to_dict(),
        "analysis_phase": "initial_300",
        "gate3_policy": {"expansion": expansion},
        "selection": {
            "path": str(initial_ids.resolve()),
            "dataset": "hotpotqa",
            "name": "gate_hotpotqa",
            "root_split": "tune",
            "question_count": 300,
        },
        "decision": {
            "status": "inconclusive",
            "metadata": {"primary_comparison": ["gcro", "lightrag_controlled"]},
        },
        "inputs": {
            "primary_controlled_lightrag": {
                "context": {
                    "method_a": "gcro",
                    "method_b": "lightrag_controlled",
                }
            },
            "small_backbone_primary_reference": {
                "context": {
                    "model_id": "qwen2.5-7b-instruct",
                    "method_a": "gcro",
                    "method_b": "lightrag_controlled",
                }
            },
        },
        "input_hashes": input_hashes,
    }
    decision = paths.results_root / "gates" / "gate3" / "initial.json"
    write_json_artifact(
        decision,
        payload,
        stage="evaluate_gate_decision",
        config={"test": "initial_gate3"},
        input_hashes=input_hashes,
    )

    provenance = campaign_module._validate_gate3_expansion_trigger(
        config=config,
        matrix=matrix,
        paths=paths,
        decision_path=decision,
        small_model="qwen2.5-7b-instruct",
    )
    assert provenance["status"] == "inconclusive"
    assert provenance["initial_ids_sha256"] == stable_hash(
        bundle.selections["gate_hotpotqa"].question_ids
    )
    assert provenance["expansion_ids_sha256"] == stable_hash(
        bundle.selections["gate_expanded"].question_ids
    )

    non_inconclusive = paths.results_root / "gates" / "gate3" / "continue.json"
    write_json_artifact(
        non_inconclusive,
        {
            **payload,
            "decision": {**payload["decision"], "status": "continue"},
        },
        stage="evaluate_gate_decision",
        config={"test": "non_inconclusive_gate3"},
        input_hashes=input_hashes,
    )
    with pytest.raises(ValueError, match="status=inconclusive"):
        campaign_module._validate_gate3_expansion_trigger(
            config=config,
            matrix=matrix,
            paths=paths,
            decision_path=non_inconclusive,
            small_model="qwen2.5-7b-instruct",
        )

    decision.write_text(decision.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ArtifactError, match="Checksum mismatch"):
        campaign_module._validate_gate3_expansion_trigger(
            config=config,
            matrix=matrix,
            paths=paths,
            decision_path=decision,
            small_model="qwen2.5-7b-instruct",
        )


def test_resume_changes_only_checkpoint_reuse_and_plan_identity(tmp_path: Path) -> None:
    fresh = _campaign()
    resumed = _campaign(resume=True)
    assert [task.task_id for task in fresh.tasks] == [task.task_id for task in resumed.tasks]
    assert [[output.path for output in task.outputs] for task in fresh.tasks] == [
        [output.path for output in task.outputs] for task in resumed.tasks
    ]
    for left, right in zip(fresh.tasks, resumed.tasks, strict=True):
        if left.category.endswith("_baselines"):
            assert "--resume-checkpoints" not in left.argv
            assert "--resume-checkpoints" in right.argv
            assert [value for value in right.argv if value != "--resume-checkpoints"] == left.argv
        else:
            assert right.argv == left.argv
    assert (
        campaign_snapshot(fresh, phase="all", dry_run=True, inspect_state=False)["plan_fingerprint"]
        != campaign_snapshot(resumed, phase="all", dry_run=True, inspect_state=False)[
            "plan_fingerprint"
        ]
    )

    checkpoint = tmp_path / "checkpoint" / "unit.json"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("{}\n", encoding="utf-8")
    probe = CampaignTask(
        task_id="resume_probe",
        phase="B",
        category="probe",
        argv=["python", "probe.py"],
        outputs=[OutputSpec(str(tmp_path / "canonical.json"))],
        checkpoint_roots=[str(checkpoint.parent)],
    )
    assert observe_task(fresh, probe) == "checkpoint_requires_resume"
    assert observe_task(replace(fresh, resume=True), probe) == "resumable_checkpoint"


def test_all_formal_gate_analysis_categories_use_deep_reuse_validation(monkeypatch) -> None:
    campaign = _campaign()
    analysis_tasks = [
        task
        for task in campaign.tasks
        if task.phase == "C"
        and not task.category.endswith("_baselines")
        and task.category != "gate1_gcro"
    ]
    observed: list[str] = []
    stages = {
        output.resolved.resolve(): output.stage
        for task in analysis_tasks
        for output in task.outputs
    }

    def fake_validate(path, **_kwargs):
        return SimpleNamespace(stage=stages[Path(path).resolve()], metadata={})

    monkeypatch.setattr(campaign_module, "validate_artifact", fake_validate)
    monkeypatch.setattr(
        campaign_module,
        "_validate_gate_analysis_task",
        lambda _campaign_value, task: observed.append(task.task_id),
    )
    for task in analysis_tasks:
        campaign_module._validate_completed_task(campaign, task)
    assert observed == [task.task_id for task in analysis_tasks]


def test_command_snapshot_is_stable() -> None:
    campaign = _campaign()
    core = [
        {
            "task_id": task.task_id,
            "phase": task.phase,
            "category": task.category,
            "argv": task.argv,
            "outputs": [output.path for output in task.outputs],
            "execution_policy": task.execution_policy,
        }
        for task in campaign.tasks
    ]
    assert stable_hash(core) == "67d116cc01f3f7c6062fcf2d304aa0ab4807a4c49df48d3004511ad54a3ba8b2"


def test_nonzero_child_stops_campaign_and_uses_no_shell(monkeypatch) -> None:
    campaign = _campaign()
    tasks = [task for task in campaign.tasks if task.execution_policy == "automatic"][:2]
    calls: list[dict[str, object]] = []

    monkeypatch.setattr(campaign_module, "_selected_tasks", lambda *_: tasks)
    monkeypatch.setattr(campaign_module, "observe_task", lambda *_: "pending")
    monkeypatch.setattr(campaign_module, "_validate_required_inputs", lambda *_: None)
    monkeypatch.setattr(campaign_module, "_ensure_executor_config", lambda *_: None)

    def fake_run(argv, **kwargs):
        calls.append({"argv": argv, **kwargs})
        return SimpleNamespace(returncode=17)

    monkeypatch.setattr(campaign_module.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="exited 17"):
        campaign_module.execute_campaign(campaign, phase="all")

    assert len(calls) == 1
    assert calls[0]["shell"] is False
    assert calls[0]["check"] is False
    argv = calls[0]["argv"]
    assert isinstance(argv, list)
    assert argv[1].endswith("/scripts/run_with_evidence.py")
