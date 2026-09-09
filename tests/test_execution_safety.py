from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import scripts.run_campaign as gate_campaign
import scripts.run_full_campaign as full_campaign
import scripts.snapshot_campaign_inputs as snapshot_inputs
from gcro.baselines.workers.common import (
    PROTOCOL_VERSION,
    WorkerContractError,
    create_fresh_workspace,
    mark_workspace_complete,
    stable_hash,
)


def _request(*, model_id: str = "llama3-8b-instruct") -> dict[str, object]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "request_id": "question-1:graphrag_controlled:0123456789abcdef",
        "method": "graphrag_controlled",
        "question_id": "question-1",
        "question_pool_hash": "1" * 64,
        "corpus_hash": "2" * 64,
        "workspace_key": "3" * 64,
        "generation": {"model_id": model_id},
    }


def _response(request: dict[str, object]) -> dict[str, object]:
    generation = request["generation"]
    assert isinstance(generation, dict)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "request_id": request["request_id"],
        "method": request["method"],
        "model_id": generation["model_id"],
        "workspace_key": request["workspace_key"],
        "answer": "answer",
    }


def test_official_workspace_retry_preserves_crash_and_completes_fresh_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GCRO_OFFICIAL_RUN_NAMESPACE", "gate/task:model/a")
    request = _request()

    crashed = create_fresh_workspace(request, tmp_path)
    assert (crashed / "gcro_attempt_started.json").is_file()
    assert not (crashed / "gcro_attempt_complete.json").exists()

    retry = create_fresh_workspace(request, tmp_path)
    assert retry != crashed
    assert retry.parent == crashed.parent
    complete = mark_workspace_complete(retry, _response(request))

    assert crashed.is_dir()
    assert not (crashed / "gcro_attempt_complete.json").exists()
    marker = json.loads(complete.read_text(encoding="utf-8"))
    assert marker["state"] == "complete"
    assert marker["response_sha256"] == stable_hash(_response(request))
    assert not list(retry.glob(".gcro_attempt_complete.*.tmp"))
    original = complete.read_bytes()
    with pytest.raises(WorkerContractError, match="already has a complete marker"):
        mark_workspace_complete(retry, {**_response(request), "answer": "overwrite"})
    assert complete.read_bytes() == original


def test_official_workspace_attempt_allocation_is_concurrent_and_model_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GCRO_OFFICIAL_RUN_NAMESPACE", "full/task-7")
    request = _request()
    with ThreadPoolExecutor(max_workers=12) as pool:
        attempts = list(pool.map(lambda _: create_fresh_workspace(request, tmp_path), range(32)))

    assert len(set(attempts)) == 32
    assert len({attempt.parent for attempt in attempts}) == 1
    assert all((attempt / "gcro_attempt_started.json").is_file() for attempt in attempts)

    other_model = create_fresh_workspace(_request(model_id="qwen2.5-7b-instruct"), tmp_path)
    assert other_model.parent != attempts[0].parent
    manifests = [
        json.loads((path / "gcro_attempt_started.json").read_text(encoding="utf-8"))
        for path in (attempts[0], other_model)
    ]
    assert {manifest["model_id"] for manifest in manifests} == {
        "llama3-8b-instruct",
        "qwen2.5-7b-instruct",
    }
    assert {manifest["run_namespace"] for manifest in manifests} == {"full/task-7"}


def test_gate_and_full_campaign_share_one_nonblocking_writer_lock(tmp_path: Path) -> None:
    lock_path = tmp_path / "formal_campaign.execution.lock"
    with gate_campaign._single_writer_execution_lock(
        lock_path, campaign_kind="pre_gate", phase="A"
    ):
        with pytest.raises(RuntimeError, match="Another formal campaign execution"):
            with full_campaign._single_writer_execution_lock(
                lock_path, campaign_kind="post_gate_full", phase="D"
            ):
                raise AssertionError("the second writer must never enter")

    with full_campaign._single_writer_execution_lock(
        lock_path, campaign_kind="post_gate_full", phase="D"
    ):
        owner = json.loads(lock_path.read_text(encoding="utf-8"))
        assert owner["campaign_kind"] == "post_gate_full"


def test_writer_lock_is_released_when_campaign_body_raises(tmp_path: Path) -> None:
    lock_path = tmp_path / "formal_campaign.execution.lock"
    with pytest.raises(ValueError, match="simulated crash"):
        with gate_campaign._single_writer_execution_lock(
            lock_path, campaign_kind="pre_gate", phase="B"
        ):
            raise ValueError("simulated crash")

    with gate_campaign._single_writer_execution_lock(
        lock_path, campaign_kind="pre_gate", phase="C"
    ):
        pass


def test_full_plan_mode_changes_fingerprint_path_and_allows_dual_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = full_campaign.build_campaign(
        config_path=Path("configs/base.yaml"),
        matrix_path=Path("configs/experiment_matrix.yaml"),
        dag_path=Path("configs/artifact_dag.yaml"),
        python=Path("/data/gaiyiming/gcro_tcss_revision_20260905/environment/venv/bin/python"),
        minicheck_python=Path("/home/gaiyiming/miniconda3/envs/qwen3next/bin/python"),
        minicheck_cache=Path("/data/huggingface/hub"),
        official_config=Path(
            "/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/"
            "official_adapters.json"
        ),
        workers=2,
        resume=False,
    )
    dry = full_campaign.campaign_snapshot(campaign, phase="all", dry_run=True, inspect_state=False)
    execution = full_campaign.campaign_snapshot(
        campaign, phase="all", dry_run=False, inspect_state=False
    )
    assert dry["plan_fingerprint"] != execution["plan_fingerprint"]
    dry_default = full_campaign._default_plan_output(campaign, dry, phase="all", dry_run=True)
    execution_default = full_campaign._default_plan_output(
        campaign, execution, phase="all", dry_run=False
    )
    assert dry_default.name.startswith("dry_run.")
    assert execution_default.name.startswith("execution.")
    assert dry_default != execution_default

    monkeypatch.setattr(full_campaign, "_inside", lambda *_args, **_kwargs: True)
    dry_path = tmp_path / dry_default.name
    execution_path = tmp_path / execution_default.name
    assert full_campaign._publish_plan(dry_path, dry) == "written"
    assert full_campaign._publish_plan(execution_path, execution) == "written"
    assert dry_path.is_file() and execution_path.is_file()


def test_campaign_official_namespaces_are_unique_and_cross_campaign_isolated() -> None:
    official = Path(
        "/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/"
        "official_adapters.json"
    )
    gate = gate_campaign.build_campaign(
        config_path=Path("configs/base.yaml"),
        matrix_path=Path("configs/experiment_matrix.yaml"),
        dag_path=Path("configs/artifact_dag.yaml"),
        python=Path("/data/gaiyiming/gcro_tcss_revision_20260905/environment/venv/bin/python"),
        workers=2,
        resume=False,
        gate3_small_reference_model="qwen2.5-7b-instruct",
        official_adapter_config=official,
    )
    full = full_campaign.build_campaign(
        config_path=Path("configs/base.yaml"),
        matrix_path=Path("configs/experiment_matrix.yaml"),
        dag_path=Path("configs/artifact_dag.yaml"),
        python=Path("/data/gaiyiming/gcro_tcss_revision_20260905/environment/venv/bin/python"),
        minicheck_python=Path("/home/gaiyiming/miniconda3/envs/qwen3next/bin/python"),
        minicheck_cache=Path("/data/huggingface/hub"),
        official_config=official,
        workers=2,
        resume=False,
    )

    gate_namespaces = {
        task.environment[gate_campaign.OFFICIAL_RUN_NAMESPACE_ENV]
        for task in gate.tasks
        if "--official-adapter-config" in task.argv
    }
    full_namespaces = {
        task.environment[full_campaign.OFFICIAL_RUN_NAMESPACE_ENV]
        for task in full.tasks
        if "--official-adapter-config" in task.argv
    }
    assert gate_namespaces and full_namespaces
    assert len(gate_namespaces) == sum(
        "--official-adapter-config" in task.argv for task in gate.tasks
    )
    assert len(full_namespaces) == sum(
        "--official-adapter-config" in task.argv for task in full.tasks
    )
    assert gate_namespaces.isdisjoint(full_namespaces)


def test_snapshot_records_exact_effective_endpoint_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GCRO_QWEN25_7B_BASE_URL", "http://localhost:38101/v1")
    observed = snapshot_inputs._endpoint_environment()
    assert observed["GCRO_QWEN25_7B_BASE_URL"] == {
        "default": "http://localhost:28101/v1",
        "environment_override_present": True,
        "effective_value": "http://localhost:38101/v1",
    }
    assert observed["GCRO_LLAMA3_8B_BASE_URL"]["effective_value"] == ("http://localhost:28100/v1")


def test_snapshot_records_effective_retry_and_timeout_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GCRO_MODEL_MAX_ATTEMPTS", "2")
    observed = snapshot_inputs._model_transport_environment()
    assert observed["GCRO_MODEL_MAX_ATTEMPTS"] == {
        "default": "4",
        "environment_override_present": True,
        "effective_value": "2",
    }
    assert observed["GCRO_MODEL_TIMEOUT_SECONDS"] == {
        "default": "600",
        "environment_override_present": False,
        "effective_value": "600",
    }


def test_snapshot_binds_optional_journal_root_in_transport_identity(monkeypatch):
    monkeypatch.delenv("GCRO_MODEL_JOURNAL_ROOT", raising=False)
    disabled = snapshot_inputs._model_transport_environment()
    assert disabled["GCRO_MODEL_JOURNAL_ROOT"] == {
        "default": "", "environment_override_present": False, "effective_value": "",
    }
    monkeypatch.setenv("GCRO_MODEL_JOURNAL_ROOT", "/diagnostic/launch_v3")
    enabled = snapshot_inputs._model_transport_environment()
    assert enabled != disabled
    assert enabled["GCRO_MODEL_JOURNAL_ROOT"] == {
        "default": "", "environment_override_present": True,
        "effective_value": "/diagnostic/launch_v3",
    }
    monkeypatch.setenv("GCRO_MODEL_JOURNAL_ROOT", "/diagnostic/different-launch")
    assert snapshot_inputs._model_transport_environment() != enabled


def test_snapshot_includes_exact_grammar_asset_bytes(tmp_path):
    grammar = tmp_path / "configs" / "schema.ebnf"
    grammar.parent.mkdir()
    grammar.write_text('root ::= "{}"\n')
    before = snapshot_inputs._code_inventory(tmp_path)
    assert [row["path"] for row in before] == ["configs/schema.ebnf"]
    grammar.write_text('root ::= "[]"\n')
    after = snapshot_inputs._code_inventory(tmp_path)
    assert before[0]["size_bytes"] == after[0]["size_bytes"]
    assert before[0]["sha256"] != after[0]["sha256"]
