from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.run_complete_campaign as module
from gcro.io import file_sha256, read_json, write_artifact, write_json_artifact


def _args(root: Path, **overrides):
    official = root / "environment" / "official.json"
    official.parent.mkdir(parents=True)
    official.write_text("{}\n", encoding="utf-8")
    snapshot = root / "evidence" / "snapshot.json"
    write_json_artifact(
        snapshot,
        {
            "official_baseline_runtime": {"adapter_config_sha256": file_sha256(official)},
        },
        stage="snapshot_campaign_inputs",
        config={},
    )
    return SimpleNamespace(
        snapshot=snapshot,
        official_config=official,
        resume=False,
        model_annotations=False,
        env_file=root / "secret.env",
        **overrides,
    )


def _option(argv, flag):
    return argv[argv.index(flag) + 1]


def _fake_process(monkeypatch, supervisor, *, initial_statuses=None, fail_at=None):
    calls = []
    statuses = initial_statuses or {"gate1": "continue", "gate2": "pivot", "gate3": "diagnose"}

    def run(wrapped, **kwargs):
        assert kwargs["shell"] is False
        assert Path(wrapped[1]).name == "run_with_evidence.py"
        argv = wrapped[wrapped.index("--") + 1 :]
        name = Path(argv[1]).name
        label = supervisor.state["active_phase"]
        calls.append((label, argv))
        if label == fail_at:
            return SimpleNamespace(returncode=7)
        if name == "verify_campaign_input_freeze.py":
            write_json_artifact(
                Path(_option(argv, "--output")),
                {"status": "passed"},
                stage="verify_campaign_input_freeze",
                config={},
            )
        elif name == "run_campaign.py" and _option(argv, "--phase") == "C":
            expanded = "--mode" in argv
            paths = module._gate_paths(supervisor.root, expanded=expanded)
            selected = [_option(argv, "--mode").split("-")[0]] if expanded else list(paths)
            for gate in selected:
                write_json_artifact(
                    paths[gate],
                    {
                        "decision": {"status": "inconclusive" if expanded else statuses[gate]},
                    },
                    stage="evaluate_gate_decision",
                    config={},
                )
        elif name == "run_full_campaign.py" and "--dry-run" in argv:
            write_json_artifact(
                Path(_option(argv, "--plan-output")),
                {"commands": []},
                stage="full_campaign_plan",
                config={},
            )
        elif name == "build_experiment_report.py":
            write_json_artifact(
                Path(_option(argv, "--output-dir")) / "report.json",
                {"status": "automatic_complete"},
                stage="experiment_report",
                config={},
            )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", run)
    return calls


def test_supervisor_runs_only_one_expansion_and_forwards_only_that_handoff(tmp_path, monkeypatch):
    supervisor = module.Supervisor(_args(tmp_path), root=tmp_path)
    calls = _fake_process(
        monkeypatch,
        supervisor,
        initial_statuses={
            "gate1": "continue",
            "gate2": "inconclusive",
            "gate3": "diagnose",
        },
    )
    supervisor.execute()
    phase_labels = [label for label, _ in calls if not label.startswith("verify_")]
    assert phase_labels == [
        "standard_A",
        "standard_B",
        "standard_C",
        "gate2_dev1000_A",
        "gate2_dev1000_B",
        "gate2_dev1000_C",
        "full_D",
        "full_E",
        "full_F",
        "final_plan",
        "final_report",
    ]
    for index, (label, argv) in enumerate(calls):
        if label.startswith(("standard_", "gate2_dev1000_", "full_")):
            assert calls[index - 1][0] == f"verify_{label}"
            assert _option(argv, "--workers") == "32"
        if label.startswith("full_"):
            assert "--gate2-expansion-decision" in argv
            assert "--gate1-expansion-decision" not in argv
            assert "--gate3-expansion-decision" not in argv
            assert not any(argument.endswith("-annotations") for argument in argv)
    state = read_json(tmp_path / "evidence" / "supervisor" / "state.json")
    assert state["status"] == "automatic_complete"
    assert state["final_gate_statuses"]["gate2"] == "inconclusive"
    assert state["active_phase"] is None


def test_supervisor_stops_on_failed_phase_and_retains_active_phase(tmp_path, monkeypatch):
    supervisor = module.Supervisor(_args(tmp_path), root=tmp_path)
    calls = _fake_process(monkeypatch, supervisor, fail_at="standard_B")
    with pytest.raises(RuntimeError, match="child exited 7"):
        supervisor.execute()
    assert calls[-1][0] == "standard_B"
    state = read_json(supervisor.state_root / "state.json")
    assert state["status"] == "failed"
    assert state["active_phase"] == "standard_B"
    assert not any(label == "standard_C" for label, _ in calls)


def test_resume_requires_same_freeze_and_uses_unique_evidence(tmp_path, monkeypatch):
    args = _args(tmp_path)
    first = module.Supervisor(args, root=tmp_path)
    _fake_process(monkeypatch, first, fail_at="standard_B")
    with pytest.raises(RuntimeError):
        first.execute()
    second = module.Supervisor(args, root=tmp_path)
    with pytest.raises(ValueError, match="requires --resume"):
        second.execute()
    args.resume = True
    resumed = module.Supervisor(args, root=tmp_path)
    calls = _fake_process(monkeypatch, resumed)
    resumed.execute()
    assert resumed.attempt_root != first.attempt_root
    assert resumed.state["previous_attempt_id"] == first.attempt_id
    assert all(
        "--resume" in argv for label, argv in calls if label.startswith(("standard_", "full_"))
    )
    snapshot = read_json(args.snapshot)
    snapshot["changed"] = True
    write_json_artifact(args.snapshot, snapshot, stage="snapshot_campaign_inputs", config={})
    with pytest.raises(ValueError, match="different freeze"):
        module.Supervisor(args, root=tmp_path).execute()


def test_model_annotation_uses_only_existing_blinded_packets_without_human_flags(
    tmp_path,
    monkeypatch,
):
    args = _args(tmp_path)
    args.model_annotations = True
    supervisor = module.Supervisor(args, root=tmp_path)
    supervisor.state_root.mkdir(parents=True)
    supervisor._initialize()
    commands = []
    for stage in module.PACKET_STAGES:
        packet = tmp_path / "audits" / f"{stage}.jsonl"
        write_artifact(packet, [{"blind_id": "one"}], stage=stage, config={})
        commands.append({"outputs": [{"stage": stage, "path": str(packet)}]})
    plan = tmp_path / "plan.json"
    write_json_artifact(plan, {"commands": commands}, stage="full_campaign_plan", config={})
    calls = []

    def run(label, argv):
        calls.append(argv)
        assert Path(argv[1]).name == "run_model_annotation.py"
        assert not any(argument.endswith("-annotations") for argument in argv)
        output = Path(_option(argv, "--output"))
        packet = Path(_option(argv, "--packet"))
        write_artifact(
            output,
            [{"human_annotation": False}],
            stage="model_auxiliary_annotation",
            config={},
            input_hashes={"packet": file_sha256(packet)},
            metadata={"human_annotation": False},
        )
        write_json_artifact(
            output.with_suffix(".summary.json"),
            {},
            stage="model_auxiliary_annotation_summary",
            config={},
            input_hashes={"annotations": file_sha256(output)},
        )

    monkeypatch.setattr(supervisor, "_verify", lambda _: None)
    monkeypatch.setattr(supervisor, "_run", run)
    summaries = supervisor._annotations(plan)
    assert len(summaries) == len(calls) == 3
    assert {_option(argv, "--kind") for argv in calls} == {"triple", "router", "reliability"}
    assert all(_option(argv, "--workers") == "8" for argv in calls)
    supervisor.args.resume = True
    assert supervisor._annotations(plan) == summaries
    assert len(calls) == 3


def test_dry_run_never_reads_snapshot_or_launches_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(module, "CAMPAIGN_ROOT", tmp_path)
    monkeypatch.setattr(
        module.sys,
        "argv",
        [
            "run_complete_campaign.py",
            "--snapshot",
            str(tmp_path / "missing.json"),
            "--official-config",
            str(tmp_path / "missing-official.json"),
            "--dry-run",
        ],
    )
    module.main()
    assert not list(tmp_path.iterdir())
    assert "dry_run_no_commands_no_artifacts" in capsys.readouterr().out
