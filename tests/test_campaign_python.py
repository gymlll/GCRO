from __future__ import annotations

import json
import subprocess
import venv
from pathlib import Path

from scripts import run_campaign, run_full_campaign


def test_campaign_children_preserve_venv_prefix_across_all_phases(tmp_path: Path) -> None:
    core_environment = tmp_path / "core-environment"
    minicheck_environment = tmp_path / "minicheck-environment"
    for environment in (core_environment, minicheck_environment):
        venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
    core_python = core_environment / "bin" / "python"
    minicheck_python = minicheck_environment / "bin" / "python"
    assert core_python.is_symlink()
    assert minicheck_python.is_symlink()
    project = Path(__file__).resolve().parents[1]
    common = {
        "config_path": project / "configs" / "base.yaml",
        "matrix_path": project / "configs" / "experiment_matrix.yaml",
        "dag_path": project / "configs" / "artifact_dag.yaml",
        "python": core_python,
        "workers": 32,
        "resume": False,
    }
    pre_gate = run_campaign.build_campaign(**common)
    post_gate = run_full_campaign.build_campaign(
        **common,
        minicheck_python=minicheck_python,
        minicheck_cache=tmp_path / "minicheck-cache",
        official_config=(
            run_full_campaign.CAMPAIGN_ROOT
            / "environment"
            / "official-baselines"
            / "official_adapters.validated.json"
        ),
    )
    assert pre_gate.paths.python == post_gate.paths.python == core_python
    assert post_gate.paths.minicheck_python == minicheck_python
    expected_prefixes = {
        str(core_python): str(core_environment),
        str(minicheck_python): str(minicheck_environment),
    }
    observed_phases = set()
    executables = set()
    for campaign, module in ((pre_gate, run_campaign), (post_gate, run_full_campaign)):
        for task in campaign.tasks:
            if not task.argv:
                continue
            observed_phases.add(task.phase)
            assert task.argv[0] in expected_prefixes
            assert module._wrapped_argv(campaign, task)[0] == str(core_python)
            executables.add(task.argv[0])
    assert observed_phases == set("ABCDEF")
    assert executables == set(expected_prefixes)
    for executable in executables:
        child = subprocess.run(
            [executable, "-c", "import json,sys; print(json.dumps({'prefix': sys.prefix}))"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert json.loads(child.stdout)["prefix"] == expected_prefixes[executable]
