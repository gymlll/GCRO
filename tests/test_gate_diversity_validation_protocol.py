"""Run the real diversity writer through Gate input and configuration validation."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gcro.exceptions import ArtifactError
from gcro.io import (
    SCHEMA_VERSION,
    file_sha256,
    read_json,
    stable_hash,
    validate_artifact,
    write_artifact,
    write_json,
)
from scripts import evaluate_candidates
from scripts.run_campaign import CampaignTask, OutputSpec, _validate_gate_analysis_task


@pytest.fixture(params=[False, True], ids=["initial", "dev1000_expansion"])
def produced_diversity(tmp_path, monkeypatch, request):
    expansion = request.param
    project = Path(__file__).resolve().parents[1]
    selection_name = "gate_expanded" if expansion else "gate_hotpotqa"
    root_split = "gate_dev" if expansion else "tune"
    ids = [f"fixture-{index}" for index in range(1000 if expansion else 3)]
    selection = tmp_path / "ids.json"
    write_json(
        selection,
        {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": "gcro_question_id_selection",
            "dataset": "hotpotqa",
            "name": selection_name,
            "parent": "source_unused_plus_tune" if expansion else "tune",
            "root_split": root_split,
            "selection_rule": (
                "tune_plus_unused_source_permutation_slice"
                if expansion
                else "prefix_of_parent_selection"
            ),
            "source_permutation_slice": None,
            "source_unused_permutation_slice": [1500, 2000] if expansion else None,
            "count": len(ids),
            "ids_sha256": stable_hash(ids),
            "question_ids": ids,
        },
    )
    if expansion:
        for name, split_ids in (
            ("tune", ids[:500]),
            ("test", [f"held-out-{index}" for index in range(1000)]),
        ):
            write_json(
                tmp_path / f"{name}.json",
                {
                    "schema_version": SCHEMA_VERSION,
                    "artifact_kind": "gcro_question_id_selection",
                    "dataset": "hotpotqa",
                    "name": name,
                    "parent": "source",
                    "root_split": name,
                    "count": len(split_ids),
                    "ids_sha256": stable_hash(split_ids),
                    "question_ids": split_ids,
                },
            )
    candidates = tmp_path / "candidates.jsonl"
    rows = []
    for method in ("gcro", "multi_prompt_no_graph", "self_consistency"):
        seeds = (42, 43, 44) if method == "self_consistency" else (None,)
        for seed in seeds:
            for qid in ids:
                rows.extend(
                    {
                        "question_id": qid,
                        "dataset": "hotpotqa",
                        "selection": selection_name,
                        "method": method,
                        "model_id": "llama3-8b-instruct",
                        "retriever": "bm25",
                        "replicate_id": (
                            "deterministic" if seed is None else f"generation_seed_{seed}"
                        ),
                        "generation_seed": seed,
                        "generation_round": 0,
                        "candidate_index": index,
                        "answer": "Alpha" if index % 2 else "Beta",
                        "reasoning": "Synthetic diversity fixture.",
                    }
                    for index in range(5)
                )
    write_artifact(
        candidates,
        rows,
        stage="run_baselines_candidates",
        config={},
        input_hashes={"selection_ids": file_sha256(selection)},
        metadata={
            "dataset": "hotpotqa",
            "selection": selection_name,
            "question_ids_hash": stable_hash(ids),
            "model_id": "llama3-8b-instruct",
            "retriever": "bm25",
        },
    )
    output = tmp_path / "diversity.json"
    argv = [
        sys.executable,
        str(Path(evaluate_candidates.__file__)),
        "--config",
        str(project / "configs/base.yaml"),
        "--matrix-config",
        str(project / "configs/experiment_matrix.yaml"),
        "--candidates",
        str(candidates),
        "--selection-ids",
        str(selection),
        "--comparison-family",
        "gate2",
        "--output",
        str(output),
    ]
    if expansion:
        argv.append("--gate2-inconclusive-expansion")
    monkeypatch.setattr(sys, "argv", argv[1:])
    evaluate_candidates.main()
    task = CampaignTask(
        task_id="fixture_diversity",
        phase="C",
        category=(
            "gate2_expansion_candidate_evaluation" if expansion else "gate2_candidate_evaluation"
        ),
        argv=argv,
        outputs=[OutputSpec(str(output), "evaluate_candidate_diversity")],
        context={"model": "llama3-8b-instruct", "retriever": "bm25"},
    )
    return task, ids, candidates


def test_actual_diversity_producer_passes_entire_gate_validation(produced_diversity):
    task, ids, candidates = produced_diversity
    _validate_gate_analysis_task(SimpleNamespace(), task)
    report = read_json(task.outputs[0].resolved)
    assert len(report["per_question"]) == len(ids) * 5
    manifest = validate_artifact(task.outputs[0].resolved)
    assert manifest.input_hashes["candidates_manifest:0"] == file_sha256(
        candidates.with_suffix(candidates.suffix + ".manifest.json")
    )


@pytest.mark.parametrize("mutation", ["missing_sidecar", "wrong_sidecar", "wrong_config"])
def test_old_or_forged_diversity_provenance_and_config_are_rejected(produced_diversity, mutation):
    task, _, _ = produced_diversity
    output = task.outputs[0].resolved
    sidecar = output.with_suffix(output.suffix + ".manifest.json")
    manifest = read_json(sidecar)
    if mutation == "missing_sidecar":
        del manifest["input_hashes"]["candidates_manifest:0"]
    elif mutation == "wrong_sidecar":
        manifest["input_hashes"]["candidates_manifest:0"] = "0" * 64
    else:
        manifest["config_hash"] = stable_hash({"comparison_family": "diagnostic"})
    write_json(sidecar, manifest)
    expected = ArtifactError if mutation == "wrong_config" else ValueError
    with pytest.raises(expected):
        _validate_gate_analysis_task(SimpleNamespace(), task)


def test_real_published_v8_gate2_diversity_is_accepted_without_rewriting():
    root = Path("/data/gaiyiming/gcro_tcss_revision_20260905")
    plan = root / "evidence/supervisor/attempts/20260905T115138-eaa99a5f/plans/standard_C.json"
    if not plan.is_file():
        pytest.skip("Original v8 formal plan is not installed in this checkout")
    raw = next(
        row for row in read_json(plan)["commands"] if row["task_id"] == "c35_gate2_diversity"
    )
    task = CampaignTask(
        task_id=raw["task_id"],
        phase=raw["phase"],
        category=raw["category"],
        argv=raw["argv"],
        outputs=[OutputSpec(**row) for row in raw["outputs"]],
        context=raw["context"],
    )
    output = task.outputs[0].resolved
    if not output.is_file():
        pytest.skip("Original v8 diversity product is not present")
    source = Path(task.argv[task.argv.index("--candidates") + 1])
    paths = [
        path
        for item in (output, source)
        for path in (item, item.with_suffix(item.suffix + ".manifest.json"))
    ]
    before = {str(path): file_sha256(path) for path in paths}
    _validate_gate_analysis_task(SimpleNamespace(), task)
    assert len(read_json(output)["per_question"]) == 1500
    assert {str(path): file_sha256(path) for path in paths} == before
