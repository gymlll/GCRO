from __future__ import annotations

from pathlib import Path

import numpy as np

from gcro.config import ExperimentConfig
from gcro.data import (
    build_split_bundle,
    load_id_selection,
    selection_path,
    write_split_bundle,
)


def test_seed42_uses_source_order_default_rng_permutation_and_nested_subsets(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"frozen source")
    source_ids = [f"q-{index:04d}" for index in range(2400)]
    subset_specs = {
        "gate_hotpotqa": {
            "parent": "tune",
            "size": 300,
            "datasets": ["hotpotqa"],
        },
        "prompt_baselines_shared": {"parent": "test", "size": 500},
        "backbone_32b": {"parent": "test", "size": 500},
        "reliability_human_audit": {"parent": "test", "size": 100},
        "self_extraction_diagnostic": {
            "parent": "gate_hotpotqa",
            "size": 300,
            "datasets": ["hotpotqa"],
        },
    }

    bundle = build_split_bundle(
        dataset="hotpotqa",
        source_path=source,
        source_ids=source_ids,
        seed=42,
        tune_size=500,
        test_size=1000,
        subset_specs=subset_specs,
    )
    expected_indices = np.random.default_rng(42).permutation(len(source_ids))

    assert bundle.selections["tune"].question_ids == [
        source_ids[int(index)] for index in expected_indices[:500]
    ]
    assert bundle.selections["test"].question_ids == [
        source_ids[int(index)] for index in expected_indices[500:1500]
    ]
    assert set(bundle.selections["tune"].question_ids).isdisjoint(
        bundle.selections["test"].question_ids
    )
    assert (
        bundle.selections["gate_hotpotqa"].question_ids
        == bundle.selections["tune"].question_ids[:300]
    )
    assert bundle.selections["prompt_baselines_shared"].root_split == "test"
    assert (
        bundle.selections["self_extraction_diagnostic"].question_ids
        == bundle.selections["gate_hotpotqa"].question_ids[:300]
    )
    assert bundle.selections["self_extraction_diagnostic"].root_split == "tune"

    write_split_bundle(tmp_path / "prepared", bundle)
    restored = load_id_selection(selection_path(tmp_path / "prepared", "hotpotqa", "gate_hotpotqa"))
    assert restored == bundle.selections["gate_hotpotqa"]


def test_dataset_specific_gate_is_not_emitted_for_other_datasets(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"source")
    bundle = build_split_bundle(
        dataset="musique",
        source_path=source,
        source_ids=[f"m-{index}" for index in range(1600)],
        seed=42,
        tune_size=500,
        test_size=1000,
        subset_specs={
            "gate_hotpotqa": {"parent": "tune", "size": 300},
            "prompt_baselines_shared": {"parent": "test", "size": 500},
        },
    )
    assert "gate_hotpotqa" not in bundle.selections
    assert "prompt_baselines_shared" in bundle.selections


def test_formal_base_subset_specs_resolve_for_every_configured_dataset(tmp_path):
    config = ExperimentConfig.from_files(
        Path(__file__).resolve().parents[1] / "configs" / "base.yaml"
    )
    subset_specs = config.require("splits.subsets")
    source_ids = [f"q-{index:04d}" for index in range(2400)]

    for dataset in config.require("datasets"):
        source = tmp_path / f"{dataset}.source"
        source.write_bytes(dataset.encode("utf-8"))
        bundle = build_split_bundle(
            dataset=dataset,
            source_path=source,
            source_ids=source_ids,
            seed=int(config.require("seed")),
            tune_size=int(config.require("splits.tune_size")),
            test_size=int(config.require("splits.test_size")),
            subset_specs=subset_specs,
        )

        if dataset == "hotpotqa":
            expanded = bundle.selections["gate_expanded"]
            assert len(expanded.question_ids) == 1000
            assert expanded.root_split == "gate_dev"
            assert expanded.question_ids[:500] == bundle.selections["tune"].question_ids
            assert set(expanded.question_ids).isdisjoint(bundle.selections["test"].question_ids)
            expected = np.random.default_rng(42).permutation(len(source_ids))
            assert expanded.question_ids[500:] == [source_ids[int(i)] for i in expected[1500:2000]]
            write_split_bundle(tmp_path / "prepared", bundle)
            assert (
                load_id_selection(selection_path(tmp_path / "prepared", dataset, "gate_expanded"))
                == expanded
            )
            assert bundle.selections["self_extraction_diagnostic"].question_ids == (
                bundle.selections["gate_hotpotqa"].question_ids
            )
            assert len(bundle.selections["self_extraction_diagnostic"].question_ids) == 300
        else:
            assert "gate_expanded" not in bundle.selections
            assert "gate_hotpotqa" not in bundle.selections
            assert "self_extraction_diagnostic" not in bundle.selections
