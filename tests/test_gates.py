from __future__ import annotations

import pytest

from gcro.config import ExperimentConfig, default_config_path
from gcro.data import build_split_bundle, selection_path, write_split_bundle
from gcro.evaluation.statistics import BootstrapResult
from gcro.experiments.gates import (
    assert_gate_context,
    decide_gate1,
    decide_gate2_with_inconclusive_expansion,
    decide_gate3_with_scaling_diagnostic,
    frozen_gate_protocol,
)
from scripts.evaluate_gates import (
    _gate3_decision_context,
    _gate3_policy,
    _gate_expansion_policy,
    _validate_selection,
)


def _result(estimate: float, lower: float, upper: float) -> BootstrapResult:
    return BootstrapResult(estimate, lower, upper, 0.01, 300, 1000, 1000, 42, 0.95)


def test_gate1_requires_enrichment_and_retention() -> None:
    decision = decide_gate1(
        _result(1.20, 1.10, 1.30),
        _result(0.96, 0.92, 0.99),
        enrichment_epsilon=0.02,
        minimum_oracle_retention=0.90,
    )
    assert decision.status == "continue"


def test_gate1_does_not_hide_low_retention() -> None:
    decision = decide_gate1(
        _result(1.20, 1.10, 1.30),
        _result(0.70, 0.65, 0.75),
        enrichment_epsilon=0.02,
        minimum_oracle_retention=0.90,
    )
    assert decision.status == "pivot"


def test_gate1_initial_inconclusive_allows_one_dev1000_expansion() -> None:
    decision = decide_gate1(
        _result(1.03, 0.99, 1.07),
        _result(0.95, 0.89, 0.99),
        enrichment_epsilon=0.02,
        minimum_oracle_retention=0.90,
    )

    assert decision.status == "inconclusive"
    assert "complete gate_expanded-1000" in decision.required_action
    assert "identical methods, model, retriever, scorer weights, and thresholds" in (
        decision.required_action
    )
    assert decision.metadata["analysis_phase"] == "initial_300"
    assert decision.metadata["inconclusive_expansion"]["maximum_expansions"] == 1


def test_gate1_second_inconclusive_stops_without_test_peeking() -> None:
    decision = decide_gate1(
        BootstrapResult(1.03, 0.99, 1.07, 0.2, 1000, 1000, 1000, 42, 0.95),
        BootstrapResult(0.95, 0.89, 0.99, 0.2, 1000, 1000, 1000, 42, 0.95),
        enrichment_epsilon=0.02,
        minimum_oracle_retention=0.90,
        analysis_phase="inconclusive_expansion_1000",
    )

    assert decision.status == "inconclusive"
    assert decision.required_action.startswith("Stop the Gate analysis")
    assert "do not expand again" in decision.required_action


def test_gate2_initial_then_second_inconclusive_is_at_most_once() -> None:
    initial = decide_gate2_with_inconclusive_expansion(
        _result(0.01, -0.01, 0.03),
        effect_epsilon=0.005,
    )
    expanded = decide_gate2_with_inconclusive_expansion(
        BootstrapResult(0.01, -0.01, 0.03, 0.2, 1000, 1000, 1000, 42, 0.95),
        effect_epsilon=0.005,
        analysis_phase="inconclusive_expansion_1000",
    )

    assert initial.status == expanded.status == "inconclusive"
    assert "complete gate_expanded-1000" in initial.required_action
    assert expanded.required_action.startswith("Stop the Gate analysis")
    assert expanded.metadata["primary_comparison"] == [
        "gcro",
        "multi_prompt_no_graph",
    ]


def test_gate3_triggers_fixed_self_extraction_diagnostic() -> None:
    decision = decide_gate3_with_scaling_diagnostic(
        _result(0.01, -0.01, 0.03),
        small_backbone_gain=0.04,
        effect_epsilon=0.005,
        trigger_gain_drop=0.005,
    )
    assert decision.status == "diagnose"


def test_gate3_initial_inconclusive_allows_only_full_tune_expansion() -> None:
    decision = decide_gate3_with_scaling_diagnostic(
        _result(0.01, -0.01, 0.03),
        small_backbone_gain=0.01,
        effect_epsilon=0.005,
        trigger_gain_drop=0.005,
    )

    assert decision.status == "inconclusive"
    assert "complete gate_expanded-1000" in decision.required_action
    assert "do not inspect held-out test" in decision.required_action
    assert decision.metadata["inconclusive_expansion"] == {
        "selection": "gate_expanded",
        "root_split": "gate_dev",
        "total_questions": 1000,
        "maximum_expansions": 1,
        "allow_interim_method_changes": False,
        "allow_held_out_test_decision": False,
    }


def test_gate3_second_inconclusive_stops_without_test_peeking() -> None:
    decision = decide_gate3_with_scaling_diagnostic(
        BootstrapResult(0.01, -0.01, 0.03, 0.2, 1000, 1000, 1000, 42, 0.95),
        small_backbone_gain=0.01,
        effect_epsilon=0.005,
        trigger_gain_drop=0.005,
        analysis_phase="inconclusive_expansion_1000",
    )

    assert decision.status == "inconclusive"
    assert "Stop the Gate analysis" in decision.required_action
    assert "do not expand again" in decision.required_action


def _experiment() -> ExperimentConfig:
    base = default_config_path()
    return ExperimentConfig.from_files(base, base.with_name("experiment_matrix.yaml"))


def test_gate2_protocol_is_loaded_from_the_frozen_matrix() -> None:
    protocol = frozen_gate_protocol(_experiment(), "gate2_graph_contribution")

    assert protocol.dataset == "hotpotqa"
    assert protocol.selection == "gate_hotpotqa"
    assert protocol.retriever == "bm25"
    assert protocol.model_id == "llama3-8b-instruct"
    assert set(protocol.methods) == {
        "gcro",
        "multi_prompt_no_graph",
        "self_consistency",
    }

    policy = _gate_expansion_policy(_experiment(), "gate2_graph_contribution")
    assert policy["maximum_expansions"] == 1
    assert policy["expansion"] == {
        "trigger_status": "inconclusive",
        "selection": "gate_expanded",
        "root_split": "gate_dev",
        "total_questions": 1000,
        "reuse_frozen_methods_and_thresholds": True,
        "allow_interim_method_changes": False,
        "allow_held_out_test_decision": False,
    }


def test_gate3_protocol_is_hotpot_tune_300_only() -> None:
    experiment = _experiment()
    with pytest.raises(ValueError, match="is not configured"):
        frozen_gate_protocol(
            experiment,
            "gate3_large_backbone",
            dataset="not-a-dataset",
        )

    protocol = frozen_gate_protocol(experiment, "gate3_large_backbone")
    policy = _gate3_policy(experiment)

    assert protocol.dataset == "hotpotqa"
    assert protocol.model_id == "qwen2.5-32b-instruct"
    assert protocol.selection == "gate_hotpotqa"
    assert policy["primary_pair"] == ("gcro", "lightrag_controlled")
    assert policy["mechanism_diagnostic_pair"] == (
        "gcro",
        "multi_prompt_no_graph",
    )
    assert policy["expansion"] == {
        "trigger_status": "inconclusive",
        "selection": "gate_expanded",
        "root_split": "gate_dev",
        "total_questions": 1000,
        "reuse_frozen_methods_and_thresholds": True,
        "allow_interim_method_changes": False,
        "allow_held_out_test_decision": False,
    }


def test_gate3_status_ignores_secondary_no_graph_effect() -> None:
    primary_context = {"method_a": "gcro", "method_b": "lightrag_controlled"}
    mechanism_context = {"method_a": "gcro", "method_b": "multi_prompt_no_graph"}
    policy = _gate3_policy(_experiment())
    decision, context = _gate3_decision_context(
        primary_result=_result(0.04, 0.02, 0.06),
        primary_context=primary_context,
        mechanism_result=_result(-0.20, -0.25, -0.15),
        mechanism_context=mechanism_context,
        small_primary_result=_result(0.05, 0.03, 0.07),
        small_primary_context=primary_context,
        effect_epsilon=0.005,
        trigger_gain_drop=0.02,
        analysis_phase="initial_300",
        policy=policy,
    )

    assert decision.status == "continue"
    assert context["primary_controlled_lightrag"]["affects_gate_status"] is True
    assert context["secondary_no_graph_mechanism"]["affects_gate_status"] is False


def test_gate3_selection_validation_accepts_only_tune_prefix_then_full_tune(
    tmp_path,
) -> None:
    experiment = _experiment()
    source = tmp_path / "source.bin"
    source.write_bytes(b"frozen source")
    bundle = build_split_bundle(
        dataset="hotpotqa",
        source_path=source,
        source_ids=[f"q-{index:04d}" for index in range(2400)],
        seed=int(experiment.require("seed")),
        tune_size=int(experiment.require("splits.tune_size")),
        test_size=int(experiment.require("splits.test_size")),
        subset_specs=experiment.require("splits.subsets"),
    )
    root = tmp_path / "prepared"
    write_split_bundle(root, bundle)
    protocol = frozen_gate_protocol(experiment, "gate3_large_backbone")
    initial_path = selection_path(root, "hotpotqa", "gate_hotpotqa")
    tune_path = selection_path(root, "hotpotqa", "gate_expanded")
    test_path = selection_path(root, "hotpotqa", "test")

    _validate_selection(bundle.selections["gate_hotpotqa"], protocol, experiment, initial_path)
    _validate_selection(
        bundle.selections["gate_expanded"],
        protocol,
        experiment,
        tune_path,
        expansion_policy=_gate3_policy(experiment)["expansion"],
    )
    with pytest.raises(ValueError, match="expected_name='gate_expanded'"):
        _validate_selection(
            bundle.selections["test"],
            protocol,
            experiment,
            test_path,
            expansion_policy=_gate3_policy(experiment)["expansion"],
        )


def test_cli_context_cannot_relabel_a_frozen_gate_protocol() -> None:
    protocol = frozen_gate_protocol(_experiment(), "gate2_graph_contribution")

    assert_gate_context(
        protocol,
        dataset="hotpotqa",
        model_id="llama3-8b-instruct",
        retriever="bm25",
    )
    with pytest.raises(ValueError, match="cannot override"):
        assert_gate_context(protocol, retriever="bge_rerank")
