#!/usr/bin/env python3
"""Run preregistered paired question bootstraps and Holm correction."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from gcro.config import ExperimentConfig, default_config_path
from gcro.evaluation.statistics import (
    holm_bonferroni,
    paired_question_bootstrap,
    summarize_stochastic_seeds,
)
from gcro.io import (
    ensure_distinct_output_paths,
    file_sha256,
    iter_jsonl,
    stable_hash,
    validate_artifact,
    write_json_artifact,
)

STOCHASTIC_METHODS = {
    "self_consistency",
    "tot_5_request",
    "tot_official_structure",
}
FROZEN_STRATA_FIELDS = (
    "dataset",
    "selection",
    "selection_id_set_sha256",
    "model_id",
    "retriever",
)
FAMILY_MATRIX_KEYS = {
    "primary": "primary_qa",
    "gate2": "gate2_graph_contribution",
    "gate3": "gate3_large_backbone",
    "stronger_backbone": "stronger_backbone",
    "prompt_baselines": "prompt_baselines",
    "retrieval_robustness": "retrieval_robustness",
    "stronger_backbone_full_optional": "stronger_backbone_full_optional",
}


def _field(row: dict[str, object], key: str, default: object = "unknown") -> object:
    if key in row:
        return row[key]
    metadata = row.get("metadata", {})
    return metadata.get(key, default) if isinstance(metadata, dict) else default


def _parse_comparison(value: str) -> tuple[str, str]:
    parts = [part.strip() for part in value.split(":", maxsplit=1)]
    if len(parts) != 2 or not all(parts):
        raise argparse.ArgumentTypeError("comparison must be METHOD_A:METHOD_B")
    return parts[0], parts[1]


def _question_scores(
    rows: list[dict[str, object]], metric_key: str, *, deterministic_seed: int
) -> dict[str, dict[str, float]]:
    """Average only frozen stochastic seeds; deterministic duplicates fail."""

    by_method_seed_question: dict[tuple[str, str, str], float] = {}
    seed_ids: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        method = str(row["method"])
        question_id = str(row["question_id"])
        raw_seed = row.get("generation_seed", "deterministic")
        seed = "deterministic" if raw_seed is None or not str(raw_seed).strip() else str(raw_seed)
        raw_replicate = row.get("replicate_id", "deterministic")
        replicate_id = (
            "deterministic"
            if raw_replicate is None or not str(raw_replicate).strip()
            else str(raw_replicate)
        )
        if method in STOCHASTIC_METHODS:
            if seed == "deterministic" or replicate_id != f"generation_seed_{seed}":
                raise ValueError(
                    f"{method} requires replicate_id=generation_seed_<seed>; "
                    f"observed seed={seed!r}, replicate_id={replicate_id!r}"
                )
            seed_key = seed
        else:
            if replicate_id != "deterministic" or seed not in {
                "deterministic",
                str(deterministic_seed),
            }:
                raise ValueError(
                    f"Deterministic method {method} must have one deterministic replicate and "
                    f"may only record the frozen request seed {deterministic_seed}; observed "
                    f"seed={seed!r}, replicate_id={replicate_id!r}"
                )
            # A temperature-zero method has one statistical replicate.  Some
            # runners preserve the fixed request seed while artifact replays
            # write ``deterministic``; neither is a stochastic repetition.
            seed_key = "deterministic"
        key = (method, seed_key, question_id)
        if key in by_method_seed_question:
            raise ValueError(f"Duplicate score row for method/seed/question: {key}")
        metric_value = row[metric_key]
        if not isinstance(metric_value, int | float):
            raise ValueError(f"Score {metric_key!r} must be numeric for method/seed/question {key}")
        by_method_seed_question[key] = float(metric_value)
        seed_ids[method].add(seed_key)

    output: dict[str, dict[str, float]] = {}
    for method, seeds in seed_ids.items():
        sets = {
            seed: {
                question_id
                for candidate_method, candidate_seed, question_id in by_method_seed_question
                if candidate_method == method and candidate_seed == seed
            }
            for seed in seeds
        }
        reference = sets[sorted(seeds)[0]]
        for seed, ids in sets.items():
            if ids != reference:
                raise ValueError(f"Generation seed {seed} for {method} does not use shared IDs")
        output[method] = {
            question_id: mean(
                by_method_seed_question[(method, seed, question_id)] for seed in sorted(seeds)
            )
            for question_id in sorted(reference)
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--metric", choices=("exact_match", "token_f1"), default="exact_match")
    parser.add_argument(
        "--stratify-by",
        default="dataset,selection,selection_id_set_sha256,model_id,retriever",
        help="comma-separated independent result-table strata",
    )
    parser.add_argument("--comparison", action="append", type=_parse_comparison)
    parser.add_argument(
        "--comparison-family",
        choices=tuple(FAMILY_MATRIX_KEYS),
        default="primary",
        help="Frozen experiment block whose complete method/comparison family is required.",
    )
    parser.add_argument(
        "--gate3-small-reference",
        action="store_true",
        help="For gate3 only, require a configured primary small backbone on Gate-3 IDs.",
    )
    parser.add_argument(
        "--gate2-inconclusive-expansion",
        action="store_true",
        help=(
            "For gate2 only, admit the one preregistered full dev-1000 follow-up; "
            "evaluate_gates.py still requires the initial inconclusive decision."
        ),
    )
    parser.add_argument(
        "--gate3-inconclusive-expansion",
        action="store_true",
        help=(
            "For gate3 only, admit the one preregistered full dev-1000 follow-up; "
            "evaluate_gates.py still requires the initial inconclusive decision."
        ),
    )
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=default_config_path().with_name("experiment_matrix.yaml"),
    )
    parser.add_argument("--resamples", type=int)
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ensure_distinct_output_paths(
        (args.output,),
        (args.scores, args.config, args.matrix_config),
    )

    config = ExperimentConfig.from_files(args.config, args.matrix_config)
    deterministic_repetitions = int(
        config.require("experiment_matrix.statistical_inference.deterministic_repetitions")
    )
    if deterministic_repetitions != 1:
        raise ValueError("The frozen statistical protocol requires deterministic_repetitions=1")
    matrix_stochastic = set(
        config.require("experiment_matrix.statistical_inference.stochastic_methods")
    )
    if matrix_stochastic != {"self_consistency", "tot_5_request"}:
        raise ValueError(
            "Frozen stochastic method list changed in experiment_matrix.yaml: "
            f"{sorted(matrix_stochastic)}"
        )
    frozen_resamples = int(config.require("statistics.paired_bootstrap_resamples"))
    frozen_confidence = float(config.require("statistics.confidence_level"))
    frozen_seed = int(config.require("seed"))
    frozen_alpha = float(config.get("statistics.alpha", 0.05))
    supplied_numeric = {
        "resamples": (args.resamples, frozen_resamples),
        "confidence": (args.confidence, frozen_confidence),
        "seed": (args.seed, frozen_seed),
        "alpha": (args.alpha, frozen_alpha),
    }
    mismatched_numeric = {
        key: {"supplied": supplied, "frozen": frozen}
        for key, (supplied, frozen) in supplied_numeric.items()
        if supplied is not None and supplied != frozen
    }
    if mismatched_numeric:
        raise ValueError(f"CLI cannot override frozen inference settings: {mismatched_numeric}")
    resamples = frozen_resamples
    confidence = frozen_confidence
    seed = frozen_seed
    alpha = frozen_alpha
    primary_comparisons = [
        (str(pair[0]), str(pair[1]))
        for pair in config.require("experiment_matrix.statistical_inference.primary_comparisons")
    ]
    if primary_comparisons != [
        (str(pair[0]), str(pair[1])) for pair in config.require("statistics.primary_comparisons")
    ]:
        raise ValueError("base.yaml and experiment_matrix.yaml primary comparisons differ")
    matrix_key = FAMILY_MATRIX_KEYS[args.comparison_family]
    family_matrix = config.require(f"experiment_matrix.{matrix_key}")
    family_methods = {str(value) for value in family_matrix["methods"]}
    comparisons = [
        pair
        for pair in primary_comparisons
        if pair[0] in family_methods and pair[1] in family_methods
    ]
    if args.comparison is not None and args.comparison != comparisons:
        raise ValueError(
            "--comparison is assertion-only and must equal the complete frozen family; "
            f"expected={comparisons}, observed={args.comparison}"
        )
    if not comparisons:
        raise ValueError(f"No frozen primary comparisons apply to {args.comparison_family}")
    if args.gate3_small_reference and args.comparison_family != "gate3":
        raise ValueError("--gate3-small-reference is valid only for --comparison-family gate3")
    if args.gate3_inconclusive_expansion and args.comparison_family != "gate3":
        raise ValueError(
            "--gate3-inconclusive-expansion is valid only for --comparison-family gate3"
        )
    if args.gate2_inconclusive_expansion and args.comparison_family != "gate2":
        raise ValueError(
            "--gate2-inconclusive-expansion is valid only for --comparison-family gate2"
        )
    if args.gate2_inconclusive_expansion and args.gate3_inconclusive_expansion:
        raise ValueError("Gate-2 and Gate-3 expansion modes are mutually exclusive")
    gate_expansion = bool(
        args.gate2_inconclusive_expansion or args.gate3_inconclusive_expansion
    )

    scores_manifest = validate_artifact(args.scores)
    allowed_score_stages = {
        "evaluate_predictions_question_scores",
        "merge_qa_question_scores",
    }
    if scores_manifest.stage not in allowed_score_stages:
        raise ValueError(
            "Statistics require evaluated QA question scores or their dedicated merge; "
            f"observed stage={scores_manifest.stage!r}"
        )
    if scores_manifest.stage == "merge_qa_question_scores":
        source_stages = (scores_manifest.metadata or {}).get("source_stages")
        if not isinstance(source_stages, dict) or set(source_stages.values()) != {
            "evaluate_predictions_question_scores"
        }:
            raise ValueError(
                "Merged statistics input must contain only evaluated QA question-score artifacts"
            )
    rows = [dict(row) for row in iter_jsonl(args.scores)]
    if not rows:
        raise ValueError("No question-level score rows were supplied")
    if any(args.metric not in row for row in rows):
        raise ValueError(f"Some score rows do not contain metric {args.metric!r}")
    strata_fields = tuple(field.strip() for field in args.stratify_by.split(",") if field.strip())
    if strata_fields != FROZEN_STRATA_FIELDS:
        raise ValueError(
            "Formal statistics must preserve the frozen full stratum: "
            f"{','.join(FROZEN_STRATA_FIELDS)}"
        )
    strata: dict[tuple[str, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        strata[tuple(str(_field(row, field)) for field in strata_fields)].append(row)
    stratum_outputs: list[dict[str, object]] = []
    for stratum_index, (stratum_key, stratum_rows) in enumerate(sorted(strata.items())):
        stratum_context = dict(zip(strata_fields, stratum_key, strict=True))
        configured_datasets = {str(value) for value in family_matrix["datasets"]}
        configured_selection = (
            "gate_expanded" if gate_expansion else str(family_matrix["selection"])
        )
        configured_retriever = str(family_matrix["retriever"])
        configured_backbones = {
            str(value)
            for value in family_matrix.get(
                "backbones",
                config.require("experiment_matrix.primary_qa.backbones"),
            )
        }
        if args.gate3_small_reference:
            configured_backbones = {
                str(value) for value in config.require("experiment_matrix.primary_qa.backbones")
            }
        if (
            stratum_context["dataset"] not in configured_datasets
            or stratum_context["selection"] != configured_selection
            or stratum_context["retriever"] != configured_retriever
            or stratum_context["model_id"] not in configured_backbones
        ):
            raise ValueError(
                f"Statistics stratum is outside comparison family {args.comparison_family}: "
                f"{stratum_context}"
            )
        observed_methods = {str(row.get("method", "")) for row in stratum_rows}
        if observed_methods != family_methods:
            raise ValueError(
                f"Statistics stratum must contain the complete {args.comparison_family} method "
                f"set; expected={sorted(family_methods)}, observed={sorted(observed_methods)}"
            )
        expected_seed_sets = {
            "self_consistency": {
                str(value)
                for value in config.require("baselines.self_consistency.generation_seeds")
            },
            "tot_5_request": {
                str(value)
                for value in config.require("baselines.tree_of_thoughts.generation_seeds")
            },
            "tot_official_structure": {
                str(value)
                for value in config.require("baselines.tree_of_thoughts.generation_seeds")
            },
        }
        for stochastic_method, expected_seeds in expected_seed_sets.items():
            observed_seeds = {
                (
                    "deterministic"
                    if row.get("generation_seed", "deterministic") is None
                    or not str(row.get("generation_seed", "deterministic")).strip()
                    else str(row.get("generation_seed", "deterministic"))
                )
                for row in stratum_rows
                if str(row.get("method", "")) == stochastic_method
            }
            if observed_seeds and observed_seeds != expected_seeds:
                raise ValueError(
                    f"{stochastic_method} statistics require exactly the frozen generation "
                    f"seeds; expected={sorted(expected_seeds)}, "
                    f"observed={sorted(observed_seeds)}"
                )
        by_method = _question_scores(
            stratum_rows,
            args.metric,
            deterministic_seed=frozen_seed,
        )
        method_id_sets = {method: set(scores) for method, scores in by_method.items()}
        reference_ids = next(iter(method_id_sets.values()))
        if any(question_ids != reference_ids for question_ids in method_id_sets.values()):
            raise ValueError("All methods in a statistics stratum must use identical question IDs")
        if gate_expansion and len(reference_ids) != int(
            config.require("splits.subsets.gate_expanded.size")
        ):
            raise ValueError(
                "Gate inconclusive expansion must contain the complete dev-1000 ID set"
            )
        observed_set_sha256 = stable_hash(sorted(reference_ids))
        declared_hashes = {str(_field(row, "selection_id_set_sha256", "")) for row in stratum_rows}
        if declared_hashes != {observed_set_sha256}:
            raise ValueError(
                "Declared selection ID-set hash does not match observed statistics rows: "
                f"declared={sorted(declared_hashes)}, observed={observed_set_sha256}"
            )
        results: dict[str, dict[str, object]] = {}
        raw_p_values: dict[str, float] = {}
        for comparison_index, (method_a, method_b) in enumerate(comparisons):
            if method_a not in by_method or method_b not in by_method:
                raise ValueError(
                    f"Missing scores for primary comparison {method_a}:{method_b} "
                    f"in stratum {stratum_key}"
                )
            name = f"{method_a}_vs_{method_b}"
            bootstrap = paired_question_bootstrap(
                by_method[method_a],
                by_method[method_b],
                n_resamples=resamples,
                confidence_level=confidence,
                seed=seed + stratum_index * 100 + comparison_index,
            )
            results[name] = {
                "method_a": method_a,
                "method_b": method_b,
                **asdict(bootstrap),
            }
            if bootstrap.p_value_two_sided is None:
                raise RuntimeError("Paired bootstrap unexpectedly omitted a p-value")
            raw_p_values[name] = bootstrap.p_value_two_sided
        seed_rows = [{**row, "score": row[args.metric]} for row in stratum_rows]
        stratum_outputs.append(
            {
                **{field: value for field, value in zip(strata_fields, stratum_key, strict=True)},
                "comparisons": results,
                "n_questions": len(reference_ids),
                "observed_question_id_set_sha256": observed_set_sha256,
                "holm_bonferroni": holm_bonferroni(raw_p_values, alpha=alpha),
                "holm_family": sorted(raw_p_values),
                "seed_summary": summarize_stochastic_seeds(seed_rows),
            }
        )
    report = {
        "metric": args.metric,
        "paired_unit": "question_id",
        "deterministic_repetitions": deterministic_repetitions,
        "stochastic_methods": sorted(matrix_stochastic),
        "comparison_family": args.comparison_family,
        "gate3_small_reference": args.gate3_small_reference,
        "gate2_inconclusive_expansion": args.gate2_inconclusive_expansion,
        "gate3_inconclusive_expansion": args.gate3_inconclusive_expansion,
        "stochastic_method_protocol": (
            "mean per question across seeds for paired inference; seed-level mean±sample-SD "
            "also reported"
        ),
        "stratify_by": list(strata_fields),
        "strata": stratum_outputs,
    }
    artifact_config = {
        "config_hash": config.hash,
        "metric": args.metric,
        "stratify_by": list(strata_fields),
        "comparisons": comparisons,
        "resamples": resamples,
        "confidence": confidence,
        "seed": seed,
        "alpha": alpha,
        "comparison_family": args.comparison_family,
        "gate3_small_reference": args.gate3_small_reference,
        "deterministic_repetitions": deterministic_repetitions,
        "stochastic_methods": sorted(matrix_stochastic),
    }
    artifact_metadata = {
        "n_strata": len(stratum_outputs),
        "comparison_family": args.comparison_family,
        "gate3_small_reference": args.gate3_small_reference,
    }
    if args.gate3_inconclusive_expansion:
        artifact_config["gate3_inconclusive_expansion"] = True
        artifact_metadata["gate3_inconclusive_expansion"] = True
    if args.gate2_inconclusive_expansion:
        artifact_config["gate2_inconclusive_expansion"] = True
        artifact_metadata["gate2_inconclusive_expansion"] = True
    write_json_artifact(
        args.output,
        report,
        stage="run_statistics",
        config=artifact_config,
        input_hashes={
            "scores": file_sha256(args.scores),
            "config": file_sha256(args.config),
            "matrix_config": file_sha256(args.matrix_config),
        },
        metadata=artifact_metadata,
    )


if __name__ == "__main__":
    main()
