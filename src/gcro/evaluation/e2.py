"""E2 incremental graph-signal study with grouped out-of-fold prediction."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from statistics import mean, stdev
from typing import Any, Iterable, Mapping, Sequence

from ..io import stable_hash
from .scorer import _roc_auc
from .statistics import percentile, question_cluster_bootstrap

REQUIRED_RETRIEVERS = ("bm25", "bge_rerank")


def _mapping(record: object) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    if is_dataclass(record):
        return asdict(record)
    raise TypeError(f"Expected a mapping or dataclass, got {type(record).__name__}")


def _sklearn_components() -> tuple[Any, ...]:
    try:
        from sklearn.calibration import calibration_curve
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import log_loss
        from sklearn.model_selection import GroupKFold
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:  # pragma: no cover - environment-specific branch
        raise RuntimeError(
            "E2 requires scikit-learn; install the project dependencies before running "
            "this analysis"
        ) from exc
    return (
        calibration_curve,
        LogisticRegression,
        log_loss,
        GroupKFold,
        Pipeline,
        StandardScaler,
    )


def _feature_names(rows: Sequence[Mapping[str, Any]], key: str) -> list[str]:
    first = rows[0].get(key)
    if not isinstance(first, Mapping) or not first:
        raise ValueError(f"{key} must be a non-empty mapping")
    names = sorted(str(name) for name in first)
    expected = set(names)
    for row in rows:
        features = row.get(key)
        if not isinstance(features, Mapping) or set(map(str, features)) != expected:
            raise ValueError(f"All rows must expose the same {key} fields")
        for value in features.values():
            if not math.isfinite(float(value)):
                raise ValueError(f"Non-finite value in {key}")
    return names


def _matrix(rows: Sequence[Mapping[str, Any]], key: str, names: Sequence[str]) -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("E2 requires numpy") from exc
    return np.asarray([[float(row[key][name]) for name in names] for row in rows], dtype=float)


def _oof_logistic(
    features: Any,
    labels: Any,
    groups: Any,
    *,
    folds: int,
    c_value: float,
    seed: int,
) -> Any:
    (
        _calibration_curve,
        LogisticRegression,
        _log_loss,
        GroupKFold,
        Pipeline,
        StandardScaler,
    ) = _sklearn_components()
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("E2 requires numpy") from exc
    unique_groups = sorted(set(map(str, groups)))
    if len(unique_groups) < folds:
        raise ValueError(f"GroupKFold({folds}) requires at least {folds} questions")
    splitter = GroupKFold(n_splits=folds)
    predictions = np.full(len(labels), np.nan, dtype=float)
    for fold_index, (train_index, test_index) in enumerate(
        splitter.split(features, labels, groups)
    ):
        if len(set(int(value) for value in labels[train_index])) < 2:
            raise ValueError(f"Training fold {fold_index} contains only one correctness class")
        pipeline = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        penalty="l2",
                        C=c_value,
                        solver="liblinear",
                        max_iter=2_000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipeline.fit(features[train_index], labels[train_index])
        predictions[test_index] = pipeline.predict_proba(features[test_index])[:, 1]
    if not bool(np.isfinite(predictions).all()):
        raise RuntimeError("Some E2 observations did not receive an out-of-fold prediction")
    return predictions


def _calibration(labels: Any, probabilities: Any, bins: int) -> dict[str, object]:
    calibration_curve, *_rest = _sklearn_components()
    observed, predicted = calibration_curve(labels, probabilities, n_bins=bins, strategy="quantile")
    return {
        "strategy": "quantile",
        "requested_bins": bins,
        "mean_predicted_probability": [float(value) for value in predicted],
        "fraction_positive": [float(value) for value in observed],
    }


def _permuted_graph_matrix(
    rows: Sequence[Mapping[str, Any]],
    graph_matrix: Any,
    *,
    seed: int,
) -> Any:
    """Exchange complete, candidate-index-ordered graph blocks between questions."""

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("E2 requires numpy") from exc
    by_question: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_question[str(row["question_id"])].append(index)
    for indices in by_question.values():
        indices.sort(key=lambda index: int(rows[index].get("candidate_index", index)))
    by_size: dict[int, list[str]] = defaultdict(list)
    for question_id, indices in by_question.items():
        by_size[len(indices)].append(question_id)

    rng = random.Random(seed)
    output = np.empty_like(graph_matrix)
    for block_size, question_ids in by_size.items():
        ordered = sorted(question_ids)
        if len(ordered) < 2:
            raise ValueError(
                "Cannot question-block permute the sole question with candidate block size "
                f"{block_size}"
            )
        shuffled = list(ordered)
        rng.shuffle(shuffled)
        donors = shuffled[1:] + shuffled[:1]
        donor_by_recipient = dict(zip(shuffled, donors, strict=True))
        for recipient in ordered:
            recipient_indices = by_question[recipient]
            donor_indices = by_question[donor_by_recipient[recipient]]
            output[recipient_indices, :] = graph_matrix[donor_indices, :]
    return output


def _evaluate_retriever(
    rows: Sequence[Mapping[str, Any]],
    *,
    folds: int,
    c_value: float,
    cluster_resamples: int,
    permutation_repeats: int,
    calibration_bins: int,
    confidence_level: float,
    seed: int,
) -> dict[str, object]:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("E2 requires numpy") from exc
    _calibration_curve, _lr, log_loss, *_rest = _sklearn_components()
    retrieval_names = _feature_names(rows, "retrieval_features")
    graph_names = _feature_names(rows, "graph_features")
    retrieval_matrix = _matrix(rows, "retrieval_features", retrieval_names)
    graph_matrix = _matrix(rows, "graph_features", graph_names)
    combined_matrix = np.concatenate([retrieval_matrix, graph_matrix], axis=1)
    labels = np.asarray([int(bool(row["correct"])) for row in rows], dtype=int)
    groups = np.asarray([str(row["question_id"]) for row in rows], dtype=object)
    if len(set(map(int, labels))) < 2:
        raise ValueError("E2 requires both correct and incorrect candidate instances")

    prediction_r = _oof_logistic(
        retrieval_matrix, labels, groups, folds=folds, c_value=c_value, seed=seed
    )
    prediction_rg = _oof_logistic(
        combined_matrix, labels, groups, folds=folds, c_value=c_value, seed=seed
    )
    auc_r = _roc_auc(labels.tolist(), prediction_r.tolist())
    auc_rg = _roc_auc(labels.tolist(), prediction_rg.tolist())
    oof_rows = [
        {
            "question_id": str(row["question_id"]),
            "candidate_index": int(row.get("candidate_index", index)),
            "correct": int(labels[index]),
            "probability_retrieval": float(prediction_r[index]),
            "probability_retrieval_graph": float(prediction_rg[index]),
        }
        for index, row in enumerate(rows)
    ]

    def delta_auc(sample: Sequence[Mapping[str, Any]]) -> float:
        sample_labels = [int(row["correct"]) for row in sample]
        return _roc_auc(
            sample_labels,
            [float(row["probability_retrieval_graph"]) for row in sample],
        ) - _roc_auc(
            sample_labels,
            [float(row["probability_retrieval"]) for row in sample],
        )

    delta_bootstrap = question_cluster_bootstrap(
        oof_rows,
        delta_auc,
        n_resamples=cluster_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )

    permutation_deltas: list[float] = []
    for repeat in range(permutation_repeats):
        permuted_graph = _permuted_graph_matrix(rows, graph_matrix, seed=seed + 10_000 + repeat)
        permuted_combined = np.concatenate([retrieval_matrix, permuted_graph], axis=1)
        permuted_prediction = _oof_logistic(
            permuted_combined,
            labels,
            groups,
            folds=folds,
            c_value=c_value,
            seed=seed + repeat,
        )
        permutation_deltas.append(
            _roc_auc(labels.tolist(), permuted_prediction.tolist()) - auc_r
        )

    return {
        "n_questions": len(set(groups.tolist())),
        "n_candidate_instances": len(rows),
        "retrieval_feature_names": retrieval_names,
        "graph_feature_names": graph_names,
        "retrieval_only": {
            "roc_auc": auc_r,
            "log_loss": float(log_loss(labels, prediction_r, labels=[0, 1])),
            "calibration": _calibration(labels, prediction_r, calibration_bins),
        },
        "retrieval_plus_graph": {
            "roc_auc": auc_rg,
            "log_loss": float(log_loss(labels, prediction_rg, labels=[0, 1])),
            "calibration": _calibration(labels, prediction_rg, calibration_bins),
        },
        "delta_auc": asdict(delta_bootstrap),
        "permutation_control": {
            "unit": "whole question graph-feature block",
            "repeats": permutation_repeats,
            "mean_delta_auc": mean(permutation_deltas),
            "std_delta_auc": stdev(permutation_deltas) if len(permutation_deltas) > 1 else 0.0,
            "ci_lower": percentile(permutation_deltas, (1.0 - confidence_level) / 2.0),
            "ci_upper": percentile(permutation_deltas, 1.0 - (1.0 - confidence_level) / 2.0),
        },
        "oof_predictions": oof_rows,
    }


def run_e2_study(
    records: Iterable[object],
    *,
    folds: int = 5,
    c_value: float = 1.0,
    cluster_resamples: int = 1_000,
    permutation_repeats: int = 100,
    calibration_bins: int = 10,
    confidence_level: float = 0.95,
    seed: int = 42,
    required_retrievers: Sequence[str] = REQUIRED_RETRIEVERS,
    expected_candidates_per_question: int = 5,
    expected_question_ids: Sequence[str] | None = None,
    expected_dataset: str | None = None,
    expected_model_id: str | None = None,
    expected_selection_name: str | None = None,
) -> dict[str, object]:
    """Run the complete E2 protocol; fail if either retrieval setting is absent."""

    rows = [dict(_mapping(record)) for record in records]
    if not rows:
        raise ValueError("E2 requires feature rows")
    if folds < 2 or cluster_resamples <= 0 or permutation_repeats <= 0:
        raise ValueError("E2 folds, clustered resamples, and permutation repeats must be positive")
    if c_value <= 0.0:
        raise ValueError("E2 logistic-regression regularization C must be positive")
    if calibration_bins < 2:
        raise ValueError("E2 calibration requires at least two bins")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("E2 confidence_level must be between zero and one")
    if not required_retrievers or len(required_retrievers) != len(set(required_retrievers)):
        raise ValueError("E2 required_retrievers must be a non-empty unique sequence")
    if expected_candidates_per_question <= 0:
        raise ValueError("E2 expected_candidates_per_question must be positive")
    published_ids: list[str] | None = None
    published_id_set: set[str] | None = None
    if expected_question_ids is not None:
        published_ids = [str(question_id) for question_id in expected_question_ids]
        if not published_ids or len(published_ids) != len(set(published_ids)):
            raise ValueError("E2 expected_question_ids must be a non-empty unique sequence")
        published_id_set = set(published_ids)
    invalid_splits = sorted(
        {str(row.get("split", "")) for row in rows if row.get("split") != "test"}
    )
    if invalid_splits:
        raise ValueError(f"E2 must use held-out test candidate rows, found: {invalid_splits}")
    experiment_contexts = {
        (str(row.get("dataset", "")), str(row.get("model_id", ""))) for row in rows
    }
    if len(experiment_contexts) != 1:
        raise ValueError(
            "Run E2 separately for each dataset/model context; found "
            f"{sorted(experiment_contexts)}"
        )
    dataset, model_id = next(iter(experiment_contexts))
    if expected_dataset is not None and dataset != expected_dataset:
        raise ValueError(
            f"E2 dataset does not match the published selection: {dataset!r} != "
            f"{expected_dataset!r}"
        )
    if expected_model_id is not None and model_id != expected_model_id:
        raise ValueError(
            f"E2 model context does not match the requested model: {model_id!r} != "
            f"{expected_model_id!r}"
        )
    if expected_selection_name is not None:
        observed_selections = {str(row.get("selection", "")) for row in rows}
        if observed_selections != {expected_selection_name}:
            raise ValueError(
                "E2 rows do not carry the requested published selection name: "
                f"{sorted(observed_selections)}"
            )
    by_retriever: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_retriever[str(row["retriever"])].append(row)
    missing = [retriever for retriever in required_retrievers if retriever not in by_retriever]
    if missing:
        raise ValueError(
            "E2 is an all-or-nothing BM25 plus BGE-rerank study; missing retrievers: "
            f"{missing}"
        )
    unexpected = sorted(set(by_retriever) - set(required_retrievers))
    if unexpected:
        raise ValueError(f"E2 input contains unconfigured retrievers: {unexpected}")
    id_sets = {
        retriever: {str(row["question_id"]) for row in by_retriever[retriever]}
        for retriever in required_retrievers
    }
    shared_ids = id_sets[required_retrievers[0]]
    for retriever, ids in id_sets.items():
        if ids != shared_ids:
            raise ValueError(f"E2 retriever {retriever} does not use the shared question set")
        if published_id_set is not None and ids != published_id_set:
            raise ValueError(
                f"E2 retriever {retriever} does not exactly cover the published selection; "
                f"missing={sorted(published_id_set - ids)[:5]}, "
                f"extra={sorted(ids - published_id_set)[:5]}"
            )

    results: dict[str, object] = {}
    for offset, retriever in enumerate(required_retrievers):
        retriever_rows = sorted(
            by_retriever[retriever],
            key=lambda row: (str(row["question_id"]), int(row.get("candidate_index", 0))),
        )
        identities = [
            (str(row["question_id"]), int(row.get("candidate_index", index)))
            for index, row in enumerate(retriever_rows)
        ]
        if len(identities) != len(set(identities)):
            raise ValueError(f"Duplicate candidate identities for E2 retriever {retriever}")
        counts: dict[str, int] = defaultdict(int)
        indices_by_question: dict[str, set[int]] = defaultdict(set)
        for row in retriever_rows:
            question_id = str(row["question_id"])
            counts[question_id] += 1
            indices_by_question[question_id].add(int(row.get("candidate_index", -1)))
        invalid = {
            question_id: counts[question_id]
            for question_id in counts
            if counts[question_id] != expected_candidates_per_question
            or indices_by_question[question_id] != set(range(expected_candidates_per_question))
        }
        if invalid:
            raise ValueError(
                f"E2 {retriever} requires indexed candidate blocks 0.."
                f"{expected_candidates_per_question - 1}; "
                f"invalid={dict(list(sorted(invalid.items()))[:5])}"
            )
        results[retriever] = _evaluate_retriever(
            retriever_rows,
            folds=folds,
            c_value=c_value,
            cluster_resamples=cluster_resamples,
            permutation_repeats=permutation_repeats,
            calibration_bins=calibration_bins,
            confidence_level=confidence_level,
            seed=seed + 1_000 * offset,
        )
    output: dict[str, object] = {
        "dataset": dataset,
        "model_id": model_id,
        "model": "L2 logistic regression",
        "preprocessing": "fold-local StandardScaler for both models",
        "regularization_c": c_value,
        "cross_validation": f"GroupKFold(n_splits={folds}, groups=question_id)",
        "cluster_unit": "question_id",
        "retrievers_required_and_completed": list(required_retrievers),
        "question_id_set_sha256": stable_hash(sorted(shared_ids)),
        "results": results,
    }
    if published_ids is not None:
        output.update(
            {
                "selection": expected_selection_name,
                "selection_ids_sha256": stable_hash(published_ids),
                "selection_id_set_sha256": stable_hash(sorted(published_ids)),
                "published_test_selection_exact_per_retriever": True,
            }
        )
    return output
