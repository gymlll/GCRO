from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from gcro.scoring.aggregate import AnswerAggregator, IndividualAnswerSelector
from gcro.scoring.features import FeatureExtractor, ScoringFeatures
from gcro.scoring.scorer import MultiObjectiveScorer, ScorerWeights
from gcro.scoring.tune import TuningCandidate, WeightTuner, simplex_vectors
from gcro.types import (
    Candidate,
    CandidateScore,
    ConstraintDecision,
    GraphEntity,
    KnowledgeGraphRecord,
    QueryGraphRecord,
    ReasoningPath,
    RetrievalHit,
)


def _candidate(index: int, answer: str, normalized: str | None = None) -> Candidate:
    return Candidate(
        question_id="q1",
        candidate_index=index,
        strategy="unit",
        answer=answer,
        normalized_answer=normalized if normalized is not None else answer.casefold(),
    )


def _score(index: int, total: float, *, question_id: str = "q1") -> CandidateScore:
    return CandidateScore(question_id, index, total, {}, {}, True)


def _features(*, document_support: float = 0.0) -> ScoringFeatures:
    return ScoringFeatures(
        document_support=document_support,
        graph_coverage=0.0,
        path_alignment=0.0,
        evidence_citation=0.0,
        unsupported_entity=0.0,
        structural_inconsistency=0.0,
        verbosity=0.0,
    )


def test_feature_extraction_handles_matched_entities_with_no_aliases() -> None:
    candidate = _candidate(0, "Alpha")
    decision = ConstraintDecision("q1", 0, "soft_only", True, False)
    graph = KnowledgeGraphRecord(
        "q1", "x", [GraphEntity("a", "Alpha", [])], []
    )
    query_graph = QueryGraphRecord("q1", ["a"], ["a"], [], [])
    hits = [RetrievalHit("q1", "d1", 1, 1.0, "bm25", "Alpha", "Alpha evidence")]

    features = FeatureExtractor().extract(
        candidate, decision, hits, graph, query_graph
    )

    assert features.graph_coverage == 1.0
    assert features.document_support == 1.0
    assert features.path_alignment == 0.5


def test_path_alignment_matches_supporting_entity_aliases() -> None:
    candidate = _candidate(0, "Alpha")
    candidate.supporting_entities = ["A"]
    decision = ConstraintDecision("q1", 0, "entity_path", True, True)
    graph = KnowledgeGraphRecord(
        "q1", "x", [GraphEntity("a", "Alpha", ["A"])], []
    )
    query_graph = QueryGraphRecord(
        "q1",
        ["a"],
        ["a"],
        [],
        [ReasoningPath(["a"], [], 0)],
    )
    hits = [RetrievalHit("q1", "d1", 1, 1.0, "bm25", "Alpha", "Alpha evidence")]

    features = FeatureExtractor().extract(
        candidate, decision, hits, graph, query_graph
    )

    assert features.path_alignment == 1.0


def test_multiobjective_score_subtracts_penalties() -> None:
    weights = ScorerWeights(
        rewards={
            "document_support": 0.5,
            "graph_coverage": 0.25,
            "path_alignment": 0.0,
            "evidence_citation": 0.0,
        },
        penalties={
            "unsupported_entity": 0.5,
            "structural_inconsistency": 0.0,
            "verbosity": 0.0,
        },
    )
    scorer = MultiObjectiveScorer(weights)
    features = ScoringFeatures(1.0, 0.4, 0.0, 0.0, 0.2, 0.0, 0.0)
    candidate = _candidate(0, "Alpha")
    decision = ConstraintDecision("q1", 0, "entity_path", True, True)

    score = scorer.score(candidate, decision, features)

    assert score.total == pytest.approx(0.5)
    assert score.rewards["graph_coverage"] == 0.4
    assert score.penalties["unsupported_entity"] == 0.2


def test_vote_aggregation_preserves_duplicate_answer_instances() -> None:
    candidates = [
        _candidate(0, "Alpha", "alpha"),
        _candidate(1, "ALPHA", "alpha"),
        _candidate(2, "Beta", "beta"),
    ]
    scores = [_score(0, 0.1), _score(1, 0.2), _score(2, 100.0)]

    prediction = AnswerAggregator().aggregate(
        candidates, scores, method="gcro", model_id="model"
    )

    assert prediction.normalized_answer == "alpha"
    assert prediction.answer == "ALPHA"
    assert prediction.selected_candidate_indices == [0, 1]
    groups = {row["normalized_answer"]: row for row in prediction.metadata["groups"]}
    assert groups["alpha"]["vote_count"] == 2
    assert groups["alpha"]["candidate_indices"] == [0, 1]


def test_aggregation_uses_earliest_index_before_lexicographic_fallback() -> None:
    candidates = [_candidate(2, "Alpha"), _candidate(0, "Zulu")]
    scores = [_score(2, 1.0), _score(0, 1.0)]

    prediction = AnswerAggregator().aggregate(
        candidates, scores, method="gcro", model_id="model"
    )

    assert prediction.answer == "Zulu"
    assert prediction.selected_candidate_indices == [0]


@pytest.mark.parametrize(
    ("candidates", "scores", "message"),
    [
        (
            [_candidate(0, "Alpha"), _candidate(0, "Beta")],
            [_score(0, 1.0)],
            "Candidate indices must be unique",
        ),
        (
            [_candidate(0, "Alpha")],
            [_score(0, 1.0), _score(0, 2.0)],
            "Score candidate indices must be unique",
        ),
        (
            [_candidate(0, "Alpha")],
            [_score(1, 1.0)],
            "Missing scores",
        ),
    ],
)
def test_aggregation_rejects_broken_index_contracts(
    candidates: list[Candidate], scores: list[CandidateScore], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        AnswerAggregator().aggregate(
            candidates, scores, method="gcro", model_id="model"
        )


def test_individual_selector_reports_missing_scores_explicitly() -> None:
    with pytest.raises(ValueError, match="Missing scores"):
        IndividualAnswerSelector().aggregate(
            [_candidate(0, "Alpha")], [], method="ablation", model_id="model"
        )


def test_weight_tuner_optimizes_question_level_aggregated_answer() -> None:
    wrong = TuningCandidate(_candidate(0, "Wrong"), _features(), False, 0.0)
    correct = TuningCandidate(
        _candidate(1, "Correct"),
        _features(document_support=1.0),
        True,
        1.0,
    )

    result = WeightTuner(grid_step=1.0).tune({"q1": [wrong, correct]})

    assert result.exact_match == 1.0
    assert result.token_f1 == 1.0
    assert result.weights.rewards["document_support"] == 1.0
    assert sum(result.weights.rewards.values()) + sum(
        result.weights.penalties.values()
    ) == 1.0
    assert result.evaluated_weight_vectors == 7


def test_weight_tuner_rejects_empty_question_groups_before_aggregation() -> None:
    with pytest.raises(ValueError, match="empty groups"):
        WeightTuner(grid_step=1.0).tune({"q-empty": []})


def test_pooled_namespaces_keep_same_raw_question_across_datasets_and_models_separate() -> None:
    pooled = {}
    for dataset, model in (("data-a", "model-a"), ("data-a", "model-b"), ("data-b", "model-a")):
        key = f"{dataset}|{model}|q1"
        pooled[key] = [
            TuningCandidate(
                replace(_candidate(0, f"Wrong-{dataset}-{model}"), model_id=model),
                _features(), False, 0.0,
            ),
            TuningCandidate(
                replace(_candidate(1, f"Correct-{dataset}-{model}"), model_id=model),
                _features(document_support=1.0), True, 1.0,
            ),
        ]
    original = {key: [asdict(row) for row in rows] for key, rows in pooled.items()}
    # Independent oracle: copy both identities into unique per-group IDs. The
    # original Candidate IDs must not be mutated to obtain the same grid trials.
    renamed = {
        key: [replace(row, candidate=replace(row.candidate, question_id=key)) for row in rows]
        for key, rows in pooled.items()
    }
    observed = WeightTuner(grid_step=1.0).tune(pooled)
    expected = WeightTuner(grid_step=1.0).tune(renamed)
    assert asdict(observed) == asdict(expected)
    assert observed.exact_match == observed.token_f1 == 1.0
    assert observed.evaluated_weight_vectors == 7
    assert {key: [asdict(row) for row in rows] for key, rows in pooled.items()} == original


def test_namespaced_tuner_still_rejects_mixed_raw_question_ids() -> None:
    rows = [
        TuningCandidate(_candidate(0, "Alpha"), _features(), False, 0.0),
        TuningCandidate(
            replace(_candidate(1, "Beta"), question_id="q2"), _features(), True, 1.0,
        ),
    ]
    with pytest.raises(ValueError, match="Candidates from different questions"):
        WeightTuner(grid_step=1.0).tune({"dataset|model|q1": rows})


def test_aggregator_still_rejects_scores_for_a_different_question() -> None:
    with pytest.raises(ValueError, match="Candidate scores belong to a different question"):
        AnswerAggregator().aggregate(
            [_candidate(0, "Alpha")], [_score(0, 1.0, question_id="wrong-qid")],
            method="tuning", model_id="tuning",
        )


def _load_real_first_pooled_tuning_group():
    """Read one actual tune group, without generating text or publishing weights."""
    from gcro.config import ExperimentConfig, default_config_path
    from gcro.constraints import ConstraintEngine, ConstraintPipeline
    from gcro.evaluation.qa import score_answer
    from gcro.io import file_sha256, validate_artifact
    from gcro.serde import (
        analysis_from_dict,
        candidate_from_dict,
        graph_from_dict,
        query_graph_from_dict,
        retrieval_hit_from_dict,
    )

    root = Path("/data/gaiyiming/gcro_tcss_revision_20260905/artifacts")
    model = "llama3-8b-instruct"
    paths = {
        "ids": root / "data/hotpotqa/ids/tune.json",
        "prepared": root / "data/hotpotqa/prepared/tune.jsonl",
        "retrieval": root / "retrieval/bm25/hotpotqa/tune.jsonl",
        "graphs": root / "graphs/fixed_qwen25_7b/bm25/hotpotqa/tune/records.jsonl",
        "initial_candidates": (
            root / "candidates/graph" / model / "bm25/hotpotqa/tune/candidates.jsonl"
        ),
        "regeneration": (
            root / "candidates/restricted/standard/graph" / model
            / "bm25/hotpotqa/tune/records.jsonl"
        ),
    }
    if not all(path.is_file() for path in paths.values()):
        pytest.skip("Local completed formal tune caches are unavailable")
    for key, path in paths.items():
        if key != "ids":
            validate_artifact(path)
    qid = json.loads(paths["ids"].read_text())["question_ids"][0]
    assert qid == "5add1d575542992c1e3a2540"

    def selected_rows(path):
        with path.open() as handle:
            return [row for line in handle if (row := json.loads(line))["question_id"] == qid]

    example = selected_rows(paths["prepared"])[0]
    graph_row = selected_rows(paths["graphs"])[0]
    graph, query_graph, analysis = (
        graph_from_dict(graph_row["graph"]), query_graph_from_dict(graph_row["query_graph"]),
        analysis_from_dict(graph_row["analysis"]),
    )
    hits = [retrieval_hit_from_dict(row) for row in selected_rows(paths["retrieval"])]
    initial = [candidate_from_dict(row) for row in selected_rows(paths["initial_candidates"])]
    regeneration_record = selected_rows(paths["regeneration"])[0]
    cached = [candidate_from_dict(row) for row in regeneration_record["regeneration_candidates"]]
    config = ExperimentConfig.from_files(default_config_path())
    constraints = config.require("constraints")
    engine = ConstraintEngine(
        maximum_path_length=constraints["entity_path"]["maximum_path_length"],
        entity_match_threshold=constraints["entity_path"]["answer_entity_match_threshold"],
        fail_closed_comparison=constraints["comparison"]["fail_closed_when_inconclusive"],
    )
    requested = []

    def regenerate(index, round_number):
        requested.append((index, round_number))
        assert len(cached) == 1 and index == 5 and round_number == 1
        return cached[0]

    run = ConstraintPipeline(
        engine,
        maximum_regeneration_rounds=constraints["fallback"]["maximum_regeneration_rounds"],
        candidates_per_round=constraints["fallback"]["candidates_per_round"],
    ).apply(
        initial, policy=example["pred_constraint_policy"], graph=graph,
        query_graph=query_graph, analysis=analysis, regenerate=regenerate,
    )
    assert [c.candidate_index for c in run.selection_candidates] == (
        regeneration_record["selection_candidate_indices"]
    )
    assert len(requested) == len(cached)
    decisions = {decision.candidate_index: decision for decision in run.all_decisions}
    extractor = FeatureExtractor(
        entity_match_threshold=constraints["entity_path"]["answer_entity_match_threshold"],
        maximum_path_length=constraints["entity_path"]["maximum_path_length"],
    )
    tuning_rows = []
    for candidate in run.selection_candidates:
        features = extractor.extract(
            candidate, decisions[candidate.candidate_index], hits, graph, query_graph,
        )
        # These are the existing tune labels; no test split or model request is used.
        correct = score_answer(candidate.answer, example["answers"])
        tuning_rows.append(TuningCandidate(
            candidate, features, bool(correct.exact_match), correct.token_f1,
        ))
    inputs = {key: {"path": str(path), "sha256": file_sha256(path)}
              for key, path in paths.items()}
    return f"hotpotqa|{model}|{qid}", tuning_rows, inputs, config


def test_real_first_pooled_tune_group_replays_without_model_calls() -> None:
    key, rows, _inputs, _config = _load_real_first_pooled_tuning_group()
    original = [asdict(row) for row in rows]
    result = WeightTuner(grid_step=1.0).tune({key: rows})
    assert result.evaluated_weight_vectors == 7
    assert [asdict(row) for row in rows] == original
    assert {row.candidate.question_id for row in rows} == {"5add1d575542992c1e3a2540"}


@pytest.mark.parametrize(("dimension", "step"), [(0, 0.5), (2, 0.0), (2, 0.3)])
def test_simplex_grid_rejects_invalid_shapes(dimension: int, step: float) -> None:
    with pytest.raises(ValueError):
        list(simplex_vectors(dimension, step))
