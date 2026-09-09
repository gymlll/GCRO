from __future__ import annotations

from collections.abc import Sequence

from gcro.evaluation.reliability import load_external_scores
from gcro.io import stable_hash
from gcro.reliability import NLIPairScore, ReliabilityEvaluator, ReliabilityRequest
from gcro.reliability.minicheck import MiniCheckVerifier


class FakeVerifier:
    verifier_id = "independent-nli:test"

    def __init__(self) -> None:
        self.calls = 0

    def score_pairs(
        self,
        premises: Sequence[str],
        claims: Sequence[str],
    ) -> Sequence[NLIPairScore]:
        self.calls += 1
        probabilities = (0.9, 0.4)
        return tuple(
            NLIPairScore(
                premise=premise,
                claim=claim,
                verifier_label=int(probability > 0.5),
                support_probability=probability,
            )
            for premise, claim, probability in zip(premises, claims, probabilities, strict=True)
        )


def test_sentence_and_response_reliability_are_separate() -> None:
    verifier = FakeVerifier()
    evaluator = ReliabilityEvaluator(
        verifier=verifier,
        sentence_splitter=lambda _answer: ("Supported claim.", "Unsupported claim."),
    )
    result = evaluator.evaluate(
        observation_id="obs",
        question_id="q1",
        method="naive_rag",
        answer="Two claims.",
        evidence=("Evidence.",),
        evidence_scope="retrieved",
    )
    assert len(result.sentences) == 2
    assert result.response.all_sentences_supported is False
    assert result.response.minimum_support_probability == 0.4
    assert result.response.supported_sentence_rate == 0.5
    assert result.response.to_dict()["entailment_score"] == 0.4
    assert result.response.to_dict()["entailed"] is False


def test_multiple_answers_share_one_verifier_call_without_crossing_boundaries() -> None:
    verifier = FakeVerifier()
    evaluator = ReliabilityEvaluator(
        verifier=verifier,
        sentence_splitter=lambda answer: (answer,),
    )
    results = evaluator.evaluate_many(
        (
            ReliabilityRequest(
                observation_id="first",
                question_id="q1",
                method="gcro",
                answer="First claim.",
                evidence=("First evidence.",),
                evidence_scope="retrieved",
            ),
            ReliabilityRequest(
                observation_id="second",
                question_id="q2",
                method="gcro",
                answer="Second claim.",
                evidence=("Second evidence.",),
                evidence_scope="retrieved",
            ),
        )
    )
    assert verifier.calls == 1
    assert [result.response.observation_id for result in results] == ["first", "second"]
    assert [result.response.minimum_support_probability for result in results] == [0.9, 0.4]
    assert results[0].sentences[0].claim == "First claim."
    assert results[1].sentences[0].claim == "Second claim."


class FakeMiniCheckScorer:
    def score(self, *, docs: list[str], claims: list[str]) -> tuple[object, object, object, object]:
        assert docs == ["evidence"]
        assert claims == ["claim"]
        return [1], [0.8], [["chunk"]], [[0.8]]


def test_minicheck_adapter_preserves_all_four_official_outputs() -> None:
    verifier = MiniCheckVerifier(FakeMiniCheckScorer(), "flan-t5-large")
    score = verifier.score_pairs(["evidence"], ["claim"])[0]
    assert score.verifier_label == 1
    assert score.support_probability == 0.8
    assert score.used_chunks == ["chunk"]
    assert score.support_probability_per_chunk == [0.8]


def test_empty_answer_is_response_level_unsupported_without_model_call() -> None:
    verifier = FakeVerifier()
    evaluator = ReliabilityEvaluator(verifier=verifier)
    result = evaluator.evaluate(
        observation_id="empty",
        question_id="q1",
        method="base_llm",
        answer="",
        evidence=("Evidence.",),
        evidence_scope="retrieved",
    )
    assert result.sentences == ()
    assert result.response.all_sentences_supported is False
    assert result.response.minimum_support_probability == 0.0
    assert verifier.calls == 0


def test_probability_equal_to_threshold_is_not_supported() -> None:
    class BoundaryVerifier:
        verifier_id = "independent-nli:boundary"

        def score_pairs(
            self,
            premises: Sequence[str],
            claims: Sequence[str],
        ) -> Sequence[NLIPairScore]:
            return tuple(
                NLIPairScore(premise, claim, 0, 0.5)
                for premise, claim in zip(premises, claims, strict=True)
            )

    result = ReliabilityEvaluator(
        verifier=BoundaryVerifier(),
        entailment_threshold=0.5,
        sentence_splitter=lambda answer: (answer,),
    ).evaluate(
        observation_id="boundary",
        question_id="q1",
        method="gcro",
        answer="Claim.",
        evidence=("Evidence.",),
        evidence_scope="retrieved",
    )
    assert result.sentences[0].supported_at_threshold is False
    assert result.response.all_sentences_supported is False
    row = {
        **result.response.to_dict(),
        "report_point": "gcro_final_all",
        "structural_violation": False,
        "structural_applicable": False,
        "structural_unresolved": False,
        "fallback_used": False,
        "dataset": "toy",
        "model_id": "model",
        "retriever": "bm25",
        "replicate_id": "deterministic",
        "run_mode": "standard",
        "selection": "test",
        "selection_ids_sha256": stable_hash(["q1"]),
        "selection_id_set_sha256": stable_hash(["q1"]),
        "generation_source_sha256": stable_hash("generation"),
        "structural_graph_sha256": stable_hash("graph"),
    }
    assert load_external_scores([row])[0].entailed is False
