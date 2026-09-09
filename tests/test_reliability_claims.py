from __future__ import annotations

import json
from pathlib import Path

import pytest

from gcro.models.base import GenerationResponse
from gcro.reliability.claims import QAClaimVerbalizer
from gcro.reliability.contracts import NLIPairScore
from gcro.reliability.evaluator import ReliabilityEvaluator, ReliabilityRequest


class RecordingGateway:
    def __init__(self, text='{"claims":["Mira and Jonas were not born in the same country."]}'):
        self.requests = []
        self.text = text

    def generate(self, request):
        self.requests.append(request)
        return GenerationResponse(
            request_id=request.request_id,
            model_id=request.model_id,
            text=self.text,
            input_tokens=100,
            output_tokens=20,
            latency_seconds=0.25,
            finish_reason="stop",
            raw_response={"attempts": 1},
        )


def test_qa_claim_converter_seals_public_inputs_and_reuses_identical_pairs(tmp_path: Path):
    gateway = RecordingGateway()
    converter = QAClaimVerbalizer(gateway=gateway, cache_root=tmp_path)
    question = "Were Mira and Jonas born in the same country?"
    records = converter.verbalize_many([(question, "no"), (question, "no")])
    assert len(gateway.requests) == 1
    assert json.loads(gateway.requests[0].messages[1].content) == {
        "question": question,
        "supplied_answer": "no",
    }
    assert records[0]["claims"] == ["Mira and Jonas were not born in the same country."]
    assert records[0]["cache_key"] == records[1]["cache_key"]
    assert converter.verbalize(question=question, answer="no")["cache_hit"] is True
    assert len(gateway.requests) == 1
    other = converter.verbalize(question="Did Mira travel to France?", answer="no")
    assert len(gateway.requests) == 2
    assert other["cache_key"] != records[0]["cache_key"]
    assert records[0]["usage"]["cost_scope"] == (
        "evaluation_preprocessing_excluded_from_method_inference_cost"
    )


def test_empty_answer_does_not_invent_a_claim_or_call_a_model(tmp_path: Path):
    gateway = RecordingGateway()
    converter = QAClaimVerbalizer(gateway=gateway, cache_root=tmp_path)
    result = converter.verbalize(question="Where was Mira born?", answer="")
    assert result["claims"] == []
    assert result["usage"] is None
    assert gateway.requests == []


def test_invalid_claim_does_not_become_a_successful_cache(tmp_path: Path):
    gateway = RecordingGateway('{"claims":["Where was Mira born?"]}')
    converter = QAClaimVerbalizer(gateway=gateway, cache_root=tmp_path)
    with pytest.raises(ValueError, match="question instead"):
        converter.verbalize(question="Where was Mira born?", answer="Canada")
    assert list(tmp_path.rglob("*.json")) == []


def test_evaluator_scores_verbalized_claims_and_keeps_the_original_answer():
    class Verifier:
        verifier_id = "independent_test_nli"

        def score_pairs(self, premises, claims):
            assert claims == ["Mira and Jonas were not born in the same country."]
            return [
                NLIPairScore(
                    premise=premises[0],
                    claim=claims[0],
                    verifier_label=1,
                    support_probability=0.9,
                )
            ]

    request = ReliabilityRequest(
        observation_id="q:no",
        question_id="q",
        method="cot_rag",
        answer="no",
        evidence=("Mira was born in Canada. Jonas was born in France.",),
        evidence_scope="retrieved",
        claims=("Mira and Jonas were not born in the same country.",),
    )
    result = ReliabilityEvaluator(Verifier()).evaluate_many([request])[0]
    assert result.response.answer == "no"
    assert result.response.all_sentences_supported is True
    assert result.sentences[0].claim != "no"
