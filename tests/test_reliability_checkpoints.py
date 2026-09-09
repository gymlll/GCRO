from __future__ import annotations

from typing import Any

import pytest

from gcro.io import stable_hash
from gcro.store import QuestionArtifactStore
from scripts.evaluate_reliability import _join_annotations
from scripts.run_reliability import (
    _checkpoint_identity,
    _observations,
    _validate_method_mode,
    _validated_checkpoint_payload,
)


def _identity() -> dict[str, object]:
    identity = _checkpoint_identity(
        observation_id="q1:method:deterministic",
        question_id="q1",
        method="method",
        report_point="baseline_final",
        answer_source="final",
        run_mode="standard",
        evidence_scope="retrieved",
        external_evaluator="minicheck:model@commit",
        answer="Supported answer.",
        evidence=("evidence",),
        dataset="toy",
        model_id="answer-model",
        retriever="bm25",
        replicate_id="deterministic",
        candidate_id=None,
        candidate_index=None,
        generation_round=None,
        selection="test",
        selection_ids_sha256=stable_hash(["q1"]),
        selection_id_set_sha256=stable_hash(["q1"]),
        generation_source_sha256=stable_hash("generation-source"),
        structural_graph_sha256=stable_hash("fixed-graph"),
        noise_kind=None,
        noise_rate=None,
    )
    identity["fallback_used"] = None
    return identity


def _payload(identity: dict[str, object]) -> dict[str, Any]:
    observation_id = str(identity["observation_id"])
    shared = {
        "question_id": identity["question_id"],
        "method": identity["method"],
        "report_point": identity["report_point"],
        "run_mode": identity["run_mode"],
        "dataset": identity["dataset"],
        "model_id": identity["model_id"],
        "retriever": identity["retriever"],
        "replicate_id": identity["replicate_id"],
        "candidate_id": identity["candidate_id"],
        "candidate_index": identity["candidate_index"],
        "generation_round": identity["generation_round"],
        "selection": identity["selection"],
        "selection_ids_sha256": identity["selection_ids_sha256"],
        "selection_id_set_sha256": identity["selection_id_set_sha256"],
        "generation_source_sha256": identity["generation_source_sha256"],
        "structural_graph_sha256": identity["structural_graph_sha256"],
        "noise_kind": identity["noise_kind"],
        "noise_rate": identity["noise_rate"],
        "evidence_scope": identity["evidence_scope"],
        "external_evaluator": identity["external_evaluator"],
        "fallback_used": identity["fallback_used"],
    }
    sentence_id = f"{observation_id}:sentence:0"
    return {
        "identity": identity,
        "response": {
            **shared,
            "observation_id": observation_id,
            "answer": "Supported answer.",
            "evidence": ["evidence"],
            "entailment_threshold": 0.5,
            "sentence_count": 1,
            "sentence_observation_ids": [sentence_id],
        },
        "sentences": [
            {
                **shared,
                "observation_id": sentence_id,
                "sentence_index": 0,
                "entailment_threshold": 0.5,
            }
        ],
    }


def test_checkpoint_payload_round_trips_only_in_its_sealed_context(tmp_path) -> None:
    identity = _identity()
    checkpoint_config = {
        "run_config": {
            "verifier": identity["external_evaluator"],
            "evidence_scope": identity["evidence_scope"],
        },
        "input_hashes": {"predictions": "prediction-hash"},
    }
    store = QuestionArtifactStore(
        tmp_path / stable_hash(checkpoint_config),
        stage="run_reliability_observation",
        config=checkpoint_config,
    )
    store.put(str(identity["observation_id"]), _payload(identity))

    response, sentences = _validated_checkpoint_payload(
        store,
        observation_id=str(identity["observation_id"]),
        expected_identity=identity,
        entailment_threshold=0.5,
    )

    assert response["external_evaluator"] == identity["external_evaluator"]
    assert sentences[0]["evidence_scope"] == "retrieved"

    mixed_payload = _payload(identity)
    mixed_payload["response"]["evidence_scope"] = "allowed_pool"
    store.put(str(identity["observation_id"]), mixed_payload)
    with pytest.raises(ValueError, match="incompatible evidence_scope"):
        _validated_checkpoint_payload(
            store,
            observation_id=str(identity["observation_id"]),
            expected_identity=identity,
            entailment_threshold=0.5,
        )


def test_qa_checkpoint_rejects_changed_question_or_verbalized_claim(tmp_path) -> None:
    question = "Where was Mira born?"
    protocol = {"protocol": "synthetic_qa_claim_test"}
    identity = _identity()
    identity["question_sha256"] = stable_hash(question)
    identity["claim_protocol_sha256"] = stable_hash(protocol)
    payload = _payload(identity)
    conversion_identity = {
        "question": question,
        "answer": payload["response"]["answer"],
        "config": protocol,
    }
    payload["response"]["question"] = question
    payload["response"]["metadata"] = {
        "claim_conversion": {
            "identity": conversion_identity,
            "cache_key": stable_hash(conversion_identity),
            "claims": ["Mira was born in Canada."],
        }
    }
    payload["sentences"][0]["claim"] = "Mira was born in Canada."
    store = QuestionArtifactStore(tmp_path, stage="run_reliability_observation", config={})
    store.put(str(identity["observation_id"]), payload)
    kwargs = dict(
        observation_id=str(identity["observation_id"]),
        expected_identity=identity,
        entailment_threshold=0.5,
    )
    _validated_checkpoint_payload(store, **kwargs)
    payload["sentences"][0]["claim"] = "Mira was born in France."
    store.put(str(identity["observation_id"]), payload)
    with pytest.raises(ValueError, match="verbalized NLI claims"):
        _validated_checkpoint_payload(store, **kwargs)
    payload["response"]["question"] = "Where was Jonas born?"
    store.put(str(identity["observation_id"]), payload)
    with pytest.raises(ValueError, match="different public question"):
        _validated_checkpoint_payload(store, **kwargs)


def test_graph_noise_reliability_mode_requires_matching_frozen_context() -> None:
    prediction = {
        "method": "gcro_noise_deletion_10pct",
        "replicate_id": "deterministic",
        "metadata": {"noise_kind": "deletion", "noise_rate": 0.1},
    }
    assert _validate_method_mode(
        prediction,
        report_point="gcro_final_all",
        run_mode="graph_noise",
    ) == ("gcro_noise_deletion_10pct", "deletion", 0.1)
    with pytest.raises(ValueError, match="requires method='gcro'"):
        _validate_method_mode(
            prediction,
            report_point="gcro_final_all",
            run_mode="standard",
        )
    with pytest.raises(ValueError, match="method/provenance mismatch"):
        _validate_method_mode(
            {**prediction, "method": "gcro_noise_injection_10pct"},
            report_point="gcro_final_all",
            run_mode="graph_noise",
        )


def test_final_observation_identity_is_namespaced_by_report_point() -> None:
    prediction = {
        "question_id": "q1",
        "method": "gcro",
        "replicate_id": "deterministic",
        "answer": "answer",
    }
    final_all = _observations(prediction, answer_source="final", report_point="gcro_final_all")[0][
        0
    ]
    non_fallback = _observations(
        prediction,
        answer_source="final",
        report_point="gcro_final_non_fallback",
    )[0][0]
    assert final_all != non_fallback


def test_reliability_annotation_join_replays_frozen_packet_content() -> None:
    key = [{"blind_id": "REL-001", "external_entailed": True}]
    packet = [
        {
            "blind_id": "REL-001",
            "question": "Question?",
            "retrieved_evidence": ["Evidence."],
            "answer_claim": "Answer.",
        }
    ]
    annotation = [{**packet[0], "human_supported": "yes"}]
    joined = _join_annotations(annotation, key, packet)
    assert joined[0]["human_supported"] == "yes"

    changed = [{**annotation[0], "answer_claim": "Changed answer."}]
    with pytest.raises(ValueError, match="changed frozen packet fields"):
        _join_annotations(changed, key, packet)
