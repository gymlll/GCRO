from __future__ import annotations

from collections import Counter

from gcro.evaluation.reliability import ReliabilityObservation
from gcro.evaluation.reliability_audit_global import (
    build_global_reliability_audit,
    select_global_reliability_observations,
)

DATASETS = ("hotpotqa", "2wikimultihopqa", "musique")
MODELS = ("llama3-8b-instruct", "qwen2.5-7b-instruct")


def _observation(
    dataset: str, model: str, question_id: str, report_point: str
) -> ReliabilityObservation:
    method = "naive_rag" if report_point == "baseline_final" else "gcro"
    candidate_index = None if report_point == "baseline_final" else 0
    identity = f"{dataset}:{model}:{question_id}:{report_point}:{method}"
    return ReliabilityObservation(
        question_id=question_id,
        observation_id=identity,
        report_point=report_point,  # type: ignore[arg-type]
        method=method,
        external_evaluator="minicheck",
        entailment_score=0.75,
        entailment_threshold=0.5,
        entailed=True,
        structural_violation=False,
        structural_applicable=True,
        structural_unresolved=False,
        fallback_used=False,
        candidate_index=candidate_index,
        question=f"Question {question_id}?",
        answer="answer",
        evidence=("evidence",),
        dataset=dataset,
        model_id=model,
        retriever="bm25",
        replicate_id="deterministic",
        run_mode="standard",
        selection="test",
        selection_ids_sha256="a" * 64,
        selection_id_set_sha256="b" * 64,
        generation_source_sha256="c" * 64,
        structural_graph_sha256="d" * 64,
    )


def test_global_reliability_audit_is_total_100_balanced_and_deterministic() -> None:
    frames = {dataset: [f"{dataset}-q{index:03d}" for index in range(40)] for dataset in DATASETS}
    observations = [
        _observation(dataset, model, question_id, point)
        for dataset in DATASETS
        for model in MODELS
        for question_id in frames[dataset]
        for point in ("baseline_final", "gcro_pre_filter")
    ]
    contexts = [(dataset, model) for dataset in DATASETS for model in MODELS]

    selected = select_global_reliability_observations(
        observations,
        audit_question_ids=frames,
        expected_contexts=contexts,
        size=100,
        seed=42,
    )
    repeated = select_global_reliability_observations(
        list(reversed(observations)),
        audit_question_ids=frames,
        expected_contexts=list(reversed(contexts)),
        size=100,
        seed=42,
    )

    assert [row.observation_id for row in selected] == [row.observation_id for row in repeated]
    assert len(selected) == 100
    strata = Counter((row.dataset, row.model_id, row.report_point) for row in selected)
    assert len(strata) == 12
    assert set(strata.values()) == {8, 9}
    per_context_questions: dict[tuple[str, str], list[str]] = {}
    for row in selected:
        per_context_questions.setdefault((row.dataset, row.model_id), []).append(row.question_id)
    assert all(len(ids) == len(set(ids)) for ids in per_context_questions.values())

    score_hashes = {f"{dataset}|{model}": "e" * 64 for dataset, model in contexts}
    selection_hashes = {dataset: "f" * 64 for dataset in DATASETS}
    packet, key, provenance = build_global_reliability_audit(
        selected,
        size=100,
        seed=42,
        score_hashes=score_hashes,
        selection_hashes=selection_hashes,
    )
    assert len(packet) == len(key) == 100
    assert len({row["blind_id"] for row in packet}) == 100
    assert packet[0]["human_supported"] == ""
    assert key[0]["audit_provenance"] == provenance
    assert provenance["sample_size_total"] == 100
