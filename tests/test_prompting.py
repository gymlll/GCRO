from __future__ import annotations

import json

import pytest

from gcro.candidates.generation import CandidateGenerator
from gcro.candidates.parser import parse_candidate
from gcro.models.base import GenerationResponse
from gcro.prompting import STRATEGIES, PromptBuilder, PromptContext
from gcro.types import (
    GraphEntity,
    GraphTriple,
    KnowledgeGraphRecord,
    QueryGraphRecord,
    ReasoningPath,
    RetrievalHit,
)


def _context(*, with_graph: bool = True) -> PromptContext:
    hits = [
        RetrievalHit(
            "q1",
            "d1",
            1,
            1.0,
            "bm25",
            "Source title",
            "Alpha is connected to Beta.",
        )
    ]
    if not with_graph:
        return PromptContext("q1", "Who is connected to Alpha?", hits)
    graph = KnowledgeGraphRecord(
        "q1",
        "extractor",
        [GraphEntity("a", "Alpha", []), GraphEntity("b", "Beta", [])],
        [
            GraphTriple(
                "t1",
                "a",
                "Alpha",
                "connected_to",
                "b",
                "Beta",
                source_document_id="d1",
                evidence_verified=True,
            )
        ],
    )
    query_graph = QueryGraphRecord(
        "q1",
        ["a"],
        ["a", "b"],
        ["t1"],
        [ReasoningPath(["a", "b"], ["t1"], 1, 1.0)],
    )
    return PromptContext("q1", "Who is connected to Alpha?", hits, graph, query_graph)


def test_five_strategies_have_paired_graph_and_no_graph_prompts() -> None:
    builder = PromptBuilder()
    graph_context = _context()
    no_graph_context = _context(with_graph=False)
    graph_prompts: list[str] = []
    no_graph_prompts: list[str] = []

    for strategy in STRATEGIES:
        graph_prompt = builder.build(strategy, graph_context, include_graph=True)
        no_graph_prompt = builder.build(strategy, no_graph_context, include_graph=False)
        graph_prompts.append(graph_prompt)
        no_graph_prompts.append(no_graph_prompt)

        assert f"Strategy: {strategy}" in graph_prompt
        assert f"Strategy: {strategy}" in no_graph_prompt
        assert "Question:\nWho is connected to Alpha?" in graph_prompt
        assert "Question:\nWho is connected to Alpha?" in no_graph_prompt
        assert "[Document D1 | rank=1 | title=Source title]" in graph_prompt
        assert "[Document D1 | rank=1 | title=Source title]" in no_graph_prompt
        assert "Graph guidance:" in graph_prompt
        assert "Graph triples:" in graph_prompt
        assert "Candidate graph paths:" in graph_prompt
        assert "Graph guidance:" not in no_graph_prompt
        assert "Graph triples:" not in no_graph_prompt
        assert graph_prompt != no_graph_prompt

    assert len(set(graph_prompts)) == 5
    assert len(set(no_graph_prompts)) == 5


def test_path_ablation_keeps_graph_triples_but_removes_precomputed_paths() -> None:
    prompt = PromptBuilder().build(
        "path_guided", _context(), include_graph=True, include_paths=False
    )

    assert "Alpha --connected_to--> Beta" in prompt
    assert "Candidate graph paths: [ablated; no paths supplied]" in prompt
    assert "Follow a supplied graph path hop by hop" not in prompt


@pytest.mark.parametrize("strategy", ["evidence_first", "decomposition"])
def test_path_ablation_does_not_request_removed_paths_in_other_strategies(strategy: str) -> None:
    builder = PromptBuilder()
    full_prompt = builder.build(strategy, _context(), include_graph=True)
    ablated_prompt = builder.build(strategy, _context(), include_graph=True, include_paths=False)

    full_instruction = full_prompt.split("\n\nQuestion:", 1)[0]
    ablated_instruction = ablated_prompt.split("\n\nQuestion:", 1)[0]
    assert "path" in full_instruction
    assert "path" not in ablated_instruction
    assert "graph triples" in ablated_instruction
    assert "Alpha --connected_to--> Beta" in ablated_prompt


def test_graph_conditioned_prompt_requires_both_graph_records() -> None:
    with pytest.raises(ValueError, match="requires graph and query_graph"):
        PromptBuilder().build(
            "evidence_first", _context(with_graph=False), include_graph=True
        )


def test_restricted_regeneration_always_requires_graph_guidance() -> None:
    builder = PromptBuilder()

    with pytest.raises(ValueError, match="requires graph guidance"):
        builder.build_restricted_regeneration(_context(with_graph=False))

    prompt = builder.build_restricted_regeneration(_context())
    assert "previous candidates all violated" in prompt
    assert "Graph guidance:" in prompt
    assert "Candidate graph paths:" in prompt


class _Gateway:
    def __init__(self) -> None:
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        index = request.metadata["candidate_index"]
        text = json.dumps(
            {
                "answer": f"answer-{index}",
                "reasoning": "supported",
                "cited_document_ids": ["D1"],
                "supporting_entities": ["Alpha"],
            }
        )
        return GenerationResponse(
            request.request_id,
            request.model_id,
            text,
            input_tokens=1,
            output_tokens=1,
            latency_seconds=0.0,
        )


def test_candidate_generation_preserves_frozen_strategy_index_order() -> None:
    gateway = _Gateway()
    generator = CandidateGenerator(gateway, model_id="model", temperature=0.0)

    candidates = generator.generate_five(
        _context(), include_graph=True, method="gcro"
    )

    assert [candidate.candidate_index for candidate in candidates] == list(range(5))
    assert [candidate.strategy for candidate in candidates] == list(STRATEGIES)
    assert [request.metadata["candidate_index"] for request in gateway.requests] == list(
        range(5)
    )
    assert [request.metadata["strategy"] for request in gateway.requests] == list(STRATEGIES)


def _long_reference_context() -> PromptContext:
    context = _context()
    original_id = "fc04494a0baf11ebab90acde48001122::doc_1"
    context.retrieval_hits[0].document_id = original_id
    context.graph.triples[0].source_document_id = original_id
    context.retrieval_hits.insert(0, RetrievalHit(
        "q1", "fc04494a0baf11ebab90acde48001122::doc_2", 2, 0.5,
        "bm25", "Second title", "Beta has a complete name.",
    ))
    return context


def test_short_references_are_identical_in_paired_and_regeneration_evidence():
    context = _long_reference_context()
    builder = PromptBuilder()
    expected = {
        "D1": "fc04494a0baf11ebab90acde48001122::doc_1",
        "D2": "fc04494a0baf11ebab90acde48001122::doc_2",
    }
    assert builder.document_reference_map(context) == expected
    prompts = [
        builder.build(strategy, context, include_graph=graph)
        for strategy in STRATEGIES for graph in (True, False)
    ] + [builder.build_restricted_regeneration(context)]
    for prompt in prompts:
        assert "[Document D1 | rank=1 | title=Source title]" in prompt
        assert "[Document D2 | rank=2 | title=Second title]" in prompt
        assert prompt.index("[Document D1") < prompt.index("[Document D2")
        assert "fc04494a0baf11ebab90acde48001122" not in prompt
        assert "Alpha is connected to Beta." in prompt
        assert "Beta has a complete name." in prompt
        if "Graph guidance:" in prompt:
            assert "Alpha --connected_to--> Beta [source=D1]" in prompt
            assert "- Alpha --connected_to--> Beta" in prompt  # unchanged path content
    assert "compact, single-line JSON" in builder.system_message
    assert "at most 20 English words" in builder.system_message


def test_parser_restores_only_exact_known_short_references_and_keeps_raw_output():
    text = json.dumps({
        "answer": "Beta Complete Name", "reasoning": "Alpha connects to Beta.",
        "cited_document_ids": ["D1", "D2", "D9", "d1", "original-long-id"],
        "supporting_entities": ["Alpha Full Name", "Beta Complete Name"],
    })
    mapping = {"D1": "original-long-id", "D2": "other-long-id"}
    candidate = parse_candidate(
        text, question_id="q1", candidate_index=0, strategy="evidence_first",
        generation_round=0, model_id="model", document_reference_map=mapping,
    )
    assert candidate.cited_document_ids == [
        "original-long-id", "other-long-id", "D9", "d1", "original-long-id",
    ]
    assert candidate.raw_text == text
    assert candidate.answer == "Beta Complete Name"
    assert candidate.supporting_entities == ["Alpha Full Name", "Beta Complete Name"]
    assert candidate.metadata["document_reference_map"] == mapping
    assert candidate.metadata["raw_cited_document_ids"] == [
        "D1", "D2", "D9", "d1", "original-long-id",
    ]


def test_generation_and_regeneration_restore_ids_and_save_mapping_and_raw_attempts():
    context = _long_reference_context()
    for include_graph in (False, True):
        gateway = _Gateway()
        generator = CandidateGenerator(gateway, model_id="model", temperature=0.0)
        candidates = generator.generate_five(
            context, include_graph=include_graph, method="gcro" if include_graph else "no_graph",
        )
        candidates.append(generator.regenerate_restricted(
            context, candidate_index=5, generation_round=1,
        ))
        for candidate, request in zip(candidates, gateway.requests, strict=True):
            assert candidate.cited_document_ids == ["fc04494a0baf11ebab90acde48001122::doc_1"]
            assert candidate.metadata["document_reference_map"] == request.metadata[
                "document_reference_map"
            ]
            assert candidate.metadata["raw_generation_attempts"][0]["raw_text"] == (
                candidate.raw_text
            )
            assert request.max_output_tokens == 256


def test_candidate_repair_requests_compression_without_changing_answer_or_distinct_references():
    class RepairGateway(_Gateway):
        def generate(self, request):
            if not self.requests:
                self.requests.append(request)
                return GenerationResponse(
                    request.request_id, request.model_id,
                    '{"answer":"Beta Complete Name","reasoning":"too long',
                    1, 256, 0.0, "length",
                )
            response = super().generate(request)
            if request.metadata.get("stage") == "candidate_json_repair":
                payload = json.loads(response.text)
                payload["answer"] = "Beta Complete Name"
                payload["cited_document_ids"] = ["D1", "D2"]
                payload["supporting_entities"] = ["Alpha Full Name", "Beta Complete Name"]
                response.text = json.dumps(payload, separators=(",", ":"))
            return response

    gateway = RepairGateway()
    generator = CandidateGenerator(gateway, model_id="model", temperature=0.0)
    candidates = generator.generate_five(
        _long_reference_context(), include_graph=True, method="gcro"
    )
    assert len(gateway.requests) == 6
    repair = gateway.requests[1]
    assert repair.metadata["stage"] == "candidate_json_repair"
    assert repair.max_output_tokens == 256
    assert "20 English words" in repair.messages[0].content
    assert "Preserve the original answer and every distinct cited" in repair.messages[0].content
    assert "complete supporting entity name" in repair.messages[0].content
    assert "Original task and evidence:" in repair.messages[1].content
    assert "[Document D1" in repair.messages[1].content
    assert candidates[0].metadata["json_repair_calls"] == 1
    assert len(candidates[0].metadata["raw_generation_attempts"]) == 2
    assert candidates[0].metadata["raw_generation_attempts"][0]["finish_reason"] == "length"
    assert candidates[0].answer == "Beta Complete Name"
    assert candidates[0].cited_document_ids == [
        "fc04494a0baf11ebab90acde48001122::doc_1",
        "fc04494a0baf11ebab90acde48001122::doc_2",
    ]
    assert candidates[0].supporting_entities == ["Alpha Full Name", "Beta Complete Name"]
