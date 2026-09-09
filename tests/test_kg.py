from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from gcro.experiments.core import GraphStageRecord, graph_stage_record_from_dict
from gcro.kg.builder import GraphBuilder
from gcro.kg.extraction import DocumentExtraction, ExtractedEntity, ExtractedTriple
from gcro.kg.query_graph import (
    QueryGraphBuilder,
    format_reasoning_paths,
    match_mentions_to_entities,
)
from gcro.types import (
    GraphEntity,
    GraphTriple,
    KnowledgeGraphRecord,
    QueryAnalysisRecord,
)


@pytest.mark.parametrize("tail_type", ["person", "organization", "location", "work", "event"])
def test_entity_subtypes_from_live_extractor_are_canonicalized(tail_type):
    from gcro.kg.extraction import parse_document_extraction

    raw = json.dumps(
        {
            "entities": [],
            "triples": [
                {
                    "head": "Alice",
                    "relation": "created",
                    "tail": "A Work",
                    "tail_type": tail_type,
                    "normalized_value": None,
                    "evidence": "Alice created A Work.",
                }
            ],
        }
    )
    parsed = parse_document_extraction(raw, "doc", 40)
    assert parsed.triples[0].tail_type == "entity"
    assert parsed.raw_text == raw


@pytest.mark.parametrize(
    ("question", "expected_surface"),
    [
        ("Who is older, Alice or Bob?", "entity"),
        ("Which opened first, Alpha or Beta?", "entity"),
        ("Are Alice and Bob from the same country?", "yes_no"),
        ("How many years older is Alice than Bob?", None),
        ("Where was Alice born?", None),
    ],
)
def test_query_schema_prevents_live_answer_surface_errors(question, expected_surface):
    from gcro.kg.extraction import query_analysis_schema

    comparison = query_analysis_schema(question)["properties"]["comparison"]
    if expected_surface is None:
        assert comparison == {"type": "null"}
    else:
        alternatives = comparison["anyOf"]
        assert {"type": "null"} in alternatives  # Ambiguous analysis can abstain.
        resolved = next(option for option in alternatives if option["type"] == "object")
        assert resolved["properties"]["answer_form"]["enum"] == [expected_surface]


def _path_graph() -> KnowledgeGraphRecord:
    return KnowledgeGraphRecord(
        question_id="q1",
        extractor_id="extractor",
        entities=[
            GraphEntity("e_a", "Alpha", [], source_document_ids=["d1"]),
            GraphEntity("e_b", "Bridge", [], source_document_ids=["d1"]),
            GraphEntity("e_c", "Gamma", [], source_document_ids=["d2"]),
        ],
        triples=[
            GraphTriple(
                "t_ab",
                "e_a",
                "Alpha",
                "linked_to",
                "e_b",
                "Bridge",
                source_document_id="d1",
                evidence_text="Alpha links to Bridge",
                evidence_verified=True,
            ),
            GraphTriple(
                "t_bc",
                "e_b",
                "Bridge",
                "linked_to",
                "e_c",
                "Gamma",
                source_document_id="d2",
                evidence_text="Bridge links to Gamma",
                evidence_verified=True,
            ),
            GraphTriple(
                "t_date",
                "e_a",
                "Alpha",
                "release_date",
                None,
                "1990",
                tail_type="date",
                normalized_value="1990",
                source_document_id="d1",
                evidence_text="Alpha was released in 1990",
                evidence_verified=True,
            ),
        ],
    )


def test_graph_builder_merges_exact_entities_and_preserves_provenance() -> None:
    extractions = [
        DocumentExtraction(
            document_id="d1",
            entities=[ExtractedEntity("Ada Lovelace", ["Ada"], "person")],
            triples=[
                ExtractedTriple(
                    "Ada Lovelace",
                    "worked with",
                    "Charles Babbage",
                    "entity",
                    None,
                    "Ada Lovelace worked with Charles Babbage",
                )
            ],
            repair_calls=1,
            raw_text="{}",
        ),
        DocumentExtraction(
            document_id="d2",
            entities=[ExtractedEntity("Ada Lovelace", ["A. Lovelace"], "person")],
            triples=[],
            repair_calls=0,
            raw_text="{}",
        ),
    ]

    graph = GraphBuilder().build(
        "q1",
        "extractor",
        extractions,
        {
            "d1": "Ada Lovelace worked with Charles Babbage.",
            "d2": "A short biography of Ada Lovelace.",
        },
    )

    ada = next(entity for entity in graph.entities if entity.canonical_name == "Ada Lovelace")
    assert set(ada.aliases) == {"Ada Lovelace", "Ada", "A. Lovelace"}
    assert ada.source_document_ids == ["d1", "d2"]
    assert graph.triples[0].evidence_verified is True
    assert graph.triples[0].source_document_id == "d1"
    assert graph.extraction_calls == 3


def test_empty_alias_lists_are_safe_during_fuzzy_seed_matching() -> None:
    matched, unmatched = match_mentions_to_entities(_path_graph(), ["Alph"], 80.0)

    assert matched == ["e_a"]
    assert unmatched == []


def test_query_graph_contains_bounded_paths_and_seed_literal_attributes() -> None:
    graph = _path_graph()
    analysis = QueryAnalysisRecord("q1", ["Alpha", "Gamma"])

    query_graph = QueryGraphBuilder(
        bfs_hops=2,
        maximum_path_length=3,
        maximum_paths=20,
        seed_match_threshold=95.0,
    ).build(graph, analysis)

    assert query_graph.seed_entity_ids == ["e_a", "e_c"]
    assert query_graph.entity_ids == ["e_a", "e_b", "e_c"]
    assert query_graph.triple_ids == ["t_ab", "t_bc", "t_date"]
    assert len(query_graph.paths) == 1
    assert query_graph.paths[0].entity_ids == ["e_a", "e_b", "e_c"]
    assert query_graph.paths[0].triple_ids == ["t_ab", "t_bc"]
    assert query_graph.paths[0].length == 2
    assert format_reasoning_paths(graph, query_graph) == [
        "Alpha --linked_to--> Bridge ; Bridge --linked_to--> Gamma"
    ]


def test_query_graph_path_cap_is_applied_after_deterministic_ranking() -> None:
    graph = _path_graph()
    graph.triples.append(
        GraphTriple(
            "t_ac",
            "e_a",
            "Alpha",
            "directly_linked_to",
            "e_c",
            "Gamma",
            evidence_verified=True,
        )
    )

    query_graph = QueryGraphBuilder(maximum_paths=1).build(
        graph, QueryAnalysisRecord("q1", ["Alpha", "Gamma"])
    )

    assert len(query_graph.paths) == 1
    assert query_graph.paths[0].triple_ids == ["t_ac"]


def test_query_graph_rejects_analysis_from_a_different_question() -> None:
    with pytest.raises(ValueError, match="different question IDs"):
        QueryGraphBuilder().build(_path_graph(), QueryAnalysisRecord("other", ["Alpha"]))


def test_graph_stage_dataclasses_round_trip_through_explicit_serde() -> None:
    graph = _path_graph()
    analysis = QueryAnalysisRecord("q1", ["Alpha", "Gamma"], model_id="extractor")
    query_graph = QueryGraphBuilder().build(graph, analysis)
    record = GraphStageRecord("q1", analysis, graph, query_graph)

    restored = graph_stage_record_from_dict(asdict(record))

    assert restored == record


def test_graph_stage_serde_rejects_mixed_nested_question_ids() -> None:
    graph = _path_graph()
    analysis = QueryAnalysisRecord("q1", ["Alpha"])
    query_graph = QueryGraphBuilder().build(graph, analysis)
    raw = asdict(GraphStageRecord("q1", analysis, graph, query_graph))
    raw["analysis"]["question_id"] = "other"

    with pytest.raises(ValueError, match="mixed question IDs"):
        graph_stage_record_from_dict(raw)
