from __future__ import annotations

import json
from pathlib import Path

import pytest

from gcro.exceptions import StructuredOutputError
from gcro.kg.builder import GraphBuilder
from gcro.kg.extraction import DocumentGraphExtractor, parse_document_extraction
from gcro.models.base import GenerationResponse
from gcro.text import normalize_entity
from gcro.types import Document


def _payload():
    return {
        "entities": [{"name": "Alpha", "aliases": [], "type": "other"}],
        "triples": [{"head": "Alpha", "relation": "links to", "tail": "Beta",
                     "tail_type": "entity", "normalized_value": None,
                     "evidence": "Alpha links to Beta."}],
    }


@pytest.mark.parametrize(("container", "field"), [
    ("entities", "name"), ("triples", "head"), ("triples", "tail"),
])
@pytest.mark.parametrize("name", [".", "?", "___", " — ؟ ？ ", "＿", "\u200b"])
def test_register_entities_are_validated_with_existing_normalization(container, field, name):
    assert normalize_entity(name) == ""
    value = _payload()
    value[container][0][field] = name
    with pytest.raises(StructuredOutputError, match="non-empty after entity normalization"):
        parse_document_extraction(json.dumps(value), "d", 40)


@pytest.mark.parametrize("tail_type", ["person", "organization", "location", "work", "event"])
def test_entity_subtype_tails_are_checked_after_existing_canonicalization(tail_type):
    value = _payload()
    value["triples"][0].update(tail="?", tail_type=tail_type)
    with pytest.raises(StructuredOutputError, match=r"triples\[0\].tail"):
        parse_document_extraction(json.dumps(value), "d", 40)


@pytest.mark.parametrize("name", ["a", "an", "the", "The Who", "Ａ", "東京", "R.E.M."])
def test_valid_names_and_articles_are_not_rewritten_or_rejected(name):
    value = _payload()
    value["entities"][0]["name"] = name
    value["triples"][0].update(head=name, tail=name)
    parsed = parse_document_extraction(json.dumps(value), "d", 40)
    assert parsed.entities[0].name == parsed.triples[0].head == parsed.triples[0].tail == name
    graph = GraphBuilder().build("q", "extractor", [parsed], {})
    assert graph.entities


def test_non_registered_literals_aliases_and_relations_keep_existing_validation():
    value = _payload()
    value["entities"][0]["aliases"] = ["?"]
    value["triples"][0].update(tail="?", tail_type="string", relation="...")
    parsed = parse_document_extraction(json.dumps(value), "d", 40)
    assert parsed.entities[0].aliases == ["?"]
    assert parsed.triples[0].tail == "?" and parsed.triples[0].relation == "..."


class _Gateway:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return GenerationResponse(request.request_id, request.model_id, next(self.outputs),
                                  12, 30, 0.1, "stop")


def test_empty_normalized_entity_enters_existing_repair_then_success_flow():
    invalid = _payload()
    invalid["entities"][0]["name"] = "."
    gateway = _Gateway([json.dumps(invalid), json.dumps(_payload())])
    extraction = DocumentGraphExtractor(gateway, model_id="extractor").extract(
        "q", Document("d", "Source", "Alpha links to Beta."),
    )
    assert len(gateway.requests) == 2
    assert extraction.repair_calls == 1 and not extraction.extraction_failed
    assert "entity normalization" in extraction.attempts[0]["validation_error"]
    assert extraction.attempts[1]["validation_error"] is None
    assert len(GraphBuilder().build("q", "extractor", [extraction], {}).triples) == 1


def test_repeated_invalid_name_enters_existing_document_failure_without_crashing_merge():
    invalid = _payload()
    invalid["triples"][0]["head"] = "?"
    bad = json.dumps(invalid)
    gateway = _Gateway([bad, bad, json.dumps(_payload())])
    extractor = DocumentGraphExtractor(gateway, model_id="extractor")
    failed = extractor.extract("q", Document("bad", "Source", "Alpha links to Beta."))
    good = extractor.extract("q", Document("good", "Source", "Alpha links to Beta."))
    assert failed.extraction_failed and failed.repair_calls == 1
    assert failed.entities == failed.triples == []
    assert all(attempt["raw_text"] == bad for attempt in failed.attempts)
    graph = GraphBuilder().build("q", "extractor", [failed, good], {})
    assert graph.metadata["document_extraction_summary"]["failed_document_count"] == 1
    assert len(graph.triples) == 1 and graph.triples[0].source_document_id == "good"


def test_actual_punctuation_only_work_name_is_rejected_before_graph_registration():
    fixture = json.loads((Path(__file__).parent / "fixtures" /
                          "kg_empty_normalized_entity_5ab91f98.json").read_text())
    raw = fixture["raw_text"]
    payload = json.loads(raw)
    assert payload["entities"][4]["name"] == "."
    assert payload["triples"][3]["tail"] == "."
    assert payload["triples"][3]["tail_type"] == "entity"
    with pytest.raises(StructuredOutputError, match=r"entities\[4\].name.*entity normalization"):
        parse_document_extraction(raw, fixture["document_id"], 40)
    # Replay the same saved bytes as a mocked exhausted repair; no live request,
    # factual judgment, invented replacement name, or extra repair is involved.
    gateway = _Gateway([raw, raw])
    failed = DocumentGraphExtractor(gateway, model_id="extractor").extract(
        fixture["question_id"], Document(fixture["document_id"], "Source", "Original source"),
    )
    assert failed.extraction_failed and failed.repair_calls == 1
    assert all(attempt["raw_text"] == raw for attempt in failed.attempts)
    graph = GraphBuilder().build(fixture["question_id"], "extractor", [failed], {})
    assert graph.entities == graph.triples == []
    assert graph.metadata["document_extraction_summary"]["failed_document_count"] == 1
