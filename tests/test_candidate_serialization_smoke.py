from __future__ import annotations

import json
from pathlib import Path

import pytest

from gcro.io import SCHEMA_VERSION, stable_hash, write_json
from scripts.smoke_candidate_serialization import _smoke_path, load_inputs


def _source(tmp_path: Path, *, complete: bool = True) -> Path:
    root = tmp_path / "smoke" / "source"
    data = root / "artifacts" / "data" / "synthetic"
    ids = ["q1", "q2"]
    write_json(
        data / "ids/tune.json",
        {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": "gcro_question_id_selection",
            "dataset": "synthetic",
            "name": "tune",
            "parent": "source",
            "root_split": "tune",
            "count": 2,
            "question_ids": ids,
            "ids_sha256": stable_hash(ids),
        },
    )
    prepared = data / "prepared/tune.jsonl"
    prepared.parent.mkdir(parents=True)
    with prepared.open("w") as handle:
        for qid in ids:
            handle.write(
                json.dumps(
                    {
                        "question_id": qid,
                        "question": "Where is Mira?",
                        "dataset": "synthetic",
                        "split": "tune",
                        "answers": ["GOLD_SENTINEL"],
                        "gold_surface_type": "GOLD_SENTINEL",
                        "documents": "MUST_NOT_USE",
                        "pred_constraint_policy": "GOLD_SENTINEL",
                        "supporting_facts": "MUST_NOT_USE",
                    }
                )
                + "\n"
            )
    for qid in ids if complete else ids[:1]:
        directory = root / "questions" / stable_hash(qid)[:24]
        write_json(
            directory / "retrieval.json",
            [
                {
                    "question_id": qid,
                    "document_id": f"{qid}::1",
                    "rank": 1,
                    "score": 1.0,
                    "retriever": "bm25",
                    "title": "Mira",
                    "text": "Mira is in Paris.",
                }
            ],
        )
        write_json(
            directory / "fixed_kg.json",
            {
                "question_id": qid,
                "analysis": {
                    "question_id": qid,
                    "seed_mentions": ["Mira"],
                    "metadata": {"question_sha256": stable_hash("Where is Mira?")},
                },
                "graph": {
                    "question_id": qid,
                    "extractor_id": "fixed",
                    "entities": [],
                    "triples": [],
                },
                "query_graph": {"question_id": qid},
            },
        )
    return root


def test_public_question_allowlist_never_populates_annotations(tmp_path: Path) -> None:
    inputs, manifest = load_inputs(_source(tmp_path), "synthetic", ["q1"])
    example = inputs[0].example()
    assert example.answers == []
    assert example.gold_surface_type == "unknown"
    assert example.pred_constraint_policy != "GOLD_SENTINEL"
    assert example.documents[0].text == "Mira is in Paris."
    assert set(inputs[0].public) == {"question_id", "question", "dataset", "split"}
    assert manifest["gold_fields_used"] == []
    assert "GOLD_SENTINEL" not in json.dumps(manifest)


def test_full_selection_cannot_shrink_to_existing_graphs(tmp_path: Path) -> None:
    source = _source(tmp_path, complete=False)
    inputs, _ = load_inputs(source, "synthetic", ["q1"])
    assert len(inputs) == 1
    with pytest.raises(FileNotFoundError, match="denominator is 2"):
        load_inputs(source, "synthetic", None)


def test_source_question_identity_and_smoke_namespace_are_required(tmp_path: Path) -> None:
    source = _source(tmp_path)
    path = source / "questions" / stable_hash("q1")[:24] / "fixed_kg.json"
    raw = json.loads(path.read_text())
    raw["analysis"]["metadata"]["question_sha256"] = stable_hash("Another question?")
    write_json(path, raw)
    with pytest.raises(ValueError, match="different question"):
        load_inputs(source, "synthetic", ["q1"])
    with pytest.raises(ValueError, match="smoke namespace"):
        _smoke_path(tmp_path / "formal")
