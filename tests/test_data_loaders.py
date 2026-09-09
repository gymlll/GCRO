from __future__ import annotations

import json

import pytest

from gcro.data import HotpotQALoader, MusiqueLoader, TwoWikiMultiHopQALoader

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def test_hotpot_retains_question_and_warns_on_bad_support_index(tmp_path):
    source = tmp_path / "hotpot.parquet"
    rows = [
        {
            "id": "bad-hotpot-id",
            "question": "Who played the role?",
            "answer": "A Person",
            "type": "bridge",
            "level": "hard",
            "supporting_facts": {
                "title": ["Evidence", "Evidence"],
                "sent_id": [0, 902],
            },
            "context": {
                "title": ["Evidence", "Distractor"],
                "sentences": [["A Person played the role."], ["Unrelated text."]],
            },
        }
    ]
    pq.write_table(pa.Table.from_pylist(rows), source)
    seen_questions: list[str] = []

    def router(question: str):
        seen_questions.append(question)
        return "entity_path"

    result = HotpotQALoader(source).load(["bad-hotpot-id"], "tune", router=router)

    assert len(result.examples) == 1
    assert result.examples[0].question_id == "bad-hotpot-id"
    assert [fact.sentence_index for fact in result.examples[0].supporting_facts] == [0]
    assert [issue.code for issue in result.issues] == ["invalid_supporting_fact_index"]
    assert result.issues[0].details["sentence_index"] == 902
    assert seen_questions == ["Who played the role?"]
    assert [document.document_id for document in result.examples[0].documents] == [
        "bad-hotpot-id::0",
        "bad-hotpot-id::1",
    ]


def test_2wiki_decodes_json_fields_and_preserves_duplicate_titles(tmp_path):
    source = tmp_path / "2wiki.parquet"
    context = [["Same", ["first"]], ["Same", ["second"]], ["Gold", ["answer sentence"]]]
    row = {
        "_id": "2wiki-id",
        "type": "comparison",
        "question": "Which came first, A or B?",
        "context": json.dumps(context),
        "supporting_facts": json.dumps([["Gold", 0]]),
        "evidences": json.dumps([["A", "date of birth", "1900"]]),
        "answer": "A",
    }
    pq.write_table(pa.Table.from_pylist([row]), source)

    result = TwoWikiMultiHopQALoader(source).load(
        ["2wiki-id"], "test", router=lambda question: "comparison"
    )
    example = result.examples[0]

    assert [document.title for document in example.documents[:2]] == ["Same", "Same"]
    assert [document.document_id for document in example.documents] == [
        "2wiki-id::0",
        "2wiki-id::1",
        "2wiki-id::2",
    ]
    assert example.gold_triples[0].relation == "date of birth"
    assert example.supporting_facts[0].sentence_index == 0
    assert example.pred_constraint_policy == "comparison"


def test_musique_keeps_aliases_decomposition_and_paragraph_indices(tmp_path):
    source = tmp_path / "musique.jsonl"
    row = {
        "id": "2hop__1_2",
        "paragraphs": [
            {
                "idx": 7,
                "title": "Repeated",
                "paragraph_text": "First evidence.",
                "is_supporting": True,
            },
            {
                "idx": 9,
                "title": "Repeated",
                "paragraph_text": "Different evidence.",
                "is_supporting": True,
            },
        ],
        "question": "Who is the spouse?",
        "question_decomposition": [
            {"id": 1, "question": "X >> performer", "answer": "Y", "paragraph_support_idx": 7},
            {"id": 2, "question": "#1 >> spouse", "answer": "Z", "paragraph_support_idx": 9},
        ],
        "answer": "Z",
        "answer_aliases": ["Zed", "Z"],
        "answerable": True,
    }
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")

    result = MusiqueLoader(source).load(
        ["2hop__1_2"], "test", router=lambda question: "entity_path"
    )
    example = result.examples[0]

    assert example.answers == ["Z", "Zed"]
    assert [document.document_id for document in example.documents] == [
        "2hop__1_2::7",
        "2hop__1_2::9",
    ]
    assert [fact.paragraph_index for fact in example.supporting_facts] == [7, 9]
    assert example.decomposition == row["question_decomposition"]
    assert example.metadata["hop_count"] == 2

