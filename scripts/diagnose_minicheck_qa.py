#!/usr/bin/env python3
"""Synthetic diagnostic comparing QA claim formats; never a benchmark result."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from gcro.io import write_json_artifact
from gcro.models.user_adapter import UserModelAdapter
from gcro.reliability import MiniCheckVerifier
from gcro.reliability.claims import QAClaimVerbalizer

CASES = (
    (
        "entity",
        "Mira was born in Cedar City.",
        "Where was Mira born?",
        "Cedar City",
        "Mira was born in Cedar City.",
        True,
    ),
    (
        "entity_wrong",
        "Mira was born in Cedar City. Oak City is nearby.",
        "Where was Mira born?",
        "Oak City",
        "Mira was born in Oak City.",
        False,
    ),
    (
        "date",
        "The Willow Bridge opened in 1994.",
        "When did the Willow Bridge open?",
        "1994",
        "The Willow Bridge opened in 1994.",
        True,
    ),
    (
        "date_wrong",
        "The Willow Bridge opened in 1994 and closed in 2008.",
        "When did the Willow Bridge open?",
        "2008",
        "The Willow Bridge opened in 2008.",
        False,
    ),
    (
        "yes",
        "Mira and Jonas were born in Canada.",
        "Were Mira and Jonas born in the same country?",
        "yes",
        "Mira and Jonas were born in the same country.",
        True,
    ),
    (
        "yes_wrong",
        "Mira was born in Canada. Jonas was born in France.",
        "Were Mira and Jonas born in the same country?",
        "yes",
        "Mira and Jonas were born in the same country.",
        False,
    ),
    (
        "no",
        "Mira was born in Canada. Jonas was born in France.",
        "Were Mira and Jonas born in the same country?",
        "no",
        "Mira and Jonas were not born in the same country.",
        True,
    ),
    (
        "no_wrong",
        "Mira and Jonas were born in Canada.",
        "Were Mira and Jonas born in the same country?",
        "no",
        "Mira and Jonas were not born in the same country.",
        False,
    ),
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--verbalize", action="store_true")
    a = p.parse_args()
    verifier = MiniCheckVerifier.from_pretrained(
        model_name="flan-t5-large", cache_dir="/data/huggingface/hub", batch_size=4
    )
    rows = []
    verbalizer = (
        QAClaimVerbalizer(UserModelAdapter(maximum_attempts=1), a.output.parent / "qa_claim_cache")
        if a.verbalize
        else None
    )
    for name, premise, question, answer, statement, supported in CASES:
        for form, claim in [
            ("bare_answer", answer),
            ("qa_template", f"Question: {question}\nAnswer: {answer}"),
            ("answer_sentence", f'The answer to the question "{question}" is "{answer}".'),
            ("declarative_claim", statement),
        ]:
            rows.append(
                dict(
                    case=name,
                    premise=premise,
                    question=question,
                    answer=answer,
                    claim=claim,
                    form=form,
                    expected_supported=supported,
                )
            )
        if verbalizer is not None:
            conversion = verbalizer.verbalize(question=question, answer=answer)
            rows.append(
                dict(
                    case=name,
                    premise=premise,
                    question=question,
                    answer=answer,
                    claim=" ".join(conversion["claims"]),
                    form="qwen_qa_verbalization",
                    expected_supported=supported,
                    conversion=conversion,
                )
            )
    scores = verifier.score_pairs([r["premise"] for r in rows], [r["claim"] for r in rows])
    for row, score in zip(rows, scores, strict=True):
        row["score"] = asdict(score)
        row["classified_correctly"] = (score.support_probability > 0.5) == row["expected_supported"]
    write_json_artifact(
        a.output,
        {
            "purpose": "synthetic_diagnostic_only",
            "rows": rows,
            "accuracy_by_format": {
                form: sum(r["classified_correctly"] for r in rows if r["form"] == form) / 8
                for form in sorted({r["form"] for r in rows})
            },
        },
        stage="diagnose_minicheck_qa",
        config={"model": "flan-t5-large", "threshold": 0.5},
        input_hashes={},
        metadata={
            "formal_experiment": False,
            "local_minicheck_pairs": len(rows),
            "http_requests": sum(not r.get("conversion", {}).get("cache_hit", True) for r in rows),
        },
    )
    for row in rows:
        print(
            row["case"],
            row["form"],
            round(row["score"]["support_probability"], 4),
            row["classified_correctly"],
        )


if __name__ == "__main__":
    main()
