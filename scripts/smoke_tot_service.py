#!/usr/bin/env python3
"""Exercise the strict five-request ToT schedule without creating a paper result."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from gcro.baselines.contracts import BaselineDocument, BaselineInput
from gcro.baselines.tot import FiveRequestToT
from gcro.io import file_sha256, write_json_artifact
from gcro.models.user_adapter import UserModelAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model-doc",
        type=Path,
        default=Path("/home/gaiyiming/Paper/模型调用文档.md"),
    )
    args = parser.parse_args()

    documents = (
        BaselineDocument(
            document_id="toy-1",
            title="Blue House",
            text="The Blue House is located in Cedar City.",
            rank=1,
        ),
        BaselineDocument(
            document_id="toy-2",
            title="Cedar City",
            text="Cedar City is a city in Canada.",
            rank=2,
        ),
    )
    item = BaselineInput(
        question_id="deployment-smoke-tot",
        question="In which country is the Blue House located?",
        pool_documents=documents,
        evidence_documents=documents,
        dataset="synthetic_connectivity_only",
        retriever="synthetic_fixed",
    )
    result = FiveRequestToT(
        UserModelAdapter(timeout_seconds=180, maximum_attempts=1),
        "llama3-8b-instruct",
        max_output_tokens=256,
        seed=42,
    ).run(item)
    if result.usage.requests != 5 or result.usage.completions != 11:
        raise ValueError("Strict ToT smoke violated the five-request/eleven-completion budget")
    write_json_artifact(
        args.output,
        {
            "purpose": "deployment_connectivity_only_not_a_paper_result",
            "result": asdict(result),
        },
        stage="smoke_tot_service",
        config={
            "model_id": "llama3-8b-instruct",
            "seed": 42,
            "depth": 2,
            "samples_per_parent": 3,
            "beam_width": 2,
            "maximum_http_requests": 5,
        },
        input_hashes={
            "model_documentation": file_sha256(args.model_doc),
            "adapter_source": file_sha256(
                Path(__file__).parents[1] / "src/gcro/models/user_adapter.py"
            ),
            "tot_source": file_sha256(
                Path(__file__).parents[1] / "src/gcro/baselines/tot.py"
            ),
        },
        metadata={"formal_experiment": False},
    )


if __name__ == "__main__":
    main()
