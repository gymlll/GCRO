#!/usr/bin/env python3
"""Exercise every deployed model endpoint and publish an auditable smoke artifact."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

from gcro.io import file_sha256, write_json_artifact
from gcro.models.base import GenerationRequest, Message
from gcro.models.user_adapter import UserModelAdapter
from gcro.retrieval.bge import QUERY_PREFIX

CHAT_MODELS = (
    "llama3-8b-instruct",
    "qwen2.5-7b-instruct",
    "qwen2.5-32b-instruct",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model-doc",
        type=Path,
        default=Path("/home/gaiyiming/Paper/模型调用文档.md"),
    )
    args = parser.parse_args()
    adapter = UserModelAdapter(timeout_seconds=180, maximum_attempts=1)

    generations = []
    for model_id in CHAT_MODELS:
        response = adapter.generate(
            GenerationRequest(
                request_id=f"deployment-smoke:{model_id}",
                model_id=model_id,
                messages=(Message(role="user", content="Reply with exactly: OK"),),
                temperature=0.0,
                max_output_tokens=16,
                seed=42,
            )
        )
        if not response.text.strip():
            raise ValueError(f"Smoke generation returned empty text for {model_id}")
        generations.append(asdict(response))

    native_batch = adapter.generate_batch(
        GenerationRequest(
            request_id="deployment-smoke:llama3-8b-instruct:native-n",
            model_id="llama3-8b-instruct",
            messages=(
                Message(
                    role="user",
                    content='Return exactly the JSON object {"value": 1}.',
                ),
            ),
            temperature=0.7,
            max_output_tokens=32,
            seed=42,
            response_format="json_object",
        ),
        n=3,
    )
    if len(native_batch.completions) != 3 or any(
        completion.output_tokens is None for completion in native_batch.completions
    ):
        raise ValueError("Native-n smoke did not return three exactly metered completions")

    embedding = adapter.embed(
        [
            f"{QUERY_PREFIX}Where do giant pandas live?",
            "The giant panda is a bear native to south central China.",
            "The Moon orbits Earth.",
        ],
        "bge-base-en-v1.5",
    )
    dimensions = {len(vector) for vector in embedding.vectors}
    if len(dimensions) != 1 or dimensions == {0}:
        raise ValueError(f"Smoke embedding dimensions are invalid: {dimensions}")
    if any(not math.isfinite(value) for vector in embedding.vectors for value in vector):
        raise ValueError("Smoke embedding contains a non-finite value")

    reranking = adapter.rerank(
        "Where do giant pandas live?",
        [
            "The giant panda is a bear native to south central China.",
            "The Moon orbits Earth.",
        ],
        "bge-reranker-base",
    )
    if len(reranking.scores) != 2 or not all(
        math.isfinite(value) for value in reranking.scores
    ):
        raise ValueError("Smoke reranking scores are incomplete or non-finite")

    report = {
        "purpose": "deployment_connectivity_only_not_a_paper_result",
        "generation": generations,
        "native_batch_generation": asdict(native_batch),
        "embedding": {
            "model_id": embedding.model_id,
            "vector_count": len(embedding.vectors),
            "dimension": next(iter(dimensions)),
            "input_tokens": embedding.input_tokens,
            "latency_seconds": embedding.latency_seconds,
            "raw_response": embedding.raw_response,
        },
        "reranking": asdict(reranking),
    }
    write_json_artifact(
        args.output,
        report,
        stage="smoke_model_services",
        config={
            "chat_models": list(CHAT_MODELS),
            "embedding_model": "bge-base-en-v1.5",
            "reranker_model": "bge-reranker-base",
            "temperature": 0.0,
            "native_batch_n": 3,
            "seed": 42,
        },
        input_hashes={
            "model_documentation": file_sha256(args.model_doc),
            "adapter_source": file_sha256(
                Path(__file__).parents[1] / "src/gcro/models/user_adapter.py"
            ),
        },
        metadata={"formal_experiment": False, "service_count": 5},
    )


if __name__ == "__main__":
    main()
