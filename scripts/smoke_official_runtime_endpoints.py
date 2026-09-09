#!/usr/bin/env python3
"""Minimal real-endpoint smoke for one pinned official graph runtime.

This is deliberately not a RAG experiment: it does not index a corpus or run an
author query pipeline. It constructs the requested factory in an isolated
workspace, sends one tiny chat request plus document/query embedding requests,
checks official-provider integration, and persists a compact evidence record.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Literal

EXPECTED = {
    "graphrag": {"distribution": "graphrag", "version": "3.1.2"},
    "lightrag": {"distribution": "lightrag-hku", "version": "1.5.7"},
}


def _request(family: str) -> dict[str, object]:
    workspace_keys = {
        "graphrag": "5f470302b80fc9bde8365a65d273c018c57b874b8015e4fa02cf9327032e1e7c",
        "lightrag": "0d9abdb36d8b219b5f27804d8493eb739630b6c5b90a3e3abc79b038ed53bbe2",
    }
    return {
        "method": f"{family}_controlled",
        "setting": "controlled",
        "workspace_key": workspace_keys[family],
        "generation": {
            "model_id": "llama3-8b-instruct",
            "temperature": 0.0,
            "max_output_tokens": 16,
            "seed": 42,
        },
    }


def _new_workspace(path: Path) -> Path:
    workspace = path.expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    return workspace


def _graphrag_smoke(runtime: object) -> dict[str, object]:
    from graphrag_llm.completion import create_completion
    from graphrag_llm.embedding import create_embedding
    from pydantic import BaseModel

    class SmokeReply(BaseModel):
        reply: Literal["OK"]

    completion_config = runtime.config.completion_models["gcro_common_completion"]
    document_config = runtime.config.embedding_models["gcro_bge_document"]
    query_config = runtime.config.embedding_models["gcro_bge_query"]
    completion = create_completion(completion_config)
    document_embedding = create_embedding(document_config)
    query_embedding = create_embedding(query_config)

    response = completion.completion(
        messages=[
            {
                "role": "user",
                "content": 'Return exactly this JSON object: {"reply":"OK"}',
            }
        ],
        response_format=SmokeReply,
    )
    if response.formatted_response != SmokeReply(reply="OK"):
        raise RuntimeError("GraphRAG structured completion did not validate")
    document_response = document_embedding.embedding(input=["Pandas live in China."])
    query_response = query_embedding.embedding(input=["Where do pandas live?"])
    return {
        "structured_reply": response.formatted_response.model_dump(),
        "document_embedding_dimension": len(document_response.first_embedding),
        "query_embedding_dimension": len(query_response.first_embedding),
    }


async def _lightrag_smoke(runtime: object) -> dict[str, object]:
    reply = await runtime.llm_model_func("Reply with only OK.")
    if not isinstance(reply, str) or not reply.strip():
        raise RuntimeError("LightRAG completion returned empty content")
    document = await runtime.embedding_func(["Pandas live in China."], context="document")
    query = await runtime.embedding_func(["Where do pandas live?"], context="query")
    return {
        "reply": reply.strip(),
        "document_embedding_shape": list(document.shape),
        "query_embedding_shape": list(query.shape),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=sorted(EXPECTED), required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path("/home/gaiyiming/Paper/code/deployments/official_baselines"),
    )
    args = parser.parse_args()

    spec = EXPECTED[args.family]
    observed_version = importlib.metadata.version(spec["distribution"])
    if observed_version != spec["version"]:
        raise RuntimeError(
            f"{spec['distribution']} version {observed_version} != {spec['version']}"
        )
    workspace = _new_workspace(args.workspace)
    sys.path.insert(0, str(args.runtime_dir.expanduser().resolve()))
    runtime_module = importlib.import_module("gcro_official_runtime")
    factory = getattr(runtime_module, f"create_{args.family}_runtime")
    request = _request(args.family)
    runtime = factory(request=request, workspace_dir=workspace)
    if runtime.usage_meter.summary() != {
        "requests": 0,
        "completions": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }:
        raise RuntimeError("Factory construction unexpectedly used a provider")

    if args.family == "graphrag":
        checks = _graphrag_smoke(runtime)
    else:
        checks = asyncio.run(_lightrag_smoke(runtime))
    usage = runtime.usage_meter.summary()
    if usage["requests"] != 3 or usage["completions"] != 3:
        raise RuntimeError(f"Expected exactly three provider responses, got {usage}")
    if usage["input_tokens"] <= 0 or usage["output_tokens"] <= 0:
        raise RuntimeError(f"Provider token usage is incomplete: {usage}")

    result = {
        "kind": "non_experimental_endpoint_smoke",
        "family": args.family,
        "distribution": spec["distribution"],
        "version": observed_version,
        "runtime_contract_version": runtime.runtime_contract_version,
        "workspace": str(workspace),
        "generation": request["generation"],
        "checks": checks,
        "usage": usage,
        "provider_latency_seconds": runtime.usage_meter.provider_latency_seconds(),
    }
    evidence_path = workspace / "smoke_result.json"
    with evidence_path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
