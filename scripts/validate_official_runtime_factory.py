#!/usr/bin/env python3
"""Construct one official runtime without running indexing, query, or any model call."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import sys
import tempfile
from pathlib import Path

EXPECTED = {
    "graphrag": {"distribution": "graphrag", "version": "3.1.2"},
    "lightrag": {"distribution": "lightrag-hku", "version": "1.5.7"},
}


def _request(family: str) -> dict[str, object]:
    workspace_key = "a" * 64
    return {
        "method": f"{family}_controlled",
        "setting": "controlled",
        "workspace_key": workspace_key,
        "generation": {
            "model_id": "llama3-8b-instruct",
            "temperature": 0.0,
            "max_output_tokens": 256,
            "seed": 42,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=sorted(EXPECTED), required=True)
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path("/home/gaiyiming/Paper/code/deployments/official_baselines"),
    )
    parser.add_argument(
        "--tmp-root",
        type=Path,
        default=Path("/data/gaiyiming/gcro_tcss_revision_20260905/tmp"),
    )
    args = parser.parse_args()
    spec = EXPECTED[args.family]
    observed_version = importlib.metadata.version(spec["distribution"])
    if observed_version != spec["version"]:
        raise RuntimeError(
            f"{spec['distribution']} version {observed_version} != {spec['version']}"
        )
    sys.path.insert(0, str(args.runtime_dir.resolve()))
    runtime_module = importlib.import_module("gcro_official_runtime")
    factory = getattr(runtime_module, f"create_{args.family}_runtime")
    args.tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f"{args.family}-runtime-validation-", dir=args.tmp_root
    ) as temporary:
        workspace = Path(temporary)
        runtime = factory(request=_request(args.family), workspace_dir=workspace)
        if runtime.answer_format_protocol != runtime_module.SHORT_ANSWER_PROTOCOL:
            raise RuntimeError("Runtime changed the frozen native answer-format protocol")
        if runtime.answer_parser is not runtime_module.parse_short_answer_json:
            raise RuntimeError("Runtime does not use strict native short-answer JSON parsing")
        if runtime.usage_meter.summary() != {
            "requests": 0,
            "completions": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "provider_latency_seconds": 0.0,
        }:
            raise RuntimeError("Runtime construction unexpectedly recorded provider usage")
        details: dict[str, object] = {
            "family": args.family,
            "distribution": spec["distribution"],
            "version": observed_version,
            "runtime_contract_version": runtime.runtime_contract_version,
            "model_id": runtime.model_id,
            "temperature": runtime.temperature,
            "max_output_tokens": runtime.max_output_tokens,
            "seed": runtime.seed,
            "enforces_generation_budget": runtime.enforces_generation_budget,
            "provider_usage_after_construction": runtime.usage_meter.summary(),
            "runtime_manifest": json.loads(
                runtime.runtime_manifest_path.read_text(encoding="utf-8")
            ),
        }
        if args.family == "graphrag":
            from graphrag.config.enums import IndexingMethod
            from graphrag.index.workflows.factory import PipelineFactory
            from graphrag_llm.completion import create_completion
            from graphrag_llm.embedding import create_embedding

            config = runtime.config
            standard_workflows = PipelineFactory.create_pipeline(
                config, IndexingMethod.Standard
            ).names()
            required_workflows = {
                "extract_graph",
                "create_communities",
                "create_community_reports",
            }
            if not required_workflows.issubset(standard_workflows):
                raise RuntimeError(
                    "GraphRAG Standard pipeline lacks global/community workflows: "
                    f"{standard_workflows}"
                )
            if runtime.query_method != "global":
                raise RuntimeError("Frozen GraphRAG runtime must use global_search")
            if (
                config.community_reports.completion_model_id != "gcro_common_completion"
                or config.global_search.completion_model_id != "gcro_common_completion"
            ):
                raise RuntimeError("Global/report stages do not use the common completion model")
            from graphrag.config.models.community_reports_config import CommunityReportsConfig
            from graphrag.config.models.global_search_config import GlobalSearchConfig

            if config.community_reports.max_length != CommunityReportsConfig().max_length:
                raise RuntimeError("Community report length differs from the native default")
            if config.global_search.map_max_length != GlobalSearchConfig().map_max_length:
                raise RuntimeError("Global map output length differs from the native default")
            if config.global_search.reduce_max_length != runtime.max_output_tokens:
                raise RuntimeError("Final reducer word budget differs from the final envelope")
            if (
                config.community_reports.max_input_length != runtime.intermediate_context_tokens
                or config.global_search.data_max_tokens != runtime.intermediate_context_tokens
            ):
                raise RuntimeError("Native intermediate stages use the wrong context budget")
            completion_model = config.completion_models["gcro_common_completion"]
            if (
                completion_model.model != runtime.model_id
                or completion_model.gcro_temperature != runtime.temperature
                or completion_model.gcro_max_output_tokens != runtime.max_output_tokens
                or completion_model.gcro_seed != runtime.seed
            ):
                raise RuntimeError("GraphRAG provider does not preserve the request envelope")
            completion_provider = create_completion(completion_model)
            document_embedding_provider = create_embedding(
                config.embedding_models["gcro_bge_document"]
            )
            query_embedding_provider = create_embedding(config.embedding_models["gcro_bge_query"])
            if runtime.usage_meter.summary() != {
                "requests": 0,
                "completions": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "provider_latency_seconds": 0.0,
            }:
                raise RuntimeError("Provider construction unexpectedly used a model endpoint")
            details.update(
                {
                    "config_class": type(config).__name__,
                    "workflows": config.workflows,
                    "completion_model_types": sorted(
                        model.type for model in config.completion_models.values()
                    ),
                    "embedding_model_types": sorted(
                        model.type for model in config.embedding_models.values()
                    ),
                    "query_method": runtime.query_method,
                    "vector_size": config.vector_store.vector_size,
                    "standard_workflows": standard_workflows,
                    "community_reports_model": config.community_reports.completion_model_id,
                    "community_reports_max_length": config.community_reports.max_length,
                    "intermediate_output_tokens": runtime.intermediate_output_tokens,
                    "intermediate_context_tokens": runtime.intermediate_context_tokens,
                    "community_reports_max_input_length": (
                        config.community_reports.max_input_length
                    ),
                    "global_search_model": config.global_search.completion_model_id,
                    "global_map_max_length": config.global_search.map_max_length,
                    "global_reduce_max_length": config.global_search.reduce_max_length,
                    "global_context_tokens": config.global_search.max_context_tokens,
                    "global_data_max_tokens": config.global_search.data_max_tokens,
                    "completion_provider_class": type(completion_provider).__name__,
                    "document_embedding_provider_class": type(document_embedding_provider).__name__,
                    "query_embedding_provider_class": type(query_embedding_provider).__name__,
                }
            )
        else:
            if runtime.query_mode != "mix":
                raise RuntimeError("Frozen LightRAG runtime must use mix mode")
            if runtime.rag_kwargs["summary_max_tokens"] != runtime.intermediate_output_tokens:
                raise RuntimeError("LightRAG summary stage does not preserve output budget")
            if (
                runtime.rag_kwargs["summary_context_size"] != runtime.intermediate_context_tokens
                or runtime.query_param_kwargs["max_total_tokens"]
                != runtime.rag_kwargs["max_total_tokens"]
            ):
                raise RuntimeError("LightRAG stages do not share one context budget")
            if runtime.query_param_kwargs["enable_rerank"] is not False:
                raise RuntimeError("Unmetered LightRAG internal reranking must remain disabled")
            details.update(
                {
                    "llm_callable": callable(runtime.llm_model_func),
                    "embedding_callable": callable(runtime.embedding_func),
                    "embedding_dimension": runtime.embedding_func.embedding_dim,
                    "embedding_model": runtime.embedding_func.model_name,
                    "query_mode": runtime.query_mode,
                    "reranker_enabled": runtime.rerank_model_func is not None,
                    "chunk_tokens": runtime.rag_kwargs["chunk_token_size"],
                    "chunk_overlap_tokens": runtime.rag_kwargs["chunk_overlap_token_size"],
                    "context_tokens": runtime.rag_kwargs["max_total_tokens"],
                    "summary_max_tokens": runtime.rag_kwargs["summary_max_tokens"],
                    "top_k": runtime.query_param_kwargs["top_k"],
                }
            )
        print(json.dumps(details, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
