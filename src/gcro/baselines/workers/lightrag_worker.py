#!/usr/bin/env python3
"""One-shot HKUDS LightRAG v1.5.7 worker.

The runtime factory must return an object exposing ``llm_model_func``, ``embedding_func``,
``model_id``, ``temperature``, ``max_output_tokens``, ``seed``,
``enforces_generation_budget=True``, and ``usage_meter``. Optional fields are ``rerank_model_func``,
``rag_kwargs``, ``query_mode``, ``query_param_kwargs``, and ``answer_parser``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.metadata
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

try:
    from .common import (
        WorkerContractError,
        build_runtime,
        common_response,
        create_fresh_workspace,
        emit_response,
        load_runtime_factory,
        mark_workspace_complete,
        read_one_request,
        reset_usage_meter,
        usage_snapshot,
        usage_with_breakdown,
        validate_request,
        verify_runtime_generation,
        verify_source_and_package,
    )
except ImportError:  # Direct-file execution in the isolated official environment.
    from common import (  # type: ignore[no-redef]
        WorkerContractError,
        build_runtime,
        common_response,
        create_fresh_workspace,
        emit_response,
        load_runtime_factory,
        mark_workspace_complete,
        read_one_request,
        reset_usage_meter,
        usage_snapshot,
        usage_with_breakdown,
        validate_request,
        verify_runtime_generation,
        verify_source_and_package,
    )

FAMILY = "lightrag"
_FORBIDDEN_RAG_KWARGS = {
    "working_dir",
    "workspace",
    "kv_storage",
    "vector_storage",
    "graph_storage",
    "doc_status_storage",
    "llm_model_func",
    "embedding_func",
    "rerank_model_func",
    "llm_model_name",
    "llm_model_kwargs",
    "role_llm_configs",
}
_FORBIDDEN_QUERY_KWARGS = {
    "mode",
    "only_need_context",
    "only_need_prompt",
    "stream",
}
_GRAPH_QUERY_MODES = {"local", "global", "hybrid", "mix"}


def _mapping_attribute(runtime: Any, field: str) -> dict[str, Any]:
    value = getattr(runtime, field, {})
    if not isinstance(value, Mapping):
        raise WorkerContractError(f"runtime.{field} must be a mapping")
    return dict(value)


def _answer_text(raw: Any, parser: Any) -> str:
    answer = parser(raw) if callable(parser) else raw
    if not isinstance(answer, str) or not answer.strip():
        raise WorkerContractError(
            "LightRAG query response is not a non-empty string; provide runtime.answer_parser"
        )
    return answer.strip()


def _render_document(document: Mapping[str, Any]) -> str:
    title = str(document["title"]).strip()
    text = str(document["text"]).strip()
    return f"Title: {title}\n\n{text}" if title else text


def _used_document_ids(
    response: Mapping[str, Any],
    requested_ids: list[str],
    field_separator: str,
) -> list[str]:
    data = response.get("data")
    if not isinstance(data, Mapping):
        raise WorkerContractError("LightRAG aquery_llm response has no structured data object")
    observed: set[str] = set()
    for collection_name in ("entities", "relationships", "chunks", "references"):
        collection = data.get(collection_name, [])
        if not isinstance(collection, list):
            raise WorkerContractError(f"LightRAG response data.{collection_name} must be a list")
        for row in collection:
            if not isinstance(row, Mapping):
                continue
            raw_path = row.get("file_path")
            paths = raw_path if isinstance(raw_path, list) else [raw_path]
            for path in paths:
                if not isinstance(path, str):
                    continue
                observed.update(
                    part.strip() for part in path.split(field_separator) if part.strip()
                )
    outside = observed - set(requested_ids) - {"unknown_source"}
    if outside:
        raise WorkerContractError(
            f"LightRAG query context references outside document IDs: {sorted(outside)}"
        )
    return [document_id for document_id in requested_ids if document_id in observed]


async def _run_official(
    request: Mapping[str, Any],
    documents: list[dict[str, Any]],
    runtime: Any,
    workspace: Path,
    meter: Any,
) -> tuple[str, list[str], list[str], dict[str, Any], dict[str, Any]]:
    from lightrag import LightRAG, QueryParam
    from lightrag.constants import GRAPH_FIELD_SEP

    llm_model_func = getattr(runtime, "llm_model_func", None)
    embedding_func = getattr(runtime, "embedding_func", None)
    rerank_model_func = getattr(runtime, "rerank_model_func", None)
    if not callable(llm_model_func):
        raise WorkerContractError("runtime.llm_model_func must be callable")
    if not callable(embedding_func):
        raise WorkerContractError("runtime.embedding_func must be callable")
    if rerank_model_func is not None and not callable(rerank_model_func):
        raise WorkerContractError("runtime.rerank_model_func must be callable or None")

    rag_kwargs = _mapping_attribute(runtime, "rag_kwargs")
    forbidden_rag = sorted(set(rag_kwargs) & _FORBIDDEN_RAG_KWARGS)
    if forbidden_rag:
        raise WorkerContractError(
            f"runtime.rag_kwargs may not override isolation/model fields: {forbidden_rag}"
        )
    query_kwargs = _mapping_attribute(runtime, "query_param_kwargs")
    forbidden_query = sorted(set(query_kwargs) & _FORBIDDEN_QUERY_KWARGS)
    if forbidden_query:
        raise WorkerContractError(
            f"runtime.query_param_kwargs may not override method-integrity fields: "
            f"{forbidden_query}"
        )
    query_mode = getattr(runtime, "query_mode", "mix")
    if query_mode not in _GRAPH_QUERY_MODES:
        raise WorkerContractError(
            f"runtime.query_mode must use LightRAG's graph path, got {query_mode!r}"
        )
    llm_model_kwargs = _mapping_attribute(runtime, "llm_model_kwargs")
    supplied_temperature = llm_model_kwargs.get("temperature")
    if supplied_temperature is not None and (
        isinstance(supplied_temperature, bool)
        or not isinstance(supplied_temperature, (int, float))
        or float(supplied_temperature) != float(request["generation"]["temperature"])
    ):
        raise WorkerContractError("runtime.llm_model_kwargs overrides the common temperature")
    llm_model_kwargs["temperature"] = float(request["generation"]["temperature"])

    indexing_started = time.perf_counter()
    working_dir = workspace / "lightrag_state"
    working_dir.mkdir(exist_ok=False)
    rag = LightRAG(
        working_dir=str(working_dir),
        workspace=str(request["workspace_key"]),
        kv_storage="JsonKVStorage",
        vector_storage="NanoVectorDBStorage",
        graph_storage="NetworkXStorage",
        doc_status_storage="JsonDocStatusStorage",
        llm_model_func=llm_model_func,
        embedding_func=embedding_func,
        rerank_model_func=rerank_model_func,
        llm_model_name=str(request["generation"]["model_id"]),
        llm_model_kwargs=llm_model_kwargs,
        **rag_kwargs,
    )
    if Path(rag.working_dir).resolve() != working_dir.resolve():
        raise WorkerContractError("LightRAG changed its isolated working directory")
    if rag.workspace != request["workspace_key"]:
        raise WorkerContractError("LightRAG changed its per-question workspace namespace")
    expected_storage = {
        "kv_storage": "JsonKVStorage",
        "vector_storage": "NanoVectorDBStorage",
        "graph_storage": "NetworkXStorage",
        "doc_status_storage": "JsonDocStatusStorage",
    }
    for field, expected in expected_storage.items():
        if getattr(rag, field) != expected:
            raise WorkerContractError(f"LightRAG {field} is not the forced local backend")

    requested_ids = [str(document["document_id"]) for document in documents]
    try:
        await rag.initialize_storages()
        await rag.ainsert(
            [_render_document(document) for document in documents],
            ids=requested_ids,
            file_paths=requested_ids,
        )
        missing_ids = [
            document_id
            for document_id in requested_ids
            if await rag.full_docs.get_by_id(document_id) is None
        ]
        if missing_ids:
            raise WorkerContractError(
                f"LightRAG failed to preserve requested document IDs: {missing_ids}"
            )
        indexing_snapshot = usage_snapshot(meter)
        if callable(getattr(meter, "set_phase", None)):
            meter.set_phase("online_query")
        indexing_latency = time.perf_counter() - indexing_started
        online_started = time.perf_counter()
        graph_labels = await rag.get_graph_labels()
        query_param = QueryParam(
            mode=query_mode,
            only_need_context=False,
            only_need_prompt=False,
            stream=False,
            **query_kwargs,
        )
        query_response = await rag.aquery_llm(
            str(request["question"]),
            param=query_param,
        )
    finally:
        await rag.finalize_storages()

    if not isinstance(query_response, Mapping) or query_response.get("status") != "success":
        raise WorkerContractError(f"LightRAG native query failed: {query_response}")
    llm_response = query_response.get("llm_response")
    if not isinstance(llm_response, Mapping) or llm_response.get("is_streaming") is not False:
        raise WorkerContractError("LightRAG worker requires a non-streaming native query response")
    answer = _answer_text(
        llm_response.get("content"),
        getattr(runtime, "answer_parser", None),
    )
    used_ids = _used_document_ids(query_response, requested_ids, GRAPH_FIELD_SEP)
    total_snapshot = usage_snapshot(meter)
    online_latency = time.perf_counter() - online_started
    usage = usage_with_breakdown(
        indexing_snapshot=indexing_snapshot,
        total_snapshot=total_snapshot,
        indexing_latency_seconds=indexing_latency,
        online_query_latency_seconds=online_latency,
    )
    metadata = {
        "worker": "lightrag_worker",
        "official_package": "lightrag-hku",
        "official_package_version": importlib.metadata.version("lightrag-hku"),
        "official_index_api": "LightRAG.ainsert",
        "official_query_api": "LightRAG.aquery_llm (the complete API underlying aquery)",
        "query_mode": query_mode,
        "native_raw_response": llm_response.get("content"),
        "native_no_answer": llm_response.get("content")
        in getattr(
            runtime,
            "native_no_data_responses",
            (),
        ),
        "abstained": llm_response.get("content")
        in getattr(
            runtime,
            "native_no_data_responses",
            (),
        ),
        "generation_budget_scope": "final_answer_only",
        "provider_chat_budgets": (
            meter.chat_budget_trace() if callable(getattr(meter, "chat_budget_trace", None)) else []
        ),
        "answer_format_protocol": getattr(runtime, "answer_format_protocol", None),
        "answer_format_adaptation": {
            "preserved": ["native_indexing", "native_graph_search", "original_usage"],
            "modified": ["native_final_answer_format"],
            "extra_answer_selection_calls": 0,
        },
        "local_storage_backends": expected_storage,
        "graph_label_count": len(graph_labels),
        "workspace": str(workspace),
        "document_rendering": "optional_title_header_then_text",
        "indexed_document_order_verified": True,
        "used_document_ids_source": "native_query_structured_context_file_paths",
    }
    return answer, requested_ids, used_ids, metadata, usage


def main() -> None:
    parser = argparse.ArgumentParser(description="Pinned HKUDS LightRAG one-shot worker")
    parser.add_argument("--runtime-factory", required=True, help="module.path:callable")
    parser.add_argument("--factory-path", type=Path, action="append", default=[])
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    args = parser.parse_args()

    request = read_one_request()
    documents = validate_request(request, family=FAMILY)
    workspace = create_fresh_workspace(request, args.workspace_root)
    with contextlib.redirect_stdout(sys.stderr):
        verify_source_and_package(family=FAMILY, source_dir=args.source_dir)
        factory = load_runtime_factory(args.runtime_factory, args.factory_path)
        runtime = build_runtime(factory, request, workspace)
        verify_runtime_generation(runtime, request)
        meter = reset_usage_meter(runtime)
        answer, indexed_ids, used_ids, metadata, usage = asyncio.run(
            _run_official(request, documents, runtime, workspace, meter)
        )
    response = common_response(
        request,
        answer=answer,
        usage=usage,
        indexed_document_ids=indexed_ids,
        used_document_ids=used_ids,
        metadata=metadata,
    )
    mark_workspace_complete(workspace, response)
    emit_response(response)


if __name__ == "__main__":
    main()
