#!/usr/bin/env python3
"""One-shot Microsoft GraphRAG v3.1.2 worker.

Run this file with the pinned GraphRAG environment.  A user-supplied runtime factory must return
an object exposing ``config``, ``model_id``, ``temperature``, ``max_output_tokens``, ``seed``,
``enforces_generation_budget=True``, and ``usage_meter``. Optional fields
are ``query_method`` (``local`` or ``global``), ``community_level``, ``response_type``,
``dynamic_community_selection``, ``index_callbacks``, ``query_callbacks``, and ``answer_parser``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.metadata
import sys
import time
import json
import re
from collections.abc import Mapping, Sequence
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
        require_within,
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
        require_within,
        reset_usage_meter,
        usage_snapshot,
        usage_with_breakdown,
        validate_request,
        verify_runtime_generation,
        verify_source_and_package,
    )

FAMILY = "graphrag"


def _native_empty_graph_failures(index_results: Sequence[Any]) -> bool:
    errors = [result for result in index_results if result.error is not None]
    return bool(errors) and all(
        (
            result.workflow == "extract_graph"
            and type(result.error).__name__ == "ValueError"
            and str(result.error)
            in {
                "Graph Extraction failed. No entities detected during extraction.",
                "Graph Extraction failed. No relationships detected during extraction.",
            }
        )
        or (
            result.workflow == "create_communities"
            and type(result.error).__name__ in {"EmptyNetworkError", "EmptyNetwork"}
        )
        or (
            result.workflow == "create_community_reports"
            and type(result.error).__name__ == "KeyError"
            and "community" in str(result.error)
        )
        for result in errors
    )


def _callbacks(runtime: Any, field: str) -> list[Any]:
    value = getattr(runtime, field, ())
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise WorkerContractError(f"runtime.{field} must be a sequence")
    return list(value)


def _validate_storage_isolation(config: Any, workspace: Path) -> None:
    if getattr(config, "workflows", None) is not None:
        raise WorkerContractError(
            "GraphRAG config.workflows must be None so IndexingMethod.Standard cannot be replaced"
        )
    output_storage = getattr(config, "output_storage", None)
    input_storage = getattr(config, "input_storage", None)
    cache = getattr(config, "cache", None)
    cache_storage = getattr(cache, "storage", None)
    reporting = getattr(config, "reporting", None)
    vector_store = getattr(config, "vector_store", None)
    require_within(
        getattr(output_storage, "base_dir", None), workspace, "config.output_storage.base_dir"
    )
    require_within(
        getattr(input_storage, "base_dir", None), workspace, "config.input_storage.base_dir"
    )
    require_within(
        getattr(cache_storage, "base_dir", None), workspace, "config.cache.storage.base_dir"
    )
    require_within(getattr(reporting, "base_dir", None), workspace, "config.reporting.base_dir")
    require_within(getattr(vector_store, "db_uri", None), workspace, "config.vector_store.db_uri")
    type_requirements = (
        (output_storage, "file", "config.output_storage.type"),
        (input_storage, "file", "config.input_storage.type"),
        (cache_storage, "file", "config.cache.storage.type"),
        (reporting, "file", "config.reporting.type"),
        (vector_store, "lancedb", "config.vector_store.type"),
    )
    for owner, expected, label in type_requirements:
        raw = getattr(owner, "type", None)
        observed = str(getattr(raw, "value", raw)).lower()
        if expected not in observed:
            raise WorkerContractError(
                f"{label} must be local {expected!r} storage, observed {observed!r}"
            )


def _answer_text(raw: Any, parser: Any) -> str:
    if callable(parser):
        answer = parser(raw)
    else:
        answer = raw
    if not isinstance(answer, str) or not answer.strip():
        raise WorkerContractError(
            "GraphRAG query response is not a non-empty string; provide runtime.answer_parser"
        )
    return answer.strip()


def _list_values(value: Any) -> list[str]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    return []


def _records(frame: Any) -> list[dict[str, Any]]:
    if frame is None or not hasattr(frame, "to_dict"):
        return []
    value = frame.to_dict(orient="records")
    return [dict(row) for row in value]


def _context_ids(context: Any, context_name: str) -> list[str]:
    if not isinstance(context, Mapping):
        return []
    frame = next(
        (value for key, value in context.items() if str(key).casefold() == context_name.casefold()),
        None,
    )
    rows = _records(frame)
    output: list[str] = []
    for row in rows:
        in_context = row.get("in_context", True)
        if in_context in {False, "false", "False"}:
            continue
        if row.get("id") is not None:
            output.append(str(row["id"]))
    return output


def _used_documents_from_context(
    *,
    context: Any,
    requested_ids: Sequence[str],
    text_units: Any,
    entities: Any,
    relationships: Any,
    communities: Any,
    community_reports: Any,
    covariates: Any,
) -> list[str]:
    """Resolve native context short IDs back to original requested documents."""

    text_rows = _records(text_units)
    text_by_id = {str(row.get("id")): row for row in text_rows}
    text_by_short = {
        str(row.get("human_readable_id")): row
        for row in text_rows
        if row.get("human_readable_id") is not None
    }
    text_unit_ids: set[str] = set()
    for short_id in _context_ids(context, "sources"):
        row = text_by_short.get(short_id)
        if row is not None:
            text_unit_ids.add(str(row.get("id")))

    def add_provenance(context_name: str, frame: Any) -> None:
        by_short = {
            str(row.get("human_readable_id")): row
            for row in _records(frame)
            if row.get("human_readable_id") is not None
        }
        for short_id in _context_ids(context, context_name):
            row = by_short.get(short_id)
            if row is not None:
                text_unit_ids.update(_list_values(row.get("text_unit_ids")))

    add_provenance("entities", entities)
    add_provenance("relationships", relationships)
    add_provenance("claims", covariates)

    community_by_key: dict[str, dict[str, Any]] = {}
    for row in _records(communities):
        for key in (row.get("id"), row.get("community")):
            if key is not None:
                community_by_key[str(key)] = row
    report_by_short = {
        str(row.get("human_readable_id")): row
        for row in _records(community_reports)
        if row.get("human_readable_id") is not None
    }
    for short_id in _context_ids(context, "reports"):
        report = report_by_short.get(short_id)
        if report is None:
            continue
        community = community_by_key.get(str(report.get("community")))
        if community is not None:
            text_unit_ids.update(_list_values(community.get("text_unit_ids")))

    used: set[str] = set()
    for text_unit_id in text_unit_ids:
        row = text_by_id.get(text_unit_id)
        document_id = None if row is None else row.get("document_id")
        if document_id is not None:
            used.add(str(document_id))
    outside = used - set(requested_ids)
    if outside:
        raise WorkerContractError(
            f"GraphRAG query context resolved outside requested documents: {sorted(outside)}"
        )
    return [document_id for document_id in requested_ids if document_id in used]


async def _run_official(
    request: Mapping[str, Any],
    documents: list[dict[str, Any]],
    runtime: Any,
    workspace: Path,
    meter: Any,
) -> tuple[str, list[str], list[str], dict[str, Any], dict[str, Any]]:
    import pandas as pd
    from graphrag import api
    from graphrag.config.enums import IndexingMethod
    from graphrag.config.models.graph_rag_config import GraphRagConfig
    from graphrag.data_model.data_reader import DataReader
    from graphrag_storage import create_storage
    from graphrag_storage.tables.table_provider_factory import create_table_provider

    config = getattr(runtime, "config", None)
    if not isinstance(config, GraphRagConfig):
        raise WorkerContractError("runtime.config must be a GraphRagConfig")
    _validate_storage_isolation(config, workspace)
    query_method = getattr(runtime, "query_method", "local")
    if query_method not in {"local", "global"}:
        raise WorkerContractError("runtime.query_method must be 'local' or 'global'")
    community_level = getattr(runtime, "community_level", 2)
    if community_level is not None and (
        isinstance(community_level, bool)
        or not isinstance(community_level, int)
        or community_level < 0
    ):
        raise WorkerContractError("runtime.community_level must be null or non-negative integer")
    if query_method == "local" and community_level is None:
        raise WorkerContractError("Local GraphRAG query requires an integer community_level")
    response_type = getattr(runtime, "response_type", "Single Sentence")
    if not isinstance(response_type, str) or not response_type.strip():
        raise WorkerContractError("runtime.response_type must be a non-empty string")
    dynamic = getattr(runtime, "dynamic_community_selection", False)
    if not isinstance(dynamic, bool):
        raise WorkerContractError("runtime.dynamic_community_selection must be boolean")

    input_frame = pd.DataFrame(
        [
            {
                "id": document["document_id"],
                "human_readable_id": index,
                "title": document["title"],
                "text": document["text"],
                "creation_date": "1970-01-01T00:00:00+00:00",
                "raw_data": None,
            }
            for index, document in enumerate(documents)
        ]
    )
    indexing_started = time.perf_counter()
    index_results = await api.build_index(
        config=config,
        method=IndexingMethod.Standard,
        is_update_run=False,
        callbacks=_callbacks(runtime, "index_callbacks"),
        additional_context={
            "gcro_question_id": request["question_id"],
            "gcro_question_pool_hash": request["question_pool_hash"],
            "gcro_corpus_hash": request["corpus_hash"],
        },
        verbose=False,
        input_documents=input_frame,
    )
    failures = [
        f"{result.workflow}: {result.error}" for result in index_results if result.error is not None
    ]
    empty_graph_failure = _native_empty_graph_failures(index_results)
    if failures and not empty_graph_failure:
        raise WorkerContractError(f"GraphRAG indexing failed: {failures}")
    indexing_snapshot = usage_snapshot(meter)
    if callable(getattr(meter, "set_phase", None)):
        meter.set_phase("online_query")
    indexing_latency = time.perf_counter() - indexing_started

    online_started = time.perf_counter()
    storage = create_storage(config.output_storage)
    provider = create_table_provider(config.table_provider, storage=storage)
    reader = DataReader(provider)
    indexed_documents = await reader.documents()
    indexed_ids = [str(value) for value in indexed_documents["id"].tolist()]
    requested_ids = [str(document["document_id"]) for document in documents]
    if indexed_ids != requested_ids:
        raise WorkerContractError(
            f"GraphRAG documents table changed IDs/order: {indexed_ids} != {requested_ids}"
        )

    if empty_graph_failure:
        usage = usage_with_breakdown(
            indexing_snapshot=indexing_snapshot,
            total_snapshot=indexing_snapshot,
            indexing_latency_seconds=indexing_latency,
            online_query_latency_seconds=0.0,
            native_query_skipped=True,
        )
        metadata = {
            "worker": "graphrag_worker",
            "official_package": "graphrag",
            "official_package_version": importlib.metadata.version("graphrag"),
            "official_index_api": "graphrag.api.build_index",
            "official_query_api": None,
            "indexing_method": "standard",
            "query_method": query_method,
            "method_failure": True,
            "failure_kind": "native_empty_graph",
            "native_failure_errors": failures,
            "native_failure_error_types": [
                type(result.error).__name__ for result in index_results if result.error is not None
            ],
            "abstained": True,
            "native_query_skipped": True,
            "native_graph_construction_succeeded": False,
            "native_raw_response": "\n".join(failures),
            "answer_format_protocol": getattr(runtime, "answer_format_protocol", None),
            "generation_budget_scope": "final_answer_only",
            "provider_chat_budgets": meter.chat_budget_trace(),
            "workspace": str(workspace),
            "indexed_document_order_verified": True,
            "used_document_ids_source": "none_native_indexing_failed_before_query",
        }
        return "unknown", indexed_ids, [], metadata, usage

    entities = await reader.entities()
    communities = await reader.communities()
    community_reports = await reader.community_reports()
    text_units = await reader.text_units()
    query_callbacks = _callbacks(runtime, "query_callbacks")
    if query_method == "local":
        relationships = await reader.relationships()
        covariates = await reader.covariates() if await provider.has("covariates") else None
        raw_answer, query_context = await api.local_search(
            config=config,
            entities=entities,
            communities=communities,
            community_reports=community_reports,
            text_units=text_units,
            relationships=relationships,
            covariates=covariates,
            community_level=int(community_level),
            response_type=response_type,
            query=str(request["question"]),
            callbacks=query_callbacks,
            verbose=False,
        )
        table_counts = {
            "documents": len(indexed_documents),
            "entities": len(entities),
            "communities": len(communities),
            "community_reports": len(community_reports),
            "text_units": len(text_units),
            "relationships": len(relationships),
            "covariates": 0 if covariates is None else len(covariates),
        }
    else:
        relationships = None
        covariates = None
        raw_answer, query_context = await api.global_search(
            config=config,
            entities=entities,
            communities=communities,
            community_reports=community_reports,
            community_level=community_level,
            dynamic_community_selection=dynamic,
            response_type=response_type,
            query=str(request["question"]),
            callbacks=query_callbacks,
            verbose=False,
        )
        table_counts = {
            "documents": len(indexed_documents),
            "entities": len(entities),
            "communities": len(communities),
            "community_reports": len(community_reports),
        }
    # Normalize citation/Markdown noise deterministically before strict protocol parsing.
    if isinstance(raw_answer, str):
        try:
            obj = json.loads(raw_answer)
            if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
                val = obj["answer"].splitlines()[0].strip()
                val = re.split(r"\s*(?:\[Data:|###|\*\*)", val, maxsplit=1)[0].strip()
                raw_answer = json.dumps({"answer": val})
        except (TypeError, ValueError):
            pass
    answer = _answer_text(raw_answer, getattr(runtime, "answer_parser", None))
    used_ids = _used_documents_from_context(
        context=query_context,
        requested_ids=requested_ids,
        text_units=text_units,
        entities=entities,
        relationships=relationships,
        communities=communities,
        community_reports=community_reports,
        covariates=covariates,
    )
    total_snapshot = usage_snapshot(meter)
    online_latency = time.perf_counter() - online_started
    usage = usage_with_breakdown(
        indexing_snapshot=indexing_snapshot,
        total_snapshot=total_snapshot,
        indexing_latency_seconds=indexing_latency,
        online_query_latency_seconds=online_latency,
    )
    metadata = {
        "worker": "graphrag_worker",
        "official_package": "graphrag",
        "official_package_version": importlib.metadata.version("graphrag"),
        "official_index_api": "graphrag.api.build_index",
        "official_query_api": f"graphrag.api.{query_method}_search",
        "indexing_method": "standard",
        "query_method": query_method,
        "community_level": community_level,
        "dynamic_community_selection": dynamic,
        "response_type": response_type,
        "native_raw_response": raw_answer,
        "native_no_answer": raw_answer in getattr(runtime, "native_no_data_responses", ()),
        "abstained": raw_answer in getattr(runtime, "native_no_data_responses", ()),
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
        "table_row_counts": table_counts,
        "workspace": str(workspace),
        "indexed_document_order_verified": True,
        "used_document_ids_source": "native_query_context_provenance",
    }
    return answer, indexed_ids, used_ids, metadata, usage


def main() -> None:
    parser = argparse.ArgumentParser(description="Pinned Microsoft GraphRAG one-shot worker")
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
