"""Build versioned per-question BM25 or gateway-backed BGE retrieval caches."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from gcro.concurrency import (
    ordered_parallel_map,
    positive_worker_count,
    question_parallelism_metadata,
)
from gcro.config import ExperimentConfig, default_config_path
from gcro.data import load_id_selection, load_prepared_examples, selection_path
from gcro.io import (
    ArtifactManifest,
    file_sha256,
    iter_jsonl,
    read_json,
    stable_hash,
    validate_artifact,
    write_artifact,
)
from gcro.models.base import ModelGateway
from gcro.models.metering import (
    MeteredGateway,
    UsageCollector,
    contextualize_usage,
)
from gcro.models.user_adapter import UserModelAdapter
from gcro.retrieval import (
    BGERerankRetriever,
    BM25Retriever,
    build_retrieval_cache,
    validate_question_retrieval_hits,
    write_retrieval_cache,
)
from gcro.store import QuestionArtifactStore
from gcro.types import QAExample, RetrievalHit, UsageRecord


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dataset", action="append", dest="datasets")
    parser.add_argument("--selection", default="test")
    parser.add_argument(
        "--retriever",
        action="append",
        choices=("bm25", "bge_rerank"),
        dest="retrievers",
        help="Repeat for both; default is the preregistered primary BM25 retriever.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help=(
            "Parent directory for atomic BGE question checkpoints; each "
            "retriever/dataset/selection receives an isolated namespace."
        ),
    )
    parser.add_argument(
        "--resume-checkpoints",
        action="store_true",
        help="Reuse only exact, validated BGE checkpoints or completed artifacts.",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        help="Maximum number of new BGE questions per dataset in this invocation.",
    )
    parser.add_argument(
        "--workers",
        type=positive_worker_count,
        default=1,
        help=(
            "Concurrent BGE question workers (default: 1). This scheduling-only "
            "option does not change checkpoint or artifact identity; BM25 remains local."
        ),
    )
    return parser.parse_args()


def _make_retriever(
    config: ExperimentConfig,
    name: str,
    gateway: ModelGateway | None,
) -> tuple[Any, dict[str, Any]]:
    if name == "bm25":
        raw = config.require("retrieval.primary")
        if raw.get("name") != name:
            raise ValueError("Primary retrieval configuration must be named bm25")
        if raw["scope"] != "per_question_distractor_pool":
            raise ValueError("BM25 retrieval scope must remain per-question")
        retriever = BM25Retriever(
            top_k=int(raw["top_k"]),
            k1=float(raw["k1"]),
            b=float(raw["b"]),
            tokenizer_name=str(raw["tokenizer"]),
        )
        return retriever, dict(raw)
    if name == "bge_rerank":
        raw = config.require("retrieval.robustness")
        if raw.get("name") != name:
            raise ValueError("Robustness retrieval configuration must be named bge_rerank")
        if raw["scope"] != "per_question_distractor_pool":
            raise ValueError("BGE retrieval scope must remain per-question")
        if int(raw.get("maximum_input_tokens", -1)) != UserModelAdapter.POOLING_MAX_INPUT_TOKENS:
            raise ValueError("BGE maximum-input-token setting differs from the deployment adapter")
        if str(raw.get("truncation_side", "")) != UserModelAdapter.POOLING_TRUNCATION_SIDE:
            raise ValueError("BGE truncation side differs from the deployment adapter")
        # The deployment adapter is pinned to the locally documented service endpoint.
        model_gateway = gateway if gateway is not None else UserModelAdapter()
        retriever = BGERerankRetriever(
            gateway=model_gateway,
            embedding_model=str(raw["embedding_model"]),
            reranker_model=str(raw["reranker_model"]),
            embedding_top_k=int(raw["embedding_top_k"]),
            top_k=int(raw["top_k"]),
        )
        return retriever, dict(raw)
    raise ValueError(f"Unknown retriever: {name}")


def _stage_config(
    config: ExperimentConfig,
    *,
    dataset: str,
    selection_name: str,
    retriever_config: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "config_hash": config.hash,
        "retriever": dict(retriever_config),
        "dataset": dataset,
        "selection": selection_name,
    }


def _question_input_hash(example: QAExample) -> str:
    """Hash only fields visible to retrieval, never gold annotations."""

    return stable_hash(
        {
            "question_id": example.question_id,
            "dataset": example.dataset,
            "split": example.split,
            "question": example.question,
            "documents": [
                {
                    "document_id": document.document_id,
                    "title": document.title,
                    "text": document.text,
                }
                for document in example.documents
            ],
        }
    )


def _checkpoint_identity(
    example: QAExample,
    *,
    dataset: str,
    selection_name: str,
    stage_config: Mapping[str, Any],
    input_hashes: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "checkpoint_schema_version": 1,
        "question_id": example.question_id,
        "dataset": dataset,
        "selection": selection_name,
        "retriever": "bge_rerank",
        "stage_config_hash": stable_hash(stage_config),
        "input_hashes": dict(input_hashes),
        "question_input_hash": _question_input_hash(example),
    }


def _expected_bge_hit_count(example: QAExample, retriever: BGERerankRetriever) -> int:
    return min(len(example.documents), retriever.embedding_top_k, retriever.top_k)


def _exact_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _validate_bge_hits(
    example: QAExample,
    hits: Sequence[RetrievalHit],
    retriever: BGERerankRetriever,
) -> None:
    validate_question_retrieval_hits(
        example,
        hits,
        retriever_name=retriever.name,
    )
    if len(hits) != _expected_bge_hit_count(example, retriever):
        raise ValueError(f"BGE hit-count mismatch for {example.question_id}")
    expected_dense_k = min(len(example.documents), retriever.embedding_top_k)
    dense_ranks: list[int] = []
    for hit in hits:
        metadata = hit.metadata
        if _exact_int(metadata.get("requested_embedding_k")) != retriever.embedding_top_k:
            raise ValueError(f"BGE embedding-k mismatch for {example.question_id}")
        if _exact_int(metadata.get("effective_embedding_k")) != expected_dense_k:
            raise ValueError(f"BGE effective embedding-k mismatch for {example.question_id}")
        if _exact_int(metadata.get("requested_k")) != retriever.top_k:
            raise ValueError(f"BGE requested-k mismatch for {example.question_id}")
        if metadata.get("embedding_model") != retriever.embedding_model:
            raise ValueError(f"BGE embedding-model mismatch for {example.question_id}")
        if metadata.get("reranker_model") != retriever.reranker_model:
            raise ValueError(f"BGE reranker-model mismatch for {example.question_id}")
        dense_rank = metadata.get("dense_rank")
        if not isinstance(dense_rank, int) or isinstance(dense_rank, bool):
            raise ValueError(f"Invalid BGE dense rank for {example.question_id}")
        if not 1 <= dense_rank <= expected_dense_k:
            raise ValueError(f"Out-of-range BGE dense rank for {example.question_id}")
        dense_score = metadata.get("dense_score")
        if not isinstance(dense_score, (int, float)) or isinstance(dense_score, bool):
            raise ValueError(f"Non-numeric BGE dense score for {example.question_id}")
        if not math.isfinite(float(dense_score)):
            raise ValueError(f"Non-finite BGE dense score for {example.question_id}")
        dense_ranks.append(dense_rank)
    if len(dense_ranks) != len(set(dense_ranks)):
        raise ValueError(f"Duplicate BGE dense ranks for {example.question_id}")


def _validate_bge_usage_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    example: QAExample,
    dataset: str,
    selection_name: str,
    retriever: BGERerankRetriever,
) -> None:
    expected = (
        []
        if not example.documents
        else [
            ("embedding", retriever.embedding_model, "batch_size", len(example.documents) + 1),
            (
                "reranking",
                retriever.reranker_model,
                "document_count",
                min(len(example.documents), retriever.embedding_top_k),
            ),
        ]
    )
    if len(rows) != len(expected):
        raise ValueError(
            f"BGE usage row count mismatch for {example.question_id}: "
            f"{len(rows)} != {len(expected)}"
        )
    for row, (stage, model_id, size_field, expected_size) in zip(rows, expected, strict=True):
        if row.get("question_id") != example.question_id:
            raise ValueError(f"BGE usage question-ID mismatch for {example.question_id}")
        if row.get("dataset") != dataset or row.get("retriever") != retriever.name:
            raise ValueError(f"BGE usage context mismatch for {example.question_id}")
        if row.get("selection") != selection_name:
            raise ValueError(f"BGE usage selection mismatch for {example.question_id}")
        if row.get("method") != retriever.name or row.get("stage") != stage:
            raise ValueError(f"BGE usage stage mismatch for {example.question_id}")
        if row.get("model_id") != model_id:
            raise ValueError(f"BGE usage model mismatch for {example.question_id}/{stage}")
        requests = row.get("requests")
        if (
            isinstance(requests, bool)
            or not isinstance(requests, int)
            or requests < 1
            or row.get("calls") != requests
        ):
            raise ValueError(f"BGE usage request count mismatch for {example.question_id}/{stage}")
        if row.get("completions") != 0 or row.get("output_tokens") != 0:
            raise ValueError(
                f"BGE non-generation counts must be zero for {example.question_id}/{stage}"
            )
        if row.get("replicate_id") != "deterministic":
            raise ValueError(f"BGE usage replicate mismatch for {example.question_id}/{stage}")
        input_tokens = row.get("input_tokens")
        if input_tokens is not None and (
            not isinstance(input_tokens, int) or isinstance(input_tokens, bool) or input_tokens < 0
        ):
            raise ValueError(f"Invalid BGE input-token count for {example.question_id}/{stage}")
        latency = row.get("latency_seconds")
        if not isinstance(latency, (int, float)) or isinstance(latency, bool):
            raise ValueError(f"Missing BGE latency for {example.question_id}/{stage}")
        if not math.isfinite(float(latency)) or float(latency) < 0:
            raise ValueError(f"Invalid BGE latency for {example.question_id}/{stage}")
        metadata = row.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ValueError(f"Missing BGE usage metadata for {example.question_id}/{stage}")
        transport = metadata.get("transport")
        if not isinstance(transport, Mapping):
            raise ValueError(f"Missing BGE transport metadata for {example.question_id}/{stage}")
        attempts = transport.get("attempts", 1)
        if attempts != requests:
            raise ValueError(f"BGE transport-attempt mismatch for {example.question_id}/{stage}")
        if (
            metadata.get("dataset") != dataset
            or metadata.get("retriever") != retriever.name
            or metadata.get("selection") != selection_name
            or metadata.get("replicate_id") != "deterministic"
            or metadata.get("operation_kind") != stage
            or _exact_int(metadata.get(size_field)) != expected_size
        ):
            raise ValueError(f"BGE usage metadata mismatch for {example.question_id}/{stage}")


def _contextualize_bge_usage(
    records: Sequence[UsageRecord],
    *,
    example: QAExample,
    dataset: str,
    selection_name: str,
    retriever: BGERerankRetriever,
) -> list[dict[str, object]]:
    with_question_id = []
    for record in records:
        if record.question_id not in {"", example.question_id}:
            raise ValueError(
                f"Gateway usage leaked across questions: {record.question_id} != "
                f"{example.question_id}"
            )
        with_question_id.append(replace(record, question_id=example.question_id))
    rows = contextualize_usage(
        with_question_id,
        dataset=dataset,
        retriever=retriever.name,
        extra_metadata={"selection": selection_name},
    )
    for row in rows:
        row["selection"] = selection_name
        # Embedding and reranking issue physical requests but generate no completions/tokens.
        row["completions"] = 0
        row["output_tokens"] = 0
        metadata = row["metadata"]
        if not isinstance(metadata, dict):
            raise TypeError("contextualize_usage must return object-valued metadata")
        metadata["operation_kind"] = str(row["stage"])
        metadata["output_tokens_semantics"] = "non_generative_zero"
    _validate_bge_usage_rows(
        rows,
        example=example,
        dataset=dataset,
        selection_name=selection_name,
        retriever=retriever,
    )
    return rows


def _validate_checkpoint_namespace(
    store: QuestionArtifactStore,
    *,
    question_ids: Sequence[str],
    resume: bool,
) -> None:
    files = sorted(store.items_root.glob("*.json")) if store.items_root.exists() else []
    if files and not resume:
        raise ValueError(
            "BGE checkpoints already exist; pass --resume-checkpoints to validate and reuse "
            f"them: {store.root}"
        )
    if not files:
        return
    expected_ids = set(question_ids)
    expected_names = [f"{stable_hash(question_id)[:24]}.json" for question_id in question_ids]
    if len(expected_names) != len(set(expected_names)):
        raise ValueError("BGE checkpoint filename hash collision in selected question IDs")
    observed_ids: set[str] = set()
    for path in files:
        raw = read_json(path)
        if not isinstance(raw, Mapping):
            raise ValueError(f"Malformed BGE checkpoint envelope at {path}")
        question_id = raw.get("question_id")
        if not isinstance(question_id, str) or question_id not in expected_ids:
            raise ValueError(f"Unexpected BGE checkpoint question ID at {path}")
        expected_name = f"{stable_hash(question_id)[:24]}.json"
        if path.name != expected_name or question_id in observed_ids:
            raise ValueError(f"Misnamed or duplicate BGE checkpoint at {path}")
        if (
            raw.get("stage") != store.stage
            or raw.get("config_hash") != store.config_hash
            or raw.get("complete") is not True
        ):
            raise ValueError(f"Incompatible or incomplete BGE checkpoint at {path}")
        observed_ids.add(question_id)


def _checkpoint_payload(
    store: QuestionArtifactStore,
    *,
    example: QAExample,
    expected_identity: Mapping[str, Any],
    dataset: str,
    selection_name: str,
    retriever: BGERerankRetriever,
) -> tuple[list[RetrievalHit], list[dict[str, Any]]]:
    payload = store.get(example.question_id)
    if not isinstance(payload, Mapping) or payload.get("identity") != dict(expected_identity):
        raise ValueError(f"BGE checkpoint identity mismatch for {example.question_id}")
    raw_hits = payload.get("hits")
    raw_usage = payload.get("usage")
    if not isinstance(raw_hits, list) or not all(isinstance(row, Mapping) for row in raw_hits):
        raise ValueError(f"Malformed BGE hits checkpoint for {example.question_id}")
    if not isinstance(raw_usage, list) or not all(isinstance(row, Mapping) for row in raw_usage):
        raise ValueError(f"Malformed BGE usage checkpoint for {example.question_id}")
    hits = [RetrievalHit(**dict(row)) for row in raw_hits]
    usage = [dict(row) for row in raw_usage]
    _validate_bge_hits(example, hits, retriever)
    _validate_bge_usage_rows(
        usage,
        example=example,
        dataset=dataset,
        selection_name=selection_name,
        retriever=retriever,
    )
    return hits, usage


def _assert_manifest_contract(
    manifest: ArtifactManifest,
    *,
    stage: str,
    config: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    question_ids: Sequence[str],
) -> None:
    if manifest.stage != stage:
        raise ValueError(f"Artifact stage mismatch: {manifest.stage} != {stage}")
    if manifest.config_hash != stable_hash(config):
        raise ValueError(f"Artifact configuration mismatch for {stage}")
    if manifest.input_hashes != dict(input_hashes):
        raise ValueError(f"Artifact input-hash mismatch for {stage}")
    metadata = manifest.metadata or {}
    if metadata.get("question_count") != len(question_ids):
        raise ValueError(f"Artifact question-count mismatch for {stage}")
    if metadata.get("question_ids_hash") != stable_hash(list(question_ids)):
        raise ValueError(f"Artifact question-ID hash mismatch for {stage}")


def _load_completed_bge_artifacts(
    *,
    output_path: Path,
    usage_path: Path,
    examples: Sequence[QAExample],
    retriever: BGERerankRetriever,
    stage_config: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    dataset: str,
    selection_name: str,
    resume_checkpoints: bool,
) -> tuple[int, str] | None:
    retrieval_manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    usage_manifest_path = usage_path.with_suffix(usage_path.suffix + ".manifest.json")
    retrieval_pair = (output_path.exists(), retrieval_manifest_path.exists())
    usage_pair = (usage_path.exists(), usage_manifest_path.exists())
    if not any(retrieval_pair) and not any(usage_pair):
        return None
    if any(retrieval_pair) and not all(retrieval_pair):
        raise ValueError(f"Unverifiable partial BGE retrieval artifact exists near {output_path}")
    if any(usage_pair) and not all(usage_pair):
        raise ValueError(f"Unverifiable partial BGE usage artifact exists near {usage_path}")
    if not all(retrieval_pair):
        raise ValueError(f"BGE usage exists without its retrieval artifact: {usage_path}")

    retrieval_manifest = validate_artifact(output_path, expected_config=stage_config)
    _assert_manifest_contract(
        retrieval_manifest,
        stage="retrieval_bge_rerank",
        config=stage_config,
        input_hashes=input_hashes,
        question_ids=[example.question_id for example in examples],
    )
    hits_by_question = {example.question_id: [] for example in examples}
    observed_hit_count = 0
    for row in iter_jsonl(output_path):
        hit = RetrievalHit(**row)
        if hit.question_id not in hits_by_question:
            raise ValueError(f"Unexpected question ID in completed BGE cache: {hit.question_id}")
        hits_by_question[hit.question_id].append(hit)
        observed_hit_count += 1
    for example in examples:
        _validate_bge_hits(example, hits_by_question[example.question_id], retriever)
    retrieval_metadata = retrieval_manifest.metadata or {}
    if (
        retrieval_manifest.record_count != observed_hit_count
        or retrieval_metadata.get("hit_count") != observed_hit_count
        or retrieval_metadata.get("retriever") != retriever.name
        or retrieval_metadata.get("selection") != selection_name
        or retrieval_metadata.get("checkpointed") is not True
        or retrieval_metadata.get("usage_artifact") != str(usage_path.resolve())
    ):
        raise ValueError(f"Completed BGE retrieval manifest metadata mismatch: {output_path}")

    if not any(usage_pair):
        if not resume_checkpoints:
            raise ValueError(
                "A validated retrieval artifact exists without its usage ledger; pass "
                f"--resume-checkpoints to finalize from exact checkpoints: {output_path}"
            )
        return None

    usage_input_hashes = {
        **dict(input_hashes),
        "retrieval": file_sha256(output_path),
    }
    usage_manifest = validate_artifact(usage_path, expected_config=stage_config)
    _assert_manifest_contract(
        usage_manifest,
        stage="retrieval_bge_rerank_usage",
        config=stage_config,
        input_hashes=usage_input_hashes,
        question_ids=[example.question_id for example in examples],
    )
    usage_by_question = {example.question_id: [] for example in examples}
    observed_usage_count = 0
    for row in iter_jsonl(usage_path):
        question_id = str(row.get("question_id", ""))
        if question_id not in usage_by_question:
            raise ValueError(f"Unexpected question ID in completed BGE usage: {question_id}")
        usage_by_question[question_id].append(row)
        observed_usage_count += 1
    for example in examples:
        _validate_bge_usage_rows(
            usage_by_question[example.question_id],
            example=example,
            dataset=dataset,
            selection_name=selection_name,
            retriever=retriever,
        )
    usage_metadata = usage_manifest.metadata or {}
    if (
        usage_manifest.record_count != observed_usage_count
        or usage_metadata.get("request_count") != observed_usage_count
        or usage_metadata.get("request_stages") != ["embedding", "reranking"]
        or usage_metadata.get("flat_question_level_ledger") is not True
        or usage_metadata.get("checkpointed") is not True
    ):
        raise ValueError(f"Completed BGE usage manifest metadata mismatch: {usage_path}")
    return retrieval_manifest.record_count, retrieval_manifest.output_sha256


def _build_bge_cache(
    *,
    examples: Sequence[QAExample],
    retriever: BGERerankRetriever,
    collector: UsageCollector,
    output_path: Path,
    checkpoint_dir: Path,
    stage_config: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    dataset: str,
    selection_name: str,
    resume_checkpoints: bool,
    limit: int | None,
    source_paths: Mapping[str, Path],
    workers: int = 1,
    question_retriever_factory: (
        Callable[[], tuple[BGERerankRetriever, UsageCollector]] | None
    ) = None,
) -> dict[str, Any]:
    workers = positive_worker_count(workers)
    if workers > 1 and question_retriever_factory is None:
        raise ValueError(
            "Concurrent BGE retrieval requires a question-local retriever/collector factory"
        )
    question_ids = [example.question_id for example in examples]
    if not question_ids or len(question_ids) != len(set(question_ids)):
        raise ValueError("BGE retrieval requires non-empty, unique question IDs")
    if any(example.dataset != dataset for example in examples):
        raise ValueError("BGE examples do not match the requested dataset")
    if limit is not None and limit <= 0:
        raise ValueError("BGE --limit must be positive")
    if set(source_paths) != set(input_hashes):
        raise ValueError("BGE source paths and input-hash labels must match exactly")
    initial_observed_hashes = {name: file_sha256(path) for name, path in source_paths.items()}
    if initial_observed_hashes != dict(input_hashes):
        raise ValueError("BGE source hashes do not match the requested input hashes")
    usage_path = output_path.with_name(f"{output_path.stem}.usage.jsonl")
    completed = _load_completed_bge_artifacts(
        output_path=output_path,
        usage_path=usage_path,
        examples=examples,
        retriever=retriever,
        stage_config=stage_config,
        input_hashes=input_hashes,
        dataset=dataset,
        selection_name=selection_name,
        resume_checkpoints=resume_checkpoints,
    )
    if completed is not None:
        if not resume_checkpoints:
            raise ValueError(
                "Completed BGE artifacts already exist; pass --resume-checkpoints to validate "
                f"and reuse them: {output_path}"
            )
        hit_count, output_sha256 = completed
        return {
            "dataset": dataset,
            "selection": selection_name,
            "retriever": retriever.name,
            "complete": True,
            "reused_completed_artifact": True,
            "processed_this_invocation": 0,
            "workers": workers,
            "question_count": len(examples),
            "hit_count": hit_count,
            "output_path": str(output_path.resolve()),
            "usage_path": str(usage_path.resolve()),
            "output_sha256": output_sha256,
        }

    checkpoint_config = {
        "checkpoint_schema_version": 1,
        "stage_config": dict(stage_config),
        "input_hashes": dict(input_hashes),
        "question_ids_hash": stable_hash(question_ids),
    }
    store = QuestionArtifactStore(
        checkpoint_dir,
        stage="retrieval_bge_rerank_checkpoint",
        config=checkpoint_config,
    )
    _validate_checkpoint_namespace(
        store,
        question_ids=question_ids,
        resume=resume_checkpoints,
    )

    existing_ids: set[str] = set()
    for example in examples:
        identity = _checkpoint_identity(
            example,
            dataset=dataset,
            selection_name=selection_name,
            stage_config=stage_config,
            input_hashes=input_hashes,
        )
        if store.contains(example.question_id):
            _checkpoint_payload(
                store,
                example=example,
                expected_identity=identity,
                dataset=dataset,
                selection_name=selection_name,
                retriever=retriever,
            )
            existing_ids.add(example.question_id)

    pending_examples = [example for example in examples if example.question_id not in existing_ids]
    if limit is not None:
        pending_examples = pending_examples[:limit]

    def process_one(
        example: QAExample,
    ) -> tuple[str, dict[str, Any]]:
        if question_retriever_factory is None:
            question_retriever = retriever
            question_collector = collector
        else:
            question_retriever, question_collector = question_retriever_factory()
            expected_retriever_context = (
                retriever.name,
                retriever.embedding_model,
                retriever.reranker_model,
                retriever.embedding_top_k,
                retriever.top_k,
            )
            observed_retriever_context = (
                question_retriever.name,
                question_retriever.embedding_model,
                question_retriever.reranker_model,
                question_retriever.embedding_top_k,
                question_retriever.top_k,
            )
            if observed_retriever_context != expected_retriever_context:
                raise ValueError(
                    "Question-local BGE retriever differs from the frozen stage retriever"
                )
        identity = _checkpoint_identity(
            example,
            dataset=dataset,
            selection_name=selection_name,
            stage_config=stage_config,
            input_hashes=input_hashes,
        )
        if question_collector.drain():
            raise ValueError("BGE usage collector was not empty at a question boundary")
        hits = question_retriever.retrieve(example)
        _validate_bge_hits(example, hits, question_retriever)
        usage = _contextualize_bge_usage(
            question_collector.drain(),
            example=example,
            dataset=dataset,
            selection_name=selection_name,
            retriever=question_retriever,
        )
        return (
            example.question_id,
            {
                "identity": identity,
                "hits": [asdict(hit) for hit in hits],
                "usage": usage,
            },
        )

    processed = 0
    for question_id, payload in ordered_parallel_map(
        process_one,
        pending_examples,
        workers=workers,
        thread_name_prefix="gcro-bge-retrieval",
    ):
        store.put(
            question_id,
            payload,
        )
        processed += 1

    missing = [question_id for question_id in question_ids if not store.contains(question_id)]
    summary: dict[str, Any] = {
        "dataset": dataset,
        "selection": selection_name,
        "retriever": retriever.name,
        "complete": not missing,
        "processed_this_invocation": processed,
        "workers": workers,
        "reused_checkpoints": len(existing_ids),
        "completed": len(question_ids) - len(missing),
        "question_count": len(question_ids),
        "first_missing": missing[:5],
        "checkpoint_dir": str(checkpoint_dir.resolve()),
    }
    observed_hashes = {name: file_sha256(path) for name, path in source_paths.items()}
    if observed_hashes != dict(input_hashes):
        raise ValueError(
            "BGE source artifacts changed during retrieval; checkpoints remain isolated and "
            "canonical outputs were not published"
        )
    if missing:
        return summary

    all_hits: list[RetrievalHit] = []
    all_usage: list[dict[str, Any]] = []
    for example in examples:
        identity = _checkpoint_identity(
            example,
            dataset=dataset,
            selection_name=selection_name,
            stage_config=stage_config,
            input_hashes=input_hashes,
        )
        hits, usage = _checkpoint_payload(
            store,
            example=example,
            expected_identity=identity,
            dataset=dataset,
            selection_name=selection_name,
            retriever=retriever,
        )
        all_hits.extend(hits)
        all_usage.extend(usage)

    retrieval_manifest = write_retrieval_cache(
        examples,
        all_hits,
        output_path,
        retriever_name=retriever.name,
        config=dict(stage_config),
        input_hashes=dict(input_hashes),
        selection_name=selection_name,
        extra_metadata={
            "checkpointed": True,
            "usage_artifact": str(usage_path.resolve()),
            **question_parallelism_metadata(workers),
        },
    )
    _assert_manifest_contract(
        retrieval_manifest,
        stage="retrieval_bge_rerank",
        config=stage_config,
        input_hashes=input_hashes,
        question_ids=question_ids,
    )
    usage_input_hashes = {
        **dict(input_hashes),
        "retrieval": file_sha256(output_path),
    }
    usage_manifest = write_artifact(
        usage_path,
        all_usage,
        stage="retrieval_bge_rerank_usage",
        config=dict(stage_config),
        input_hashes=usage_input_hashes,
        metadata={
            "question_count": len(question_ids),
            "question_ids_hash": stable_hash(question_ids),
            "request_count": len(all_usage),
            "request_stages": ["embedding", "reranking"],
            "flat_question_level_ledger": True,
            "checkpointed": True,
            **question_parallelism_metadata(workers),
        },
    )
    _assert_manifest_contract(
        usage_manifest,
        stage="retrieval_bge_rerank_usage",
        config=stage_config,
        input_hashes=usage_input_hashes,
        question_ids=question_ids,
    )
    summary |= {
        "hit_count": retrieval_manifest.record_count,
        "request_count": usage_manifest.record_count,
        "output_path": str(output_path.resolve()),
        "usage_path": str(usage_path.resolve()),
        "output_sha256": retrieval_manifest.output_sha256,
    }
    return summary


def build_one_cache(
    *,
    config: ExperimentConfig,
    data_root: Path,
    output_root: Path,
    dataset: str,
    selection_name: str,
    retriever_name: str,
    gateway: ModelGateway | None = None,
    checkpoint_root: Path | None = None,
    resume_checkpoints: bool = False,
    limit: int | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    workers = positive_worker_count(workers)
    ids_path = selection_path(data_root, dataset, selection_name)
    selection = load_id_selection(ids_path)
    if selection.dataset != dataset or selection.name != selection_name:
        raise ValueError(f"Selection identity mismatch at {ids_path}")
    prepared_path = data_root / dataset / "prepared" / f"{selection.root_split}.jsonl"
    validate_artifact(prepared_path)
    examples = load_prepared_examples(prepared_path, selection.question_ids)
    if [example.question_id for example in examples] != selection.question_ids:
        raise ValueError(f"Prepared example order does not match selection at {ids_path}")
    if any(example.dataset != dataset for example in examples):
        raise ValueError(f"Prepared examples do not all belong to {dataset}")
    if any(example.split != selection.root_split for example in examples):
        raise ValueError(f"Prepared examples do not all belong to {selection.root_split}")

    input_hashes = {
        "prepared_examples": file_sha256(prepared_path),
        "id_selection": file_sha256(ids_path),
    }
    output_path = output_root / retriever_name / dataset / f"{selection_name}.jsonl"

    if retriever_name == "bm25":
        retriever, retriever_config = _make_retriever(config, retriever_name, None)
        stage_config = _stage_config(
            config,
            dataset=dataset,
            selection_name=selection_name,
            retriever_config=retriever_config,
        )
        manifest = build_retrieval_cache(
            examples,
            retriever,
            output_path,
            config=stage_config,
            input_hashes=input_hashes,
            selection_name=selection_name,
        )
        _assert_manifest_contract(
            manifest,
            stage="retrieval_bm25",
            config=stage_config,
            input_hashes=input_hashes,
            question_ids=selection.question_ids,
        )
        return {
            "dataset": dataset,
            "selection": selection_name,
            "retriever": retriever_name,
            "complete": True,
            "question_count": len(examples),
            "hit_count": manifest.record_count,
            "output_path": str(output_path.resolve()),
            "output_sha256": manifest.output_sha256,
        }

    if workers > 1 and gateway is not None:
        raise ValueError("Concurrent BGE retrieval cannot share an injected gateway; use workers=1")
    collector = UsageCollector()
    metered_gateway = MeteredGateway(
        gateway if gateway is not None else UserModelAdapter(),
        collector,
    )
    retriever, retriever_config = _make_retriever(
        config,
        retriever_name,
        metered_gateway,
    )
    if not isinstance(retriever, BGERerankRetriever):
        raise TypeError("Expected BGERerankRetriever for model-backed retrieval")
    stage_config = _stage_config(
        config,
        dataset=dataset,
        selection_name=selection_name,
        retriever_config=retriever_config,
    )
    checkpoints = (
        (checkpoint_root if checkpoint_root is not None else output_root / "_checkpoints")
        / retriever_name
        / dataset
        / selection_name
    )

    def make_question_retriever() -> tuple[BGERerankRetriever, UsageCollector]:
        question_collector = UsageCollector()
        question_gateway = MeteredGateway(UserModelAdapter(), question_collector)
        question_retriever, _ = _make_retriever(
            config,
            retriever_name,
            question_gateway,
        )
        if not isinstance(question_retriever, BGERerankRetriever):
            raise TypeError("Expected BGERerankRetriever for model-backed retrieval")
        return question_retriever, question_collector

    return _build_bge_cache(
        examples=examples,
        retriever=retriever,
        collector=collector,
        output_path=output_path,
        checkpoint_dir=checkpoints,
        stage_config=stage_config,
        input_hashes=input_hashes,
        dataset=dataset,
        selection_name=selection_name,
        resume_checkpoints=resume_checkpoints,
        limit=limit,
        source_paths={"prepared_examples": prepared_path, "id_selection": ids_path},
        workers=workers,
        question_retriever_factory=(make_question_retriever if workers > 1 else None),
    )


def main() -> None:
    args = _arguments()
    config = ExperimentConfig.from_files(args.config)
    data_root = (
        (
            args.data_root
            if args.data_root is not None
            else Path(config.require("paths.artifact_root")) / "data"
        )
        .expanduser()
        .resolve()
    )
    output_root = (
        (
            args.output_root
            if args.output_root is not None
            else Path(config.require("paths.artifact_root")) / "retrieval"
        )
        .expanduser()
        .resolve()
    )
    configured = config.require("datasets")
    datasets = args.datasets or list(configured)
    unknown = sorted(set(datasets) - set(configured))
    if unknown:
        raise ValueError(f"Unknown configured datasets: {unknown}")
    retrievers = args.retrievers or ["bm25"]
    if (args.limit is not None or args.resume_checkpoints or args.checkpoint_dir is not None) and (
        "bge_rerank" not in retrievers
    ):
        raise ValueError(
            "--limit, --checkpoint-dir, and --resume-checkpoints apply only when "
            "--retriever bge_rerank is requested"
        )
    if args.workers != 1 and "bge_rerank" not in retrievers:
        raise ValueError("--workers greater than one applies only to BGE retrieval")

    summaries = [
        build_one_cache(
            config=config,
            data_root=data_root,
            output_root=output_root,
            dataset=dataset,
            selection_name=args.selection,
            retriever_name=retriever,
            checkpoint_root=(
                None if args.checkpoint_dir is None else args.checkpoint_dir.expanduser().resolve()
            ),
            resume_checkpoints=args.resume_checkpoints,
            limit=args.limit,
            workers=args.workers,
        )
        for retriever in retrievers
        for dataset in datasets
    ]
    print(json.dumps(summaries, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
