"""Gold-free GCROExecutor backed by the repository's frozen stage artifacts."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Mapping

from ..config import ExperimentConfig
from ..experiments.core import (
    load_candidates,
    load_graph_stage_records,
    load_regeneration_candidates,
    load_retrieval_hits,
    load_scorer_weights,
    make_gcro_pipeline,
)
from ..io import file_sha256, stable_hash, validate_artifact
from ..models.user_adapter import UserModelAdapter
from ..routing.policy import route_constraint_policy
from ..types import Document, QAExample
from .contracts import BaselineCandidate, BaselineUsage
from .delegated import GCROExecutionOutput, GCROExecutionRequest
from .errors import BaselineConfigurationError, BaselineProtocolError, MethodIntegrityError


def _required_path(
    config: Mapping[str, Any], name: str, *, artifact: bool = True
) -> Path:
    value = config.get(name)
    if not isinstance(value, str) or not value.strip():
        raise BaselineConfigurationError(f"Artifact executor config requires path {name!r}")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise BaselineConfigurationError(f"Configured path does not exist: {path}")
    if artifact:
        validate_artifact(path)
    return path


class ArtifactBackedGCROExecutor:
    """Replay filtering/scoring/aggregation without reading any gold annotation.

    Candidate, graph, retrieval, regeneration, and tune-weight artifacts are
    loaded once.  At execution time the public ``BaselineInput`` is compared
    byte-for-byte with the cached evidence before a question-only policy route
    is reconstructed.  Gold answers/types/supporting facts are never loaded.
    """

    def __init__(self, config_path: str | Path) -> None:
        self.executor_config_path = Path(config_path).expanduser().resolve()
        with self.executor_config_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, Mapping):
            raise BaselineConfigurationError("Artifact executor config must be a JSON object")
        experiment_config_path = _required_path(raw, "experiment_config", artifact=False)
        override_value = raw.get("config_override")
        override_path = (
            None
            if override_value in (None, "")
            else Path(str(override_value)).expanduser().resolve()
        )
        if override_path is not None and not override_path.is_file():
            raise BaselineConfigurationError(f"Missing config override: {override_path}")
        self.config = ExperimentConfig.from_files(
            *(
                [experiment_config_path, override_path]
                if override_path is not None
                else [experiment_config_path]
            )
        )
        self.retrieval_path = _required_path(raw, "retrieval")
        self.graph_path = _required_path(raw, "graphs")
        self.candidate_path = _required_path(raw, "candidates")
        self.regeneration_path = _required_path(raw, "regeneration_candidates")
        self.weights_path = Path(str(raw.get("weights", ""))).expanduser().resolve()
        if not self.weights_path.is_file():
            raise BaselineConfigurationError(f"Missing tuned weights: {self.weights_path}")
        self.model_id = str(raw.get("model_id", "")).strip()
        if not self.model_id:
            raise BaselineConfigurationError("Artifact executor config requires model_id")
        self.dataset = str(raw.get("dataset", "")).strip()
        self.split = str(raw.get("split", "test")).strip()
        self.retriever = str(raw.get("retriever", "")).strip()
        if not self.dataset or not self.retriever or self.split not in {"tune", "test", "gate_dev"}:
            raise BaselineConfigurationError(
                "Artifact executor requires dataset, retriever, and split=tune|test|gate_dev"
            )

        self.hits = load_retrieval_hits(self.retrieval_path)
        self.graphs = load_graph_stage_records(self.graph_path)
        self.candidates = load_candidates(self.candidate_path)
        self.regeneration = load_regeneration_candidates(self.regeneration_path)
        ids = set(self.hits)
        for label, observed in {
            "graphs": set(self.graphs),
            "candidates": set(self.candidates),
            "regeneration": set(self.regeneration),
        }.items():
            if observed != ids:
                raise BaselineConfigurationError(
                    f"Artifact executor {label} IDs differ from retrieval IDs"
                )
        weights = load_scorer_weights(self.weights_path, require_test_free=True)
        self.pipeline = make_gcro_pipeline(
            UserModelAdapter(),
            self.config,
            self.model_id,
            weights,
        )
        self.input_hashes = {
            "executor_config": file_sha256(self.executor_config_path),
            "experiment_config": file_sha256(experiment_config_path),
            "retrieval": file_sha256(self.retrieval_path),
            "graphs": file_sha256(self.graph_path),
            "candidates": file_sha256(self.candidate_path),
            "regeneration_candidates": file_sha256(self.regeneration_path),
            "weights": file_sha256(self.weights_path),
        }
        if override_path is not None:
            self.input_hashes["config_override"] = file_sha256(override_path)

    def _safe_example(self, request: GCROExecutionRequest) -> QAExample:
        item = request.item
        if item.dataset != self.dataset:
            raise BaselineProtocolError(
                f"Executor dataset mismatch: {item.dataset} != {self.dataset}"
            )
        if item.retriever != self.retriever:
            raise BaselineProtocolError(
                f"Executor retriever mismatch: {item.retriever} != {self.retriever}"
            )
        if item.question_id not in self.hits:
            raise BaselineProtocolError(
                f"Question is absent from executor artifacts: {item.question_id}"
            )
        cached_hits = self.hits[item.question_id]
        graph_record = self.graphs[item.question_id]
        cached_question_hash = graph_record.analysis.metadata.get("question_sha256")
        if cached_question_hash != stable_hash(item.question):
            raise BaselineProtocolError(
                f"Question text differs from the frozen graph artifact for {item.question_id}"
            )
        cached_signature = [
            (hit.document_id, hit.title, hit.text, hit.rank) for hit in cached_hits
        ]
        request_signature = [
            (document.document_id, document.title, document.text, document.rank)
            for document in item.evidence_documents
        ]
        if request_signature != cached_signature:
            raise BaselineProtocolError(
                f"Public evidence differs from the frozen cache for {item.question_id}"
            )
        documents = [
            Document(
                document_id=document.document_id,
                title=document.title,
                text=document.text,
            )
            for document in item.pool_documents
        ]
        return QAExample(
            question_id=item.question_id,
            dataset=self.dataset,
            split=self.split,  # type: ignore[arg-type]
            question=item.question,
            answers=[],
            documents=documents,
            gold_surface_type="unknown_not_loaded",
            gold_reasoning_type="analysis_not_loaded",
            pred_constraint_policy=route_constraint_policy(item.question),
            metadata={"gold_free_artifact_executor": True},
        )

    @staticmethod
    def _baseline_candidate(candidate: Any) -> BaselineCandidate:
        return BaselineCandidate(
            candidate_id=f"c{candidate.candidate_index}",
            answer=candidate.answer,
            normalized_answer=candidate.normalized_answer,
            raw_text=candidate.raw_text,
            strategy=candidate.strategy,
            candidate_index=candidate.candidate_index,
            generation_round=candidate.generation_round,
            metadata={
                **candidate.metadata,
                "reasoning": candidate.reasoning,
                "cited_document_ids": list(candidate.cited_document_ids),
                "supporting_entities": list(candidate.supporting_entities),
            },
        )

    def execute(self, request: GCROExecutionRequest) -> GCROExecutionOutput:
        item = request.item
        example = self._safe_example(request)
        graph_record = self.graphs[item.question_id]
        initial = self.candidates[item.question_id]
        started = time.perf_counter()
        if request.temperature != 0.0:
            raise MethodIntegrityError("Cached deterministic GCRO artifacts require temperature 0")
        if request.apply_hard_filtering:
            if not request.use_graph_conditioned_prompts or not request.use_graph_scoring:
                raise MethodIntegrityError("Full GCRO requires graph prompts and graph scoring")
            result = self.pipeline.run_question(
                example,
                self.hits[item.question_id],
                graph_record.graph,
                graph_record.analysis,
                graph_record.query_graph,
                candidates=initial,
                regeneration_candidates=self.regeneration[item.question_id],
            )
            prediction = result.prediction
            all_candidates = [
                *result.initial_candidates,
                *result.constraint_run.regeneration_candidates,
            ]
            fallback_used = result.constraint_run.fallback_used
            regeneration_used = result.constraint_run.regeneration_used
            selection_wall_clock_component = "constraint_scoring_aggregation_component"
        else:
            if not request.use_graph_conditioned_prompts or not request.use_graph_scoring:
                raise MethodIntegrityError(
                    "Artifact executor supports only graph_score_no_filter or full GCRO"
                )
            prediction = self.pipeline.score_without_hard_filter(
                example,
                self.hits[item.question_id],
                graph_record.graph,
                graph_record.analysis,
                graph_record.query_graph,
                initial,
                method="graph_score_no_filter",
            )
            all_candidates = list(initial)
            fallback_used = False
            regeneration_used = False
            selection_wall_clock_component = (
                "graph_scoring_aggregation_no_filter_component"
            )
        selection_wall_clock_seconds = time.perf_counter() - started
        candidates = tuple(self._baseline_candidate(candidate) for candidate in all_candidates)
        selected_ids = tuple(f"c{index}" for index in prediction.selected_candidate_indices)
        return GCROExecutionOutput(
            model_id=self.model_id,
            answer=prediction.answer,
            candidates=candidates,
            selected_candidate_ids=selected_ids,
            # All expensive calls occurred in the supplied cached stages. They
            # must be composed from their ledgers, not double-counted here.
            usage=BaselineUsage(
                requests=0,
                completions=0,
                input_tokens=0,
                output_tokens=0,
                latency_seconds=0.0,
            ),
            metadata={
                "artifact_backed": True,
                "artifact_input_hashes": self.input_hashes,
                "selection_wall_clock_component": selection_wall_clock_component,
                "selection_wall_clock_seconds": selection_wall_clock_seconds,
                "selection_wall_clock_measurement": "fresh_artifact_replay",
                "upstream_usage_must_be_composed": True,
                "fallback_used": fallback_used,
                "regeneration_used": regeneration_used,
                "gold_fields_loaded": False,
            },
        )


def artifact_executor_from_env() -> ArtifactBackedGCROExecutor:
    """Zero-argument factory accepted by ``run_baselines.py``."""

    config_path = os.environ.get("GCRO_EXECUTOR_CONFIG", "").strip()
    if not config_path:
        raise BaselineConfigurationError(
            "Set GCRO_EXECUTOR_CONFIG to an artifact-executor JSON file"
        )
    return ArtifactBackedGCROExecutor(config_path)
