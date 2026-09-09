"""Composable implementations of graph, candidate, scoring, and GCRO stages."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..candidates import CandidateGenerator
from ..config import ExperimentConfig
from ..constraints import ConstraintEngine, ConstraintPipeline
from ..io import iter_jsonl, read_json
from ..kg import DocumentGraphExtractor, GraphBuilder, QueryAnalyzer, QueryGraphBuilder
from ..models.base import ModelGateway
from ..pipeline import GCROPipeline
from ..prompting import STRATEGIES, PromptContext
from ..retrieval import validate_question_retrieval_hits
from ..scoring import AnswerAggregator, FeatureExtractor, MultiObjectiveScorer, ScorerWeights
from ..serde import (
    analysis_from_dict,
    candidate_from_dict,
    graph_from_dict,
    query_graph_from_dict,
    retrieval_hit_from_dict,
)
from ..types import (
    Candidate,
    Document,
    KnowledgeGraphRecord,
    QAExample,
    QueryAnalysisRecord,
    QueryGraphRecord,
    RetrievalHit,
)


@dataclass(slots=True)
class GraphStageRecord:
    question_id: str
    analysis: QueryAnalysisRecord
    graph: KnowledgeGraphRecord
    query_graph: QueryGraphRecord


def group_retrieval_hits(hits: Iterable[RetrievalHit]) -> dict[str, list[RetrievalHit]]:
    grouped: dict[str, list[RetrievalHit]] = {}
    for hit in hits:
        grouped.setdefault(hit.question_id, []).append(hit)
    for question_id, question_hits in grouped.items():
        question_hits.sort(key=lambda hit: hit.rank)
        ranks = [hit.rank for hit in question_hits]
        if ranks != list(range(1, len(ranks) + 1)):
            raise ValueError(f"Non-contiguous retrieval ranks for {question_id}: {ranks}")
    return grouped


def load_retrieval_hits(path: str | Path) -> dict[str, list[RetrievalHit]]:
    return group_retrieval_hits(retrieval_hit_from_dict(raw) for raw in iter_jsonl(path))


def graph_stage_record_from_dict(raw: dict[str, Any]) -> GraphStageRecord:
    record = GraphStageRecord(
        question_id=str(raw["question_id"]),
        analysis=analysis_from_dict(raw["analysis"]),
        graph=graph_from_dict(raw["graph"]),
        query_graph=query_graph_from_dict(raw["query_graph"]),
    )
    nested_question_ids = {
        record.analysis.question_id,
        record.graph.question_id,
        record.query_graph.question_id,
    }
    if nested_question_ids != {record.question_id}:
        raise ValueError(
            "Graph-stage record contains mixed question IDs: "
            f"root={record.question_id}, nested={sorted(nested_question_ids)}"
        )
    return record


def load_graph_stage_records(path: str | Path) -> dict[str, GraphStageRecord]:
    records = [graph_stage_record_from_dict(raw) for raw in iter_jsonl(path)]
    if len(records) != len({record.question_id for record in records}):
        raise ValueError(f"Duplicate graph-stage question IDs: {path}")
    return {record.question_id: record for record in records}


def _document_grammar(config: ExperimentConfig) -> str | None:
    metadata = config.get("kg.structured_output_grammar")
    if metadata is None:
        return None
    from ..kg.grammar import load_document_extraction_grammar

    path = Path(str(metadata)).expanduser()
    if not path.is_absolute():
        project_root = config.get("paths.project_root", Path(__file__).resolve().parents[3])
        path = Path(project_root) / path
    return load_document_extraction_grammar(
        path, max_triples=int(config.require("kg.max_triples_per_document"))
    )


def build_graph_stage_record(
    example: QAExample,
    hits: list[RetrievalHit],
    gateway: ModelGateway,
    config: ExperimentConfig,
) -> GraphStageRecord:
    kg_config = config.require("kg")
    query_config = config.require("query_graph")
    model_id = str(kg_config["extractor_model"])
    query_grammar_directory = kg_config.get("query_analysis_grammar_directory")
    if query_grammar_directory is not None:
        query_grammar_directory = Path(str(query_grammar_directory)).expanduser()
        if not query_grammar_directory.is_absolute():
            query_grammar_directory = Path(
                config.get("paths.project_root", Path(__file__).resolve().parents[3])
            ) / query_grammar_directory
    analyzer = QueryAnalyzer(
        gateway,
        model_id=model_id,
        max_output_tokens=int(kg_config["query_analysis_max_output_tokens"]),
        max_repairs=int(kg_config["max_repair_attempts"]),
        seed=int(config.require("seed")),
        grammar_directory=query_grammar_directory,
    )
    extractor = DocumentGraphExtractor(
        gateway,
        model_id=model_id,
        max_output_tokens=int(kg_config["max_output_tokens"]),
        max_triples=int(kg_config["max_triples_per_document"]),
        max_repairs=int(kg_config["max_repair_attempts"]),
        seed=int(config.require("seed")),
        response_grammar=_document_grammar(config),
    )
    analysis = analyzer.analyze(example.question_id, example.question)
    documents = [
        Document(
            document_id=hit.document_id,
            title=hit.title,
            text=hit.text,
            metadata={"retrieval_rank": hit.rank, "retrieval_score": hit.score},
        )
        for hit in hits
    ]
    extractions = [extractor.extract(example.question_id, document) for document in documents]
    graph = GraphBuilder().build(
        example.question_id,
        model_id,
        extractions,
        {document.document_id: document.text for document in documents},
    )
    graph.metadata.update(
        dataset=example.dataset,
        split=example.split,
        retriever=hits[0].retriever if hits else None,
        document_grammar_asset=config.get("kg.structured_output_grammar"),
        query_grammar_directory=config.get("kg.query_analysis_grammar_directory"),
    )
    query_graph = QueryGraphBuilder(
        bfs_hops=int(query_config["bfs_hops"]),
        maximum_path_length=int(query_config["maximum_path_length"]),
        maximum_paths=int(query_config["maximum_paths"]),
        seed_match_threshold=float(query_config["seed_match_threshold"]),
    ).build(graph, analysis)
    return GraphStageRecord(example.question_id, analysis, graph, query_graph)


def make_candidate_generator(
    gateway: ModelGateway,
    config: ExperimentConfig,
    model_id: str,
    *,
    temperature: float | None = None,
    seed: int | None = None,
    regeneration_include_paths: bool = True,
) -> CandidateGenerator:
    generation = config.require("generation")
    return CandidateGenerator(
        gateway,
        model_id=model_id,
        temperature=(
            float(generation["deterministic_temperature"])
            if temperature is None
            else float(temperature)
        ),
        max_output_tokens=int(generation["max_output_tokens"]),
        seed=int(config.require("seed") if seed is None else seed),
        max_json_repairs=int(generation["max_json_repair_attempts"]),
        regeneration_include_paths=regeneration_include_paths,
    )


def generate_graph_candidates(
    example: QAExample,
    hits: list[RetrievalHit],
    graph_record: GraphStageRecord,
    generator: CandidateGenerator,
    *,
    include_paths: bool = True,
) -> list[Candidate]:
    context = PromptContext(
        question_id=example.question_id,
        question=example.question,
        retrieval_hits=hits,
        graph=graph_record.graph,
        query_graph=graph_record.query_graph,
    )
    return generator.generate_five(
        context,
        include_graph=True,
        include_paths=include_paths,
        method="gcro" if include_paths else "gcro_no_path",
    )


def generate_no_graph_candidates(
    example: QAExample,
    hits: list[RetrievalHit],
    generator: CandidateGenerator,
) -> list[Candidate]:
    context = PromptContext(example.question_id, example.question, hits)
    return generator.generate_five(
        context, include_graph=False, method="multi_prompt_no_graph"
    )


def load_candidates(path: str | Path) -> dict[str, list[Candidate]]:
    grouped: dict[str, list[Candidate]] = {}
    for raw in iter_jsonl(path):
        candidate = candidate_from_dict(raw)
        grouped.setdefault(candidate.question_id, []).append(candidate)
    for question_id, candidates in grouped.items():
        candidates.sort(key=lambda candidate: candidate.candidate_index)
        indices = [candidate.candidate_index for candidate in candidates]
        if len(indices) != len(set(indices)):
            raise ValueError(f"Duplicate candidate indices for {question_id}")
        expected_indices = list(range(len(STRATEGIES)))
        if indices != expected_indices:
            raise ValueError(
                f"Expected five indexed candidates for {question_id}: "
                f"expected={expected_indices}, observed={indices}"
            )
        observed_strategies = [candidate.strategy for candidate in candidates]
        if observed_strategies != list(STRATEGIES):
            raise ValueError(
                f"Candidate strategies do not match the frozen index order for {question_id}: "
                f"expected={list(STRATEGIES)}, observed={observed_strategies}"
            )
    return grouped


def load_regeneration_candidates(path: str | Path) -> dict[str, list[Candidate]]:
    """Load one record per question from the restricted-regeneration prepass.

    Empty lists are meaningful: they prove that the initial hard-filter set was
    non-empty (or that the policy was soft-only), so no extra model call was
    made.  Keeping those rows also lets downstream stages enforce exact ID
    alignment rather than silently treating an absent row as "no regeneration".
    """

    output: dict[str, list[Candidate]] = {}
    for raw in iter_jsonl(path):
        question_id = str(raw.get("question_id", "")).strip()
        if not question_id:
            raise ValueError(f"Regeneration record lacks question_id: {path}")
        if question_id in output:
            raise ValueError(f"Duplicate regeneration record for {question_id}: {path}")
        candidate_rows = raw.get("regeneration_candidates", [])
        if not isinstance(candidate_rows, list):
            raise ValueError(
                f"regeneration_candidates must be a list for {question_id}: {path}"
            )
        candidates = [candidate_from_dict(value) for value in candidate_rows]
        if any(candidate.question_id != question_id for candidate in candidates):
            raise ValueError(
                f"Regeneration record contains mixed question IDs for {question_id}: {path}"
            )
        identities = [
            (candidate.generation_round, candidate.candidate_index)
            for candidate in candidates
        ]
        if len(identities) != len(set(identities)):
            raise ValueError(f"Duplicate regeneration candidate identity for {question_id}")
        if identities != sorted(identities):
            raise ValueError(
                f"Regeneration candidates are not in round/index order for {question_id}"
            )
        if any(
            round_number < 1 or candidate_index < len(STRATEGIES)
            for round_number, candidate_index in identities
        ):
            raise ValueError(
                f"Invalid restricted-regeneration identity for {question_id}: {identities}"
            )
        output[question_id] = candidates
    if not output:
        raise ValueError(f"Restricted-regeneration artifact is empty: {path}")
    return output


def load_scorer_weights(
    path: str | Path, *, require_test_free: bool = False
) -> ScorerWeights:
    raw = read_json(path)
    if not isinstance(raw, dict):
        raise ValueError(f"Scorer-weight artifact must be a JSON object: {path}")
    if require_test_free:
        sensitivity = raw.get("sensitivity")
        sensitivity_marker = (
            sensitivity.get("test_data_used")
            if isinstance(sensitivity, dict)
            else None
        )
        if raw.get("test_data_used") is not False and sensitivity_marker is not False:
            raise ValueError(
                f"Scorer weights are not explicitly marked test-free: {path}"
            )
    weights = raw.get("weights", raw)
    if not isinstance(weights, dict):
        raise ValueError(f"Scorer-weight payload is not an object: {path}")
    return ScorerWeights(
        rewards={str(key): float(value) for key, value in weights["rewards"].items()},
        penalties={str(key): float(value) for key, value in weights["penalties"].items()},
        tuning_scope=str(weights.get("tuning_scope", "global_pooled_tune")),
        source_artifact=str(Path(path).resolve()),
    )


def make_gcro_pipeline(
    gateway: ModelGateway,
    config: ExperimentConfig,
    model_id: str,
    weights: ScorerWeights,
    *,
    regeneration_include_paths: bool = True,
    require_nonzero_weights: bool | None = None,
) -> GCROPipeline:
    constraint_config = config.require("constraints")
    entity_config = constraint_config["entity_path"]
    comparison_config = constraint_config["comparison"]
    fallback = constraint_config["fallback"]
    aggregation = config.require("scoring.aggregation")
    engine = ConstraintEngine(
        maximum_path_length=int(entity_config["maximum_path_length"]),
        entity_match_threshold=float(entity_config["answer_entity_match_threshold"]),
        fail_closed_comparison=bool(comparison_config["fail_closed_when_inconclusive"]),
    )
    return GCROPipeline(
        make_candidate_generator(
            gateway,
            config,
            model_id,
            regeneration_include_paths=regeneration_include_paths,
        ),
        ConstraintPipeline(
            engine,
            maximum_regeneration_rounds=int(fallback["maximum_regeneration_rounds"]),
            candidates_per_round=int(fallback["candidates_per_round"]),
        ),
        FeatureExtractor(
            entity_match_threshold=float(entity_config["answer_entity_match_threshold"]),
            maximum_path_length=int(entity_config["maximum_path_length"]),
        ),
        MultiObjectiveScorer(
            weights,
            require_nonzero=(
                bool(config.require("scoring.require_tuned_weights"))
                if require_nonzero_weights is None
                else require_nonzero_weights
            ),
        ),
        AnswerAggregator(str(aggregation["rule"]), list(aggregation["tie_breakers"])),
    )


def ensure_question_alignment(
    examples: list[QAExample],
    hits: dict[str, list[RetrievalHit]],
    graph_records: dict[str, GraphStageRecord] | None = None,
    candidates: dict[str, list[Candidate]] | None = None,
    *,
    expected_retriever: str | None = None,
) -> None:
    expected = {example.question_id for example in examples}
    components = {"retrieval": set(hits)}
    if graph_records is not None:
        components["graph"] = set(graph_records)
    if candidates is not None:
        components["candidates"] = set(candidates)
    for name, observed in components.items():
        if observed != expected:
            raise ValueError(
                f"Question alignment mismatch for {name}: "
                f"missing={sorted(expected - observed)[:5]}, "
                f"extra={sorted(observed - expected)[:5]}"
            )
    if expected_retriever is not None:
        for example in examples:
            validate_question_retrieval_hits(
                example,
                hits[example.question_id],
                retriever_name=expected_retriever,
            )
