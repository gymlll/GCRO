"""Construction of every preregistered baseline behind one ``run(item)`` interface."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from ..models.base import ModelGateway
from .contracts import Baseline, BatchedCompletionGateway, SingleCompletionBatchGateway
from .delegated import (
    FullGCROBaseline,
    GCROExecutor,
    GraphScoreNoFilterBaseline,
    UnconfiguredGCROExecutor,
)
from .errors import BaselineConfigurationError
from .methods import (
    BaseLLMBaseline,
    CoTRAGBaseline,
    FiveStrategyNoGraphBaseline,
    NaiveRAGBaseline,
    SelfConsistencyBaseline,
)
from .official import (
    AuthorReleasedGraphBaseline,
    OfficialBaselineAdapter,
    UnconfiguredOfficialBaselineAdapter,
)
from .structured_gateway import baseline_batch_gateway
from .tot import FiveRequestToT, OfficialStructureToT, ToTConfig

CANONICAL_METHODS: tuple[str, ...] = (
    "base_llm",
    "naive_rag",
    "cot_rag",
    "self_consistency",
    "tot_official_structure",
    "tot_5_request",
    "multi_prompt_no_graph",
    "graph_score_no_filter",
    "graphrag_adapted",
    "graphrag_controlled",
    "lightrag_adapted",
    "lightrag_controlled",
    "full_gcro",
)

METHOD_ALIASES: dict[str, str] = {
    "base": "base_llm",
    "rag": "naive_rag",
    "cot": "cot_rag",
    "sc": "self_consistency",
    "tot": "tot_5_request",
    "no_graph": "multi_prompt_no_graph",
    "gcro": "full_gcro",
}


def canonical_method_name(name: str) -> str:
    normalized = name.strip().casefold().replace("-", "_")
    normalized = METHOD_ALIASES.get(normalized, normalized)
    if normalized not in CANONICAL_METHODS:
        raise BaselineConfigurationError(
            f"Unknown baseline {name!r}; choose one of {', '.join(CANONICAL_METHODS)}"
        )
    return normalized


@dataclass(slots=True)
class BaselineDependencies:
    gateway: ModelGateway
    model_id: str
    batched_gateway: BatchedCompletionGateway | None = None
    gcro_executor: GCROExecutor = field(default_factory=UnconfiguredGCROExecutor)
    official_adapters: Mapping[str, OfficialBaselineAdapter] = field(default_factory=dict)
    deterministic_seed: int = 42
    max_output_tokens: int = 256
    max_json_repairs: int = 1
    tot_config: ToTConfig = field(default_factory=ToTConfig)

    def batch_gateway(self) -> BatchedCompletionGateway:
        if self.batched_gateway is not None:
            return baseline_batch_gateway(self.batched_gateway)
        if isinstance(self.gateway, BatchedCompletionGateway):
            return baseline_batch_gateway(self.gateway)
        return SingleCompletionBatchGateway(self.gateway)


def build_baseline(
    name: str,
    dependencies: BaselineDependencies,
    *,
    generation_seed: int | None = None,
) -> Baseline:
    method = canonical_method_name(name)
    common = {
        "gateway": dependencies.gateway,
        "model_id": dependencies.model_id,
        "max_output_tokens": dependencies.max_output_tokens,
        "seed": dependencies.deterministic_seed,
    }
    if method == "base_llm":
        return BaseLLMBaseline(**common)
    if method == "naive_rag":
        return NaiveRAGBaseline(**common)
    if method == "cot_rag":
        return CoTRAGBaseline(**common)
    if method == "self_consistency":
        if generation_seed is None:
            raise BaselineConfigurationError(
                "self_consistency must be constructed once per preregistered generation seed"
            )
        return SelfConsistencyBaseline(
            gateway=dependencies.gateway,
            model_id=dependencies.model_id,
            generation_seed=generation_seed,
            max_output_tokens=dependencies.max_output_tokens,
        )
    if method == "multi_prompt_no_graph":
        return FiveStrategyNoGraphBaseline(
            **common,
            max_json_repairs=dependencies.max_json_repairs,
        )
    if method == "tot_official_structure":
        return OfficialStructureToT(
            gateway=dependencies.batch_gateway(),
            model_id=dependencies.model_id,
            config=dependencies.tot_config,
            seed=(
                dependencies.deterministic_seed
                if generation_seed is None
                else generation_seed
            ),
        )
    if method == "tot_5_request":
        return FiveRequestToT(
            gateway=dependencies.batch_gateway(),
            model_id=dependencies.model_id,
            max_output_tokens=dependencies.max_output_tokens,
            seed=(
                dependencies.deterministic_seed
                if generation_seed is None
                else generation_seed
            ),
            document_scope=dependencies.tot_config.document_scope,
        )
    if method == "graph_score_no_filter":
        return GraphScoreNoFilterBaseline(
            dependencies.gcro_executor,
            maximum_json_repairs=dependencies.max_json_repairs,
        )
    if method == "full_gcro":
        return FullGCROBaseline(
            dependencies.gcro_executor,
            maximum_json_repairs=dependencies.max_json_repairs,
        )
    if method.startswith("graphrag_") or method.startswith("lightrag_"):
        family, setting = method.split("_", maxsplit=1)
        adapter = dependencies.official_adapters.get(
            method,
            UnconfiguredOfficialBaselineAdapter(),
        )
        return AuthorReleasedGraphBaseline(
            family=family,  # type: ignore[arg-type]
            setting=setting,  # type: ignore[arg-type]
            adapter=adapter,
            model_id=dependencies.model_id,
            max_output_tokens=dependencies.max_output_tokens,
            seed=dependencies.deterministic_seed,
        )
    raise AssertionError(f"Unreachable canonical method: {method}")
