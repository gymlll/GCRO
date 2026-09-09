"""Unified baselines for the GCRO TCSS revision experiments."""

from .contracts import (
    Baseline,
    BaselineCandidate,
    BaselineDocument,
    BaselineInput,
    BaselineResult,
    BaselineUsage,
    BatchedCompletionGateway,
    BatchGenerationResponse,
    CallTrace,
    Completion,
)
from .artifact_executor import ArtifactBackedGCROExecutor, artifact_executor_from_env
from .delegated import (
    FullGCROBaseline,
    GCROExecutionOutput,
    GCROExecutionRequest,
    GCROExecutor,
    GraphScoreNoFilterBaseline,
)
from .input import RetrievedEvidence, group_retrieval_hits, project_baseline_input
from .methods import (
    BaseLLMBaseline,
    CoTRAGBaseline,
    FiveStrategyNoGraphBaseline,
    NaiveRAGBaseline,
    SelfConsistencyBaseline,
)
from .official import (
    AuthorReleasedGraphBaseline,
    ContractOfficialBaselineAdapter,
    OfficialBaselineAdapter,
    SubprocessJSONTransport,
)
from .registry import CANONICAL_METHODS, BaselineDependencies, build_baseline
from .tot import FiveRequestToT, OfficialStructureToT, ToTConfig

__all__ = [
    "AuthorReleasedGraphBaseline",
    "Baseline",
    "BaselineCandidate",
    "BaselineDependencies",
    "BaselineDocument",
    "BaselineInput",
    "BaselineResult",
    "BaselineUsage",
    "ArtifactBackedGCROExecutor",
    "artifact_executor_from_env",
    "BaseLLMBaseline",
    "BatchedCompletionGateway",
    "BatchGenerationResponse",
    "CANONICAL_METHODS",
    "CallTrace",
    "CoTRAGBaseline",
    "Completion",
    "ContractOfficialBaselineAdapter",
    "FiveRequestToT",
    "FiveStrategyNoGraphBaseline",
    "FullGCROBaseline",
    "GCROExecutionOutput",
    "GCROExecutionRequest",
    "GCROExecutor",
    "GraphScoreNoFilterBaseline",
    "NaiveRAGBaseline",
    "OfficialBaselineAdapter",
    "OfficialStructureToT",
    "RetrievedEvidence",
    "SelfConsistencyBaseline",
    "SubprocessJSONTransport",
    "ToTConfig",
    "build_baseline",
    "group_retrieval_hits",
    "project_baseline_input",
]
