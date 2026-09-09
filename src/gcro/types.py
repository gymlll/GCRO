"""Canonical, JSON-serializable records shared by every experiment stage."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

# Keep a real runtime type alias: ``None | bool`` attempts to call ``__or__`` on
# the ``None`` singleton when this module is imported.  Putting a type on the
# left lets ``types.UnionType`` handle ``None`` as ``NoneType`` on Python 3.10+.
JSONValue = bool | int | float | str | None | list["JSONValue"] | dict[str, "JSONValue"]
ConstraintPolicy = Literal["entity_path", "comparison", "soft_only"]
SplitName = Literal["tune", "test", "gate_dev"]


@dataclass(slots=True)
class SupportingFact:
    title: str
    sentence_index: int | None = None
    paragraph_index: int | None = None


@dataclass(slots=True)
class GoldTriple:
    head: str
    relation: str
    tail: str


@dataclass(slots=True)
class Document:
    document_id: str
    title: str
    text: str
    sentences: list[str] = field(default_factory=list)
    is_supporting: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class QAExample:
    question_id: str
    dataset: str
    split: SplitName
    question: str
    answers: list[str]
    documents: list[Document]
    gold_surface_type: str
    gold_reasoning_type: str
    pred_constraint_policy: ConstraintPolicy
    supporting_facts: list[SupportingFact] = field(default_factory=list)
    gold_triples: list[GoldTriple] = field(default_factory=list)
    decomposition: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievalHit:
    question_id: str
    document_id: str
    rank: int
    score: float
    retriever: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GraphEntity:
    entity_id: str
    canonical_name: str
    aliases: list[str]
    entity_type: str = "unknown"
    source_document_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class GraphTriple:
    triple_id: str
    head_id: str
    head: str
    relation: str
    tail_id: str | None
    tail: str
    tail_type: str = "entity"
    normalized_value: str | float | None = None
    source_document_id: str = ""
    evidence_text: str = ""
    evidence_verified: bool = False
    confidence: float | None = None
    is_spurious: bool = False


@dataclass(slots=True)
class KnowledgeGraphRecord:
    question_id: str
    extractor_id: str
    entities: list[GraphEntity]
    triples: list[GraphTriple]
    malformed_outputs: int = 0
    extraction_calls: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ComparisonSpec:
    mode: str
    left_entity: str
    right_entity: str
    attribute: str
    operator: str
    answer_form: str
    conclusive_from_question: bool = True


@dataclass(slots=True)
class QueryAnalysisRecord:
    question_id: str
    seed_mentions: list[str]
    comparison: ComparisonSpec | None = None
    model_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ReasoningPath:
    entity_ids: list[str]
    triple_ids: list[str]
    length: int
    score: float = 0.0


@dataclass(slots=True)
class QueryGraphRecord:
    question_id: str
    seed_entity_ids: list[str]
    entity_ids: list[str]
    triple_ids: list[str]
    paths: list[ReasoningPath]
    unmatched_seed_mentions: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Candidate:
    question_id: str
    candidate_index: int
    strategy: str
    answer: str
    normalized_answer: str
    reasoning: str = ""
    cited_document_ids: list[str] = field(default_factory=list)
    supporting_entities: list[str] = field(default_factory=list)
    raw_text: str = ""
    generation_round: int = 0
    model_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ConstraintDecision:
    question_id: str
    candidate_index: int
    policy: ConstraintPolicy
    feasible: bool
    conclusive: bool
    matched_entity_ids: list[str] = field(default_factory=list)
    shortest_path_length: int | None = None
    expected_answers: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CandidateScore:
    question_id: str
    candidate_index: int
    total: float
    rewards: dict[str, float]
    penalties: dict[str, float]
    feasible: bool


@dataclass(slots=True)
class Prediction:
    question_id: str
    method: str
    model_id: str
    answer: str
    normalized_answer: str
    selected_candidate_indices: list[int]
    fallback_used: bool = False
    regeneration_used: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class UsageRecord:
    question_id: str
    method: str
    stage: str
    model_id: str
    calls: int
    input_tokens: int | None
    output_tokens: int | None
    latency_seconds: float
    cache_hit: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def to_dict(record: Any) -> dict[str, Any]:
    """Convert a canonical dataclass record to a plain dictionary."""

    return asdict(record)
