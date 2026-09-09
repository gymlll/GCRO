"""Stage constructors and experiment-matrix orchestration."""

from .core import (
    GraphStageRecord,
    build_graph_stage_record,
    group_retrieval_hits,
    load_graph_stage_records,
    load_regeneration_candidates,
    load_retrieval_hits,
)
from .gates import (
    FrozenGateProtocol,
    GateDecision,
    GateMatrixKey,
    assert_gate_context,
    decide_gate1,
    decide_gate2_with_inconclusive_expansion,
    decide_gate3_with_scaling_diagnostic,
    decide_paired_accuracy_gate,
    frozen_gate_protocol,
)

__all__ = [
    "GraphStageRecord",
    "build_graph_stage_record",
    "group_retrieval_hits",
    "load_graph_stage_records",
    "load_regeneration_candidates",
    "load_retrieval_hits",
    "FrozenGateProtocol",
    "GateDecision",
    "GateMatrixKey",
    "assert_gate_context",
    "decide_gate1",
    "decide_gate2_with_inconclusive_expansion",
    "decide_gate3_with_scaling_diagnostic",
    "decide_paired_accuracy_gate",
    "frozen_gate_protocol",
]
