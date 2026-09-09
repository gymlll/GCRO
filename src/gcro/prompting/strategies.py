"""Five preregistered strategies with controlled graph/no-graph variants."""

from __future__ import annotations

from dataclasses import dataclass

from ..kg.query_graph import format_reasoning_paths
from ..types import KnowledgeGraphRecord, QueryGraphRecord, RetrievalHit

PROMPT_VERSION = "five_strategies_v3_compact_document_refs"
STRATEGIES = (
    "evidence_first",
    "path_guided",
    "entity_anchored",
    "decomposition",
    "verify_then_answer",
)

_OUTPUT_SCHEMA_EXAMPLE = (
    '{"answer":"short final answer only","reasoning":"Evidence supports the answer.",'
    '"cited_document_ids":["D1"],'
    '"supporting_entities":["complete entity names used in the reasoning"]}'
)
_SYSTEM = f"""You answer multi-hop questions using only the supplied evidence. Do not use outside
knowledge. Return exactly one compact, single-line JSON object with this schema:
{_OUTPUT_SCHEMA_EXAMPLE}
Use no indentation or whitespace outside quoted strings. Keep reasoning to at most 20 English words.
Copy the short document references D1, D2, etc. from the evidence. Preserve the complete answer,
every distinct cited document, and full supporting entity names; do not shorten names or omit
distinct citations to shorten the output.
If the evidence is insufficient, set answer to "insufficient information" and explain why. Never put
the JSON in a Markdown code fence."""

_GRAPH_INSTRUCTIONS = {
    "evidence_first": (
        "First identify the smallest set of evidence statements needed to answer. Then use graph "
        "paths only to check how those statements connect."
    ),
    "path_guided": (
        "Follow a supplied graph path hop by hop. Verify every hop against the cited document text "
        "before producing the answer."
    ),
    "entity_anchored": (
        "Anchor the reasoning on entities in the query, identify a bridge entity in the supplied "
        "graph, and connect that bridge to the answer entity."
    ),
    "decomposition": (
        "Decompose the question into ordered subquestions. Resolve each subquestion from evidence, "
        "then ensure the composed chain agrees with a supplied graph path."
    ),
    "verify_then_answer": (
        "Construct a tentative answer from the evidence, then actively verify that its entities "
        "and relations occur in the supplied graph and cited text before returning it."
    ),
}

_NO_GRAPH_INSTRUCTIONS = {
    "evidence_first": (
        "First identify the smallest set of evidence statements needed to answer, connect those "
        "statements using only the document text, and then answer."
    ),
    "path_guided": (
        "Reason step by step across the supplied documents. Verify every reasoning hop against "
        "cited document text; no graph path is provided."
    ),
    "entity_anchored": (
        "Anchor the reasoning on entities in the query, identify a bridge entity from the "
        "documents, and connect that bridge to the answer using only document text."
    ),
    "decomposition": (
        "Decompose the question into ordered subquestions, resolve each from the documents, and "
        "compose the results into the final answer."
    ),
    "verify_then_answer": (
        "Construct a tentative answer, then actively verify that every claim is supported by the "
        "supplied document text before returning it."
    ),
}

# Preserve each reasoning strategy when paths are ablated, without asking the
# model to use information that is no longer present in its context.
_NO_PATH_INSTRUCTIONS = {
    "evidence_first": (
        "First identify the smallest set of evidence statements needed to answer. Then use graph "
        "triples only to check how those statements connect."
    ),
    "path_guided": (
        "Reason step by step using the supplied evidence and graph triples, but no "
        "precomputed reasoning path is available in this ablation."
    ),
    "decomposition": (
        "Decompose the question into ordered subquestions. Resolve each subquestion from evidence, "
        "then ensure the composed chain agrees with the supplied graph triples."
    ),
}


@dataclass(slots=True)
class PromptContext:
    question_id: str
    question: str
    retrieval_hits: list[RetrievalHit]
    graph: KnowledgeGraphRecord | None = None
    query_graph: QueryGraphRecord | None = None


def _document_reference_map(hits: list[RetrievalHit]) -> dict[str, str]:
    ordered = sorted(hits, key=lambda item: item.rank)
    if len({hit.document_id for hit in ordered}) != len(ordered):
        raise ValueError("Document references require distinct retrieved document IDs")
    return {f"D{index}": hit.document_id for index, hit in enumerate(ordered, start=1)}


def _render_evidence(hits: list[RetrievalHit]) -> str:
    blocks = []
    references = {
        document_id: short for short, document_id in _document_reference_map(hits).items()
    }
    for hit in sorted(hits, key=lambda item: item.rank):
        blocks.append(
            f"[Document {references[hit.document_id]} | rank={hit.rank} | title={hit.title}]\n"
            f"{hit.text}"
        )
    return "\n\n".join(blocks)


def _render_graph(context: PromptContext, *, include_paths: bool = True) -> str:
    if context.graph is None or context.query_graph is None:
        return ""
    references = {
        document_id: short for short, document_id in
        _document_reference_map(context.retrieval_hits).items()
    }
    entity_ids = set(context.query_graph.entity_ids)
    triple_ids = set(context.query_graph.triple_ids)
    entities = {
        entity.entity_id: entity.canonical_name
        for entity in context.graph.entities
        if entity.entity_id in entity_ids
    }
    triples = [
        triple
        for triple in context.graph.triples
        if triple.triple_id in triple_ids
    ]
    triple_lines = [
        f"- {triple.head} --{triple.relation}--> {triple.tail} "
        f"[source={references.get(triple.source_document_id, triple.source_document_id)}]"
        for triple in triples
    ]
    paths = format_reasoning_paths(context.graph, context.query_graph) if include_paths else []
    path_lines = [f"- {path}" for path in paths]
    return (
        "Query-specific graph entities:\n"
        + ", ".join(entities[entity_id] for entity_id in sorted(entities))
        + "\n\nGraph triples:\n"
        + ("\n".join(triple_lines) if triple_lines else "(none)")
        + (
            "\n\nCandidate graph paths:\n"
            + ("\n".join(path_lines) if path_lines else "(none)")
            if include_paths
            else "\n\nCandidate graph paths: [ablated; no paths supplied]"
        )
    )


class PromptBuilder:
    def document_reference_map(self, context: PromptContext) -> dict[str, str]:
        """One rank-ordered bijection for graph/no-graph prompts and regeneration."""
        return _document_reference_map(context.retrieval_hits)

    @property
    def system_message(self) -> str:
        return _SYSTEM

    def build(
        self,
        strategy: str,
        context: PromptContext,
        *,
        include_graph: bool,
        include_paths: bool = True,
    ) -> str:
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown prompt strategy: {strategy}")
        instruction = (
            _GRAPH_INSTRUCTIONS[strategy] if include_graph else _NO_GRAPH_INSTRUCTIONS[strategy]
        )
        if include_graph and not include_paths:
            instruction = _NO_PATH_INSTRUCTIONS.get(strategy, instruction)
        graph_block = _render_graph(context, include_paths=include_paths) if include_graph else ""
        if include_graph and not graph_block:
            raise ValueError("A graph-conditioned prompt requires graph and query_graph records")
        parts = [
            f"Strategy: {strategy}\n{instruction}",
            f"Question:\n{context.question}",
            f"Evidence:\n{_render_evidence(context.retrieval_hits)}",
        ]
        if include_graph:
            parts.append(f"Graph guidance:\n{graph_block}")
        return "\n\n".join(parts)

    def build_restricted_regeneration(
        self, context: PromptContext, *, include_paths: bool = True
    ) -> str:
        graph_block = _render_graph(context, include_paths=include_paths)
        if not graph_block:
            raise ValueError("Restricted regeneration requires graph guidance")
        return "\n\n".join(
            [
                "The previous candidates all violated the applicable graph feasibility rule. "
                "Regenerate one short answer. For an entity answer, the answer or a conservative "
                "alias must be a listed graph entity connected to a query seed within the supplied "
                "path limit. For a comparison answer, use only attributes explicitly supported by "
                "the graph evidence. If this cannot be done, answer insufficient information.",
                f"Question:\n{context.question}",
                f"Evidence:\n{_render_evidence(context.retrieval_hits)}",
                f"Graph guidance:\n{graph_block}",
            ]
        )
