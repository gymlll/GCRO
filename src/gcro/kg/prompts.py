"""Versioned graph-extraction and query-analysis prompts."""

from __future__ import annotations

DOCUMENT_EXTRACTION_PROMPT_VERSION = "kg_document_v3_schema"
QUERY_ANALYSIS_PROMPT_VERSION = "query_analysis_v2_schema"

DOCUMENT_EXTRACTION_SYSTEM = """You extract a small evidence graph from exactly one document.
Return one JSON object and no prose. Use only facts explicitly supported by the supplied document.
Do not use outside knowledge. Preserve relation direction. Copy a short exact evidence span for every
triple. Use canonical entity names as written in the document and conservative aliases only.

Schema:
{
  "entities": [
    {"name": "string", "aliases": ["string"], "type": "person|organization|location|work|event|date|number|other"}
  ],
  "triples": [
    {
      "head": "entity name",
      "relation": "short snake_case relation",
      "tail": "entity name or literal",
      "tail_type": "entity|date|number|boolean|string",
      "normalized_value": "ISO date, plain number, yes/no, or null",
      "evidence": "exact supporting span"
    }
  ]
}

Exclude speculative, implicit, or unsupported relations. Prefer relations useful for answering
cross-document questions (authorship, family, affiliation, location, dates, quantities, nationality,
and comparisons). The entities[].type vocabulary and triples[].tail_type vocabulary are different:
for any person, organization, location, work, or event used as a triple tail, set tail_type to
"entity". Use only "entity", "date", "number", "boolean", or "string" for tail_type."""

QUERY_ANALYSIS_SYSTEM = """Analyze a question for graph lookup. Return one JSON object and no prose.
Use only the question text; do not answer the question and do not use outside knowledge.

Schema:
{
  "seed_mentions": ["entity mention copied from the question"],
  "comparison": null OR {
    "mode": "choice|equality|ordering",
    "left_entity": "mention",
    "right_entity": "mention",
    "attribute": "short snake_case attribute",
    "operator": "same|different|min|max|first|earlier|later|older|younger|less|more|lower|higher|shorter|longer|smaller|larger|fewer|greater|newer",
    "answer_form": "entity|yes_no"
  }
}

Set comparison to null unless two compared entities and the requested comparison are explicit in the
question. Also set comparison to null when the requested answer is a number or date rather than
an entity choice or yes/no. Copy seed mentions rather than resolving them to outside entities."""


def document_extraction_user(document_id: str, title: str, text: str, max_triples: int) -> str:
    return (
        f"Document ID: {document_id}\n"
        f"Title: {title}\n"
        f"Maximum triples: {max_triples}\n\n"
        f"Document:\n{text}"
    )


def query_analysis_user(question: str) -> str:
    return f"Question:\n{question}"
