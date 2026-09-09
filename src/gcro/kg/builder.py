"""Merge per-document extractions into a provenance-preserving directed multigraph record."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict

from ..io import stable_hash
from ..text import normalize_entity, normalize_relation, normalize_unicode
from ..types import GraphEntity, GraphTriple, KnowledgeGraphRecord
from .extraction import DocumentExtraction, ExtractedEntity


def _identifier(prefix: str, *parts: object) -> str:
    return f"{prefix}_{stable_hash(list(parts))[:16]}"


def _evidence_is_verbatim(evidence: str, document_text: str) -> bool:
    needle = " ".join(normalize_unicode(evidence).casefold().split())
    haystack = " ".join(normalize_unicode(document_text).casefold().split())
    return bool(needle) and needle in haystack


class GraphBuilder:
    """Conservative exact-normalization merge; fuzzy matching is reserved for lookup."""

    def build(
        self,
        question_id: str,
        extractor_id: str,
        extractions: list[DocumentExtraction],
        document_text_by_id: dict[str, str],
    ) -> KnowledgeGraphRecord:
        entity_sources: dict[str, set[str]] = defaultdict(set)
        entity_aliases: dict[str, set[str]] = defaultdict(set)
        entity_names: dict[str, str] = {}
        entity_types: dict[str, str] = {}
        if len({item.document_id for item in extractions}) != len(extractions):
            raise ValueError("Duplicate document extraction would inflate extraction denominators")
        for item in extractions:
            if item.extraction_failed and (item.entities or item.triples):
                raise ValueError("Failed document extraction cannot contribute accepted facts")

        def register(raw: ExtractedEntity, document_id: str) -> str:
            key = normalize_entity(raw.name)
            if not key:
                raise ValueError("Cannot register an empty normalized entity")
            entity_names.setdefault(key, raw.name.strip())
            entity_types.setdefault(key, raw.entity_type)
            entity_aliases[key].update(alias.strip() for alias in raw.aliases if alias.strip())
            entity_aliases[key].add(raw.name.strip())
            entity_sources[key].add(document_id)
            return key

        for extraction in extractions:
            for entity in extraction.entities:
                register(entity, extraction.document_id)
            for triple in extraction.triples:
                register(ExtractedEntity(triple.head, [], "other"), extraction.document_id)
                if triple.tail_type == "entity":
                    register(ExtractedEntity(triple.tail, [], "other"), extraction.document_id)

        entity_id_by_key = {key: _identifier("e", key) for key in sorted(entity_names)}
        entities = [
            GraphEntity(
                entity_id=entity_id_by_key[key],
                canonical_name=entity_names[key],
                aliases=sorted(
                    entity_aliases[key], key=lambda value: (normalize_entity(value), value)
                ),
                entity_type=entity_types[key],
                source_document_ids=sorted(entity_sources[key]),
            )
            for key in sorted(entity_names)
        ]

        triples: list[GraphTriple] = []
        seen: set[tuple[str, str, str, str]] = set()
        repair_calls = 0
        for extraction in extractions:
            repair_calls += extraction.repair_calls
            document_text = document_text_by_id.get(extraction.document_id, "")
            for position, raw in enumerate(extraction.triples):
                head_key = normalize_entity(raw.head)
                tail_key = normalize_entity(raw.tail)
                relation = normalize_relation(raw.relation)
                signature = (head_key, relation, tail_key, extraction.document_id)
                if not head_key or not tail_key or not relation or signature in seen:
                    continue
                seen.add(signature)
                tail_id = entity_id_by_key.get(tail_key) if raw.tail_type == "entity" else None
                triples.append(
                    GraphTriple(
                        triple_id=_identifier(
                            "t", question_id, extraction.document_id, position, signature
                        ),
                        head_id=entity_id_by_key[head_key],
                        head=entity_names[head_key],
                        relation=relation,
                        tail_id=tail_id,
                        tail=entity_names.get(tail_key, raw.tail.strip()),
                        tail_type=raw.tail_type,
                        normalized_value=raw.normalized_value,
                        source_document_id=extraction.document_id,
                        evidence_text=raw.evidence.strip(),
                        evidence_verified=_evidence_is_verbatim(raw.evidence, document_text),
                    )
                )

        attempts = [attempt for item in extractions for attempt in item.attempts]
        failed = [item for item in extractions if item.extraction_failed]
        malformed_outputs = sum(bool(attempt["validation_error"]) for attempt in attempts)
        extraction_summary = {
            "denominator_documents": len(extractions),
            "failed_document_count": len(failed),
            "successful_document_count": len(extractions) - len(failed),
            "successful_empty_document_count": sum(
                not item.extraction_failed and not item.entities and not item.triples
                for item in extractions
            ),
            "repaired_document_count": sum(item.repair_calls > 0 for item in extractions),
            "repair_calls": repair_calls,
            "response_count": len(attempts),
            "malformed_output_count": malformed_outputs,
            "truncated_response_count": sum(
                attempt["finish_reason"] == "length" for attempt in attempts
            ),
            "documents_with_truncation_count": sum(
                any(attempt["finish_reason"] == "length" for attempt in item.attempts)
                for item in extractions
            ),
            "finish_reason_unavailable_count": sum(
                attempt["finish_reason"] is None for attempt in attempts
            ),
            "attempt_trace_complete": all(
                len(item.attempts) == 1 + item.repair_calls for item in extractions
            ),
        }
        return KnowledgeGraphRecord(
            question_id=question_id,
            extractor_id=extractor_id,
            entities=entities,
            triples=triples,
            malformed_outputs=malformed_outputs,
            extraction_calls=len(extractions) + repair_calls,
            metadata={
                "document_count": len(extractions),
                "repair_calls": repair_calls,
                "document_extraction_protocol": "explicit_failed_document_after_fixed_repair_v1",
                "document_extraction_summary": extraction_summary,
                "document_extraction_failures": [
                    {"document_id": item.document_id, "status": item.status, "error": item.error}
                    for item in failed
                ],
                # All attempted documents and both failed/successful response texts
                # are retained; valid empty outputs are distinct from extraction failure.
                "document_extractions": [asdict(item) for item in extractions],
                "verified_evidence_triples": sum(t.evidence_verified for t in triples),
                "merge_policy": "exact_normalized_entity_v1",
            },
        )
