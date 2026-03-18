from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config import get_gcpo_config, get_graph_config
from graph import Entity, KnowledgeGraph, Relationship
from models import BaseModel


_WORD_RE = re.compile(r"\w+")


def _tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def _token_set(text: str) -> set[str]:
    return set(_tokenize(text))


def _first_non_empty_line(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return text.strip()


class AnswerPostProcessor:
    """Normalize model output to short-answer style for EM/F1."""

    YES_SET = {"yes", "true"}
    NO_SET = {"no", "false"}

    @classmethod
    def clean(cls, text: str, max_words: int = 16) -> str:
        text = text.strip()
        text = re.sub(r"^```.*?\n|```$", "", text, flags=re.DOTALL).strip()
        text = re.sub(r"^answer\s*:\s*", "", text, flags=re.IGNORECASE).strip()

        first_line = _first_non_empty_line(text)
        first_line = first_line.split("\t")[0].strip()
        first_line = re.split(r"\s*[-–:]\s*", first_line, maxsplit=1)[0].strip()
        first_line = first_line.split(";", 1)[0].strip()

        normalized = first_line.lower().strip(" .,!?:;\"'`")
        if normalized in cls.YES_SET:
            return "yes"
        if normalized in cls.NO_SET:
            return "no"

        if "insufficient information" in normalized:
            return "insufficient information"

        words = _tokenize(first_line)
        if len(words) > max_words:
            first_line = " ".join(words[:max_words])

        return first_line.strip() or text[:128].strip()


@dataclass
class CandidateResult:
    answer: str
    raw_answer: str
    prompt_variant: str
    score: float
    diagnostics: Dict[str, float]


class GCPOOptimizer:
    """Graph-Constrained Prompt Optimization with candidate search + reranking."""

    def __init__(
        self,
        model: BaseModel,
        kg: KnowledgeGraph,
        graph_config: Optional[Dict[str, Any]] = None,
        gcpo_config: Optional[Dict[str, Any]] = None,
    ):
        self.model = model
        self.kg = kg
        self.graph_config = graph_config or get_graph_config()
        self.gcpo_config = gcpo_config or get_gcpo_config()

    def extract_query_entities(self, query: str, threshold: float = 0.40) -> List[str]:
        query_tokens = _token_set(query)
        if not query_tokens:
            return []

        matches: List[Tuple[str, float]] = []
        for entity_name in self.kg.entities.keys():
            entity_tokens = _token_set(entity_name)
            if not entity_tokens:
                continue
            overlap = len(query_tokens & entity_tokens) / len(entity_tokens)
            if overlap >= threshold:
                matches.append((entity_name, overlap))

        matches.sort(key=lambda x: x[1], reverse=True)
        return [name for name, _ in matches[: self.gcpo_config.get("max_seed_entities", 10)]]

    def extract_doc_entities(self, retrieved_docs: Sequence[str], threshold: float = 0.55) -> List[str]:
        doc_text = "\n".join(retrieved_docs)
        doc_tokens = _token_set(doc_text)
        if not doc_tokens:
            return []

        matches: List[Tuple[str, float]] = []
        for entity_name in self.kg.entities.keys():
            entity_tokens = _token_set(entity_name)
            if not entity_tokens:
                continue
            overlap = len(doc_tokens & entity_tokens) / len(entity_tokens)
            if overlap >= threshold:
                matches.append((entity_name, overlap))

        matches.sort(key=lambda x: x[1], reverse=True)
        return [name for name, _ in matches[: self.gcpo_config.get("max_doc_entities", 16)]]

    def _adjacency_from_relationships(self, relationships: Sequence[Relationship]) -> Dict[str, List[str]]:
        adjacency: Dict[str, List[str]] = {}
        for rel in relationships:
            adjacency.setdefault(rel.source, []).append(rel.target)
            adjacency.setdefault(rel.target, []).append(rel.source)
        return adjacency

    def _shortest_path(
        self,
        adjacency: Dict[str, List[str]],
        source: str,
        target: str,
        max_hops: int,
    ) -> List[str]:
        if source == target:
            return [source]

        queue: List[Tuple[str, List[str]]] = [(source, [source])]
        visited = {source}

        while queue:
            node, path = queue.pop(0)
            if len(path) - 1 >= max_hops:
                continue
            for nxt in adjacency.get(node, []):
                if nxt in visited:
                    continue
                next_path = path + [nxt]
                if nxt == target:
                    return next_path
                visited.add(nxt)
                queue.append((nxt, next_path))
        return []

    def collect_reasoning_paths(
        self,
        seed_entities: Sequence[str],
        relationships: Sequence[Relationship],
        max_hops: int,
    ) -> List[List[str]]:
        if len(seed_entities) < 2:
            return []

        adjacency = self._adjacency_from_relationships(relationships)
        paths: List[List[str]] = []

        for s, t in combinations(seed_entities, 2):
            path = self._shortest_path(adjacency, s, t, max_hops=max_hops)
            if path:
                paths.append(path)
            if len(paths) >= self.gcpo_config.get("max_reasoning_paths", 10):
                break

        return paths

    def _format_entities(self, entities: Sequence[Entity]) -> str:
        if not entities:
            return "[]"
        payload = [{"name": e.name, "type": e.entity_type, "description": e.description} for e in entities]
        return json.dumps(payload, ensure_ascii=False)

    def _format_relationships(self, relationships: Sequence[Relationship]) -> str:
        if not relationships:
            return "[]"
        payload = [
            {"source": r.source, "target": r.target, "keywords": r.keywords, "description": r.description}
            for r in relationships
        ]
        return json.dumps(payload, ensure_ascii=False)

    def _format_documents(self, documents: Sequence[str]) -> str:
        payload = [{"reference_id": i + 1, "content": d} for i, d in enumerate(documents)]
        return json.dumps(payload, ensure_ascii=False)

    def _format_paths(self, paths: Sequence[Sequence[str]]) -> str:
        if not paths:
            return "[]"
        formatted = [{"path": " -> ".join(path), "nodes": list(path)} for path in paths]
        return json.dumps(formatted, ensure_ascii=False)

    def _build_prompt(
        self,
        query: str,
        retrieved_docs: Sequence[str],
        subgraph_entities: Sequence[Entity],
        subgraph_rels: Sequence[Relationship],
        reasoning_paths: Sequence[Sequence[str]],
        variant: str,
    ) -> str:
        entities_str = self._format_entities(subgraph_entities)
        rels_str = self._format_relationships(subgraph_rels)
        context_str = self._format_documents(retrieved_docs)
        paths_str = self._format_paths(reasoning_paths)

        if variant == "path_strict":
            extra = (
                "Use only facts supported by context and graph paths. "
                "Prefer entities that appear on listed paths."
            )
        elif variant == "evidence_first":
            extra = (
                "Find shortest evidence chain from context, then map it to graph relations. "
                "Return only final short answer."
            )
        elif variant == "entity_focus":
            extra = (
                "Ground answer on explicitly mentioned entities from graph/context and avoid long explanations."
            )
        elif variant == "path_vote":
            extra = (
                "If multiple paths exist, choose the answer supported by most paths and context mentions."
            )
        else:
            extra = "Use graph entities/relations to guide multi-hop reasoning and keep answer concise."

        return f"""Answer the question using only the provided evidence.

Question: {query}

Knowledge Graph Entities:
{entities_str}

Knowledge Graph Relationships:
{rels_str}

Reasoning Paths:
{paths_str}

Retrieved Context:
{context_str}

Rules:
1. Do not use external knowledge.
2. If evidence is insufficient, answer exactly: insufficient information.
3. If answer is yes/no, output exactly one token: yes or no.
4. Otherwise output a short phrase (<= 8 words).
5. {extra}

Final Answer:"""

    def _graph_coverage(self, answer: str, subgraph_entities: Sequence[Entity]) -> float:
        if not subgraph_entities:
            return 0.0
        answer_lower = answer.lower()
        hits = sum(1 for e in subgraph_entities if e.name.lower() in answer_lower)
        return hits / max(1, min(len(subgraph_entities), 10))

    def _path_coverage(self, answer: str, reasoning_paths: Sequence[Sequence[str]]) -> float:
        if not reasoning_paths:
            return 0.0
        answer_lower = answer.lower()
        covered = sum(1 for path in reasoning_paths if any(node.lower() in answer_lower for node in path))
        return covered / len(reasoning_paths)

    def _doc_overlap(self, answer: str, retrieved_docs: Sequence[str]) -> float:
        if not retrieved_docs:
            return 0.0
        ans_tokens = _token_set(answer)
        if not ans_tokens:
            return 0.0
        doc_tokens = _token_set("\n".join(retrieved_docs))
        return len(ans_tokens & doc_tokens) / len(ans_tokens)

    def _exact_support(self, answer: str, retrieved_docs: Sequence[str]) -> float:
        if not answer:
            return 0.0
        answer_norm = answer.lower().strip()
        if answer_norm in {"yes", "no"}:
            return 0.2
        if answer_norm == "insufficient information":
            return 0.0
        hits = sum(1 for d in retrieved_docs if answer_norm in d.lower())
        return min(1.0, hits / max(1, len(retrieved_docs)))

    def _unsupported_entity_penalty(self, answer: str, subgraph_entities: Sequence[Entity]) -> float:
        if not answer.strip():
            return 0.0

        subgraph_names = {e.name.lower() for e in subgraph_entities}
        mentioned_known_entities = [name.lower() for name in self.kg.entities.keys() if name.lower() in answer.lower()]
        unsupported = sum(1 for name in mentioned_known_entities if name not in subgraph_names)
        return float(unsupported)

    def _score_candidate(
        self,
        answer: str,
        retrieved_docs: Sequence[str],
        subgraph_entities: Sequence[Entity],
        reasoning_paths: Sequence[Sequence[str]],
    ) -> Tuple[float, Dict[str, float]]:
        doc_overlap = self._doc_overlap(answer, retrieved_docs)
        graph_cov = self._graph_coverage(answer, subgraph_entities)
        path_cov = self._path_coverage(answer, reasoning_paths)
        exact_support = self._exact_support(answer, retrieved_docs)
        unsupported_entities = self._unsupported_entity_penalty(answer, subgraph_entities)
        length_penalty = max(0.0, (len(_tokenize(answer)) - self.gcpo_config.get("max_answer_words", 12)) / 12.0)

        score = (
            self.gcpo_config.get("w_doc_overlap", 0.40) * doc_overlap
            + self.gcpo_config.get("w_graph_coverage", 0.20) * graph_cov
            + self.gcpo_config.get("w_path_coverage", 0.25) * path_cov
            + self.gcpo_config.get("w_exact_support", 0.15) * exact_support
        )

        if self.gcpo_config.get("use_entity_grounding", True):
            score -= self.gcpo_config.get("hallucination_penalty", 0.5) * unsupported_entities

        if self.gcpo_config.get("use_path_constraints", True) and len(reasoning_paths) > 0:
            score -= self.gcpo_config.get("path_break_penalty", 0.3) * max(0.0, 1.0 - path_cov)

        score -= self.gcpo_config.get("length_penalty", 0.05) * length_penalty

        diagnostics = {
            "doc_overlap": doc_overlap,
            "graph_coverage": graph_cov,
            "path_coverage": path_cov,
            "exact_support": exact_support,
            "unsupported_entities": unsupported_entities,
            "length_penalty": length_penalty,
        }
        return score, diagnostics

    def _aggregate_candidates(self, candidates: List[CandidateResult]) -> CandidateResult:
        by_answer: Dict[str, List[CandidateResult]] = defaultdict(list)
        for c in candidates:
            key = c.answer.strip().lower()
            by_answer[key].append(c)

        best: Optional[CandidateResult] = None
        best_val = -1e9

        for key, group in by_answer.items():
            vote_bonus = self.gcpo_config.get("vote_bonus", 0.06) * len(group)
            group_score = sum(g.score for g in group) / len(group) + vote_bonus
            top = max(group, key=lambda x: x.score)
            if group_score > best_val:
                merged_diag = dict(top.diagnostics)
                merged_diag["vote_count"] = float(len(group))
                best = CandidateResult(
                    answer=top.answer,
                    raw_answer=top.raw_answer,
                    prompt_variant=top.prompt_variant,
                    score=group_score,
                    diagnostics=merged_diag,
                )
                best_val = group_score

        return best if best is not None else max(candidates, key=lambda c: c.score)

    def optimize_answer(self, query: str, retrieved_docs: Sequence[str]) -> CandidateResult:
        query_entities = self.extract_query_entities(query, threshold=self.gcpo_config.get("query_entity_threshold", 0.40))
        doc_entities = self.extract_doc_entities(retrieved_docs, threshold=self.gcpo_config.get("doc_entity_threshold", 0.55))
        seed_entities = list(dict.fromkeys(query_entities + doc_entities))

        subgraph_entities: List[Entity]
        subgraph_rels: List[Relationship]
        if seed_entities:
            subgraph_entities, subgraph_rels = self.kg.get_subgraph(
                seed_entities,
                max_hops=self.graph_config.get("max_hops", 2),
                max_entities=self.graph_config.get("max_entities_in_subgraph", 25),
            )
        else:
            subgraph_entities, subgraph_rels = [], []

        max_hops = self.graph_config.get("max_hops", 2)
        reasoning_paths = self.collect_reasoning_paths(seed_entities, subgraph_rels, max_hops=max_hops)

        # Adaptive expansion: if no path found, expand one hop once.
        if not reasoning_paths and seed_entities:
            exp_entities, exp_rels = self.kg.get_subgraph(
                seed_entities,
                max_hops=max_hops + 1,
                max_entities=self.graph_config.get("max_entities_in_subgraph", 25) + 20,
            )
            exp_paths = self.collect_reasoning_paths(seed_entities, exp_rels, max_hops=max_hops + 1)
            if exp_paths:
                subgraph_entities, subgraph_rels, reasoning_paths = exp_entities, exp_rels, exp_paths

        prompt_variants = self.gcpo_config.get(
            "prompt_variants",
            ["baseline", "path_strict", "evidence_first", "entity_focus", "path_vote"],
        )

        candidates: List[CandidateResult] = []
        for variant in prompt_variants:
            prompt = self._build_prompt(
                query=query,
                retrieved_docs=retrieved_docs,
                subgraph_entities=subgraph_entities,
                subgraph_rels=subgraph_rels,
                reasoning_paths=reasoning_paths,
                variant=variant,
            )
            messages = [
                {
                    "role": "system",
                    "content": "You are a rigorous QA system. Return only final answer text with no explanation.",
                },
                {"role": "user", "content": prompt},
            ]
            raw = self.model.generate_with_history(messages)
            cleaned = AnswerPostProcessor.clean(raw, max_words=self.gcpo_config.get("max_answer_words", 12))
            score, diag = self._score_candidate(cleaned, retrieved_docs, subgraph_entities, reasoning_paths)
            candidates.append(
                CandidateResult(
                    answer=cleaned,
                    raw_answer=raw,
                    prompt_variant=variant,
                    score=score,
                    diagnostics=diag,
                )
            )

        if not candidates:
            return CandidateResult(
                answer="insufficient information",
                raw_answer="",
                prompt_variant="none",
                score=-1.0,
                diagnostics={},
            )

        return self._aggregate_candidates(candidates)

    def generate_answer(
        self,
        query: str,
        retrieved_docs: List[str],
        context_data: Optional[str] = None,
    ) -> str:
        _ = context_data
        best = self.optimize_answer(query, retrieved_docs)
        return best.answer


class NaiveRAG:
    """Naive RAG baseline without graph constraints."""

    def __init__(self, model: BaseModel):
        self.model = model

    def build_prompt(self, query: str, retrieved_docs: Sequence[str]) -> str:
        context = "\n\n".join(f"[{i+1}] {d}" for i, d in enumerate(retrieved_docs))
        return f"""Answer the question using ONLY the context.

Context:
{context}

Question: {query}

Rules:
1. If evidence is insufficient, output: insufficient information.
2. If yes/no, output one token: yes or no.
3. Otherwise output a short phrase (<= 8 words).

Final Answer:"""

    def generate_answer(self, query: str, retrieved_docs: List[str]) -> str:
        prompt = self.build_prompt(query, retrieved_docs)
        messages = [
            {"role": "system", "content": "You are a precise QA assistant."},
            {"role": "user", "content": prompt},
        ]
        response = self.model.generate_with_history(messages)
        return AnswerPostProcessor.clean(response, max_words=10)


class BaseQA:
    """Base QA baseline without retrieval."""

    def __init__(self, model: BaseModel):
        self.model = model

    def build_prompt(self, query: str) -> str:
        return f"""Answer the question.

Question: {query}

Rules:
1. If yes/no, output one token: yes or no.
2. Otherwise output a short phrase (<= 8 words).

Final Answer:"""

    def generate_answer(self, query: str) -> str:
        prompt = self.build_prompt(query)
        messages = [
            {"role": "system", "content": "You are a precise QA assistant."},
            {"role": "user", "content": prompt},
        ]
        response = self.model.generate_with_history(messages)
        return AnswerPostProcessor.clean(response, max_words=10)


