"""Strict loaders for the three frozen, labeled benchmark development splits."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..types import (
    ConstraintPolicy,
    Document,
    GoldTriple,
    QAExample,
    SplitName,
    SupportingFact,
)
from .issues import DataIssue
from .surface import derive_gold_surface_type

PolicyRouter = Callable[[str], ConstraintPolicy]
_VALID_POLICIES: set[str] = {"entity_path", "comparison", "soft_only"}
_MUSIQUE_HOPS = re.compile(r"^(\d+)hop")


class DatasetLoadError(RuntimeError):
    """Raised when source data cannot be mapped to the frozen canonical schema."""


class BenchmarkLoader(Protocol):
    dataset: str
    source_path: Path

    def source_ids(self) -> list[str]: ...

    def scan_issues(self) -> list[DataIssue]: ...

    def load(
        self,
        question_ids: Sequence[str],
        split: SplitName,
        router: PolicyRouter | None = None,
    ) -> "DatasetLoadResult": ...


@dataclass(slots=True)
class DatasetLoadResult:
    dataset: str
    source_path: str
    source_count: int
    examples: list[QAExample]
    issues: list[DataIssue]


def _require_source(path: Path) -> None:
    if not path.is_file():
        raise DatasetLoadError(f"Dataset source file does not exist: {path}")


def _pyarrow_parquet() -> Any:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - depends on installation extras
        raise DatasetLoadError(
            "Reading HotpotQA and 2WikiMultiHopQA requires the declared pyarrow dependency"
        ) from exc
    return parquet


def _resolve_router(router: PolicyRouter | None) -> PolicyRouter:
    if router is not None:
        return router
    try:
        from gcro.routing.policy import route_constraint_policy
    except ImportError as exc:
        raise DatasetLoadError(
            "The question-only router is unavailable. Implement "
            "gcro.routing.policy.route_constraint_policy or pass an explicit router."
        ) from exc
    return route_constraint_policy


def _route_question(question: str, router: PolicyRouter) -> ConstraintPolicy:
    # The frozen no-leakage boundary is intentional: only the question crosses it.
    policy = router(question)
    if policy not in _VALID_POLICIES:
        raise DatasetLoadError(f"Router returned invalid constraint policy: {policy!r}")
    return policy


def _ordered_answers(primary: str, aliases: Sequence[str] = ()) -> list[str]:
    answers: list[str] = []
    seen: set[str] = set()
    for raw in (primary, *aliases):
        answer = str(raw).strip()
        key = answer.casefold()
        if answer and key not in seen:
            answers.append(answer)
            seen.add(key)
    return answers


def _validate_requested_ids(question_ids: Sequence[str]) -> tuple[list[str], set[str]]:
    ordered = [str(question_id) for question_id in question_ids]
    if not ordered:
        raise DatasetLoadError("At least one question ID must be requested")
    if len(ordered) != len(set(ordered)):
        raise DatasetLoadError("Requested question IDs contain duplicates")
    return ordered, set(ordered)


def _finish_result(
    *,
    dataset: str,
    source_path: Path,
    source_count: int,
    requested: Sequence[str],
    by_id: dict[str, QAExample],
    issues: list[DataIssue],
) -> DatasetLoadResult:
    missing = [question_id for question_id in requested if question_id not in by_id]
    if missing:
        preview = ", ".join(missing[:5])
        raise DatasetLoadError(
            f"{len(missing)} requested {dataset} IDs were not found in {source_path}: {preview}"
        )
    return DatasetLoadResult(
        dataset=dataset,
        source_path=str(source_path),
        source_count=source_count,
        examples=[by_id[question_id] for question_id in requested],
        issues=issues,
    )


class HotpotQALoader:
    dataset = "hotpotqa"

    def __init__(self, source_path: str | Path) -> None:
        self.source_path = Path(source_path).expanduser().resolve()
        _require_source(self.source_path)

    def source_ids(self) -> list[str]:
        parquet = _pyarrow_parquet()
        values = parquet.read_table(self.source_path, columns=["id"])["id"].to_pylist()
        return [str(value) for value in values]

    def scan_issues(self) -> list[DataIssue]:
        parquet = _pyarrow_parquet()
        rows = parquet.read_table(
            self.source_path, columns=["id", "supporting_facts", "context"]
        ).to_pylist()
        issues: list[DataIssue] = []
        for row in rows:
            issues.extend(self._supporting_fact_issues(row))
        return issues

    def _supporting_fact_issues(self, row: dict[str, Any]) -> list[DataIssue]:
        question_id = str(row["id"])
        context = row["context"]
        lengths = {
            str(title): len(sentences)
            for title, sentences in zip(context["title"], context["sentences"], strict=True)
        }
        issues: list[DataIssue] = []
        facts = row["supporting_facts"]
        for title, sentence_index in zip(facts["title"], facts["sent_id"], strict=True):
            title = str(title)
            sentence_index = int(sentence_index)
            available = lengths.get(title)
            if available is None or sentence_index < 0 or sentence_index >= available:
                issues.append(
                    DataIssue(
                        code="invalid_supporting_fact_index",
                        dataset=self.dataset,
                        question_id=question_id,
                        source_path=str(self.source_path),
                        field="supporting_facts.sent_id",
                        message=(
                            "Supporting-fact sentence index does not resolve inside the question's "
                            "distractor context; the fact is skipped but the question is retained."
                        ),
                        details={
                            "title": title,
                            "sentence_index": sentence_index,
                            "available_sentence_count": available,
                        },
                    )
                )
        return issues

    def load(
        self,
        question_ids: Sequence[str],
        split: SplitName,
        router: PolicyRouter | None = None,
    ) -> DatasetLoadResult:
        requested, wanted = _validate_requested_ids(question_ids)
        policy_router = _resolve_router(router)
        parquet = _pyarrow_parquet()
        rows = parquet.read_table(self.source_path).to_pylist()
        by_id: dict[str, QAExample] = {}
        issues: list[DataIssue] = []
        seen_source: set[str] = set()
        for source_position, row in enumerate(rows):
            question_id = str(row["id"])
            if question_id in seen_source:
                raise DatasetLoadError(f"Duplicate HotpotQA source ID: {question_id}")
            seen_source.add(question_id)
            if question_id not in wanted:
                continue

            row_issues = self._supporting_fact_issues(row)
            issues.extend(row_issues)
            invalid_facts = {
                (str(issue.details["title"]), int(issue.details["sentence_index"]))
                for issue in row_issues
            }
            facts = row["supporting_facts"]
            supporting_facts = [
                SupportingFact(title=str(title), sentence_index=int(sentence_index))
                for title, sentence_index in zip(facts["title"], facts["sent_id"], strict=True)
                if (str(title), int(sentence_index)) not in invalid_facts
            ]
            supporting_titles = {str(title) for title in facts["title"]}
            context = row["context"]
            documents: list[Document] = []
            for position, (title, raw_sentences) in enumerate(
                zip(context["title"], context["sentences"], strict=True)
            ):
                sentences = [str(sentence) for sentence in raw_sentences]
                text = " ".join(
                    sentence.strip() for sentence in sentences if sentence.strip()
                )
                documents.append(
                    Document(
                        document_id=f"{question_id}::{position}",
                        title=str(title),
                        text=text,
                        sentences=sentences,
                        is_supporting=str(title) in supporting_titles,
                        metadata={"source_position": position},
                    )
                )
            answers = _ordered_answers(str(row["answer"]))
            question = str(row["question"])
            title_collision_count = len(documents) - len(
                {document.title for document in documents}
            )
            by_id[question_id] = QAExample(
                question_id=question_id,
                dataset=self.dataset,
                split=split,
                question=question,
                answers=answers,
                documents=documents,
                gold_surface_type=derive_gold_surface_type(question, answers),
                gold_reasoning_type=str(row["type"]),
                pred_constraint_policy=_route_question(question, policy_router),
                supporting_facts=supporting_facts,
                metadata={
                    "source_split": "distractor_validation",
                    "source_position": source_position,
                    "candidate_pool_size": len(documents),
                    "document_id_policy": "question_id::source_position",
                    "title_collision_count": title_collision_count,
                    "duplicate_titles_preserved": title_collision_count > 0,
                    "dataset_level": str(row["level"]),
                    "gold_surface_type_source": "gold_answer_question_heuristic_v1",
                    "gold_surface_type_analysis_only": True,
                    "gold_labels_analysis_only": True,
                    "policy_router": "gcro.routing.policy.route_constraint_policy(question)",
                    "data_issue_codes": [issue.code for issue in row_issues],
                },
            )
        return _finish_result(
            dataset=self.dataset,
            source_path=self.source_path,
            source_count=len(rows),
            requested=requested,
            by_id=by_id,
            issues=issues,
        )


class TwoWikiMultiHopQALoader:
    dataset = "2wikimultihopqa"

    def __init__(self, source_path: str | Path) -> None:
        self.source_path = Path(source_path).expanduser().resolve()
        _require_source(self.source_path)

    def source_ids(self) -> list[str]:
        parquet = _pyarrow_parquet()
        values = parquet.read_table(self.source_path, columns=["_id"])["_id"].to_pylist()
        return [str(value) for value in values]

    @staticmethod
    def _parse_json_field(row: dict[str, Any], field: str, question_id: str) -> list[Any]:
        try:
            value = json.loads(row[field])
        except (TypeError, json.JSONDecodeError) as exc:
            raise DatasetLoadError(
                f"Invalid 2Wiki JSON field {field!r} for question {question_id}: {exc}"
            ) from exc
        if not isinstance(value, list):
            raise DatasetLoadError(
                f"2Wiki field {field!r} must decode to a list for question {question_id}"
            )
        return value

    def scan_issues(self) -> list[DataIssue]:
        # JSON corruption is fatal rather than recoverable; parsing all three fields here makes
        # preparation validate the complete development sampling frame, not only selected IDs.
        parquet = _pyarrow_parquet()
        rows = parquet.read_table(
            self.source_path, columns=["_id", "context", "supporting_facts", "evidences"]
        ).to_pylist()
        seen: set[str] = set()
        for row in rows:
            question_id = str(row["_id"])
            if question_id in seen:
                raise DatasetLoadError(f"Duplicate 2Wiki source ID: {question_id}")
            seen.add(question_id)
            context = self._parse_json_field(row, "context", question_id)
            facts = self._parse_json_field(row, "supporting_facts", question_id)
            triples = self._parse_json_field(row, "evidences", question_id)
            self._validate_support_references(question_id, context, facts)
            for index, triple in enumerate(triples):
                if not isinstance(triple, list) or len(triple) != 3:
                    raise DatasetLoadError(
                        f"Malformed 2Wiki evidence triple at {question_id} index {index}"
                    )
        return []

    @staticmethod
    def _validate_support_references(
        question_id: str,
        context: list[Any],
        raw_facts: list[Any],
    ) -> None:
        title_lengths: dict[str, list[int]] = {}
        for position, item in enumerate(context):
            if not isinstance(item, list) or len(item) != 2 or not isinstance(item[1], list):
                raise DatasetLoadError(
                    f"Malformed 2Wiki context item at {question_id} position {position}"
                )
            title_lengths.setdefault(str(item[0]), []).append(len(item[1]))
        for index, fact in enumerate(raw_facts):
            if not isinstance(fact, list) or len(fact) != 2:
                raise DatasetLoadError(
                    f"Malformed 2Wiki supporting fact at {question_id} index {index}"
                )
            title = str(fact[0])
            sentence_index = int(fact[1])
            if sentence_index < 0 or not any(
                sentence_index < length for length in title_lengths.get(title, [])
            ):
                raise DatasetLoadError(
                    f"2Wiki supporting fact does not resolve for {question_id}: "
                    f"title={title!r}, sentence_index={sentence_index}"
                )

    def load(
        self,
        question_ids: Sequence[str],
        split: SplitName,
        router: PolicyRouter | None = None,
    ) -> DatasetLoadResult:
        requested, wanted = _validate_requested_ids(question_ids)
        policy_router = _resolve_router(router)
        parquet = _pyarrow_parquet()
        rows = parquet.read_table(self.source_path).to_pylist()
        by_id: dict[str, QAExample] = {}
        seen_source: set[str] = set()
        for source_position, row in enumerate(rows):
            question_id = str(row["_id"])
            if question_id in seen_source:
                raise DatasetLoadError(f"Duplicate 2Wiki source ID: {question_id}")
            seen_source.add(question_id)
            if question_id not in wanted:
                continue

            context = self._parse_json_field(row, "context", question_id)
            raw_facts = self._parse_json_field(row, "supporting_facts", question_id)
            raw_triples = self._parse_json_field(row, "evidences", question_id)
            self._validate_support_references(question_id, context, raw_facts)
            supporting_facts: list[SupportingFact] = []
            for index, fact in enumerate(raw_facts):
                if not isinstance(fact, list) or len(fact) != 2:
                    raise DatasetLoadError(
                        f"Malformed 2Wiki supporting fact at {question_id} index {index}"
                    )
                supporting_facts.append(
                    SupportingFact(title=str(fact[0]), sentence_index=int(fact[1]))
                )
            supporting_titles = {fact.title for fact in supporting_facts}
            documents: list[Document] = []
            for position, item in enumerate(context):
                if not isinstance(item, list) or len(item) != 2 or not isinstance(item[1], list):
                    raise DatasetLoadError(
                        f"Malformed 2Wiki context item at {question_id} position {position}"
                    )
                title, raw_sentences = item
                sentences = [str(sentence) for sentence in raw_sentences]
                text = " ".join(
                    sentence.strip() for sentence in sentences if sentence.strip()
                )
                documents.append(
                    Document(
                        document_id=f"{question_id}::{position}",
                        title=str(title),
                        text=text,
                        sentences=sentences,
                        is_supporting=str(title) in supporting_titles,
                        metadata={"source_position": position},
                    )
                )
            triples: list[GoldTriple] = []
            for index, triple in enumerate(raw_triples):
                if not isinstance(triple, list) or len(triple) != 3:
                    raise DatasetLoadError(
                        f"Malformed 2Wiki evidence triple at {question_id} index {index}"
                    )
                triples.append(
                    GoldTriple(head=str(triple[0]), relation=str(triple[1]), tail=str(triple[2]))
                )
            answers = _ordered_answers(str(row["answer"]))
            question = str(row["question"])
            title_collision_count = len(documents) - len(
                {document.title for document in documents}
            )
            by_id[question_id] = QAExample(
                question_id=question_id,
                dataset=self.dataset,
                split=split,
                question=question,
                answers=answers,
                documents=documents,
                gold_surface_type=derive_gold_surface_type(question, answers),
                gold_reasoning_type=str(row["type"]),
                pred_constraint_policy=_route_question(question, policy_router),
                supporting_facts=supporting_facts,
                gold_triples=triples,
                metadata={
                    "source_split": "dev",
                    "source_position": source_position,
                    "candidate_pool_size": len(documents),
                    "document_id_policy": "question_id::source_position",
                    "title_collision_count": title_collision_count,
                    "duplicate_titles_preserved": title_collision_count > 0,
                    "gold_triples_are_incomplete_reasoning_annotations": True,
                    "gold_surface_type_source": "gold_answer_question_heuristic_v1",
                    "gold_surface_type_analysis_only": True,
                    "gold_labels_analysis_only": True,
                    "policy_router": "gcro.routing.policy.route_constraint_policy(question)",
                },
            )
        return _finish_result(
            dataset=self.dataset,
            source_path=self.source_path,
            source_count=len(rows),
            requested=requested,
            by_id=by_id,
            issues=[],
        )


class MusiqueLoader:
    dataset = "musique"

    def __init__(self, source_path: str | Path) -> None:
        self.source_path = Path(source_path).expanduser().resolve()
        _require_source(self.source_path)

    def _iter_rows(self) -> Iterator[tuple[int, dict[str, Any]]]:
        with self.source_path.open("r", encoding="utf-8") as handle:
            for source_position, line in enumerate(handle):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetLoadError(
                        f"Invalid MuSiQue JSONL at {self.source_path}:{source_position + 1}: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise DatasetLoadError(
                        f"MuSiQue row must be an object at {self.source_path}:{source_position + 1}"
                    )
                yield source_position, row

    def source_ids(self) -> list[str]:
        return [str(row["id"]) for _, row in self._iter_rows()]

    def scan_issues(self) -> list[DataIssue]:
        seen: set[str] = set()
        for _, row in self._iter_rows():
            question_id = str(row["id"])
            if question_id in seen:
                raise DatasetLoadError(f"Duplicate MuSiQue source ID: {question_id}")
            seen.add(question_id)
            if row.get("answerable") is not True:
                raise DatasetLoadError(
                    f"MuSiQue source is not the answerable split for {question_id}"
                )
            raw_indices = [int(paragraph["idx"]) for paragraph in row["paragraphs"]]
            if len(raw_indices) != len(set(raw_indices)):
                raise DatasetLoadError(f"Duplicate MuSiQue paragraph idx for {question_id}")
            paragraph_indices = set(raw_indices)
            for step in row["question_decomposition"]:
                if int(step["paragraph_support_idx"]) not in paragraph_indices:
                    raise DatasetLoadError(
                        f"MuSiQue decomposition points outside paragraphs for {question_id}"
                    )
        return []

    def load(
        self,
        question_ids: Sequence[str],
        split: SplitName,
        router: PolicyRouter | None = None,
    ) -> DatasetLoadResult:
        requested, wanted = _validate_requested_ids(question_ids)
        policy_router = _resolve_router(router)
        by_id: dict[str, QAExample] = {}
        seen_source: set[str] = set()
        source_count = 0
        for source_position, row in self._iter_rows():
            source_count += 1
            question_id = str(row["id"])
            if question_id in seen_source:
                raise DatasetLoadError(f"Duplicate MuSiQue source ID: {question_id}")
            seen_source.add(question_id)
            if question_id not in wanted:
                continue
            if row.get("answerable") is not True:
                observed_answerable = row.get("answerable")
                raise DatasetLoadError(
                    "Expected MuSiQue answerable dev data, got "
                    f"answerable={observed_answerable!r} "
                    f"for {question_id}"
                )
            paragraphs = row["paragraphs"]
            paragraph_indices = [int(paragraph["idx"]) for paragraph in paragraphs]
            if len(paragraph_indices) != len(set(paragraph_indices)):
                raise DatasetLoadError(f"Duplicate MuSiQue paragraph idx for {question_id}")
            paragraph_index_set = set(paragraph_indices)
            documents: list[Document] = []
            supporting_facts: list[SupportingFact] = []
            for position, paragraph in enumerate(paragraphs):
                paragraph_index = int(paragraph["idx"])
                title = str(paragraph["title"])
                is_supporting = bool(paragraph["is_supporting"])
                documents.append(
                    Document(
                        document_id=f"{question_id}::{paragraph_index}",
                        title=title,
                        text=str(paragraph["paragraph_text"]),
                        is_supporting=is_supporting,
                        metadata={
                            "source_position": position,
                            "paragraph_index": paragraph_index,
                        },
                    )
                )
                if is_supporting:
                    supporting_facts.append(
                        SupportingFact(title=title, paragraph_index=paragraph_index)
                    )
            decomposition = [dict(step) for step in row["question_decomposition"]]
            for step in decomposition:
                if int(step["paragraph_support_idx"]) not in paragraph_index_set:
                    raise DatasetLoadError(
                        f"MuSiQue decomposition points outside paragraphs for {question_id}"
                    )
            hop_match = _MUSIQUE_HOPS.match(question_id)
            hop_count = int(hop_match.group(1)) if hop_match else len(decomposition)
            answers = _ordered_answers(str(row["answer"]), row.get("answer_aliases", []))
            question = str(row["question"])
            title_collision_count = len(documents) - len(
                {document.title for document in documents}
            )
            by_id[question_id] = QAExample(
                question_id=question_id,
                dataset=self.dataset,
                split=split,
                question=question,
                answers=answers,
                documents=documents,
                gold_surface_type=derive_gold_surface_type(question, answers),
                gold_reasoning_type=f"{hop_count}hop_compositional",
                pred_constraint_policy=_route_question(question, policy_router),
                supporting_facts=supporting_facts,
                decomposition=decomposition,
                metadata={
                    "source_split": "dev_answerable",
                    "source_position": source_position,
                    "candidate_pool_size": len(documents),
                    "document_id_policy": "question_id::paragraph_idx",
                    "title_collision_count": title_collision_count,
                    "duplicate_titles_preserved": title_collision_count > 0,
                    "answerable": True,
                    "hop_count": hop_count,
                    "raw_id_family": question_id.split("__", 1)[0],
                    "gold_reasoning_type_source": "id_prefix_and_decomposition_derived",
                    "gold_surface_type_source": "gold_answer_question_heuristic_v1",
                    "gold_surface_type_analysis_only": True,
                    "gold_decomposition_contains_answers": True,
                    "gold_labels_analysis_only": True,
                    "policy_router": "gcro.routing.policy.route_constraint_policy(question)",
                },
            )
        return _finish_result(
            dataset=self.dataset,
            source_path=self.source_path,
            source_count=source_count,
            requested=requested,
            by_id=by_id,
            issues=[],
        )


def make_loader(dataset: str, source_path: str | Path) -> BenchmarkLoader:
    """Construct the strict loader registered for a configured dataset slug."""

    normalized = dataset.strip().casefold()
    if normalized == "hotpotqa":
        return HotpotQALoader(source_path)
    if normalized == "2wikimultihopqa":
        return TwoWikiMultiHopQALoader(source_path)
    if normalized == "musique":
        return MusiqueLoader(source_path)
    raise DatasetLoadError(f"Unsupported dataset loader: {dataset!r}")
