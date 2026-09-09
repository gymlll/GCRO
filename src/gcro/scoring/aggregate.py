"""Post-filter normalized-answer voting and deterministic tie breaking."""

from __future__ import annotations

from collections import defaultdict

from ..types import Candidate, CandidateScore, Prediction


class AnswerAggregator:
    def __init__(
        self,
        rule: str = "vote_then_mean_score",
        tie_breakers: list[str] | None = None,
    ) -> None:
        allowed = {"vote_then_mean_score", "mean_score", "sum_score"}
        if rule not in allowed:
            raise ValueError(f"Unsupported aggregation rule: {rule}")
        self.rule = rule
        self.tie_breakers = tie_breakers or [
            "max_score",
            "earliest_candidate_index",
            "normalized_answer",
        ]

    def aggregate(
        self,
        candidates: list[Candidate],
        scores: list[CandidateScore],
        *,
        method: str,
        model_id: str,
        fallback_used: bool = False,
        regeneration_used: bool = False,
    ) -> Prediction:
        if not candidates:
            raise ValueError("Cannot aggregate an empty candidate list")
        candidate_indices = [candidate.candidate_index for candidate in candidates]
        if len(candidate_indices) != len(set(candidate_indices)):
            raise ValueError("Candidate indices must be unique before aggregation")
        question_ids = {candidate.question_id for candidate in candidates}
        if len(question_ids) != 1:
            raise ValueError("Candidates from different questions cannot be aggregated")
        score_indices = [score.candidate_index for score in scores]
        if len(score_indices) != len(set(score_indices)):
            raise ValueError("Score candidate indices must be unique before aggregation")
        score_question_ids = {score.question_id for score in scores}
        if score_question_ids and score_question_ids != question_ids:
            raise ValueError("Candidate scores belong to a different question")
        score_by_index = {score.candidate_index: score.total for score in scores}
        missing = [
            candidate.candidate_index
            for candidate in candidates
            if candidate.candidate_index not in score_by_index
        ]
        if missing:
            raise ValueError(f"Missing scores for candidate indices: {missing}")
        extra = sorted(set(score_by_index) - set(candidate_indices))
        if extra:
            raise ValueError(f"Scores supplied for unknown candidate indices: {extra}")
        groups: dict[str, list[Candidate]] = defaultdict(list)
        for candidate in candidates:
            groups[candidate.normalized_answer].append(candidate)

        rows: list[dict[str, object]] = []
        for normalized_answer, members in groups.items():
            values = [score_by_index[member.candidate_index] for member in members]
            rows.append(
                {
                    "normalized_answer": normalized_answer,
                    "members": members,
                    "vote_count": len(members),
                    "mean_score": sum(values) / len(values),
                    "sum_score": sum(values),
                    "max_score": max(values),
                    "earliest_candidate_index": min(member.candidate_index for member in members),
                }
            )

        def key(row: dict[str, object]) -> tuple[object, ...]:
            if self.rule == "vote_then_mean_score":
                primary: tuple[object, ...] = (int(row["vote_count"]), float(row["mean_score"]))
            elif self.rule == "mean_score":
                primary = (float(row["mean_score"]),)
            else:
                primary = (float(row["sum_score"]),)
            extras: list[object] = []
            for name in self.tie_breakers:
                if name == "max_score":
                    extras.append(float(row[name]))
                elif name == "earliest_candidate_index":
                    extras.append(-int(row[name]))
                elif name == "normalized_answer":
                    # Lexicographic order is handled after numeric ranking below.
                    continue
                else:
                    raise ValueError(f"Unsupported aggregation tie breaker: {name}")
            return (*primary, *extras)

        best_numeric = max(key(row) for row in rows)
        tied = [row for row in rows if key(row) == best_numeric]
        chosen = sorted(tied, key=lambda row: str(row["normalized_answer"]))[0]
        members = sorted(chosen["members"], key=lambda member: member.candidate_index)  # type: ignore[arg-type]
        representative = max(
            members,
            key=lambda member: (score_by_index[member.candidate_index], -member.candidate_index),
        )
        return Prediction(
            question_id=representative.question_id,
            method=method,
            model_id=model_id,
            answer=representative.answer,
            normalized_answer=representative.normalized_answer,
            selected_candidate_indices=[member.candidate_index for member in members],
            fallback_used=fallback_used,
            regeneration_used=regeneration_used,
            metadata={
                "aggregation_rule": self.rule,
                "groups": [
                    {
                        key_name: value
                        for key_name, value in row.items()
                        if key_name != "members"
                    }
                    | {
                        "candidate_indices": [
                            member.candidate_index for member in row["members"]  # type: ignore[union-attr]
                        ]
                    }
                    for row in sorted(rows, key=lambda item: str(item["normalized_answer"]))
                ],
            },
        )


class IndividualAnswerSelector:
    """Ablation that selects one candidate directly, with no answer-group voting."""

    def aggregate(
        self,
        candidates: list[Candidate],
        scores: list[CandidateScore],
        *,
        method: str,
        model_id: str,
        fallback_used: bool = False,
        regeneration_used: bool = False,
    ) -> Prediction:
        if not candidates:
            raise ValueError("Cannot select from an empty candidate list")
        candidate_indices = [candidate.candidate_index for candidate in candidates]
        if len(candidate_indices) != len(set(candidate_indices)):
            raise ValueError("Candidate indices must be unique before selection")
        question_ids = {candidate.question_id for candidate in candidates}
        if len(question_ids) != 1:
            raise ValueError("Candidates from different questions cannot be selected")
        score_indices = [score.candidate_index for score in scores]
        if len(score_indices) != len(set(score_indices)):
            raise ValueError("Score candidate indices must be unique before selection")
        score_question_ids = {score.question_id for score in scores}
        if score_question_ids and score_question_ids != question_ids:
            raise ValueError("Candidate scores belong to a different question")
        score_by_index = {score.candidate_index: score.total for score in scores}
        missing = [index for index in candidate_indices if index not in score_by_index]
        if missing:
            raise ValueError(f"Missing scores for candidate indices: {missing}")
        extra = sorted(set(score_by_index) - set(candidate_indices))
        if extra:
            raise ValueError(f"Scores supplied for unknown candidate indices: {extra}")
        chosen = max(
            candidates,
            key=lambda candidate: (
                score_by_index[candidate.candidate_index],
                -candidate.candidate_index,
            ),
        )
        return Prediction(
            question_id=chosen.question_id,
            method=method,
            model_id=model_id,
            answer=chosen.answer,
            normalized_answer=chosen.normalized_answer,
            selected_candidate_indices=[chosen.candidate_index],
            fallback_used=fallback_used,
            regeneration_used=regeneration_used,
            metadata={"aggregation_rule": "individual_max_score_ablation"},
        )
