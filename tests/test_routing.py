from __future__ import annotations

import inspect

import pytest

from gcro.routing.policy import route_constraint_policy, route_question


@pytest.mark.parametrize(
    ("question", "rule"),
    [
        ("Which was released first, Film A or Film B?", "choice_or"),
        ("Who is older, Ada or Bea?", "choice_or"),
        ("Which was released first, Film A and Film B?", "which_ordered_comparison"),
        ("Which was released earlier: Film A and Film B?", "which_ordered_comparison"),
        ("Who is older, Ada and Bea?", "who_age_comparison"),
        ("Who is younger among Ada and Bea?", "who_age_comparison"),
        (
            "Between Pinanga and Alopecurus, which genus is more common?",
            "between_ordered_comparison",
        ),
        ("Is Ada older than Bea?", "comparative_than"),
        ("Were the two cities founded in the same year?", "same_attribute"),
    ],
)
def test_comparison_patterns_take_precedence_over_surface_rules(
    question: str, rule: str
) -> None:
    decision = route_question(question)

    assert decision.policy == "comparison"
    assert decision.predicted_surface_type == "comparison"
    assert decision.matched_rule == rule


@pytest.mark.parametrize(
    ("question", "surface"),
    [
        ("Is the museum in Paris?", "yes_no"),
        ("How many bridges cross the river?", "number"),
        ("How old was the actor when the film opened?", "number"),
        ("In which year did the museum open?", "date"),
        ("When was the museum opened?", "date"),
        ("What year was the museum opened?", "date"),
    ],
)
def test_noncomparison_nonentity_surfaces_are_soft_only(
    question: str, surface: str
) -> None:
    decision = route_question(question)

    assert decision.policy == "soft_only"
    assert decision.predicted_surface_type == surface


@pytest.mark.parametrize(
    ("question", "surface", "rule"),
    [
        (
            "How many years older is Ada than Bea?",
            "number",
            "numeric_answer_surface",
        ),
        (
            "What year was Film A released, rather than Film B?",
            "date",
            "when_or_date",
        ),
        (
            "What is the age difference between Ada and Bea?",
            "number",
            "unsupported_difference_answer",
        ),
        (
            "What is the difference between Ada and Bea?",
            "unknown",
            "unsupported_difference_answer",
        ),
    ],
)
def test_unsupported_comparison_answer_forms_are_soft_only(
    question: str, surface: str, rule: str
) -> None:
    decision = route_question(question)

    assert decision.policy == "soft_only"
    assert decision.predicted_surface_type == surface
    assert decision.matched_rule == rule


def test_ordinary_wh_question_uses_entity_path() -> None:
    decision = route_question("Who wrote the novel that inspired the film?")

    assert decision.policy == "entity_path"
    assert decision.predicted_surface_type == "entity"


@pytest.mark.parametrize(
    "question",
    [
        "What are the first two words of the album title?",
        "Which album did the band release after its successful debut?",
        "Which actor played the first president of the country?",
        "What scientist described the result as a word or short phrase?",
    ],
)
def test_incidental_order_or_or_does_not_trigger_hard_comparison(question: str) -> None:
    decision = route_question(question)

    assert decision.policy == "entity_path"
    assert decision.predicted_surface_type == "entity"


@pytest.mark.parametrize(
    "question",
    [
        "Why did the expedition end?",
        "How are the two authors related?",
    ],
)
def test_non_entity_wh_questions_fail_safe_to_soft_only(question: str) -> None:
    decision = route_question(question)

    assert decision.policy == "soft_only"
    assert decision.predicted_surface_type == "unknown"


def test_yes_no_with_embedded_relative_wh_stays_soft_only() -> None:
    decision = route_question("Is the author who wrote the novel from Canada?")

    assert decision.policy == "soft_only"
    assert decision.predicted_surface_type == "yes_no"


def test_empty_question_fails_to_soft_only() -> None:
    assert route_question("   ").policy == "soft_only"


def test_public_router_accepts_question_text_only() -> None:
    signature = inspect.signature(route_constraint_policy)

    assert list(signature.parameters) == ["question"]
    assert route_constraint_policy("Which came earlier, A or B?") == "comparison"
