"""Question-only router evaluation against independent tune annotations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping

from ..routing.policy import route_question

ROUTE_LABELS = ("comparison", "yes_no", "number", "date", "entity", "unknown")
ROUTER_AUDIT_CONFIG: dict[str, object] = {
    "labels": list(ROUTE_LABELS),
    "selection": "tune",
    "prediction_blinded_in_packet": True,
    "dataset_blinded_in_packet": True,
    "annotation_protocol": "two_independent_annotators_then_adjudication_v1",
}


def build_router_audit_rows(
    examples: Iterable[Mapping[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Deterministically replay the blinded packet and sealed key.

    Keeping this transformation shared by export and evaluation lets the latter
    prove that neither file was reordered, substituted, or edited after export.
    """

    packet: list[dict[str, object]] = []
    key: list[dict[str, object]] = []
    seen: set[str] = set()
    for row in examples:
        question_id = str(row["question_id"])
        if question_id in seen:
            raise ValueError(f"Duplicate route-audit question: {question_id}")
        if str(row.get("split", "")) != "tune":
            raise ValueError(f"Route audit accepts tune examples only: {question_id}")
        seen.add(question_id)
        packet.append(
            {
                "question_id": question_id,
                "question": row["question"],
                "annotator_1_route_label": "",
                "annotator_2_route_label": "",
                "adjudicated_route_label": "",
                "notes": "",
            }
        )
        key.append(
            {
                "question_id": question_id,
                "dataset": row.get("dataset", ""),
                "pred_constraint_policy": row.get("pred_constraint_policy"),
                "gold_surface_type_analysis_only": row.get("gold_surface_type"),
                "gold_reasoning_type_analysis_only": row.get("gold_reasoning_type"),
            }
        )
    if not packet:
        raise ValueError("No tune examples supplied")
    return packet, key


def label_to_policy(label: str) -> str:
    if label == "comparison":
        return "comparison"
    if label == "entity":
        return "entity_path"
    if label in {"yes_no", "number", "date", "unknown"}:
        return "soft_only"
    raise ValueError(f"Unknown gold route label: {label!r}")


def multiclass_cohen_kappa(left: list[str], right: list[str]) -> float | None:
    if len(left) != len(right):
        raise ValueError("Kappa label sequences must have equal length")
    if not left:
        return None
    labels = sorted(set(left) | set(right))
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / len(left)
    left_counts, right_counts = Counter(left), Counter(right)
    expected = sum(left_counts[label] * right_counts[label] for label in labels) / (len(left) ** 2)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def evaluate_router_annotations(
    examples: Iterable[Mapping[str, object]],
    annotations: Iterable[Mapping[str, object]],
) -> dict[str, object]:
    """Evaluate fine route labels and collapsed constraint policies.

    Annotations are analysis-only and consumed here, never by inference. If two
    independent labels are present, an adjudicated label is mandatory whenever
    they disagree.
    """

    example_by_id: dict[str, Mapping[str, object]] = {}
    for row in examples:
        question_id = str(row["question_id"])
        if question_id in example_by_id:
            raise ValueError(f"Duplicate example question_id: {question_id}")
        if str(row.get("split", "")) != "tune":
            raise ValueError("Router accuracy must be evaluated on the tune split")
        example_by_id[question_id] = row

    annotation_by_id: dict[str, Mapping[str, object]] = {}
    for row in annotations:
        question_id = str(row["question_id"])
        if question_id in annotation_by_id:
            raise ValueError(f"Duplicate routing annotation: {question_id}")
        annotation_by_id[question_id] = row
    if set(annotation_by_id) != set(example_by_id):
        raise ValueError(
            "Routing annotations must exactly cover the selected tune IDs; "
            f"missing={sorted(set(example_by_id) - set(annotation_by_id))[:5]}, "
            f"extra={sorted(set(annotation_by_id) - set(example_by_id))[:5]}"
        )

    gold_labels: list[str] = []
    predicted_labels: list[str] = []
    annotator_1: list[str] = []
    annotator_2: list[str] = []
    rows: list[dict[str, object]] = []
    for question_id, example in sorted(example_by_id.items()):
        annotation = annotation_by_id[question_id]
        first = str(annotation.get("annotator_1_route_label", "")).strip()
        second = str(annotation.get("annotator_2_route_label", "")).strip()
        adjudicated = str(annotation.get("adjudicated_route_label", "")).strip()
        for label in (first, second, adjudicated):
            if label and label not in ROUTE_LABELS:
                raise ValueError(f"Invalid route label for {question_id}: {label!r}")
        if not first:
            raise ValueError(f"Missing annotator_1_route_label for {question_id}")
        if second and second != first and not adjudicated:
            raise ValueError(f"Disagreeing route labels require adjudication for {question_id}")
        gold = adjudicated or second or first
        decision = route_question(str(example["question"]))
        stored_policy = str(example.get("pred_constraint_policy", ""))
        if stored_policy and stored_policy != decision.policy:
            raise ValueError(
                f"Stored policy for {question_id} was produced by a different router version"
            )
        gold_labels.append(gold)
        predicted_labels.append(decision.predicted_surface_type)
        if second:
            annotator_1.append(first)
            annotator_2.append(second)
        rows.append(
            {
                "question_id": question_id,
                "dataset": example.get("dataset", ""),
                "gold_route_label": gold,
                "predicted_route_label": decision.predicted_surface_type,
                "gold_constraint_policy": label_to_policy(gold),
                "predicted_constraint_policy": decision.policy,
                "matched_rule": decision.matched_rule,
                "route_label_correct": gold == decision.predicted_surface_type,
                "constraint_policy_correct": label_to_policy(gold) == decision.policy,
            }
        )

    label_confusion = {
        gold: {
            predicted: sum(
                row["gold_route_label"] == gold and row["predicted_route_label"] == predicted
                for row in rows
            )
            for predicted in ROUTE_LABELS
        }
        for gold in ROUTE_LABELS
    }
    policies = ("comparison", "entity_path", "soft_only")
    policy_confusion = {
        gold: {
            predicted: sum(
                row["gold_constraint_policy"] == gold
                and row["predicted_constraint_policy"] == predicted
                for row in rows
            )
            for predicted in policies
        }
        for gold in policies
    }
    return {
        "n_questions": len(rows),
        "route_label_accuracy": sum(bool(row["route_label_correct"]) for row in rows) / len(rows),
        "constraint_policy_accuracy": sum(bool(row["constraint_policy_correct"]) for row in rows)
        / len(rows),
        "gold_route_label_support": dict(sorted(Counter(gold_labels).items())),
        "predicted_route_label_support": dict(sorted(Counter(predicted_labels).items())),
        "gold_policy_support": dict(
            sorted(Counter(str(row["gold_constraint_policy"]) for row in rows).items())
        ),
        "predicted_policy_support": dict(
            sorted(Counter(str(row["predicted_constraint_policy"]) for row in rows).items())
        ),
        "route_label_confusion": label_confusion,
        "constraint_policy_confusion": policy_confusion,
        "n_double_annotated": len(annotator_1),
        "route_label_cohen_kappa": multiclass_cohen_kappa(annotator_1, annotator_2),
        "per_question": rows,
        "leakage_boundary": (
            "annotations are read only by evaluation; router signature accepts question text only"
        ),
    }
