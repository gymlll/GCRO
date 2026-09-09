#!/usr/bin/env python3
"""Audit recorded candidate JSON parsing without model calls or QA evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gcro.candidates import parser as candidate_parser
from gcro.evaluation.qa import normalize_answer
from gcro.io import file_sha256, stable_hash, write_json
from gcro.models.structured import extract_json_object
from gcro.prompting import STRATEGIES

STAGES = {"candidate_generation", "regeneration", "candidate_json_repair"}
MODELS = ("llama3-8b-instruct", "qwen2.5-7b-instruct", "qwen2.5-32b-instruct")
REPAIR = re.compile(r"^(.*)-repair-([1-9][0-9]*)$")
FIELDS = ("answer", "normalized_answer", "reasoning", "cited_document_ids", "supporting_entities")


def _smoke_path(value: Path) -> Path:
    path = value.expanduser().resolve()
    if "smoke" not in path.parts:
        raise ValueError(f"Offline replay paths must be in a smoke namespace: {path}")
    return path


def _baseline_fields(text: str, references: dict[str, str]) -> dict[str, Any]:
    """Independent field projection matching the prior complete-JSON contract."""
    value = extract_json_object(text)
    answer, reasoning = value.get("answer"), value.get("reasoning", "")
    if not isinstance(answer, str) or not answer.strip() or not isinstance(reasoning, str):
        raise ValueError("Invalid answer/reasoning field types")

    def strings(field: str) -> list[str]:
        items = value.get(field)
        if items is None:
            return []
        if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
            raise ValueError(f"Invalid {field} list")
        return [item.strip() for item in items if item.strip()]

    return {
        "answer": answer.strip(),
        "normalized_answer": normalize_answer(answer.strip()),
        "reasoning": reasoning.strip(),
        "cited_document_ids": [
            references.get(item, item) for item in strings("cited_document_ids")
        ],
        "supporting_entities": strings("supporting_entities"),
    }


def _references(source: Path, question_id: str) -> dict[str, str]:
    path = source / "questions" / stable_hash(question_id)[:24] / "retrieval.json"
    rows = sorted(json.loads(path.read_text()), key=lambda row: row["rank"])
    if [row["rank"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"Invalid saved retrieval ranks: {question_id}")
    if any(row["question_id"] != question_id for row in rows):
        raise ValueError("Cross-question saved retrieval")
    return {f"D{index}": row["document_id"] for index, row in enumerate(rows, start=1)}


def _parser_kwargs(request: dict[str, Any], references: dict[str, str]) -> dict[str, Any]:
    metadata = request["metadata"]
    return {
        "question_id": request["question_id"],
        "candidate_index": metadata["candidate_index"],
        "strategy": metadata["strategy"],
        "generation_round": metadata["generation_round"],
        "model_id": request["model_id"],
        "document_reference_map": references,
    }


def replay_model(root: Path, output: Path, recover: Any) -> dict[str, Any]:
    manifest = json.loads((root / "input_manifest.json").read_text())
    if not (root / "summary.json").is_file():
        raise ValueError(f"Source run must finish before immutable offline replay: {root}")
    expected_ids = manifest["selected_question_ids"]
    source = _smoke_path(Path(manifest["source_root"]))
    max_repairs = int(manifest["config"]["generation"]["max_json_repair_attempts"])
    model = manifest["model"]
    references = {qid: _references(source, qid) for qid in expected_ids}
    chains: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    responses = []
    transport_failures = []
    changed_complete_fields = []
    initial_slots = set()
    for path in sorted((root / "model_requests").glob("*/*.request.json")):
        request = json.loads(path.read_text())
        metadata = request.get("metadata", {})
        if metadata.get("stage") not in STAGES:
            continue
        if request["model_id"] != model or request["question_id"] not in expected_ids:
            raise ValueError(f"Unexpected model/question in journal: {path}")
        completion_path = path.with_name(path.name.replace(".request.json", ".completion.json"))
        if not completion_path.is_file():
            raise FileNotFoundError(f"Physical request has no completion evidence: {path}")
        completion = json.loads(completion_path.read_text())
        request_id = request["request_id"]
        match = REPAIR.fullmatch(request_id)
        base_id, repair_index = (match.group(1), int(match.group(2))) if match else (request_id, 0)
        if (metadata["stage"] == "candidate_json_repair") != bool(repair_index):
            raise ValueError(f"Repair identity and stage disagree: {path}")
        if repair_index > max_repairs:
            raise ValueError("Recorded chain exceeded its frozen repair budget")
        record = {
            "request_id": request_id,
            "base_request_id": base_id,
            "repair_index": repair_index,
            "request_path": str(path),
            "completion_path": str(completion_path),
            "question_id": request["question_id"],
            "model_id": model,
            "strategy": metadata["strategy"],
            "method": metadata["method"],
            "generation_round": metadata["generation_round"],
            "candidate_index": metadata["candidate_index"],
            "usage": completion.get("usage"),
            "http_attempt": request["attempt"],
        }
        raw = json.loads(completion["response_body"]) if completion.get("response_body") else {}
        if completion.get("http_status") != 200 or not raw.get("choices"):
            transport_failures.append({**record, "http_status": completion.get("http_status")})
            continue
        text = raw["choices"][0]["message"]["content"]
        record["finish_reason"] = raw["choices"][0].get("finish_reason")
        record["raw_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        kwargs = _parser_kwargs(request, references[request["question_id"]])
        try:
            expected_fields = _baseline_fields(text, kwargs["document_reference_map"])
            record["prior_complete_parser_valid"] = True
        except Exception as exc:
            expected_fields = None
            record["prior_complete_parser_valid"] = False
            record["prior_parse_error"] = str(exc)
        try:
            candidate = candidate_parser.parse_candidate(text, **kwargs)
            current_fields = {field: getattr(candidate, field) for field in FIELDS}
            record["complete_parser_valid"] = True
            unchanged = current_fields == expected_fields and candidate.raw_text == text
            record["complete_fields_and_raw_unchanged"] = unchanged
            if not unchanged:
                changed_complete_fields.append(
                    {**record, "before": expected_fields, "after": current_fields}
                )
        except Exception as exc:
            record["complete_parser_valid"] = False
            record["current_parse_error"] = str(exc)
            if expected_fields is not None:
                changed_complete_fields.append(record)
        responses.append(record)
        previous = chains[base_id].get(repair_index)
        if previous is not None:
            raise ValueError(
                f"Multiple successful physical responses for one logical request: {request_id}"
            )
        chains[base_id][repair_index] = {"record": record, "text": text, "kwargs": kwargs}
        if repair_index == 0 and metadata["stage"] == "candidate_generation":
            initial_slots.add(
                (request["question_id"], metadata["method"], metadata["candidate_index"])
            )

    recovered = []
    unrecoverable = []
    solved_by_actual_repair = []
    chain_summaries = []
    for base_id, by_index in sorted(chains.items()):
        indices = sorted(by_index)
        if indices != list(range(max(indices) + 1)):
            raise ValueError(f"Missing initial/intermediate successful response in chain {base_id}")
        final_index = max(indices)
        initial, final = by_index[0], by_index[final_index]
        record = final["record"]
        summary = {
            "base_request_id": base_id,
            "final_request_id": record["request_id"],
            "question_id": record["question_id"],
            "model_id": model,
            "final_repair_index": final_index,
            "final_finish_reason": record["finish_reason"],
        }
        if record["complete_parser_valid"]:
            summary["status"] = "complete_output"
            if final_index > 0 and not initial["record"]["complete_parser_valid"]:
                solved_by_actual_repair.append(
                    {**summary, "initial_finish_reason": initial["record"]["finish_reason"]}
                )
                summary["status"] = "initial_invalid_resolved_by_actual_repair"
        else:
            eligible = (
                max_repairs > 0
                and final_index == max_repairs
                and record["finish_reason"] == "length"
                and all(not by_index[index]["record"]["complete_parser_valid"] for index in indices)
            )
            summary["partial_recovery_eligible"] = eligible
            if eligible:
                try:
                    candidate = recover(final["text"], **final["kwargs"])
                    if candidate.raw_text != final["text"]:
                        raise ValueError("Recovery changed original raw_text")
                    recovered.append(
                        {
                            **summary,
                            "candidate": asdict(candidate),
                            "request_path": record["request_path"],
                            "completion_path": record["completion_path"],
                        }
                    )
                    summary["status"] = "final_repair_length_prefix_recovered_offline"
                except Exception as exc:
                    summary.update(status="unrecoverable_final_output", error=str(exc))
                    unrecoverable.append(summary)
            else:
                summary["status"] = "unrecoverable_final_output_not_eligible"
                unrecoverable.append(summary)
        chain_summaries.append(summary)
    unobserved = [
        {"question_id": qid, "method": method, "candidate_index": index, "strategy": strategy}
        for qid in expected_ids
        for method in ("gcro", "multi_prompt_no_graph")
        for index, strategy in enumerate(STRATEGIES)
        if (qid, method, index) not in initial_slots
    ]
    report = {
        "model_id": model,
        "source_root": str(root),
        "source_questions": len(expected_ids),
        "recorded_http_candidate_responses": len(responses),
        "recorded_candidate_chains": len(chains),
        "complete_responses": sum(row["complete_parser_valid"] for row in responses),
        "complete_field_changes": changed_complete_fields,
        "initial_failures_resolved_by_actual_repair": solved_by_actual_repair,
        "partial_recovered_final_outputs": len(recovered),
        "unrecoverable_final_outputs": unrecoverable,
        "transport_failures": transport_failures,
        "unobserved_initial_candidate_slots": unobserved,
        "missing_later_strategies_were_not_generated_or_replayed": True,
        "offline_parsing_only_not_pipeline_or_qa": True,
    }
    write_json(output / model / "responses.json", responses)
    write_json(output / model / "chains.json", chain_summaries)
    write_json(output / model / "recovered_candidates.json", recovered)
    write_json(output / model / "summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    source, output = _smoke_path(args.source_root), _smoke_path(args.output_root)
    if source == output or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Replay source and output must be disjoint")
    if output.exists():
        raise FileExistsError(f"Use a new replay output root: {output}")
    recover = getattr(candidate_parser, "recover_truncated_candidate", None)
    if not callable(recover):
        raise RuntimeError("Strict EOF recovery parser is not ready")
    output.mkdir(parents=True)
    reports = [replay_model(source / model, output, recover) for model in MODELS]
    problematic = any(
        report["complete_field_changes"] or report["unrecoverable_final_outputs"]
        for report in reports
    )
    summary = {
        "purpose": "existing_journal_parsing_audit_only_not_pipeline_qa_or_formal_results",
        "status": "parsing_issues_remain" if problematic else "recorded_outputs_parse_or_recover",
        "new_model_calls": 0,
        "qa_evaluation": False,
        "missing_strategies_executed": False,
        "parser_source_sha256": file_sha256(candidate_parser.__file__),
        "replay_script_sha256": file_sha256(__file__),
        "models": reports,
    }
    write_json(output / "summary.json", summary)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "summary": str(output / "summary.json"),
                "new_model_calls": 0,
            }
        )
    )
    if problematic:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
