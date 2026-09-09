from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from gcro.candidates.parser import CANDIDATE_PARSE_PROTOCOL, recover_truncated_candidate
from gcro.io import file_sha256, read_json, write_artifact, write_json_artifact
from gcro.kg.builder import GraphBuilder
from gcro.kg.extraction import DocumentExtraction
from scripts.build_experiment_report import build_report, render_markdown


def _fixture(root: Path) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name in ("config", "matrix", "dag"):
        path = root / f"{name}.yaml"
        path.write_text(f"{name}: fixture\n")
        sources[name] = path
    qa = root / "results" / "qa.json"
    write_json_artifact(
        qa,
        {
            "groups": [
                {
                    "dataset": "hotpotqa",
                    "method": "gcro",
                    "selection": "test",
                    "exact_match": 0.0,
                    "token_f1": 0.125,
                    "ci_lower": -0.2,
                    "ci_upper": -0.01,
                }
            ]
        },
        stage="evaluate_predictions",
        config={},
    )
    commands = [
        {
            "task_id": f"task_{phase}",
            "phase": phase,
            "execution_policy": "automatic",
            "outputs": [{"path": str(qa), "stage": "evaluate_predictions"}],
            "required_inputs": [],
            "condition": None,
        }
        for phase in ("D", "E", "F")
    ]
    commands.append(
        {
            "task_id": "human_kg",
            "phase": "F",
            "execution_policy": "human_blocked",
            "outputs": [
                {
                    "path": str(root / "results" / "human.json"),
                    "stage": "evaluate_kg_human_precision",
                }
            ],
        }
    )
    gates = []
    for index in (1, 2, 3):
        path = root / "results" / f"gate{index}.json"
        write_json_artifact(
            path,
            {"gate": f"gate{index}", "decision": {"status": "pivot"}},
            stage="evaluate_gate_decision",
            config={},
        )
        gates.append({"path": str(path), "stage": "evaluate_gate_decision"})
    plan = root / "plans" / "all.json"
    write_json_artifact(
        plan,
        {
            "artifact_kind": "gcro_post_gate_full_campaign_plan",
            "commands": commands,
            "gate_inputs": gates,
            "paths": {"root": str(root), **{key: str(value) for key, value in sources.items()}},
            "configuration": {
                "base_sha256": file_sha256(sources["config"]),
                "matrix_sha256": file_sha256(sources["matrix"]),
                "dag_sha256": file_sha256(sources["dag"]),
            },
        },
        stage="full_campaign_plan",
        config={},
    )
    return plan, qa


def test_report_keeps_zero_and_negative_results_without_synthesizing_humans(tmp_path: Path) -> None:
    plan, _ = _fixture(tmp_path)
    model = tmp_path / "model_annotations" / "auxiliary.json"
    write_json_artifact(model, {"precision": 0.9}, stage="evaluate_kg_human_precision", config={})
    report = build_report(tmp_path, [plan], [model])

    assert report["status"] == "automatic_complete"
    assert report["human_task_counts"] == {"human_not_supplied": 1}
    assert any(row["value"] == -0.2 for row in report["measurements"])
    assert any(
        row["metric"].endswith("exact_match") and row["value"] == 0.0
        for row in report["measurements"]
    )
    assert "KG人工精度" not in report["family_artifact_counts"]
    assert report["model_assisted_reports"][0]["label_source"] == "model_assisted_not_human"
    assert any(row["family"] == "模型辅助标注" for row in report["measurements"])
    assert "pivot" in render_markdown(report)


def test_missing_or_changed_outputs_never_become_final_results(tmp_path: Path) -> None:
    plan, qa = _fixture(tmp_path)
    qa.write_text('{"groups": [{"exact_match": 1.0}]}')
    report = build_report(tmp_path, [plan], [])

    assert report["status"] == "in_progress"
    assert "进展" in report["title"]
    assert not any(row["family"] == "QA" for row in report["measurements"])


def test_unplanned_smoke_results_are_not_scientific_evidence(tmp_path: Path) -> None:
    plan, _ = _fixture(tmp_path)
    smoke = tmp_path / "results" / "smoke" / "qa.json"
    write_json_artifact(smoke, {"exact_match": 1.0}, stage="evaluate_predictions", config={})
    report = build_report(tmp_path, [plan], [])

    assert not any(row["artifact"] == str(smoke) for row in report["measurements"])
    assert any(
        row["path"] == str(smoke) and row["status"] == "unplanned" for row in report["artifacts"]
    )
    no_plan = build_report(tmp_path, [], [])
    assert no_plan["status"] == "in_progress"
    assert not no_plan["measurements"]


def _add_baseline_results(root: Path, plan: Path, *, infrastructure_error: bool = False) -> Path:
    rows = []
    native_failure = {
        "method_failure": True,
        "failure_kind": "native_empty_graph",
        "native_query_skipped": True,
        "native_graph_construction_succeeded": False,
        "native_failure_errors": ["native entity extraction produced no entities"],
        "abstained": True,
    }
    if infrastructure_error:
        native_failure["failure_kind"] = "http_error"
    for index, metadata in enumerate(
        (native_failure, {"native_no_answer": True, "abstained": True}, {}, {})
    ):
        rows.append(
            {
                "question_id": f"q{index}",
                "dataset": "hotpotqa",
                "model_id": "llama3-8b-instruct",
                "method": "graphrag_adapted",
                "retriever": "bm25",
                "selection": "test",
                "replicate_id": "deterministic",
                "answer": "answer" if index == 2 else "unknown",
                "metadata": metadata,
            }
        )
    source = root / "results" / "baselines.jsonl"
    write_artifact(source, rows, stage="run_baselines", config={})
    payload = read_json(plan)
    payload["commands"][0]["outputs"].append({"path": str(source), "stage": "run_baselines"})
    write_json_artifact(plan, payload, stage="full_campaign_plan", config={})
    return source


def test_native_graph_failures_and_no_answers_keep_denominator_and_provenance(
    tmp_path: Path,
) -> None:
    plan, _ = _fixture(tmp_path)
    source = _add_baseline_results(tmp_path, plan)
    report = build_report(tmp_path, [plan], [])

    assert report["status"] == "automatic_complete"
    assert len(report["baseline_outcomes"]) == 1
    outcome = report["baseline_outcomes"][0]
    assert outcome["denominator_questions"] == 4
    assert outcome["method_failure_count"] == 1
    assert outcome["native_empty_graph_count"] == 1
    assert outcome["native_query_skipped_count"] == 1
    assert outcome["native_no_answer_count"] == 1
    assert outcome["native_no_answer_rate"] == 0.25
    assert outcome["failure_or_native_no_answer_rate"] == 0.5
    assert outcome["artifact"] == str(source)
    assert outcome["artifact_sha256"] == file_sha256(source)
    assert "空图失败" in render_markdown(report)


def test_infrastructure_failure_cannot_be_reported_as_algorithmic_abstention(
    tmp_path: Path,
) -> None:
    plan, _ = _fixture(tmp_path)
    source = _add_baseline_results(tmp_path, plan, infrastructure_error=True)
    report = build_report(tmp_path, [plan], [])

    assert report["status"] == "in_progress"
    assert not report["baseline_outcomes"]
    assert any(
        row["path"] == str(source) and row["status"] == "invalid" for row in report["artifacts"]
    )


def test_report_streams_planned_kg_failures_with_all_document_and_question_denominators(
    tmp_path: Path, monkeypatch,
) -> None:
    plan, _ = _fixture(tmp_path)
    failed = DocumentExtraction(
        "d1", [], [], 1, "bad repair", extraction_failed=True,
        status="structured_output_failed_after_repair", error="Malformed JSON",
        attempts=[
            {"validation_error": "Malformed JSON", "finish_reason": "length"},
            {"validation_error": "Malformed JSON", "finish_reason": "stop"},
        ],
    )
    empty = DocumentExtraction("d2", [], [], 0, "{}", attempts=[
        {"validation_error": None, "finish_reason": "stop"},
    ])
    graphs = [
        GraphBuilder().build("q1", "extractor", [failed, empty], {}),
        GraphBuilder().build("q2", "extractor", [empty], {}),
    ]
    source = tmp_path / "artifacts" / "kg" / "records.jsonl"
    analyses = [
        {
            "question_id": graph.question_id, "seed_mentions": [], "comparison": None,
            "metadata": {
                "query_analysis_protocol": "explicit_failed_query_analysis_after_fixed_repair_v1",
                "analysis_failed": index == 0,
                "analysis_status": (
                    "structured_output_failed_after_repair" if index == 0 else "success"
                ),
                "analysis_error": "Malformed JSON" if index == 0 else None,
                "json_repair_calls": 1 if index == 0 else 0,
                "analysis_attempts": [
                    {"raw_text": "malformed" if index == 0 else "{}",
                     "finish_reason": "length" if index == 0 else "stop",
                     "validation_error": "Malformed JSON" if index == 0 else None}
                ] * (2 if index == 0 else 1),
            },
        }
        for index, graph in enumerate(graphs)
    ]
    write_artifact(
        source, [
            {"question_id": graph.question_id, "graph": asdict(graph), "analysis": analysis}
            for graph, analysis in zip(graphs, analyses, strict=True)
        ],
        stage="extract_kg", config={},
        metadata={"dataset": "hotpotqa", "selection": "test", "retriever": "bm25"},
    )
    payload = read_json(plan)
    # The graph is a completed formal input even while its consuming QA task is pending.
    payload["commands"][0]["required_inputs"].append({"path": str(source), "stage": "extract_kg"})
    payload["commands"][0]["outputs"].append({"path": str(tmp_path / "missing.json")})
    write_json_artifact(plan, payload, stage="full_campaign_plan", config={})
    original_read_text = Path.read_text

    def guarded_read_text(path, *args, **kwargs):
        assert path != source, "KG raw response artifacts must be streamed"
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read_text)
    report = build_report(tmp_path, [plan], [])
    assert report["status"] == "in_progress"
    outcome = report["kg_extraction_outcomes"][0]
    assert outcome["denominator_questions"] == 2
    assert outcome["denominator_documents"] == 3
    assert outcome["failed_document_count"] == 1
    assert outcome["document_extraction_failure_rate"] == 1 / 3
    assert outcome["affected_question_rate"] == 0.5
    assert outcome["document_repair_rate"] == 1 / 3
    assert outcome["response_truncation_rate"] == 0.25
    assert outcome["artifact_sha256"] == file_sha256(source)
    assert outcome["dataset"] == "hotpotqa"
    assert "全部尝试抽取的检索文档" in render_markdown(report)
    query_outcome = report["query_analysis_outcomes"][0]
    assert query_outcome["denominator_questions"] == 2
    assert query_outcome["failed_question_count"] == 1
    assert query_outcome["query_analysis_failure_rate"] == 0.5
    assert query_outcome["query_analysis_repair_rate"] == 0.5
    assert query_outcome["artifact_sha256"] == file_sha256(source)
    assert "不能把格式失败造成的候选淘汰" in render_markdown(report)


def test_report_counts_saved_initial_and_regenerated_partial_candidates_with_scoped_denominators(
    tmp_path: Path,
) -> None:
    plan, _ = _fixture(tmp_path)
    source = _add_baseline_results(tmp_path, plan)
    from gcro.io import iter_jsonl

    records = list(iter_jsonl(source))
    for record in records:
        record.update(method="gcro", metadata={})
        record["candidates"] = [
            {"candidate_index": index, "generation_round": 0, "answer": "A", "metadata": {
                "candidate_parse_protocol": CANDIDATE_PARSE_PROTOCOL,
                "partial_serialization": False,
            }} for index in range(5)
        ]
    raw = '{"answer":"A","reasoning":"observed prefix'
    recovered = recover_truncated_candidate(
        raw, question_id=records[0]["question_id"], candidate_index=5,
        strategy="restricted_regeneration", generation_round=1, model_id="llama3-8b-instruct",
    )
    recovered.metadata.update(json_repair_calls=1, raw_generation_attempts=[
        {"raw_text": "malformed initial", "finish_reason": "length"},
        {"raw_text": raw, "finish_reason": "length"},
    ])
    records[0]["candidates"].append(asdict(recovered))
    write_artifact(source, records, stage="run_baselines", config={})
    report = build_report(tmp_path, [plan], [])
    outcome = report["candidate_serialization_outcomes"][0]
    assert outcome["denominator_candidates"] == 21
    assert outcome["denominator_questions"] == 4
    assert outcome["partial_serialization_count"] == 1
    assert outcome["partial_serialization_rate"] == 1 / 21
    assert outcome["affected_question_rate"] == 0.25
    assert outcome["incomplete_reasoning_count"] == 1
    assert outcome["recorded_initial_candidate_count"] == 20
    assert outcome["recorded_regeneration_candidate_count"] == 1
    assert outcome["partial_initial_candidate_count"] == 0
    assert outcome["partial_regeneration_candidate_count"] == 1
    assert outcome["is_campaign_wide_generation_rate"] is False
    assert outcome["artifact_sha256"] == file_sha256(source)
    assert "不能称为全 campaign" in render_markdown(report)
