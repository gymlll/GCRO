"""Prove cached KG parser equivalence offline; never import or migrate artifacts."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
import tarfile
from dataclasses import asdict
from itertools import zip_longest
from pathlib import Path
from typing import Any

ROOT = Path("/data/gaiyiming/gcro_tcss_revision_20260905")
SCOPES = (
    ("2wikimultihopqa", "tune", 500),
    ("hotpotqa", "gate_hotpotqa", 300),
    ("hotpotqa", "tune", 174),
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _lines(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def _extract_sources(archive: Path, destination: Path) -> Path:
    destination.mkdir(exist_ok=False)
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            relative = Path(member.name)
            if relative.parts[:2] not in {("code", "src"), ("code", "configs")}:
                continue
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Source archive contains an unsafe path")
            target = destination / relative
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, target.open("xb") as output:
                    output.write(source.read())
            else:
                raise ValueError("Source archive contains a non-file asset")
    return destination / "code"


def _parser_remainder(path: Path) -> str:
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if not (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in {"parse_document_extraction", "_entity_name"}
        )
        and not (
            isinstance(node, ast.ImportFrom)
            and node.module == "text"
            and node.level == 2
            and [alias.name for alias in node.names] == ["normalize_entity"]
        )
    ]
    return ast.dump(tree, include_attributes=False)


def replay_record(item: dict[str, Any], config: Any, code_root: Path) -> dict[str, Any]:
    """Parse every attempt and rerun extraction/graph assembly with cached responses."""
    from gcro.exceptions import StructuredOutputError
    from gcro.kg import DocumentGraphExtractor, GraphBuilder, QueryGraphBuilder
    from gcro.kg.extraction import parse_document_extraction
    from gcro.kg.grammar import load_document_extraction_grammar
    from gcro.models.base import GenerationResponse
    from gcro.serde import analysis_from_dict
    from gcro.types import Document

    record = item["record"]
    documents = record["graph"]["metadata"]["document_extractions"]
    max_triples = int(config.require("kg.max_triples_per_document"))
    outcomes, mismatches, rebuilt_documents = [], [], []
    grammar = load_document_extraction_grammar(
        code_root / config.require("kg.structured_output_grammar"),
        max_triples=max_triples,
    )

    class CachedGateway:
        def __init__(self, attempts):
            self.attempts, self.position = attempts, 0

        def generate(self, request):
            if self.position >= len(self.attempts):
                raise ValueError("Replay requested an additional uncached model response")
            attempt = self.attempts[self.position]
            self.position += 1
            if (
                request.request_id != attempt["request_id"]
                or request.model_id != attempt["model_id"]
            ):
                raise ValueError("Replay request identity differs from recorded request")
            return GenerationResponse(
                request_id=attempt["request_id"],
                model_id=attempt["model_id"],
                text=attempt["raw_text"],
                input_tokens=attempt["input_tokens"],
                output_tokens=attempt["output_tokens"],
                latency_seconds=attempt["latency_seconds"],
                finish_reason=attempt["finish_reason"],
            )

    for document in documents:
        for index, attempt in enumerate(document["attempts"]):
            text = attempt["raw_text"]
            raw_sha = hashlib.sha256(text.encode()).hexdigest()
            if raw_sha != attempt["raw_text_sha256"] or attempt["repair_index"] != index:
                raise ValueError("Checkpoint response trace has an invalid SHA or repair sequence")
            identity = {
                "scope": item["scope"],
                "question_id": record["question_id"],
                "document_id": document["document_id"],
                "repair_index": index,
                "request_id": attempt["request_id"],
                "raw_text_sha256": raw_sha,
            }
            try:
                parsed = parse_document_extraction(text, document["document_id"], max_triples)
                outcome = {"status": "parsed", "parsed": asdict(parsed)}
                observed_error = None
            except StructuredOutputError as exc:
                outcome = {
                    "status": "structured_output_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                observed_error = str(exc)
            if observed_error != attempt["validation_error"]:
                mismatches.append(
                    {
                        **identity,
                        "reason": "stored_validation_error_differs",
                        "stored": attempt["validation_error"],
                        "observed": observed_error,
                    }
                )
            outcomes.append({"identity": identity, "outcome": outcome})
        gateway = CachedGateway(document["attempts"])
        source = item["documents"][document["document_id"]]
        extractor = DocumentGraphExtractor(
            gateway,
            model_id=config.require("kg.extractor_model"),
            max_output_tokens=int(config.require("kg.max_output_tokens")),
            max_triples=max_triples,
            max_repairs=int(config.require("kg.max_repair_attempts")),
            seed=int(config.require("seed")),
            response_grammar=grammar,
        )
        try:
            rebuilt = extractor.extract(record["question_id"], Document(**source))
            if gateway.position != len(document["attempts"]) or asdict(rebuilt) != document:
                mismatches.append(
                    {
                        "document_id": document["document_id"],
                        "reason": "reconstructed_document_differs",
                    }
                )
            rebuilt_documents.append(rebuilt)
        except Exception as exc:
            mismatches.append(
                {
                    "document_id": document["document_id"],
                    "reason": "document_replay_exception",
                    "error": str(exc),
                }
            )
    rebuilt_payload_sha = None
    if len(rebuilt_documents) == len(documents):
        graph = GraphBuilder().build(
            record["question_id"],
            record["graph"]["extractor_id"],
            rebuilt_documents,
            {key: doc["text"] for key, doc in item["documents"].items()},
        )
        # These five fields were attached by core.py after GraphBuilder. Preserve
        # their original values, including query grammar provenance; do not invent
        # replacement metadata or rerun any query-analysis model request.
        for key in (
            "dataset",
            "split",
            "retriever",
            "document_grammar_asset",
            "query_grammar_directory",
        ):
            graph.metadata[key] = record["graph"]["metadata"][key]
        query = config.require("query_graph")
        query_graph = QueryGraphBuilder(
            bfs_hops=int(query["bfs_hops"]),
            maximum_path_length=int(query["maximum_path_length"]),
            maximum_paths=int(query["maximum_paths"]),
            seed_match_threshold=float(query["seed_match_threshold"]),
        ).build(graph, analysis_from_dict(record["analysis"]))
        rebuilt_payload = {
            "question_id": record["question_id"],
            "analysis": record["analysis"],
            "graph": asdict(graph),
            "query_graph": asdict(query_graph),
        }
        rebuilt_payload_sha = semantic_sha(rebuilt_payload)
        if rebuilt_payload != record:
            mismatches.append({"reason": "reconstructed_graph_stage_payload_differs"})
    return {
        "scope": item["scope"],
        "question_id": record["question_id"],
        "attempts": outcomes,
        "mismatches": mismatches,
        "rebuilt_payload_sha256": rebuilt_payload_sha,
        "original_payload_sha256": semantic_sha(record),
    }


def _worker(code_root: Path, inputs: Path, output: Path) -> None:
    sys.path.insert(0, str(code_root / "src"))
    import gcro.kg.extraction as extraction
    from gcro.config import ExperimentConfig

    module_path = Path(extraction.__file__).resolve()
    if module_path != (code_root / "src/gcro/kg/extraction.py").resolve():
        raise ValueError("Worker did not load its isolated parser")
    config = ExperimentConfig.from_files(code_root / "configs/base.yaml")
    with output.open("x", encoding="utf-8") as handle:
        for item in _lines(inputs):
            result = replay_record(item, config, code_root)
            handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
    _write(
        output.with_suffix(".identity.json"),
        {
            "parser_path": str(module_path),
            "parser_sha256": sha(module_path),
            "python_executable": sys.executable,
            "model_service_calls": 0,
        },
    )


def compare_results(old: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    if (old["scope"], old["question_id"]) != (current["scope"], current["question_id"]):
        raise ValueError("Worker question ordering differs")
    comparisons = []
    for before, after in zip_longest(old["attempts"], current["attempts"]):
        equal = before == after
        identity = (before or after)["identity"]
        comparisons.append(
            {
                **identity,
                "equivalent": equal,
                "old_outcome_sha256": semantic_sha(before["outcome"]) if before else None,
                "current_outcome_sha256": semantic_sha(after["outcome"]) if after else None,
                "old_status": before["outcome"]["status"] if before else None,
                "current_status": after["outcome"]["status"] if after else None,
                **({"old": before, "current": after} if not equal else {}),
            }
        )
    return {
        "scope": old["scope"],
        "question_id": old["question_id"],
        "attempts": comparisons,
        "old_mismatches": old["mismatches"],
        "current_mismatches": current["mismatches"],
        "original_payload_sha256": old["original_payload_sha256"],
        "old_rebuilt_payload_sha256": old["rebuilt_payload_sha256"],
        "current_rebuilt_payload_sha256": current["rebuilt_payload_sha256"],
        "equivalent": all(row["equivalent"] for row in comparisons)
        and not old["mismatches"]
        and not current["mismatches"]
        and old["rebuilt_payload_sha256"]
        == current["rebuilt_payload_sha256"]
        == old["original_payload_sha256"]
        == current["original_payload_sha256"],
    }


def prove(
    root: Path, old_archive: Path, old_freeze: Path, current_code: Path, output: Path
) -> dict:
    from gcro.config import ExperimentConfig
    from gcro.data import load_id_selection, selection_path
    from gcro.experiments.core import load_retrieval_hits
    from gcro.io import validate_artifact, write_json_artifact
    from gcro.store import QuestionArtifactStore

    if output.exists() or output.with_suffix(output.suffix + ".manifest.json").exists():
        raise FileExistsError("Refusing to replace an existing compatibility proof")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = output.parent / "parser_replay"
    work.mkdir(exist_ok=False)
    old_code = _extract_sources(old_archive, work / "old_sources")
    freeze_manifest = validate_artifact(old_freeze)
    if freeze_manifest.stage != "snapshot_campaign_inputs":
        raise ValueError("Old freeze is not a valid input snapshot")
    inventory = {row["path"]: row for row in _load(old_freeze)["code_inventory"]}
    scientific_drift = []
    source_files = {}
    for relative, frozen in inventory.items():
        if not relative.startswith(("src/", "configs/")):
            continue
        if sha(old_code / relative) != frozen["sha256"]:
            raise ValueError(f"Archived source does not match old freeze: {relative}")
        source_files[str(old_code / relative)] = sha(old_code / relative)
        source_files[str(current_code / relative)] = sha(current_code / relative)
        if (
            relative != "src/gcro/kg/extraction.py"
            and sha(current_code / relative) != frozen["sha256"]
        ):
            scientific_drift.append(relative)
    parser_relative = Path("src/gcro/kg/extraction.py")
    if _parser_remainder(old_code / parser_relative) != _parser_remainder(
        current_code / parser_relative
    ):
        scientific_drift.append("extraction.py outside document parser/normalization validator")
    if scientific_drift:
        raise ValueError(f"Changes exceed the parser compatibility scope: {scientific_drift}")

    config = ExperimentConfig.from_files(old_code / "configs/base.yaml")
    inputs = work / "records_to_replay.jsonl"
    files: dict[str, str] = source_files

    def bind(path):
        files[str(path)] = sha(path)

    for path in (
        old_archive,
        old_freeze,
        old_freeze.with_suffix(old_freeze.suffix + ".manifest.json"),
        old_code / parser_relative,
        current_code / parser_relative,
        Path(__file__).resolve(),
    ):
        bind(path)
    coverage = []
    with inputs.open("x", encoding="utf-8") as handle:
        for dataset, selection, count in SCOPES:
            scope = f"{dataset}/{selection}"
            data_root = root / "artifacts/data"
            id_path = selection_path(data_root, dataset, selection)
            ids = load_id_selection(id_path)
            expected_ids = ids.question_ids[:count]
            if len(expected_ids) != count:
                raise ValueError(f"Frozen selection is too short: {scope}")
            prepared = data_root / dataset / "prepared" / f"{ids.root_split}.jsonl"
            retrieval = root / "artifacts/retrieval/bm25" / dataset / f"{selection}.jsonl"
            for path in (prepared, retrieval):
                validate_artifact(path)
                bind(path)
                bind(path.with_suffix(path.suffix + ".manifest.json"))
            bind(id_path)
            upstream = {
                "prepared": sha(prepared),
                "id_selection": sha(id_path),
                "retrieval": sha(retrieval),
            }
            stage_config = {
                "config_hash": config.hash,
                "dataset": dataset,
                "selection": selection,
                "retriever": "bm25",
                "kg": config.require("kg"),
                "query_graph": config.require("query_graph"),
                "input_hashes": upstream,
            }
            stage_root = (
                root
                / "artifacts/graphs"
                / config.require("kg.cache_namespace")
                / "bm25"
                / dataset
                / selection
            )
            graph_store = QuestionArtifactStore(stage_root, stage="extract_kg", config=stage_config)
            usage_store = QuestionArtifactStore(
                stage_root / "usage", stage="extract_kg_usage", config=stage_config
            )
            expected_names = {graph_store._path(qid).name for qid in expected_ids}
            for store in (graph_store, usage_store):
                if {path.name for path in store.items_root.glob("*.json")} != expected_names:
                    raise ValueError(f"Checkpoint set is not the exact approved prefix: {scope}")
            records, usage_rows = [], []
            document_count = attempt_count = 0
            hits = load_retrieval_hits(retrieval)
            for qid in expected_ids:
                record = graph_store.get(qid)
                usage = usage_store.get(qid)
                if record["question_id"] != qid or any(row["question_id"] != qid for row in usage):
                    raise ValueError("Checkpoint question identity mismatch")
                for store in (graph_store, usage_store):
                    bind(store._path(qid))
                docs = record["graph"]["metadata"]["document_extractions"]
                if [doc["document_id"] for doc in docs] != [hit.document_id for hit in hits[qid]]:
                    raise ValueError("Document extraction order differs from frozen retrieval")
                document_count += len(docs)
                attempt_count += sum(len(doc["attempts"]) for doc in docs)
                item = {
                    "scope": scope,
                    "record": record,
                    "documents": {
                        hit.document_id: {
                            "document_id": hit.document_id,
                            "title": hit.title,
                            "text": hit.text,
                        }
                        for hit in hits[qid]
                    },
                }
                handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
                records.append(record)
                usage_rows.extend(usage)
            finalized = count == len(ids.question_ids)
            for filename, expected in (("records.jsonl", records), ("usage.jsonl", usage_rows)):
                path = stage_root / filename
                if finalized:
                    manifest = validate_artifact(path, expected_config=stage_config)
                    if list(_lines(path)) != expected or manifest.record_count != len(expected):
                        raise ValueError(f"Finalized artifact differs from checkpoints: {path}")
                    if filename == "records.jsonl" and manifest.input_hashes != upstream:
                        raise ValueError("Graph manifest upstream hashes differ")
                    bind(path)
                    bind(path.with_suffix(path.suffix + ".manifest.json"))
                elif path.exists() or path.with_suffix(path.suffix + ".manifest.json").exists():
                    raise ValueError("Partial Hotpot tune prefix must not have a finalized output")
            coverage.append(
                {
                    "dataset": dataset,
                    "selection": selection,
                    "submitted_questions": count,
                    "selection_question_count": len(ids.question_ids),
                    "selection_complete": finalized,
                    "ordered_question_ids_sha256": semantic_sha(expected_ids),
                    "documents": document_count,
                    "document_attempts": attempt_count,
                }
            )
    if sum(row["document_attempts"] for row in coverage) != 4868:
        raise ValueError("Document-attempt coverage differs from the approved 4,868 attempts")
    bind(inputs)
    children = []
    for label, source in (("old", old_code), ("current", current_code)):
        destination = work / f"{label}.jsonl"
        log = (work / f"{label}.log").open("x")
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--code-root",
            str(source),
            "--inputs",
            str(inputs),
            "--output",
            str(destination),
        ]
        children.append(
            (label, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log)
        )
    worker_failures = []
    for label, child, log in children:
        code = child.wait()
        log.close()
        if code != 0:
            worker_failures.append(label)
    if worker_failures:
        raise RuntimeError(f"Replay workers failed: {worker_failures}; inspect logs in {work}")
    comparisons = []
    for old, current in zip_longest(_lines(work / "old.jsonl"), _lines(work / "current.jsonl")):
        if old is None or current is None:
            raise ValueError("Worker coverage differs")
        comparisons.append(compare_results(old, current))
    changed_inputs = [name for name, expected in files.items() if sha(Path(name)) != expected]
    passed = (
        len(comparisons) == 974
        and all(row["equivalent"] for row in comparisons)
        and not changed_inputs
    )
    for label in ("old", "current"):
        bind(work / f"{label}.jsonl")
        bind(work / f"{label}.identity.json")
    report = {
        "status": "passed" if passed else "failed",
        "stage": "kg_parser_compatibility_replay",
        "purpose": "offline compatibility evidence only; no artifact migration or relabeling",
        "source_snapshot_path": str(old_freeze),
        "source_snapshot_sha256": sha(old_freeze),
        "source_archive_path": str(old_archive),
        "source_archive_sha256": sha(old_archive),
        "old_parser_sha256": sha(old_code / parser_relative),
        "new_parser_sha256": sha(current_code / parser_relative),
        "replay_script_path": str(Path(__file__).resolve()),
        "replay_script_sha256": sha(Path(__file__).resolve()),
        "old_freeze_path": str(old_freeze),
        "old_freeze_sha256": sha(old_freeze),
        "old_source_archive_sha256": sha(old_archive),
        "old_parser": _load(work / "old.identity.json"),
        "current_parser": _load(work / "current.identity.json"),
        "scientific_source_changes_outside_parser": scientific_drift,
        "coverage": coverage,
        "submitted_questions": len(comparisons),
        "checkpoint_count": len(comparisons),
        "attempt_count": sum(len(row["attempts"]) for row in comparisons),
        "changed_attempt_count": sum(
            not attempt["equivalent"] for row in comparisons for attempt in row["attempts"]
        ),
        "document_attempts": sum(len(row["attempts"]) for row in comparisons),
        "equivalent_questions": sum(row["equivalent"] for row in comparisons),
        "changed_inputs_during_replay": changed_inputs,
        "excluded": (
            "unsubmitted failed Hotpot tune question 175 "
            "and all uncommitted in-flight journal outputs"
        ),
        "preserved": (
            "original query analysis and core provenance metadata; raw responses and measured usage"
        ),
        "graph_validation": (
            "DocumentGraphExtractor cached-response replay, "
            "GraphBuilder and QueryGraphBuilder reconstruction"
        ),
        "model_service_calls": 0,
        "input_files": [
            {"path": name, "sha256": value, "size_bytes": Path(name).stat().st_size}
            for name, value in sorted(files.items())
        ],
        "differences": [row for row in comparisons if not row["equivalent"]],
        "questions": comparisons,
    }
    write_json_artifact(
        output,
        report,
        stage="kg_parser_compatibility_replay",
        config={"scope": list(SCOPES), "expected_document_attempts": 4868},
        input_hashes={
            "old_freeze": sha(old_freeze),
            "old_source_archive": sha(old_archive),
            "old_parser": sha(old_code / parser_relative),
            "current_parser": sha(current_code / parser_relative),
            "replay_inputs": sha(inputs),
        },
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--inputs", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--campaign-root", type=Path, default=ROOT)
    parser.add_argument(
        "--old-archive",
        type=Path,
        default=ROOT / "evidence/input_freeze/formal_sources_launch_v4.tar.gz",
    )
    parser.add_argument(
        "--old-freeze",
        type=Path,
        default=ROOT / "evidence/input_freeze/formal_campaign_inputs.launch_v4.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "evidence/compatible_import/launch_v4_to_v5/parser_equivalence.json",
    )
    args = parser.parse_args()
    if args.worker:
        _worker(args.code_root.resolve(), args.inputs, args.output)
        return
    report = prove(
        args.campaign_root.resolve(),
        args.old_archive.resolve(),
        args.old_freeze.resolve(),
        args.code_root.resolve(),
        args.output.resolve(),
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "submitted_questions",
                    "document_attempts",
                    "equivalent_questions",
                )
            }
        )
    )
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
