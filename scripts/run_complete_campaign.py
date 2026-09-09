#!/usr/bin/env python3
"""Supervise the frozen A--F campaign, conditional Gate expansions, and final report.

Every phase verifies the same input freeze before invoking its existing
orchestrator. This entry point creates no experiment variants or human labels.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from gcro.io import file_sha256, read_json, stable_hash, validate_artifact, write_json

CAMPAIGN_ROOT = Path("/data/gaiyiming/gcro_tcss_revision_20260905")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKERS = 32
ANNOTATION_WORKERS = 8
SMALL_MODEL = "qwen2.5-7b-instruct"
PACKET_STAGES = {
    "export_triple_audit_packet": "triple",
    "export_router_audit_packet": "router",
    "export_global_reliability_audit_packet": "reliability",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _gate_paths(root: Path, *, expanded: bool = False) -> dict[str, Path]:
    suffix = "_dev1000" if expanded else ""
    return {
        "gate1": root / "results" / "gates" / f"gate1_hotpotqa{suffix}.json",
        "gate2": root / "results" / "gates" / f"gate2_hotpotqa{suffix}.json",
        "gate3": root
        / "results"
        / "gates"
        / "gate3"
        / "hotpotqa"
        / f"decision{suffix}_small_reference_{SMALL_MODEL}.json",
    }


def _gate_status(path: Path) -> str:
    manifest = validate_artifact(path)
    if manifest.stage != "evaluate_gate_decision":
        raise ValueError(f"Unexpected Gate artifact stage: {path}")
    payload = read_json(path)
    status = payload.get("decision", {}).get("status")
    if status not in {"continue", "pivot", "diagnose", "inconclusive"}:
        raise ValueError(f"Missing or invalid Gate decision status: {path}")
    return str(status)


class Supervisor:
    def __init__(self, args: argparse.Namespace, *, root: Path = CAMPAIGN_ROOT) -> None:
        self.args = args
        self.root = root
        self.python = sys.executable
        self.state_root = root / "evidence" / "supervisor"
        self.attempt_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
        )
        self.attempt_root = self.state_root / "attempts" / self.attempt_id
        self.state: dict[str, Any] = {}
        self.expansions: dict[str, Path] = {}

    def command(self, script: str, *arguments: object) -> list[str]:
        return [self.python, str(PROJECT_ROOT / "scripts" / script), *map(str, arguments)]

    def _publish(self, event: str, **values: Any) -> None:
        entry = {"event": event, "at_utc": _now(), **values}
        self.state.update(values, updated_at_utc=entry["at_utc"])
        self.state.setdefault("events", []).append(entry)
        write_json(self.attempt_root / "state.json", self.state)
        write_json(self.state_root / "state.json", self.state)
        with (self.attempt_root / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        print(json.dumps(entry, ensure_ascii=False), flush=True)

    def _run(self, label: str, argv: list[str]) -> None:
        self._publish("stage_started", active_phase=label, status="running", active_argv=argv)
        wrapped = self.command(
            "run_with_evidence.py",
            "--ledger",
            self.root / "evidence" / "execution_receipts.jsonl",
            "--log-dir",
            self.root / "logs" / "supervisor",
            "--name",
            f"{self.attempt_id}.{label}",
            "--",
            *argv,
        )
        result = subprocess.run(wrapped, cwd=PROJECT_ROOT, shell=False, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"Stopped at {label}: child exited {result.returncode}")
        self._publish("stage_finished", active_phase=label, return_code=0)

    def _verify(self, label: str) -> None:
        if file_sha256(self.args.snapshot) != self.state["identity"]["snapshot_sha256"]:
            raise ValueError("The supervisor input freeze changed during execution")
        output = self.attempt_root / "verifications" / f"{label}.json"
        self._run(
            f"verify_{label}",
            self.command(
                "verify_campaign_input_freeze.py",
                "--snapshot",
                self.args.snapshot,
                "--output",
                output,
            ),
        )
        manifest = validate_artifact(output)
        if (
            manifest.stage != "verify_campaign_input_freeze"
            or read_json(output).get("status") != "passed"
        ):
            raise ValueError(f"Phase {label} lacks a successful input-freeze verification")

    def _phase(self, label: str, argv: list[str]) -> None:
        self._verify(label)
        plan = self.attempt_root / "plans" / f"{label}.json"
        argv.extend(["--plan-output", str(plan)])
        if self.args.resume:
            argv.append("--resume")
        self._run(label, argv)

    def _pre_gate_args(self, phase: str, *, gate: str | None = None) -> list[str]:
        argv = self.command("run_campaign.py", "--phase", phase, "--workers", WORKERS)
        if gate is not None:
            argv += [
                "--mode",
                f"{gate}-inconclusive-expansion",
                f"--initial-{gate}-decision",
                str(_gate_paths(self.root)[gate]),
            ]
        if gate in (None, "gate3"):
            argv += [
                "--gate3-small-reference-model",
                SMALL_MODEL,
                "--official-adapter-config",
                str(self.args.official_config),
            ]
        return argv

    def _full_args(self, phase: str) -> list[str]:
        argv = self.command(
            "run_full_campaign.py",
            "--phase",
            phase,
            "--workers",
            WORKERS,
            "--official-config",
            self.args.official_config,
        )
        for gate, path in sorted(self.expansions.items()):
            argv += [f"--{gate}-expansion-decision", str(path)]
        return argv

    def _annotations(self, plan: Path) -> list[Path]:
        packets: dict[str, Path] = {}
        for command in read_json(plan)["commands"]:
            for output in command["outputs"]:
                kind = PACKET_STAGES.get(output.get("stage"))
                if kind is not None:
                    path = Path(output["path"]).resolve()
                    path.relative_to(self.root)
                    manifest = validate_artifact(path)
                    if manifest.stage != output["stage"]:
                        raise ValueError(f"Annotation packet stage mismatch: {path}")
                    if kind in packets and packets[kind] != path:
                        raise ValueError(f"Multiple formal annotation packets for {kind}")
                    packets[kind] = path
        if set(packets) != set(PACKET_STAGES.values()):
            raise ValueError("Final formal plan does not expose all three completed audit packets")
        summaries = []
        for kind, packet in sorted(packets.items()):
            output = self.root / "runs" / "model_annotations" / self.state["identity_sha256"] / kind
            labels = output / "labels.jsonl"
            summary = labels.with_suffix(".summary.json")
            if labels.exists() or summary.exists():
                annotation_manifest = validate_artifact(labels)
                summary_manifest = validate_artifact(summary)
                if (
                    annotation_manifest.stage != "model_auxiliary_annotation"
                    or annotation_manifest.input_hashes.get("packet") != file_sha256(packet)
                    or (annotation_manifest.metadata or {}).get("human_annotation") is not False
                    or summary_manifest.stage != "model_auxiliary_annotation_summary"
                    or summary_manifest.input_hashes.get("annotations") != file_sha256(labels)
                ):
                    raise ValueError(f"Incompatible model annotation output: {labels}")
                self._publish("annotation_reused", annotation_kind=kind)
            else:
                if (output / "checkpoints").exists() and not self.args.resume:
                    raise ValueError("Existing annotation checkpoints require supervisor --resume")
                self._verify(f"model_annotation_{kind}")
                self._run(
                    f"model_annotation_{kind}",
                    self.command(
                        "run_model_annotation.py",
                        "--packet",
                        packet,
                        "--kind",
                        kind,
                        "--output",
                        labels,
                        "--workers",
                        ANNOTATION_WORKERS,
                        "--env-file",
                        self.args.env_file,
                    ),
                )
                validate_artifact(labels)
                validate_artifact(summary)
            summaries.append(summary)
        return summaries

    def _initialize(self) -> None:
        manifest = validate_artifact(self.args.snapshot)
        if manifest.stage != "snapshot_campaign_inputs":
            raise ValueError("--snapshot must be a complete formal input freeze")
        snapshot = read_json(self.args.snapshot)
        official_hash = file_sha256(self.args.official_config)
        if snapshot["official_baseline_runtime"]["adapter_config_sha256"] != official_hash:
            raise ValueError("--official-config does not match the frozen official adapter")
        identity = {
            "snapshot_sha256": file_sha256(self.args.snapshot),
            "snapshot_manifest_sha256": file_sha256(
                self.args.snapshot.with_suffix(self.args.snapshot.suffix + ".manifest.json")
            ),
            "official_config_sha256": official_hash,
            "workers": WORKERS,
            "small_reference_model": SMALL_MODEL,
            "model_annotations": bool(self.args.model_annotations),
            "model_annotation_workers": ANNOTATION_WORKERS,
        }
        old_state = self.state_root / "state.json"
        previous = read_json(old_state) if old_state.exists() else None
        mounted_import = snapshot.get("compatible_artifact_import")
        proof = None
        cross_freeze = previous is not None and previous.get("identity") != identity
        existing_without_head = False
        if previous is None:
            from gcro.provenance import compatible_import_inventory_roots

            existing_without_head = any(
                path.is_file()
                for directory in compatible_import_inventory_roots(self.root)
                for path in directory.rglob("*")
            )
        if "compatible_artifact_import" in snapshot:
            from gcro.artifact_imports import validate_artifact_import

            if not isinstance(mounted_import, dict) or not mounted_import.get("path"):
                raise ValueError("Frozen compatible artifact import is malformed")
            proof = validate_artifact_import(
                Path(mounted_import["path"]),
                snapshot=snapshot,
                require_exact_inventory=cross_freeze or existing_without_head,
            )
            if Path(proof["campaign_root"]).resolve() != self.root.resolve():
                raise ValueError("Compatible artifact import belongs to a different campaign root")
            if proof.get("protocol") in {
                "gcro-unchanged-generation-before-tuning-import-v1",
                "gcro-validation-protocol-name-only-import-v1",
                "gcro-diversity-source-sidecar-validation-only-import-v1",
                "gcro-native-numeric-short-answer-lexeme-import-v1",
                "gcro-full-bm25-worker-dispatch-only-import-v1",
            }:
                source_identity = read_json(proof["source_failed_state"]["path"])["identity"]
                if {
                    key: value for key, value in source_identity.items()
                    if key not in {"snapshot_sha256", "snapshot_manifest_sha256"}
                } != {
                    key: value for key, value in identity.items()
                    if key not in {"snapshot_sha256", "snapshot_manifest_sha256"}
                }:
                    raise ValueError("Audited import must retain its failed source run policy")
        if previous is not None:
            if cross_freeze:
                old_identity = previous.get("identity", {})
                unchanged_policy = {
                    key: value for key, value in old_identity.items()
                    if key not in {"snapshot_sha256", "snapshot_manifest_sha256"}
                } == {
                    key: value for key, value in identity.items()
                    if key not in {"snapshot_sha256", "snapshot_manifest_sha256"}
                }
                if not (
                    self.args.resume
                    and previous.get("status") == "failed"
                    and unchanged_policy
                    and proof is not None
                    and proof["source_snapshot_sha256"] == old_identity.get("snapshot_sha256")
                    and proof["source_snapshot_manifest_sha256"]
                    == old_identity.get("snapshot_manifest_sha256")
                    and (
                        proof.get("protocol") not in {
                            "gcro-unchanged-generation-before-tuning-import-v1",
                            "gcro-validation-protocol-name-only-import-v1",
                            "gcro-diversity-source-sidecar-validation-only-import-v1",
                            "gcro-native-numeric-short-answer-lexeme-import-v1",
                            "gcro-full-bm25-worker-dispatch-only-import-v1",
                        }
                        or proof["source_failed_state"]["sha256"] == file_sha256(old_state)
                    )
                ):
                    raise ValueError(
                        "Existing supervisor state belongs to a different freeze or policy; "
                        "requires a matching audited import from a failed attempt with --resume"
                    )
            if not self.args.resume:
                raise ValueError(
                    "Existing supervisor attempt requires --resume with the same freeze"
                )
        elif existing_without_head and not (self.args.resume and proof is not None):
            raise ValueError(
                "Existing campaign artifacts without a supervisor head require --resume "
                "and an exact audited compatible artifact import"
            )
        self.attempt_root.mkdir(parents=True, exist_ok=False)
        self.state = {
            "schema_version": "gcro-complete-campaign-supervisor-v1",
            "attempt_id": self.attempt_id,
            "previous_attempt_id": previous.get("attempt_id") if previous else None,
            "pid": os.getpid(),
            "identity": identity,
            "identity_sha256": stable_hash(identity),
            "snapshot": str(self.args.snapshot),
            "resume": self.args.resume,
            "attempt_root": str(self.attempt_root),
            "started_at_utc": _now(),
            "compatible_artifact_import": (
                {
                    **mounted_import,
                    "protocol": proof.get("protocol"),
                    "source_snapshot_path": proof["source_snapshot_path"],
                    "source_snapshot_sha256": proof["source_snapshot_sha256"],
                    "source_snapshot_manifest_sha256": proof["source_snapshot_manifest_sha256"],
                    "imported_file_count": len(proof["artifact_files"]),
                    "initial_exact_inventory_checked": cross_freeze or existing_without_head,
                    "records_regenerated": False,
                }
                if proof is not None else None
            ),
        }
        self._publish("supervisor_started", active_phase="initializing", status="running")

    def execute(self) -> None:
        self.state_root.mkdir(parents=True, exist_ok=True)
        with (self.state_root / "execution.lock").open("a") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another complete-campaign supervisor is running") from exc
            self._initialize()
            try:
                for phase in "ABC":
                    self._phase(f"standard_{phase}", self._pre_gate_args(phase))
                initial_statuses = {
                    gate: _gate_status(path) for gate, path in _gate_paths(self.root).items()
                }
                self._publish("initial_gates_validated", initial_gate_statuses=initial_statuses)
                final_statuses = dict(initial_statuses)
                for gate, status in initial_statuses.items():
                    if status != "inconclusive":
                        continue
                    for phase in "ABC":
                        self._phase(
                            f"{gate}_dev1000_{phase}", self._pre_gate_args(phase, gate=gate)
                        )
                    expanded = _gate_paths(self.root, expanded=True)[gate]
                    final_statuses[gate] = _gate_status(expanded)
                    self.expansions[gate] = expanded
                self._publish(
                    "gate_handoff_ready",
                    final_gate_statuses=final_statuses,
                    expansion_decisions={key: str(value) for key, value in self.expansions.items()},
                )
                for phase in "DEF":
                    self._phase(f"full_{phase}", self._full_args(phase))
                final_plan = self.attempt_root / "plans" / "final_full.json"
                self._verify("final_plan")
                self._run(
                    "final_plan",
                    self._full_args("all")
                    + [
                        "--dry-run",
                        "--resume",
                        "--plan-output",
                        str(final_plan),
                    ],
                )
                summaries = self._annotations(final_plan) if self.args.model_annotations else []
                report_root = self.root / "reports" / "final" / self.attempt_id
                report_argv = self.command(
                    "build_experiment_report.py",
                    "--campaign-root",
                    self.root,
                    "--plan",
                    final_plan,
                    "--output-dir",
                    report_root,
                )
                for summary in summaries:
                    report_argv += ["--model-annotation-report", str(summary)]
                self._verify("final_report")
                self._run("final_report", report_argv)
                report = report_root / "report.json"
                validate_artifact(report)
                if read_json(report).get("status") != "automatic_complete":
                    raise RuntimeError(f"Report found incomplete automatic experiments: {report}")
                self._publish(
                    "supervisor_finished",
                    status="automatic_complete",
                    active_phase=None,
                    active_argv=None,
                    finished_at_utc=_now(),
                    final_plan=str(final_plan),
                    report=str(report),
                    report_markdown=str(report_root / "实验报告.md"),
                )
            except BaseException as exc:
                self._publish(
                    "supervisor_failed",
                    status="failed",
                    error_type=type(exc).__name__,
                    error=str(exc),
                    traceback=traceback.format_exc(),
                    finished_at_utc=_now(),
                )
                raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--official-config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--model-annotations",
        action="store_true",
        help="Run authorized model-only auxiliary labels on completed blind packets",
    )
    parser.add_argument("--env-file", type=Path, default=Path("/home/gaiyiming/Paper/.env"))
    args = parser.parse_args()
    for name in ("snapshot", "official_config"):
        path = getattr(args, name).expanduser().resolve()
        path.relative_to(CAMPAIGN_ROOT)
        setattr(args, name, path)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run_no_commands_no_artifacts",
                    "workers": WORKERS,
                    "snapshot": str(args.snapshot),
                    "small_reference_model": SMALL_MODEL,
                    "workflow": [
                        "verify + standard A/B/C",
                        "validate initial Gate 1/2/3 artifacts",
                        "each initial inconclusive only: verify + one dev1000 A/B/C expansion",
                        "verify + full D/E/F",
                        "verify + final all-phase dry plan",
                        "optional model-only labels on existing blinded packets",
                        "final report",
                    ],
                    "model_annotations": args.model_annotations,
                    "model_annotation_workers": ANNOTATION_WORKERS,
                    "state": str(CAMPAIGN_ROOT / "evidence" / "supervisor" / "state.json"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    Supervisor(args).execute()


if __name__ == "__main__":
    main()
