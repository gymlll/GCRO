from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Tuple


PREFERRED_ORDER = [
    "base",
    "naive_rag",
    "lightrag",
    "gcpo",
    "gcpo_no_path",
    "gcpo_no_penalty",
]


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _latest_run_dir(results_root: Path) -> Path:
    latest_file = results_root / "latest_run.txt"
    if latest_file.exists():
        run_id = latest_file.read_text(encoding="utf-8").strip()
        run_dir = results_root / run_id
        if run_dir.exists():
            return run_dir

    run_dirs = sorted([p for p in results_root.glob("run_*") if p.is_dir()])
    if run_dirs:
        return run_dirs[-1]

    if (results_root / "experiment_summary.json").exists():
        return results_root

    raise FileNotFoundError(f"No run directories found under {results_root}")


def _load_method_file(run_dir: Path, method: str) -> Dict[str, Any]:
    return _load_json(run_dir / f"{method}_predictions.json")


def _bootstrap_diff(
    scores_a: List[float],
    scores_b: List[float],
    seed: int = 42,
    n_boot: int = 1000,
) -> Tuple[float, float, float]:
    if len(scores_a) != len(scores_b):
        raise ValueError("Input scores must have same length")

    rng = random.Random(seed)
    n = len(scores_a)
    deltas: List[float] = []

    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        a = mean(scores_a[i] for i in idxs)
        b = mean(scores_b[i] for i in idxs)
        deltas.append(a - b)

    deltas.sort()
    lo = deltas[int(0.025 * n_boot)]
    hi = deltas[int(0.975 * n_boot)]
    return mean(deltas), lo, hi


def _collect_methods(run_dir: Path) -> List[str]:
    found = []
    for p in run_dir.glob("*_predictions.json"):
        found.append(p.name.replace("_predictions.json", ""))

    ordered = [m for m in PREFERRED_ORDER if m in found]
    tail = sorted([m for m in found if m not in ordered])
    return ordered + tail


def _fallback_summary(run_dir: Path, per_method: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    results = {m: per_method[m]["metrics"] for m in per_method.keys()}
    return {
        "model_config": {"type": "unknown", "model_name": "unknown"},
        "results": results,
    }


def _method_metrics(summary: Dict[str, Any], per_method: Dict[str, Dict[str, Any]], method: str) -> Dict[str, float]:
    if summary.get("results") and method in summary["results"]:
        return summary["results"][method]
    return per_method[method]["metrics"]


def _build_markdown_report(run_dir: Path, summary: Dict[str, Any], per_method: Dict[str, Dict[str, Any]]) -> str:
    methods = _collect_methods(run_dir)
    base_method = "base" if "base" in methods else methods[0]
    base_em = _method_metrics(summary, per_method, base_method)["em"]

    model_cfg = summary.get("model_config", {})
    lines: List[str] = []
    lines.append("# GCPO Experiment Report")
    lines.append("")
    lines.append(f"- Run: `{run_dir.name}`")
    lines.append(f"- Samples: `{next(iter(per_method.values()))['total_samples']}`")
    lines.append(f"- Model: `{model_cfg.get('type', 'unknown')} / {model_cfg.get('model_name', 'unknown')}`")
    lines.append("")
    lines.append("## 1) Main Results")
    lines.append("")
    lines.append("| Method | EM | F1 | EM vs Base |")
    lines.append("|---|---:|---:|---:|")

    for method in methods:
        metrics = _method_metrics(summary, per_method, method)
        em = metrics["em"]
        f1 = metrics["f1"]
        rel = 0.0 if method == base_method else ((em - base_em) / max(base_em, 1e-8)) * 100
        lines.append(f"| {method} | {em:.2%} | {f1:.2%} | {rel:+.1f}% |")

    lines.append("")
    lines.append("## 2) Statistical Checks (EM, bootstrap 95% CI)")
    lines.append("")

    compare_pairs = []
    if "naive_rag" in methods and base_method in methods:
        compare_pairs.append(("naive_rag", base_method))
    if "lightrag" in methods and "naive_rag" in methods:
        compare_pairs.append(("lightrag", "naive_rag"))
    if "gcpo" in methods and "lightrag" in methods:
        compare_pairs.append(("gcpo", "lightrag"))
    if "gcpo" in methods and "gcpo_no_path" in methods:
        compare_pairs.append(("gcpo", "gcpo_no_path"))
    if "gcpo" in methods and "gcpo_no_penalty" in methods:
        compare_pairs.append(("gcpo", "gcpo_no_penalty"))

    if compare_pairs:
        lines.append("| Comparison | Delta EM | 95% CI |")
        lines.append("|---|---:|---:|")
        for m1, m2 in compare_pairs:
            em1 = [s["em"] for s in per_method[m1]["scores"]]
            em2 = [s["em"] for s in per_method[m2]["scores"]]
            d, lo, hi = _bootstrap_diff(em1, em2)
            lines.append(f"| {m1} - {m2} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")

    lines.append("")
    lines.append("## 3) Notes")
    lines.append("")
    lines.append("- All metrics in this report are computed from prediction files in this same run directory.")
    lines.append("- This avoids stale or mixed-source numbers from previous runs.")
    lines.append("- Use this report as the only source for paper tables.")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a GCPO run")
    parser.add_argument("--results-dir", type=str, default="./results")
    parser.add_argument("--run-dir", type=str, default=None)
    args = parser.parse_args()

    results_root = Path(args.results_dir)
    run_dir = Path(args.run_dir) if args.run_dir else _latest_run_dir(results_root)

    methods = _collect_methods(run_dir)
    if not methods:
        raise FileNotFoundError(f"No *_predictions.json found under {run_dir}")

    per_method = {m: _load_method_file(run_dir, m) for m in methods}

    summary_path = run_dir / "experiment_summary.json"
    if summary_path.exists():
        summary = _load_json(summary_path)
    else:
        summary = _fallback_summary(run_dir, per_method)

    report = _build_markdown_report(run_dir, summary, per_method)
    report_path = run_dir / "analysis_report.md"
    report_path.write_text(report, encoding="utf-8")

    print("=" * 72)
    print("Analysis done")
    print("Run:", run_dir)
    print("Report:", report_path)
    print("Methods:", ", ".join(methods))
    print("=" * 72)


if __name__ == "__main__":
    main()
