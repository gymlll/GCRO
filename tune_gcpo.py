from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


def _load_summary(run_dir: Path) -> Dict:
    path = run_dir / "experiment_summary.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _latest_run(results_dir: Path) -> Path:
    latest = results_dir / "latest_run.txt"
    if not latest.exists():
        raise FileNotFoundError(f"{latest} not found")
    run_id = latest.read_text(encoding="utf-8").strip()
    run_dir = results_dir / run_id
    if not run_dir.exists():
        raise FileNotFoundError(f"Latest run dir not found: {run_dir}")
    return run_dir


def _score(summary: Dict) -> Tuple[float, float, float]:
    res = summary["results"]
    em_delta = res["gcpo"]["em"] - res["lightrag"]["em"]
    f1_delta = res["gcpo"]["f1"] - res["lightrag"]["f1"]
    objective = em_delta * 100.0 + 0.2 * (f1_delta * 100.0)
    return objective, em_delta, f1_delta


def _candidate_space() -> List[Dict[str, str]]:
    grid = {
        "GCPO_HALLUCINATION_PENALTY": ["0.25", "0.30", "0.35", "0.40"],
        "GCPO_PATH_BREAK_PENALTY": ["0.00", "0.03", "0.06", "0.10"],
        "GCPO_W_DOC_OVERLAP": ["0.44", "0.48", "0.52"],
        "GCPO_W_PATH_COVERAGE": ["0.10", "0.14", "0.18"],
        "GCPO_W_EXACT_SUPPORT": ["0.10", "0.14", "0.18"],
        "GCPO_VOTE_BONUS": ["0.00", "0.02", "0.03", "0.05"],
        "GCPO_MAX_ANSWER_WORDS": ["10", "12", "14", "16"],
        "GCPO_USE_PATH_CONSTRAINTS": ["true", "false"],
    }

    keys = list(grid.keys())
    combos = []
    for values in itertools.product(*(grid[k] for k in keys)):
        c = {k: v for k, v in zip(keys, values)}
        # keep sane subsets
        w_doc = float(c["GCPO_W_DOC_OVERLAP"])
        w_path = float(c["GCPO_W_PATH_COVERAGE"])
        w_exact = float(c["GCPO_W_EXACT_SUPPORT"])
        w_graph = 1.0 - w_doc - w_path - w_exact
        if w_graph < 0.12 or w_graph > 0.30:
            continue
        c["GCPO_W_GRAPH_COVERAGE"] = f"{w_graph:.2f}"
        combos.append(c)

    return combos


def _run_once(
    env_overrides: Dict[str, str],
    num_samples: int,
    workers: int,
    graph_workers: int,
    results_dir: Path,
    timeout_sec: int,
) -> Tuple[Path, Dict]:
    env = os.environ.copy()
    env.update(env_overrides)

    cmd = [
        "python",
        "experiment.py",
        "--methods",
        "lightrag,gcpo",
        "--num-samples",
        str(num_samples),
        "--workers",
        str(workers),
        "--graph-workers",
        str(graph_workers),
    ]

    subprocess.run(cmd, check=True, env=env, timeout=timeout_sec)
    run_dir = _latest_run(results_dir)
    summary = _load_summary(run_dir)
    return run_dir, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto tune GCPO params for gcpo-lightrag gap")
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument("--max-runs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--graph-workers", type=int, default=10)
    parser.add_argument("--timeout-sec", type=int, default=7200)
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    space = _candidate_space()
    rng = random.Random(args.seed)
    rng.shuffle(space)
    trials = space[: args.max_runs]

    tune_id = datetime.now().strftime("tune_%Y%m%d_%H%M%S")
    tune_dir = results_dir / tune_id
    tune_dir.mkdir(parents=True, exist_ok=True)
    log_path = tune_dir / "trials.jsonl"

    best = None
    best_obj = -1e9

    print(f"Tuning runs: {len(trials)} | sample={args.num_samples}")
    print(f"Logs: {log_path}")

    for i, params in enumerate(trials, 1):
        print("=" * 80)
        print(f"Trial {i}/{len(trials)}")
        print(params)

        record = {
            "trial": i,
            "params": params,
            "status": "ok",
            "run_dir": None,
            "objective": None,
            "em_delta": None,
            "f1_delta": None,
            "error": None,
        }

        try:
            run_dir, summary = _run_once(
                env_overrides=params,
                num_samples=args.num_samples,
                workers=args.workers,
                graph_workers=args.graph_workers,
                results_dir=results_dir,
                timeout_sec=args.timeout_sec,
            )

            obj, em_delta, f1_delta = _score(summary)
            record["run_dir"] = str(run_dir)
            record["objective"] = obj
            record["em_delta"] = em_delta
            record["f1_delta"] = f1_delta

            print(f"run={run_dir.name} | em_delta={em_delta:+.4f} | f1_delta={f1_delta:+.4f} | obj={obj:+.4f}")

            if obj > best_obj:
                best_obj = obj
                best = dict(record)

        except Exception as e:
            record["status"] = "failed"
            record["error"] = str(e)
            print(f"Trial failed: {e}")

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary_out = {
        "best": best,
        "num_trials": len(trials),
        "num_samples": args.num_samples,
        "seed": args.seed,
    }

    with open(tune_dir / "best.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("Tuning finished")
    print(f"Best: {summary_out['best']}")
    print(f"Artifacts: {tune_dir}")


if __name__ == "__main__":
    main()
