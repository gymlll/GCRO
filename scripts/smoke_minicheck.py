#!/usr/bin/env python3
"""Exercise the pinned local MiniCheck evaluator and preserve a smoke artifact."""

from __future__ import annotations

import argparse
import inspect
from dataclasses import asdict
from pathlib import Path

from gcro.io import file_sha256, write_json_artifact
from gcro.reliability import MINICHECK_COMMIT, MiniCheckVerifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="flan-t5-large")
    args = parser.parse_args()

    verifier = MiniCheckVerifier.from_pretrained(
        model_name=args.model_name,
        cache_dir=args.cache_dir,
        batch_size=2,
    )
    premises = (
        "The giant panda is a bear native to south central China.",
        "The Moon orbits Earth.",
    )
    claims = (
        "Giant pandas are native to China.",
        "The Moon orbits Mars.",
    )
    scores = tuple(verifier.score_pairs(premises, claims))
    if len(scores) != 2:
        raise ValueError("MiniCheck smoke did not return two aligned scores")
    if not scores[0].support_probability > scores[1].support_probability:
        raise ValueError("MiniCheck smoke did not rank the supported claim above the false claim")

    minicheck_source = Path(inspect.getfile(type(verifier.scorer))).resolve()
    write_json_artifact(
        args.output,
        {
            "purpose": "deployment_connectivity_only_not_a_paper_result",
            "verifier_id": verifier.verifier_id,
            "scores": [asdict(score) for score in scores],
            "loaded_minicheck_source": str(minicheck_source),
        },
        stage="smoke_minicheck",
        config={
            "model_name": args.model_name,
            "source_commit": MINICHECK_COMMIT,
            "batch_size": 2,
        },
        input_hashes={
            "minicheck_source": file_sha256(minicheck_source),
            "wrapper_source": file_sha256(
                Path(__file__).parents[1] / "src/gcro/reliability/minicheck.py"
            ),
        },
        metadata={"formal_experiment": False, "cache_dir": str(args.cache_dir.resolve())},
    )


if __name__ == "__main__":
    main()
