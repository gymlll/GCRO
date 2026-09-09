"""Convert versioned evaluation JSON into CSV/JSON/LaTeX table bundles."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ..io import read_json, write_json


def _scalar(value: object) -> object:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _flatten_mapping(
    value: Mapping[str, Any], prefix: str = ""
) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            output.update(_flatten_mapping(item, name))
        else:
            output[name] = _scalar(item)
    return output


def flatten_report(kind: str, report: Mapping[str, Any]) -> list[dict[str, object]]:
    """Flatten one standard evaluator output without discarding provenance."""

    if kind == "qa":
        rows = report.get("groups", [])
    elif kind == "cost":
        rows = report.get("groups", [])
    elif kind == "candidate_diversity":
        rows = [
            {"method": method, **summary}
            for method, summary in report.get("by_method", {}).items()
        ]
    elif kind == "constraint":
        overall = report.get("overall", {})
        rows = [{"stratum": "overall", **overall}]
        rows.extend(
            {"stratum": f"policy:{policy}", **summary}
            for policy, summary in report.get("by_pred_constraint_policy", {}).items()
        )
    elif kind == "reliability":
        rows = [
            {"table_section": "four_point", **row}
            for row in report.get("four_point", [])
        ] + [
            {"table_section": "fallback", **row}
            for row in report.get("fallback", [])
        ]
    elif kind == "global_reliability":
        overall = report.get("overall")
        subgroups = report.get("subgroups")
        if not isinstance(overall, Mapping) or not isinstance(subgroups, Mapping):
            raise ValueError("Malformed global reliability report")
        common = {
            "sample_size_total": report.get("sample_size_total"),
            "sampling_provenance": _scalar(report.get("sampling_provenance")),
        }
        rows = [
            {"stratum": "overall", **common, **_flatten_mapping(overall)},
            *[
                {
                    "stratum": str(name),
                    **common,
                    **_flatten_mapping(summary),
                }
                for name, summary in subgroups.items()
                if isinstance(summary, Mapping)
            ],
        ]
    elif kind == "statistics":
        rows = []
        for stratum in report.get("strata", []):
            context = {
                key: value
                for key, value in stratum.items()
                if key not in {"comparisons", "holm_bonferroni", "seed_summary"}
            }
            for comparison, result in stratum.get("comparisons", {}).items():
                holm = stratum.get("holm_bonferroni", {}).get(comparison, {})
                rows.append(
                    {
                        **context,
                        "metric": report.get("metric"),
                        "comparison": comparison,
                        **result,
                        **{f"holm_{key}": value for key, value in holm.items()},
                    }
                )
    elif kind in {"kg_quality", "scorer", "e2", "gate"}:
        # These reports contain one or a few nested scientific summaries. A
        # dotted-column row is lossless and easier to audit than guessed joins.
        rows = [_flatten_mapping(report)]
    else:
        raise ValueError(
            "Unknown report kind. Choose qa, cost, candidate_diversity, constraint, "
            "reliability, global_reliability, statistics, kg_quality, scorer, e2, or gate."
        )
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise ValueError(f"Malformed {kind} report")
    return [{str(key): _scalar(value) for key, value in row.items()} for row in rows]


_LATEX_REPLACEMENTS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _latex(value: object) -> str:
    if value is None:
        return "--"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "--"
        rendered = f"{value:.6f}".rstrip("0").rstrip(".")
    else:
        rendered = str(value)
    return "".join(_LATEX_REPLACEMENTS.get(character, character) for character in rendered)


def write_table_bundle(
    rows: Iterable[Mapping[str, object]],
    output_stem: str | Path,
    *,
    columns: list[str] | None = None,
) -> dict[str, str]:
    """Write identical rows as JSON, CSV, and a booktabs LaTeX fragment."""

    materialized = [dict(row) for row in rows]
    if not materialized:
        raise ValueError("Cannot write an empty result table")
    inferred: list[str] = []
    for row in materialized:
        for key in row:
            if key not in inferred:
                inferred.append(key)
    selected = columns or inferred
    unknown = sorted(set(selected) - set(inferred))
    if unknown:
        raise ValueError(f"Requested table columns are absent: {unknown}")
    projected = [{column: row.get(column) for column in selected} for row in materialized]

    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    json_path = stem.with_suffix(".json")
    csv_path = stem.with_suffix(".csv")
    tex_path = stem.with_suffix(".tex")
    write_json(json_path, projected)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=selected)
        writer.writeheader()
        writer.writerows(projected)
    column_spec = "l" * len(selected)
    lines = [
        f"\\begin{{tabular}}{{{column_spec}}}",
        "\\toprule",
        " & ".join(_latex(column) for column in selected) + r" \\",
        "\\midrule",
    ]
    lines.extend(
        " & ".join(_latex(row.get(column)) for column in selected) + r" \\" for row in projected
    )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path), "latex": str(tex_path)}


def load_and_flatten(kind: str, path: str | Path) -> list[dict[str, object]]:
    report = read_json(path)
    if not isinstance(report, Mapping):
        raise ValueError(f"Expected a JSON object: {path}")
    return flatten_report(kind, report)
