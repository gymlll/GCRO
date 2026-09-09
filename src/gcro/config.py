"""Configuration loading, merging, path access, and scientific-invariant checks."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from .exceptions import ConfigurationError
from .io import SCHEMA_VERSION, stable_hash


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class ExperimentConfig:
    """Thin immutable-by-convention wrapper around the versioned YAML tree."""

    def __init__(self, data: Mapping[str, Any], sources: list[Path] | None = None) -> None:
        self._data = copy.deepcopy(dict(data))
        self.sources = list(sources or [])
        self.validate()

    @classmethod
    def from_files(cls, *paths: str | Path) -> ExperimentConfig:
        if not paths:
            raise ConfigurationError("At least one configuration file is required")
        merged: dict[str, Any] = {}
        sources: list[Path] = []
        for raw_path in paths:
            path = Path(raw_path).expanduser().resolve()
            if not path.exists():
                raise ConfigurationError(f"Configuration file does not exist: {path}")
            with path.open("r", encoding="utf-8") as handle:
                value = yaml.safe_load(handle) or {}
            if not isinstance(value, Mapping):
                raise ConfigurationError(f"Top-level YAML value must be a mapping: {path}")
            merged = _deep_merge(merged, value)
            sources.append(path)
        return cls(merged, sources)

    @property
    def data(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    @property
    def hash(self) -> str:
        return stable_hash(self._data)

    def get(self, dotted_key: str, default: Any = None) -> Any:
        cursor: Any = self._data
        for part in dotted_key.split("."):
            if not isinstance(cursor, Mapping) or part not in cursor:
                return default
            cursor = cursor[part]
        return copy.deepcopy(cursor)

    def require(self, dotted_key: str) -> Any:
        marker = object()
        value = self.get(dotted_key, marker)
        if value is marker:
            raise ConfigurationError(f"Required configuration key is missing: {dotted_key}")
        return value

    def validate(self) -> None:
        if self._data.get("schema_version") != SCHEMA_VERSION:
            observed_schema = self._data.get("schema_version")
            raise ConfigurationError(
                f"schema_version must be {SCHEMA_VERSION!r}; got {observed_schema!r}"
            )
        if int(self.get("splits.tune_size", 0)) <= 0 or int(self.get("splits.test_size", 0)) <= 0:
            raise ConfigurationError("Tune and test sizes must both be positive")
        configured_datasets = set(self.get("datasets", {}))
        subset_specs = self.get("splits.subsets", {})
        if not isinstance(subset_specs, Mapping):
            raise ConfigurationError("splits.subsets must be a mapping")
        for name, raw_spec in subset_specs.items():
            if not isinstance(raw_spec, Mapping):
                raise ConfigurationError(f"Subset {name} specification must be a mapping")
            restricted = raw_spec.get("datasets")
            if restricted is None:
                continue
            if (
                not isinstance(restricted, list)
                or not restricted
                or any(not isinstance(value, str) or not value for value in restricted)
                or len(restricted) != len(set(restricted))
            ):
                raise ConfigurationError(
                    f"Subset {name} datasets must be a non-empty list of unique names"
                )
            unknown = set(restricted) - configured_datasets
            if unknown:
                raise ConfigurationError(
                    f"Subset {name} references unknown datasets: {sorted(unknown)}"
                )
        if self.get("retrieval.primary.scope") != "per_question_distractor_pool":
            raise ConfigurationError(
                "Primary retrieval must stay inside each question's distractor pool"
            )
        if int(self.get("generation.candidates_per_question", 0)) != 5:
            raise ConfigurationError(
                "The preregistered GCRO design requires exactly five candidates"
            )
        strategies = self.get("generation.strategies", [])
        if len(strategies) != 5 or len(set(strategies)) != 5:
            raise ConfigurationError("Exactly five distinct prompt strategies are required")
        if self.get("router.comparison_first") is not True:
            raise ConfigurationError(
                "The frozen policy router must evaluate comparison patterns first"
            )
        if set(self.get("constraints.hard_policies", [])) != {"entity_path", "comparison"}:
            raise ConfigurationError("Only entity_path and comparison may use hard filtering")
        if float(self.get("generation.deterministic_temperature", -1)) != 0.0:
            raise ConfigurationError("Deterministic methods must use temperature=0")
        if int(self.get("baselines.self_consistency.samples", 0)) != 5:
            raise ConfigurationError("Self-consistency must use five samples")
        sc_seeds = self.get("baselines.self_consistency.generation_seeds", [])
        if len(sc_seeds) != 3 or len(set(sc_seeds)) != 3:
            raise ConfigurationError("Self-consistency must use exactly three generation seeds")
        tot_seeds = self.get("baselines.tree_of_thoughts.generation_seeds", [])
        if len(tot_seeds) != 3 or len(set(tot_seeds)) != 3:
            raise ConfigurationError("Tree of Thoughts must use exactly three generation seeds")
        if self.get("baselines.tree_of_thoughts.maximum_reasoning_calls") != 5:
            raise ConfigurationError("The controlled ToT comparison requires five requests")
        if [float(value) for value in self.get("noise.rates", [])] != [0.0, 0.1, 0.2, 0.3]:
            raise ConfigurationError("Graph-noise rates must remain 0/10/20/30 percent")
        if self.get("reliability.evaluator") in {"token_overlap", "gcro_scorer"}:
            raise ConfigurationError(
                "Reliability evaluation must be independent of the GCRO scorer"
            )


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "base.yaml"
