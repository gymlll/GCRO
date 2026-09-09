"""Benchmark loading, canonical serialization, and frozen split publication."""

from .issues import DataIssue
from .loaders import (
    BenchmarkLoader,
    DatasetLoadError,
    DatasetLoadResult,
    HotpotQALoader,
    MusiqueLoader,
    PolicyRouter,
    TwoWikiMultiHopQALoader,
    make_loader,
)
from .serialization import load_prepared_examples, qa_example_from_dict
from .splits import (
    DatasetSplitBundle,
    IDSelection,
    build_split_bundle,
    load_id_selection,
    selection_path,
    subset_applies_to_dataset,
    write_split_bundle,
)
from .surface import derive_gold_surface_type

__all__ = [
    "BenchmarkLoader",
    "DataIssue",
    "DatasetLoadError",
    "DatasetLoadResult",
    "DatasetSplitBundle",
    "HotpotQALoader",
    "IDSelection",
    "MusiqueLoader",
    "PolicyRouter",
    "TwoWikiMultiHopQALoader",
    "build_split_bundle",
    "derive_gold_surface_type",
    "load_id_selection",
    "load_prepared_examples",
    "make_loader",
    "qa_example_from_dict",
    "selection_path",
    "subset_applies_to_dataset",
    "write_split_bundle",
]
