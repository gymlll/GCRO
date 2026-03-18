from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict
import os


MODEL_CONFIG: Dict[str, Any] = {
    "type": "openai",
    "model_name": os.getenv("GCPO_MODEL_NAME", "xhang"),
    "api_key": os.getenv("GCPO_API_KEY", ""),
    "base_url": os.getenv("GCPO_BASE_URL", "https://xhang.buaa.edu.cn/xhang/v1"),
    "temperature": float(os.getenv("GCPO_TEMPERATURE", "0.0")),
    "max_tokens": int(os.getenv("GCPO_MAX_TOKENS", "512")),
    "max_concurrency": int(os.getenv("GCPO_MAX_CONCURRENCY", "10")),
    "request_timeout": int(os.getenv("GCPO_REQUEST_TIMEOUT", "120")),
    "max_retries": int(os.getenv("GCPO_MAX_RETRIES", "3")),
    "retry_backoff": float(os.getenv("GCPO_RETRY_BACKOFF", "1.5")),
}


RETRIEVAL_CONFIG: Dict[str, Any] = {
    "method": "bm25",
    "top_k": 5,
    "k1": 1.5,
    "b": 0.75,
}


GRAPH_CONFIG: Dict[str, Any] = {
    "entity_types": [
        "Person",
        "Organization",
        "Location",
        "Event",
        "Concept",
        "Method",
        "Object",
        "Date",
        "Number",
    ],
    "max_entities_per_doc": 50,
    "max_relations_per_doc": 50,
    "max_hops": 2,
    "max_entities_in_subgraph": 25,
    "language": "English",
    "summary_max_length": 100,
    "max_documents_for_graph": 1200,
    "graph_doc_strategy": "retrieval_coverage",
    "graph_query_sample_size": 1200,
    "graph_retrieval_top_k": 5,
}


EXPERIMENT_CONFIG: Dict[str, Any] = {
    "data_dir": Path("./data/hotpotqa"),
    "data_file": "hotpot_dev_distractor_v1.json",
    "num_samples": None,
    "random_seed": 42,
    "output_dir": Path("./results"),
    "save_predictions": True,
    "save_intermediate": True,
    "save_per_method_summary": True,
    "enable_parallel": True,
    "parallel_workers": int(os.getenv("GCPO_PARALLEL_WORKERS", "10")),
    "graph_build_workers": int(os.getenv("GCPO_GRAPH_BUILD_WORKERS", "10")),
    "methods": [
        "base",
        "naive_rag",
        "lightrag",
        "gcpo",
        "gcpo_no_path",
        "gcpo_no_penalty",
    ],
    "log_level": "INFO",
    "log_file": None,
}


GCPO_CONFIG: Dict[str, Any] = {
    "use_path_constraints": True,
    "use_entity_grounding": True,
    "use_relation_guidance": True,
    "hallucination_penalty": 0.35,
    "path_break_penalty": 0.08,
    "length_penalty": 0.04,
    "w_doc_overlap": 0.48,
    "w_graph_coverage": 0.20,
    "w_path_coverage": 0.18,
    "w_exact_support": 0.14,
    "vote_bonus": 0.03,
    "query_entity_threshold": 0.40,
    "doc_entity_threshold": 0.55,
    "prompt_variants": ["baseline", "path_strict", "evidence_first", "entity_focus", "path_vote"],
    "max_reasoning_paths": 10,
    "max_seed_entities": 10,
    "max_doc_entities": 16,
    "max_answer_words": 14,
}


DATASET_CONFIG: Dict[str, Any] = {
    "use_context": True,
    "max_context_length": 2000,
    "normalize_answer": True,
}


EVALUATION_CONFIG: Dict[str, Any] = {
    "metrics": ["em", "f1"],
    "compute_joint_em": False,
    "compute_supporting_facts": False,
    "verbose": True,
    "save_per_sample": False,
}


def _clone(config: Dict[str, Any]) -> Dict[str, Any]:
    return deepcopy(config)


def _env_float(name: str, default: float) -> float:
    v = os.getenv(name)
    return default if v is None else float(v)


def _env_int(name: str, default: int) -> int:
    v = os.getenv(name)
    return default if v is None else int(v)


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.lower() in {"1", "true", "yes", "y", "on"}


def _apply_gcpo_env_overrides(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = _clone(cfg)

    out["hallucination_penalty"] = _env_float("GCPO_HALLUCINATION_PENALTY", out["hallucination_penalty"])
    out["path_break_penalty"] = _env_float("GCPO_PATH_BREAK_PENALTY", out["path_break_penalty"])
    out["length_penalty"] = _env_float("GCPO_LENGTH_PENALTY", out["length_penalty"])

    out["w_doc_overlap"] = _env_float("GCPO_W_DOC_OVERLAP", out["w_doc_overlap"])
    out["w_graph_coverage"] = _env_float("GCPO_W_GRAPH_COVERAGE", out["w_graph_coverage"])
    out["w_path_coverage"] = _env_float("GCPO_W_PATH_COVERAGE", out["w_path_coverage"])
    out["w_exact_support"] = _env_float("GCPO_W_EXACT_SUPPORT", out["w_exact_support"])
    out["vote_bonus"] = _env_float("GCPO_VOTE_BONUS", out["vote_bonus"])

    out["query_entity_threshold"] = _env_float("GCPO_QUERY_ENTITY_THRESHOLD", out["query_entity_threshold"])
    out["doc_entity_threshold"] = _env_float("GCPO_DOC_ENTITY_THRESHOLD", out["doc_entity_threshold"])

    out["max_reasoning_paths"] = _env_int("GCPO_MAX_REASONING_PATHS", out["max_reasoning_paths"])
    out["max_seed_entities"] = _env_int("GCPO_MAX_SEED_ENTITIES", out["max_seed_entities"])
    out["max_doc_entities"] = _env_int("GCPO_MAX_DOC_ENTITIES", out["max_doc_entities"])
    out["max_answer_words"] = _env_int("GCPO_MAX_ANSWER_WORDS", out["max_answer_words"])

    out["use_path_constraints"] = _env_bool("GCPO_USE_PATH_CONSTRAINTS", out["use_path_constraints"])
    out["use_entity_grounding"] = _env_bool("GCPO_USE_ENTITY_GROUNDING", out["use_entity_grounding"])

    variants = os.getenv("GCPO_PROMPT_VARIANTS")
    if variants:
        parsed = [x.strip() for x in variants.split(",") if x.strip()]
        if parsed:
            out["prompt_variants"] = parsed

    return out


def get_model_config() -> Dict[str, Any]:
    return _clone(MODEL_CONFIG)


def get_retrieval_config() -> Dict[str, Any]:
    return _clone(RETRIEVAL_CONFIG)


def get_graph_config() -> Dict[str, Any]:
    return _clone(GRAPH_CONFIG)


def get_experiment_config() -> Dict[str, Any]:
    return _clone(EXPERIMENT_CONFIG)


def get_gcpo_config() -> Dict[str, Any]:
    return _apply_gcpo_env_overrides(GCPO_CONFIG)


def sanitize_model_config(config: Dict[str, Any]) -> Dict[str, Any]:
    safe = _clone(config)
    if "api_key" in safe:
        safe["api_key"] = "***"
    return safe


def update_config(base_config: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    merged = _clone(base_config)
    merged.update(updates)
    return merged


if __name__ == "__main__":
    print("GCPO config loaded")
    print("model:", {k: v for k, v in sanitize_model_config(MODEL_CONFIG).items()})
    print("parallel workers:", EXPERIMENT_CONFIG["parallel_workers"])
    print("gcpo config:", get_gcpo_config())
