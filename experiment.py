from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import (
    get_experiment_config,
    get_gcpo_config,
    get_graph_config,
    get_model_config,
    get_retrieval_config,
    sanitize_model_config,
)
from data import HotpotQADataset, create_corpus_from_dataset
from evaluate import Evaluator
from gcpo import BaseQA, GCPOOptimizer, NaiveRAG
from graph import KnowledgeGraph
from models import create_model
from retrieval import BaseRetriever, create_retriever


GRAPH_METHODS = {"lightrag", "gcpo", "gcpo_no_path", "gcpo_no_penalty"}
RETRIEVAL_METHODS = {"naive_rag", "lightrag", "gcpo", "gcpo_no_path", "gcpo_no_penalty"}


def _unique_documents(documents: List[str]) -> List[str]:
    seen = set()
    unique_docs = []
    for doc in documents:
        key = doc.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        unique_docs.append(doc)
    return unique_docs


class ExperimentRunner:
    def __init__(
        self,
        model_config: Dict[str, Any],
        experiment_config: Dict[str, Any],
        retrieval_config: Dict[str, Any],
        graph_config: Dict[str, Any],
        gcpo_config: Dict[str, Any],
    ):
        self.model_config = model_config
        self.experiment_config = experiment_config
        self.retrieval_config = retrieval_config
        self.graph_config = graph_config
        self.gcpo_config = gcpo_config

        print("Initializing model...")
        self.model = create_model(model_config)

        self.dataset: Optional[HotpotQADataset] = None
        self.retriever: Optional[BaseRetriever] = None
        self.kg: Optional[KnowledgeGraph] = None

        run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        self.run_dir = Path(self.experiment_config["output_dir"]) / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.summary_path = self.run_dir / "experiment_summary.json"
        self._persist_summary(results={})

    def _persist_summary(self, results: Dict[str, Dict[str, float]]) -> None:
        summary = {
            "run_id": self.run_dir.name,
            "created_at": datetime.now().isoformat(),
            "model_config": sanitize_model_config(self.model_config),
            "retrieval_config": self.retrieval_config,
            "graph_config": self.graph_config,
            "gcpo_config": self.gcpo_config,
            "experiment_config": {
                k: str(v) if isinstance(v, Path) else v for k, v in self.experiment_config.items()
            },
            "results": results,
        }

        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        latest_path = Path(self.experiment_config["output_dir"]) / "latest_run.txt"
        latest_path.write_text(self.run_dir.name, encoding="utf-8")

    def load_dataset(self) -> None:
        print("\nLoading dataset...")
        data_path = Path(self.experiment_config["data_dir"]) / self.experiment_config["data_file"]

        if not data_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {data_path}")

        self.dataset = HotpotQADataset(
            data_path=data_path,
            num_samples=self.experiment_config.get("num_samples"),
            random_seed=self.experiment_config.get("random_seed", 42),
            shuffle=False,
        )

        stats = self.dataset.get_statistics()
        print(f"Loaded {len(self.dataset)} samples")
        print(f"Type distribution: {stats['type_distribution']}")

    def build_retrieval_index(self) -> None:
        if self.dataset is None:
            raise RuntimeError("Load dataset first")

        print("\nBuilding retrieval index...")
        corpus = _unique_documents(create_corpus_from_dataset(self.dataset))
        print(f"Corpus size (deduplicated): {len(corpus)}")

        self.retriever = create_retriever(self.retrieval_config)
        start = time.time()
        self.retriever.index_documents(corpus)
        print(f"Retrieval index ready in {time.time() - start:.2f}s")

    def _select_graph_documents(self, corpus: List[str]) -> List[str]:
        strategy = self.graph_config.get("graph_doc_strategy", "head")
        max_docs = self.graph_config.get("max_documents_for_graph", min(1200, len(corpus)))

        if strategy != "retrieval_coverage" or self.retriever is None or self.dataset is None:
            return corpus[:max_docs]

        print("Selecting graph documents by retrieval coverage...")
        q_cap = min(len(self.dataset), int(self.graph_config.get("graph_query_sample_size", 1200)))
        top_k = int(self.graph_config.get("graph_retrieval_top_k", self.retrieval_config.get("top_k", 5)))

        counts: Counter[str] = Counter()
        for i in range(q_cap):
            dp = self.dataset[i]
            retrieved = self.retriever.retrieve(dp.question, top_k=top_k)
            for doc, _score in retrieved:
                counts[doc] += 1

        selected = [doc for doc, _ in counts.most_common(max_docs)]

        if len(selected) < max_docs:
            seen = set(selected)
            for doc in corpus:
                if doc not in seen:
                    selected.append(doc)
                    seen.add(doc)
                if len(selected) >= max_docs:
                    break

        print(f"Graph-doc strategy={strategy}, selected={len(selected)}, query_sample={q_cap}")
        return selected

    def build_knowledge_graph(self) -> None:
        if self.dataset is None:
            raise RuntimeError("Load dataset first")

        print("\nBuilding knowledge graph...")
        self.kg = KnowledgeGraph(model=self.model, entity_types=self.graph_config.get("entity_types", []))

        corpus = _unique_documents(create_corpus_from_dataset(self.dataset))
        selected_docs = self._select_graph_documents(corpus)
        graph_workers = int(self.experiment_config.get("graph_build_workers", 1))

        print(f"KG documents: {len(selected_docs)} | workers: {graph_workers}")

        start = time.time()
        self.kg.build_from_documents(
            selected_docs,
            language=self.graph_config.get("language", "English"),
            show_progress=True,
            max_workers=graph_workers,
        )
        print(f"Knowledge graph ready in {time.time() - start:.2f}s")
        print(f"KG stats: {self.kg.get_stats()}")

    def _build_qa_system(self, method: str):
        if method == "base":
            return BaseQA(self.model)

        if method == "naive_rag":
            return NaiveRAG(self.model)

        if method == "lightrag":
            cfg = deepcopy(self.gcpo_config)
            cfg.update(
                {
                    "prompt_variants": ["baseline"],
                    "use_path_constraints": False,
                    "use_entity_grounding": True,
                    "hallucination_penalty": 0.25,
                    "path_break_penalty": 0.0,
                    "w_path_coverage": 0.0,
                    "w_exact_support": 0.0,
                    "vote_bonus": 0.0,
                }
            )
            return GCPOOptimizer(self.model, self.kg, self.graph_config, cfg)

        if method == "gcpo":
            return GCPOOptimizer(self.model, self.kg, self.graph_config, deepcopy(self.gcpo_config))

        if method == "gcpo_no_path":
            cfg = deepcopy(self.gcpo_config)
            cfg.update(
                {
                    "use_path_constraints": False,
                    "w_path_coverage": 0.0,
                    "path_break_penalty": 0.0,
                }
            )
            return GCPOOptimizer(self.model, self.kg, self.graph_config, cfg)

        if method == "gcpo_no_penalty":
            cfg = deepcopy(self.gcpo_config)
            cfg.update(
                {
                    "hallucination_penalty": 0.0,
                    "path_break_penalty": 0.0,
                    "length_penalty": 0.0,
                }
            )
            return GCPOOptimizer(self.model, self.kg, self.graph_config, cfg)

        raise ValueError(f"Unknown method: {method}")

    def _predict_one(self, method: str, qa_system: Any, idx: int) -> Tuple[int, str, str]:
        if self.dataset is None:
            raise RuntimeError("Dataset is not loaded")

        dp = self.dataset[idx]
        if method == "base":
            pred = qa_system.generate_answer(dp.question)
        else:
            retrieved = self.retriever.retrieve(dp.question)
            docs = [doc for doc, _score in retrieved]
            pred = qa_system.generate_answer(dp.question, docs)
        return idx, pred, dp.answer

    def run_method(self, method: str, evaluator: Evaluator) -> None:
        if self.dataset is None:
            raise RuntimeError("Load dataset first")

        qa_system = self._build_qa_system(method)
        total = len(self.dataset)

        print("\n" + "=" * 72)
        print(f"Running method: {method}")
        print("=" * 72)

        use_parallel = bool(self.experiment_config.get("enable_parallel", True))
        workers = max(1, int(self.experiment_config.get("parallel_workers", 1)))

        if (not use_parallel) or workers == 1:
            for i in range(total):
                if (i + 1) % 25 == 0:
                    print(f"Progress: {i + 1}/{total}")
                _, pred, ref = self._predict_one(method, qa_system, i)
                evaluator.add(pred, ref)
            return

        print(f"Parallel inference enabled | workers={workers}")

        predictions: List[Optional[str]] = [None] * total
        references: List[Optional[str]] = [None] * total
        completed = 0

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self._predict_one, method, qa_system, i): i
                for i in range(total)
            }

            for future in as_completed(futures):
                idx = futures[future]
                try:
                    out_idx, pred, ref = future.result()
                except Exception as e:
                    out_idx = idx
                    pred = "insufficient information"
                    ref = self.dataset[idx].answer
                    print(f"Worker failed at sample {idx}: {e}")

                predictions[out_idx] = pred
                references[out_idx] = ref
                completed += 1
                if completed % 25 == 0 or completed == total:
                    print(f"Progress: {completed}/{total}")

        for i in range(total):
            evaluator.add(predictions[i] or "", references[i] or "")

    def run_all_experiments(self) -> Dict[str, Dict[str, float]]:
        self.load_dataset()

        methods = self.experiment_config.get("methods", ["base", "naive_rag", "lightrag", "gcpo"])
        needs_retrieval = any(m in RETRIEVAL_METHODS for m in methods)
        needs_graph = any(m in GRAPH_METHODS for m in methods)

        if needs_retrieval:
            self.build_retrieval_index()

        if needs_graph:
            self.build_knowledge_graph()

        results: Dict[str, Dict[str, float]] = {}

        for method in methods:
            evaluator = Evaluator()
            self.run_method(method, evaluator)
            metrics = evaluator.get_average_metrics()
            results[method] = metrics
            evaluator.print_results()

            if self.experiment_config.get("save_predictions", True):
                evaluator.save_results(str(self.run_dir / f"{method}_predictions.json"))

            # incremental summary save to avoid losing long-run results on interruption
            self._persist_summary(results)

        if self.kg and self.experiment_config.get("save_intermediate", True):
            self.kg.save(str(self.run_dir / "knowledge_graph.json"))

        self._persist_summary(results)
        print(f"\nSummary saved to: {self.summary_path}")
        self._print_comparison_table(results)
        return results

    def _print_comparison_table(self, results: Dict[str, Dict[str, float]]) -> None:
        print("\n" + "=" * 72)
        print("Method Comparison")
        print("=" * 72)
        print(f"{'Method':<20}{'EM':<12}{'F1':<12}")
        print("-" * 72)
        for method, metrics in results.items():
            print(f"{method:<20}{metrics.get('em', 0.0):<12.4f}{metrics.get('f1', 0.0):<12.4f}")
        print("=" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GCPO publishable experiment runner")
    parser.add_argument(
        "--method",
        type=str,
        choices=[
            "base",
            "naive_rag",
            "lightrag",
            "gcpo",
            "gcpo_no_path",
            "gcpo_no_penalty",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--model", type=str, choices=["ollama", "openai"], default=None)
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--workers", type=int, default=None, help="override parallel workers")
    parser.add_argument("--graph-workers", type=int, default=None, help="override graph build workers")
    parser.add_argument("--sequential", action="store_true", help="disable parallel inference")
    parser.add_argument("--methods", type=str, default=None, help="comma-separated methods, e.g. lightrag,gcpo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_config = get_model_config()
    experiment_config = get_experiment_config()
    retrieval_config = get_retrieval_config()
    graph_config = get_graph_config()
    gcpo_config = get_gcpo_config()

    if args.model:
        model_config["type"] = args.model

    if args.num_samples is not None:
        experiment_config["num_samples"] = args.num_samples

    if args.data_path:
        data_path = Path(args.data_path)
        experiment_config["data_dir"] = data_path.parent
        experiment_config["data_file"] = data_path.name

    if args.workers is not None:
        experiment_config["parallel_workers"] = args.workers

    if args.graph_workers is not None:
        experiment_config["graph_build_workers"] = args.graph_workers

    if args.sequential:
        experiment_config["enable_parallel"] = False

    if args.methods:
        requested = [m.strip() for m in args.methods.split(",") if m.strip()]
        allowed = {"base", "naive_rag", "lightrag", "gcpo", "gcpo_no_path", "gcpo_no_penalty"}
        invalid = [m for m in requested if m not in allowed]
        if invalid:
            raise ValueError(f"Unsupported methods in --methods: {invalid}")
        if not requested:
            raise ValueError("--methods is empty")
        experiment_config["methods"] = requested
    elif args.method == "all":
        experiment_config["methods"] = [
            "base",
            "naive_rag",
            "lightrag",
            "gcpo",
            "gcpo_no_path",
            "gcpo_no_penalty",
        ]
    else:
        experiment_config["methods"] = [args.method]

    print("=" * 72)
    print("GCPO Publishable Experiment")
    print("=" * 72)
    print("Model:", model_config["type"], model_config["model_name"])
    print("Samples:", experiment_config["num_samples"])
    print("Methods:", ", ".join(experiment_config["methods"]))
    print("Parallel inference:", experiment_config.get("enable_parallel", True))
    print("Workers:", experiment_config.get("parallel_workers"))
    print("Graph workers:", experiment_config.get("graph_build_workers"))
    print("Model max_concurrency:", model_config.get("max_concurrency"))
    print("=" * 72)

    runner = ExperimentRunner(
        model_config=model_config,
        experiment_config=experiment_config,
        retrieval_config=retrieval_config,
        graph_config=graph_config,
        gcpo_config=gcpo_config,
    )

    runner.run_all_experiments()
    print("\nExperiment finished.")


if __name__ == "__main__":
    main()


