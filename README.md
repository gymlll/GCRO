# GCPO: Graph-Constrained Prompt Optimization

**Graph-Constrained Prompt Optimization (GCPO)** - A reasoning framework that combines retrieval, knowledge graph construction, and graph-constrained prompt optimization for complex multi-hop question answering.

## 📋 Overview

This repository implements the GCPO framework for complex reasoning tasks:

1. **Evidence Retrieval** - BM25-based retrieval from knowledge corpus
2. **Graph Construction** - Entity-relation graph using LightRAG-style extraction
3. **Graph-Constrained Optimization** - Prompt search within graph-induced subspaces
4. **Frozen Model Evaluation** - Model-agnostic reasoning alignment layer

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- API access to an OpenAI-compatible LLM endpoint

### Installation

```bash
git clone <repository-url>
cd gcpo-reasoning
pip install -r requirements.txt
```

### Configuration

**⚠️ IMPORTANT: Never commit real API keys to version control**

Set your API credentials via environment variables:

```bash
# Linux/macOS
export GCPO_API_KEY="your_api_key_here"
export GCPO_MODEL_NAME="your_model_name"
export GCPO_BASE_URL="https://your-api-endpoint.com/v1"

# Windows PowerShell
$env:GCPO_API_KEY="your_api_key_here"
$env:GCPO_MODEL_NAME="your_model_name"
$env:GCPO_BASE_URL="https://your-api-endpoint.com/v1"
```

### Download Dataset

The HotpotQA dataset is not included in this repository. Download it manually:

```bash
# Download HotpotQA dev set
python download_hotpot.py

# Or manually download from:
# https://hotpotqa.github.io/
# Place in: data/hotpotqa/hotpot_dev_distractor_v1.json
```

## 🧪 Run Experiments

```bash
# Quick test with 100 samples
python experiment.py --method all --num-samples 100

# Full evaluation on entire dataset
python experiment.py --method all

# Run specific methods only
python experiment.py --method gcpo
python experiment.py --method base,naive_rag,lightrag

# Sequential mode (for debugging)
python experiment.py --method gcpo --sequential
```

### Results

Each run creates a timestamped directory in `results/`:

```
results/run_YYYYMMDD_HHMMSS/
├── experiment_summary.json      # Aggregate metrics
├── base_predictions.json        # Baseline predictions
├── naive_rag_predictions.json   # RAG predictions
├── lightrag_predictions.json    # LightRAG predictions
├── gcpo_predictions.json        # GCPO predictions
├── knowledge_graph.json         # Extracted knowledge graph
└── analysis_report.md           # Human-readable analysis
```

## 📊 Analyze Results

The runner now supports parallel sample inference and parallel KG building.

### Recommended settings for your API (10 concurrent requests)

```bash
# PowerShell
$env:GCPO_MAX_CONCURRENCY="10"      # hard cap in model layer
$env:GCPO_PARALLEL_WORKERS="10"     # sample-level parallel workers
$env:GCPO_GRAPH_BUILD_WORKERS="10"  # graph extraction workers
```

Run with explicit overrides:

```bash
python experiment.py --method all --workers 10 --graph-workers 10
```

Fallback to sequential mode for debugging:

```bash
python experiment.py --method gcpo --sequential
```

## 4. Analyze one run

```bash
# Analyze the latest run
python analyze_results.py

# Analyze a specific run
python analyze_results.py --run-dir results/run_20260305_120000
```

## 🏗️ Project Structure

```
gcpo-reasoning/
├── config.py              # Configuration management
├── gcpo.py                # GCPO algorithm implementation
├── models.py              # LLM interface (OpenAI-compatible)
├── graph.py               # Knowledge graph construction
├── retrieval.py           # BM25 retrieval
├── experiment.py          # Main experiment runner
├── evaluate.py            # EM/F1 metrics
├── analyze_results.py     # Result analysis
├── prompt.py              # Prompt templates
├── data.py                # Data loading utilities
├── download_hotpot.py     # Dataset download script
├── tune_gcpo.py           # Hyperparameter tuning
├── requirements.txt       # Python dependencies
└── data/                  # Data directory (empty, download required)
```

## 🔧 Methods

| Method | Description |
|--------|-------------|
| `base` | No retrieval, direct prompting |
| `naive_rag` | Retrieval + direct context injection |
| `lightrag` | Graph-aware prompting without optimization |
| `gcpo` | Full GCPO with path constraints and penalties |
| `gcpo_no_path` | Ablation: without path constraints |
| `gcpo_no_penalty` | Ablation: without hallucination penalties |

## ⚙️ Configuration

All hyperparameters are configured in `config.py`:

- **GCPO**: Penalty weights, thresholds, prompt variants
- **Retrieval**: BM25 parameters, top_k
- **Graph**: Entity types, max hops, subgraph size
- **Experiment**: Sample size, parallel workers

Override via environment variables:

```bash
export GCPO_HALLUCINATION_PENALTY=0.35
export GCPO_W_DOC_OVERLAP=0.48
export GCPO_MAX_REASONING_PATHS=10
```

## 🔬 Reproducibility

- Temperature set to 0.0 for deterministic outputs
- Fixed retrieval budget across all methods
- Random seed: 42
- Each run directory is self-contained for analysis

## 📝 Citation

```bibtex
@article{your-paper-gcpo,
  title={Graph-Constrained Prompt Optimization for Complex Reasoning},
  author={Your Name},
  year={2026},
  journal={arXiv preprint}
}
```

## ⚠️ Important Notes

- **API Keys**: Never commit real API keys. Use environment variables only.
- **Data**: HotpotQA must be downloaded separately (see Download Dataset section)
- **Results**: Generated results are not included in the repository
- **Model**: Works with any OpenAI-compatible API endpoint
