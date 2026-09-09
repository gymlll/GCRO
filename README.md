# GCRO: Graph-Conditioned Answer Reranking for Reliable Multi-Hop Question Answering

This repository contains the official implementation, frozen evaluation protocol, and analysis
tooling for the paper

> **Graph-Conditioned Answer Reranking for Reliable Multi-Hop Question Answering:
> Mechanisms and Operating Conditions**
> Yiming Gai, Xingyu Wang, Bin Liu, Ying Li, Haogang Zhu, Yingying Zhang, and Xuefei Huang
> Hangzhou International Innovation Institute, Beihang University
> *IEEE Transactions on Computational Social Systems* (under review)

**[中文文档](#中文版)**

---

## Overview

GCRO is a training-free, model-agnostic answer-selection layer that sits between a frozen reader
LLM and the final answer of a multi-hop QA system. Instead of fine-tuning the reader, GCRO

1. builds a per-question evidence graph from the retrieved paragraphs,
2. derives interpretable, graph-grounded features for every candidate answer produced by the
   reader (e.g., self-consistency sampling), and
3. reranks the candidate pool with a **frozen linear scorer** whose weights are tuned on a small
   held-out set via exact-match grid search — no gradient training, no reader modification.

Two families of graph conditions are applied at selection time:

- **Hard constraints** (feasible-set contraction) for routeable question types — entity-path and
  entity-choice/boolean *comparison* policies. Infeasible candidates trigger bounded
  regeneration, and inconclusive comparisons fail closed.
- **Soft penalties/rewards** for all questions: document support, graph coverage, path alignment,
  and citation quality, against penalties for unsupported entities, structural inconsistency, and
  verbosity.

The scorer is deliberately kept linear and inspectable: every decision decomposes into seven
named features, which is what enables the mechanism-level analysis (which signal carries the
accuracy, on which dataset, and under which operating conditions) reported in the paper.

### Design invariants

1. Test-time routing uses the **question text only**; gold answers/types are used solely for
   post-hoc analysis.
2. Candidates are indexed instances — five equal normalized answers still count as five
   candidates for the contraction statistics.
3. Hard filtering applies only to `entity_path` and resolvable `comparison` policies; numeric and
   free-form answer surfaces are soft-only.
4. The graph extracted for a question is cached and shared across every reasoning backbone;
   baselines with their own graph builders use separate namespaces.
5. Reliability evaluation (claim-level fact verification) is fully independent of the GCRO
   scoring objective.

## Repository structure

```
GCRO/
├── src/gcro/                # core package
│   ├── data/                # loaders, deterministic splits, serialization
│   ├── retrieval/           # BM25 primary + BGE embedding/reranker robustness arm
│   ├── kg/                  # grammar-constrained KG extraction, query graphs, noise model
│   ├── routing/             # question-text-only policy router (comparison-first)
│   ├── prompting/           # candidate generation strategies
│   ├── candidates/          # grammar-constrained candidate parsing
│   ├── constraints/         # hard feasible-set engine (entity-path, comparison) + fallback
│   ├── scoring/             # feature extraction, simplex-grid weight tuning, aggregation
│   ├── baselines/           # self-consistency, ToT, LightRAG/GraphRAG delegation, workers
│   ├── reliability/         # claim decomposition + MiniCheck verification
│   ├── evaluation/          # EM/F1, ablations, cost grids, statistics, audits
│   ├── experiments/         # campaign orchestration, gates
│   ├── models/              # OpenAI-compatible adapters, metering, request journal
│   └── reporting/           # tidy tables and reports
├── scripts/                 # runnable entry points (see docs/RUN_ORDER.md)
├── configs/                 # base config, model/executor templates, compiled EBNF grammars
├── tests/                   # pytest suite (unit + protocol tests)
├── docs/                    # runbook, design decisions, baseline runbook, model adapter
├── figures/                 # scripts that regenerate the paper figures
├── deployments/             # official-baseline runtime deployment helpers
└── vendor/                  # pinned baseline lockfile
```

## Installation

Requires **Python ≥ 3.10**.

```bash
git clone git@github.com:gymlll/GCRO.git
cd GCRO
python -m pip install -e '.[dev]'
```

Model endpoints are expected as local OpenAI-compatible services (three chat models, BGE
embeddings, BGE reranker, and a pinned MiniCheck evaluator). Copy the template and point it at
your deployment:

```bash
cp configs/models.template.yaml configs/models.local.yaml   # edit base URLs
```

Endpoint URLs can be overridden per model via the `GCRO_*_BASE_URL` environment variables
documented in [`docs/MODEL_ADAPTER.md`](docs/MODEL_ADAPTER.md). No credential is stored in the
repository; the adapter fails closed on transport or schema errors and journals every physical
request (tokens, latency, retries).

> **Note.** `configs/base.yaml` contains the absolute paths used in the reported experiments
> (dataset sources, artifact root, run root). Adapt them to your machine; all other settings
> (splits, seeds, thresholds, grids) should be left unchanged for reproduction.

## Datasets and splits

The pipeline reads the labeled development splits directly:

| Dataset | Split | Questions |
|---|---|---|
| HotpotQA (distractor) | validation | 7,405 |
| 2WikiMultiHopQA | development | 12,576 |
| MuSiQue (answerable) | development | 2,417 |

For each dataset the deterministic split is `tune=500` and `test=1000` (seed 42, seeded source
order permutation). Derived subsets (Gate 300, expanded gate, shared 500, 32B backbone 500,
reliability audit 100) are frozen question-ID lists derived from the published IDs — never
sampled at run time.

## Running

The frozen artifact order, exact commands, and pause points are in
[`docs/RUN_ORDER.md`](docs/RUN_ORDER.md). The pipeline stages are:

```
prepare-data -> retrieve -> extract-kg -> build-query-graph -> generate-candidates
             -> constrain/score/aggregate -> evaluate -> statistics/report
```

Typical entry points:

```bash
# validate the experiment matrix without executing anything
python scripts/plan_experiment_matrix.py --priority P0 --output artifacts/plans/p0-readiness.json

# data preparation (no model calls)
python scripts/prepare_data.py

# KG extraction / candidate generation / scoring
python scripts/extract_kg.py
python scripts/generate_candidates.py
python scripts/tune_scorer.py
python scripts/run_gcro.py

# evaluation, statistics, tables
python scripts/evaluate_predictions.py
python scripts/run_statistics.py
python scripts/export_table.py
```

Every stage writes JSONL plus a manifest (configuration hash, input hashes, schema version,
completion status), which makes expensive stages resumable and prevents cross-configuration
cache reuse.

### Tests

```bash
pytest
```

### Figures

The paper figures can be regenerated from the analysis artifacts:

```bash
python figures/make_figure1_pipeline.py
python figures/make_figure2_comparison.py
```

## Reproducibility

- Temperature 0.0 for all deterministic stages; generation seeds `[42, 43, 44]`.
- Random seed 42 for splits; frozen question-ID lists for every subset.
- Weight tuning: simplex grid (step 0.1), objective = question-level exact match on the tune
  split, token-F1 tie-break; deployed weights are frozen thereafter.
- Paired bootstrap (10,000 resamples, seed 13) for all reported confidence intervals.
- The model adapter checks returned model identities and records physical usage, so cost
  accounting matches actual API traffic.

## Citation

The paper is currently under review. A formal citation entry will be provided here upon
acceptance; in the meantime, please refer to this repository by its title and URL.

## Contact

For questions about the code or the reported experiments, please open an issue at
<https://github.com/gymlll/GCRO/issues>.

---

# 中文版

# GCRO：面向可靠多跳问答的图条件答案重排序

本仓库是论文《Graph-Conditioned Answer Reranking for Reliable Multi-Hop Question Answering:
Mechanisms and Operating Conditions》的官方实现，包含完整实验流程、冻结的评测协议与分析工具。

> **论文信息**
> 作者：Yiming Gai, Xingyu Wang, Bin Liu, Ying Li, Haogang Zhu, Yingying Zhang, Xuefei Huang
> 单位：北京航空航天大学 杭州国际创新研究院
> 投稿：IEEE Transactions on Computational Social Systems（审稿中）

## 方法概述

GCRO 是一个免训练、与模型无关的答案选择层，位于冻结的阅读模型与最终答案之间。它不微调
阅读模型，而是：

1. 从检索到的证据段落中为每个问题构建证据图；
2. 为阅读模型产生的每个候选答案（如自一致性采样）提取可解释的、以图为依据的特征；
3. 用**冻结的线性打分器**对候选池重排序——权重在小型调优集上以精确匹配为目标做网格搜索
   得到，无梯度训练、不改动阅读模型。

选择时施加两类图条件：

- **硬约束**（可行集收缩）：仅作用于可路由的问题类型——实体路径（entity_path）与实体
  选择/布尔比较（comparison）策略。不可行候选触发有界再生成；无法判定的比较问题失效关闭
  （fail-closed）。
- **软奖励/惩罚**：作用于全部问题，包括文档支持度、图覆盖、路径对齐、引用质量四项奖励，
  以及无支持实体、结构不一致、冗长三项惩罚。

打分器刻意保持线性、可检查：每个决策都分解为七个具名特征，这正是论文中机制层面分析
（哪个信号在哪个数据集上、何种运行条件下承载了精度收益）的基础。

### 设计不变量

1. 测试时路由**只使用问题文本**；标准答案/类型仅用于事后分析。
2. 候选是带索引的独立实例——五个归一化后相同的答案在收缩统计中仍计为五个候选。
3. 硬过滤只作用于 `entity_path` 与可判定的 `comparison` 策略；数值类与自由形式答案仅走
   软打分。
4. 每个问题抽取的图会被缓存，并被所有推理骨干共享；自带图构建器的基线使用独立命名空间。
5. 可靠性评测（声明级事实核查）与 GCRO 打分目标完全独立。

## 仓库结构

```
GCRO/
├── src/gcro/                # 核心包
│   ├── data/                # 数据加载、确定性切分、序列化
│   ├── retrieval/           # BM25 主检索 + BGE 向量/重排鲁棒性分支
│   ├── kg/                  # 语法约束的知识图抽取、查询图、噪声模型
│   ├── routing/             # 仅用问题文本的策略路由（比较优先）
│   ├── prompting/           # 候选生成策略
│   ├── candidates/          # 语法约束的候选解析
│   ├── constraints/         # 硬约束可行集引擎（实体路径、比较）与回退
│   ├── scoring/             # 特征提取、单纯形网格权重调优、聚合
│   ├── baselines/           # 自一致性、ToT、LightRAG/GraphRAG 委托执行
│   ├── reliability/         # 声明分解 + MiniCheck 事实核查
│   ├── evaluation/          # EM/F1、消融、成本网格、统计、审计
│   ├── experiments/         # 实验编排与门控
│   ├── models/              # OpenAI 兼容适配器、计量、请求日志
│   └── reporting/           # 汇总表与报告
├── scripts/                 # 可运行入口（见 docs/RUN_ORDER.md）
├── configs/                 # 基础配置、模型/执行器模板、编译后的 EBNF 文法
├── tests/                   # pytest 测试套件
├── docs/                    # 运行手册、设计决策、基线手册、模型适配器
├── figures/                 # 论文图重生成脚本
├── deployments/             # 官方基线运行时部署辅助
└── vendor/                  # 固定的基线锁定文件
```

## 安装

要求 **Python ≥ 3.10**。

```bash
git clone git@github.com:gymlll/GCRO.git
cd GCRO
python -m pip install -e '.[dev]'
```

模型端点应为本地 OpenAI 兼容服务（三个对话模型、BGE 向量模型、BGE 重排模型，以及固定版本
的 MiniCheck 评估器）。复制模板并指向你的部署：

```bash
cp configs/models.template.yaml configs/models.local.yaml   # 修改 base URL
```

每个模型的端点地址可通过 `GCRO_*_BASE_URL` 环境变量覆盖，详见
[`docs/MODEL_ADAPTER.md`](docs/MODEL_ADAPTER.md)。仓库中不保存任何凭据；适配器在传输或
schema 错误时失效关闭，并记录每一次物理请求（token、延迟、重试）。

> **说明**：`configs/base.yaml` 中包含报告实验所用的绝对路径（数据源、artifact 根目录、
> run 根目录），请按你的机器修改；其余设置（切分、种子、阈值、网格）在复现时请保持不变。

## 数据集与切分

流程直接读取带标注的开发集：

| 数据集 | 切分 | 问题数 |
|---|---|---|
| HotpotQA（distractor） | validation | 7,405 |
| 2WikiMultiHopQA | development | 12,576 |
| MuSiQue（可回答） | development | 2,417 |

每个数据集采用确定性切分：`tune=500`、`test=1000`（种子 42，按源顺序的种子化置换）。所有
派生子集（Gate 300、扩展 gate、共享 500、32B 骨干 500、可靠性审计 100）均为从已发布 ID
导出的冻结问题 ID 列表，运行时从不重新采样。

## 运行

冻结的 artifact 顺序、确切命令与暂停点见 [`docs/RUN_ORDER.md`](docs/RUN_ORDER.md)。流程
阶段为：

```
prepare-data -> retrieve -> extract-kg -> build-query-graph -> generate-candidates
             -> constrain/score/aggregate -> evaluate -> statistics/report
```

常用入口：

```bash
# 只校验实验矩阵，不执行任何实验
python scripts/plan_experiment_matrix.py --priority P0 --output artifacts/plans/p0-readiness.json

# 数据准备（无模型调用）
python scripts/prepare_data.py

# 知识图抽取 / 候选生成 / 打分
python scripts/extract_kg.py
python scripts/generate_candidates.py
python scripts/tune_scorer.py
python scripts/run_gcro.py

# 评测、统计、表格
python scripts/evaluate_predictions.py
python scripts/run_statistics.py
python scripts/export_table.py
```

每个阶段输出 JSONL 及一份 manifest（配置哈希、输入哈希、schema 版本、完成状态），使高开销
阶段可续跑，并防止跨配置的缓存被静默复用。

### 测试

```bash
pytest
```

### 论文图

论文图可由分析 artifact 重新生成：

```bash
python figures/make_figure1_pipeline.py
python figures/make_figure2_comparison.py
```

## 可复现性

- 所有确定性阶段温度为 0.0；生成种子为 `[42, 43, 44]`。
- 切分随机种子 42；每个子集均使用冻结的问题 ID 列表。
- 权重调优：单纯形网格（步长 0.1），目标为调优集上的问题级精确匹配，token-F1 决胜；
  部署权重此后冻结。
- 所有报告的置信区间均使用配对 bootstrap（10,000 次重采样，种子 13）。
- 模型适配器校验返回的模型身份并记录物理用量，成本核算与真实 API 流量一致。

## 引用

论文目前处于审稿阶段，正式引用条目将在录用后补充；在此之前，请以论文标题与本仓库地址
进行引用。

## 联系方式

关于代码或报告实验的问题，请在 <https://github.com/gymlll/GCRO/issues> 提交 issue。
