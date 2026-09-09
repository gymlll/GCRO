# Experiment matrix and evidence mapping

`configs/experiment_matrix.yaml` is the executable inventory.  It keeps P0, P1, and P2 separate so
an optional experiment cannot silently become part of the paper's main claim.

| Evidence block | Data / subset | Required outputs | Reviewer purpose |
|---|---|---|---|
| Main QA | all three test-1000 sets, 8B + 7B | EM, F1, paired CI, adjusted p | backbone/family and baseline comparison |
| Prompt controls | identical named test-500 IDs | CoT, SC, ToT, paired no-graph, GCRO; diversity and cost | isolate multi-sampling/prompt effects |
| Gate 3 | HotpotQA tune-prefix 300, 32B | primary GCRO vs controlled LightRAG decision; no-graph mechanism diagnostic | decide whether the strong-backbone gain persists without touching test data |
| Strong model | identical named test-500 IDs, 32B | LightRAG controlled, no-graph, GCRO | test backbone-scale dependence |
| Constraint behavior | all questions plus policy strata | hard rate, gamma/rho/enrichment, oracle metrics, empty/regen/fallback | prove candidate-level filtering really occurs |
| KG quality | 2Wiki + 500 blinded triples | gold-chain recall/coverage; human precision and kappa | extraction quality without invalid automatic precision |
| Graph noise | 0/10/20/30%, deletion and injection separately | EM/F1, retention, fallback, pass/SVR/unsupported rates | recall-vs-precision error propagation |
| Reliability | full test-1000 at four points; one globally balanced 100-observation human audit | independent NLI groundedness, unsupported rate, SVR, paired question-level CI, human agreement | avoid circular self-evaluation and pseudoreplication |
| Ablation | HotpotQA and MuSiQue | full/no hard/no path/no graph score/no aggregation | module isolation and complexity claim |
| Cost | every reported method | requests, completions, input/output tokens, latency, extraction/regen breakdown | performance-cost tradeoff |
| Scorer | exact published held-out test IDs and five round-zero candidates | AUC, point-biserial, oracle gap, clustered CI; tune heatmap | validate heuristic surrogate |
| E2 (P1) | exact same published test IDs on both BM25 and BGE+rerank, or neither | grouped OOF AUC/log-loss/calibration, clustered delta, block permutation | incremental graph signal |

## Stage order

1. `prepare_data.py` publishes immutable IDs and canonical examples.
2. `build_retrieval_cache.py` ranks only each question's allowed distractor pool. Optional BGE
   retrieval is question-checkpointed and publishes a separate flat embedding/reranking ledger;
   every resume is bound to the exact selection, retrieval-visible inputs, config, and source hashes.
3. `extract_kg.py` creates the fixed-extractor graph once per question/retriever.
4. `generate_candidates.py` creates graph, no-graph, and path-ablation candidate caches.
5. `tune_scorer.py` consumes tune artifacts only and freezes one pooled weight vector.
6. Method and baseline runners consume the same named ID manifests and upstream caches.
7. Evaluation scripts join by `question_id`, never array position, validate manifest-backed inputs,
   and bind report artifacts to the published selection's ordered and set hashes.

All three Gate decisions use `gate_hotpotqa`, the fixed 300-ID prefix of HotpotQA tune. Gate 3 is
decided only from GCRO minus controlled LightRAG; GCRO minus no-graph is retained solely as a
mechanism diagnostic and cannot change the Gate status or scaling trigger. If the primary Gate-3
interval is inconclusive, there is one preregistered expansion to HotpotQA `gate_expanded`, containing
the original tune-500 followed by 500 previously unused development IDs. The added IDs use positions
1500–1999 of the same seed-42 source permutation; positions 500–1499 remain the held-out test set.
The expansion therefore contains 1,000 questions, retains the initial 300-ID prefix, and preserves
the same methods, comparison, thresholds, and scorer weights without interim design changes. A
second inconclusive result stops the Gate analysis. Held-out test IDs and the separate
three-dataset `backbone_32b` result table never determine a Gate decision.

## Model-dependent readiness boundary

Stages 1 and primary BM25 in stage 2 are local.  The core adapter now connects the three chat
backbones plus BGE embedding/reranking services described in `MODEL_ADAPTER.md`.  A successful,
manifest-backed service smoke test is required before formal model-dependent artifacts.
Author-released GraphRAG, LightRAG, ToT, and MiniCheck stay in their pinned isolated environments
described in `BASELINE_RUNBOOK.md`.
