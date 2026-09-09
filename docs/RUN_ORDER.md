# Frozen execution order

This is the handoff runbook for the revision experiments.  It is intentionally
written before any model endpoint is connected.  The commands below are
templates only: **do not launch model-dependent phases until
`src/gcro/models/user_adapter.py` has been wired and its returned model IDs and
usage fields have been checked.**

The working directory for every command is `/home/gaiyiming/Paper/code`.
Nothing in this runbook uses a gold answer, support fact, gold reasoning type,
or 2Wiki gold triple during routing, generation, filtering, or selection.

## 0. One-time environment and dry plan

Install the core package in a dedicated environment after choosing the Python
interpreter:

```bash
python -m pip install -e '.[dev]'
```

The planner only validates the matrix/DAG and writes a readiness report; it
does not execute an experiment:

```bash
python scripts/plan_experiment_matrix.py \
  --priority P0 \
  --output artifacts/plans/p0-readiness.json
```

Use `--require-selections` only after Phase 1.  P1 must be requested
separately; in particular, BGE+reranker E2 is all-or-nothing.

### 0.1 Freeze formal inputs and verify before every phase

The proposed `launch_v6` imports only unchanged data, retrieval, KG and preparation
plans from stopped `launch_v5`. All prior candidates are archived and regenerated.
The existing v4→v5 parser-equivalence proof remains fully validated as a nested
source; its imported files keep their original paths and bytes. Ordinary
cross-freeze resume remains prohibited without explicit proof. See
[the import protocol](COMPATIBLE_ARTIFACT_IMPORT.md). After all candidate/baseline
format changes and offline checks are complete, publish the new upstream proof
before the new snapshot (never overwrite existing proofs):

```bash
export GCRO_MODEL_JOURNAL_ROOT=/data/gaiyiming/gcro_tcss_revision_20260905/evidence/model_requests/launch_v6
/data/gaiyiming/gcro_tcss_revision_20260905/environment/venv/bin/python \
  scripts/audit_upstream_artifact_import.py \
  --source-snapshot /data/gaiyiming/gcro_tcss_revision_20260905/evidence/input_freeze/formal_campaign_inputs.launch_v5.json \
  --source-archive /data/gaiyiming/gcro_tcss_revision_20260905/evidence/input_freeze/formal_sources_launch_v5.tar.gz \
  --campaign-root /data/gaiyiming/gcro_tcss_revision_20260905 \
  --output /data/gaiyiming/gcro_tcss_revision_20260905/evidence/compatible_import/launch_v5_to_v6/import_proof.json
```

After code, configs, the paper experiment plan, dataset sources, model-calling
documentation, and the validated official-adapter configuration are final,
publish one formal input freeze. Run the snapshot itself through the evidence
wrapper so its combined log and append-only receipt are retained. Enable the
HTTP request journal before freezing; retain the same exported path for every
verification, phase and resume under this freeze:

```bash
export GCRO_MODEL_JOURNAL_ROOT=/data/gaiyiming/gcro_tcss_revision_20260905/evidence/model_requests/launch_v6

/data/gaiyiming/gcro_tcss_revision_20260905/environment/venv/bin/python \
  scripts/run_with_evidence.py \
  --ledger /data/gaiyiming/gcro_tcss_revision_20260905/evidence/execution_receipts.jsonl \
  --log-dir /data/gaiyiming/gcro_tcss_revision_20260905/logs/campaign \
  --name snapshot_campaign_inputs \
  -- \
  /data/gaiyiming/gcro_tcss_revision_20260905/environment/venv/bin/python \
  scripts/snapshot_campaign_inputs.py \
  --config configs/base.yaml \
  --matrix-config configs/experiment_matrix.yaml \
  --paper-plan-root /home/gaiyiming/Paper/论文20260905内容 \
  --model-doc /home/gaiyiming/Paper/模型调用文档.md \
  --compatible-artifact-import /data/gaiyiming/gcro_tcss_revision_20260905/evidence/compatible_import/launch_v5_to_v6/import_proof.json \
  --official-adapter-config \
    /data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/official_adapters.phase_budgets.json \
  --output \
    /data/gaiyiming/gcro_tcss_revision_20260905/evidence/input_freeze/formal_campaign_inputs.launch_v6.json
```

Immediately before **each** standard Phase A--C launch, full-campaign Phase
D--F launch, or conditional Gate-expansion Phase A--C launch, invoke the
verifier through the same wrapper. Use a unique phase/attempt label and output
path so prior evidence is never overwritten; this Phase-A example is the
template:

```bash
/data/gaiyiming/gcro_tcss_revision_20260905/environment/venv/bin/python \
  scripts/run_with_evidence.py \
  --ledger /data/gaiyiming/gcro_tcss_revision_20260905/evidence/execution_receipts.jsonl \
  --log-dir /data/gaiyiming/gcro_tcss_revision_20260905/logs/campaign \
  --name verify_input_freeze_before_phase_A_attempt_01 \
  -- \
  /data/gaiyiming/gcro_tcss_revision_20260905/environment/venv/bin/python \
  scripts/verify_campaign_input_freeze.py \
  --snapshot \
    /data/gaiyiming/gcro_tcss_revision_20260905/evidence/input_freeze/formal_campaign_inputs.launch_v6.json \
  --output \
    /data/gaiyiming/gcro_tcss_revision_20260905/evidence/input_freeze/verifications/before_phase_A_attempt_01.json
```

Launch the phase only if the wrapper exits zero and the output is a complete
`verify_campaign_input_freeze` artifact with `status=passed`. For formal
execution, invoke campaign phases separately rather than relying on
`--phase all`, so a fresh verification occurs at every phase boundary. Repeat
the template with a unique label for B, C, D, E, F, and for each Gate
expansion phase.

If verification detects any code, config, paper-plan, dataset-source,
model-documentation, or official-adapter drift, stop immediately. Review the
change, assign a new versioned campaign output root/namespace, publish a new
freeze there, and restart the affected chain. Ordinary `--resume` cannot cross
that boundary. Preserving unaffected artifacts requires the separately sealed,
explicit import proof described above; configuration equality alone is insufficient.

## 1. Freeze data and IDs

For unattended execution after publishing the input freeze, use the complete
supervisor. It verifies that same freeze before every phase, executes A--C,
performs the single development-1000 expansion only for an inconclusive Gate,
and then runs D--F and writes the final report:

```bash
/data/gaiyiming/gcro_tcss_revision_20260905/environment/venv/bin/python \
  scripts/run_complete_campaign.py \
  --snapshot /data/gaiyiming/gcro_tcss_revision_20260905/evidence/input_freeze/formal_campaign_inputs.launch_v6.json \
  --official-config /data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/official_adapters.phase_budgets.json \
  --model-annotations \
  --resume
```

The optional `GCRO_MODEL_JOURNAL_ROOT` setting defaults to disabled and is part
of the frozen transport identity. When enabled, each physical HTTP attempt
writes `<prefix>/<attempt-id>.request.json` before sending and a separate
`.completion.json` as soon as a response or transport exception arrives. Both
records are atomically written and fsynced. Completion records preserve the
full response body, reported usage, finish reasons and request reference before
application parsing. Transport failures without reported usage retain `null`,
and an unmatched request record means completion was not observed; it does not
prove that the provider processed no tokens. Journal write failure stops the
run. This journal is physical evidence, not an extra set of scored results or a
second cost denominator.

Generation records carry the available question/stage/document context. The
embedding and reranking interfaces expose only operation, model and batch
context, so their question and caller request IDs remain `null`. No headers,
Authorization values, environment contents or arbitrary metadata are copied;
URL credentials and query parameters are omitted. The inference body and
original response body are retained as experiment evidence. Existing official
provider SDK calls that bypass `UserModelAdapter` are outside this journal.

The supervisor fixes formal experiment phases at 32 workers. The optional
`--model-annotations` runs authorized DeepSeek auxiliary labels on the three
completed blinded packets at eight API workers and keeps them separate from
human evaluation and formal inference-cost measurements.
Monitor `evidence/supervisor/state.json`; it records the active phase, failures,
Gate outcomes, and final report path. Each attempt has separate plans,
verifications, and event records. After an interruption, repeat the identical
command with `--resume`; a different input freeze without an exact audited import
is rejected. `--dry-run`
prints the workflow without executing commands or writing artifacts.

```bash
python scripts/prepare_data.py
```

This publishes tune-500/test-1000 and their deterministic prefix subsets.
Never reconstruct a subset with a new sampling command.  The important names
are:

| Selection | Parent | Size | Intended use |
|---|---|---:|---|
| `tune` | source permutation | 500 | scorer/router work; global weights remain frozen after tuning |
| `gate_expanded` | tune plus unused source permutation | 1000 | one conditional expansion per Gate; root split `gate_dev` |
| `test` | source permutation | 1000 | held-out main results |
| `gate_hotpotqa` | HotpotQA tune | 300 | Gates 1, 2, and 3 |
| `prompt_baselines_shared` | test | 500 | CoT/SC/ToT/no-graph/GCRO E6 |
| `backbone_32b` | test | 500 | three-dataset strong-backbone result table only; never a Gate decision |
| `self_extraction_diagnostic` | `gate_hotpotqa` | 300 | conditional 32B extractor check on the same Gate-3 IDs |
| `reliability_human_audit` | test | 100 | per-dataset sampling frame for one globally balanced 100-observation audit |

`gate_hotpotqa` and `self_extraction_diagnostic` carry an explicit
`datasets: [hotpotqa]` restriction in `base.yaml`. Split construction skips
both deterministically for 2WikiMultiHopQA and MuSiQue; on HotpotQA the
diagnostic is the same ordered 300-ID prefix as `gate_hotpotqa`.

For baseline runs, materialize the exact selection instead of passing the
whole root split.  Example:

```bash
python scripts/materialize_selection.py \
  --prepared artifacts/data/hotpotqa/prepared/test.jsonl \
  --ids artifacts/data/hotpotqa/ids/prompt_baselines_shared.json \
  --output artifacts/data/hotpotqa/materialized/prompt_baselines_shared.jsonl
```

## 2. Retrieval caches

Build BM25 independently for every dataset/selection used by the matrix.  One
representative command is:

```bash
python scripts/build_retrieval_cache.py \
  --dataset hotpotqa \
  --selection tune \
  --retriever bm25
```

Repeat for the relevant combinations of the three datasets and `tune`,
`test`, `prompt_baselines_shared`, and `backbone_32b`; add
`gate_hotpotqa` only for HotpotQA.  Each cache must say
`scope=per_question_distractor_pool`, use ranks starting at one, and record
`effective_k` when a pool contains fewer than five passages.

P1 BGE+reranker uses the same per-question pools and IDs:

```bash
python scripts/build_retrieval_cache.py \
  --dataset hotpotqa \
  --selection test \
  --retriever bge_rerank \
  --checkpoint-dir artifacts/retrieval/_checkpoints \
  --limit 100
```

`--limit` counts newly processed BGE questions per dataset, not already valid
checkpoints.  Continue an interrupted cache with the identical command plus
`--resume-checkpoints`; the runner refuses mismatched selection IDs,
retrieval-visible question inputs, model/config values, or source hashes.  It
publishes canonical files only after every selected ID is complete:
`artifacts/retrieval/bge_rerank/<dataset>/<selection>.jsonl` and the flat
`<selection>.usage.jsonl`.  Every non-empty question has one `embedding` and
one `reranking` usage row with its question, dataset, retriever, selection,
model, request count, model-reported input tokens, and model-reported latency.
BM25 remains a full deterministic local pass.  The checkpoint/limit flags are
BGE-only and are rejected by a BM25-only command.

Do not run E2 unless BGE+reranker caches and candidate features are complete
for all three datasets.

## 3. Fixed graph extraction

After the core adapter is available, extract one Qwen2.5-7B graph per
question/retriever and reuse it across reasoning backbones:

```bash
python scripts/extract_kg.py \
  --dataset hotpotqa \
  --selection tune \
  --retriever bm25
```

The graph namespace is `fixed_qwen25_7b`.  The command checkpoints each
question and exposes query-analysis, JSON-repair, extraction-token, and
component wall-clock costs.

Only if Gate 3 triggers the diagnostic, use the separate override and the
published diagnostic IDs:

```bash
python scripts/extract_kg.py \
  --config-override configs/self_extraction_32b.override.yaml \
  --dataset hotpotqa \
  --selection self_extraction_diagnostic \
  --retriever bm25
```

Never mix that namespace into the fixed-extractor main table.

## 4. Five candidates and the fallback prepass

For each reasoning model/dataset/selection, generate the five graph candidates
in the frozen strategy order:

```bash
python scripts/generate_candidates.py \
  --dataset hotpotqa \
  --selection tune \
  --retriever bm25 \
  --model llama3-8b-instruct \
  --mode graph
```

Generate the exact paired no-graph control with the same five strategies:

```bash
python scripts/generate_candidates.py \
  --dataset hotpotqa \
  --selection prompt_baselines_shared \
  --retriever bm25 \
  --model llama3-8b-instruct \
  --mode no_graph
```

For HotpotQA/MuSiQue path ablations, also generate `--mode graph_no_path`.
JSON parsing and its one repair attempt are shared across graph and no-graph
candidates.

Before tuning or final selection, cache the restricted candidate needed only
when the initial hard set is empty:

```bash
python scripts/generate_regeneration_candidates.py \
  --dataset hotpotqa \
  --selection tune \
  --retriever bm25 \
  --model llama3-8b-instruct \
  --candidate-mode graph \
  --policy-mode standard
```

For `no_path_information`, use the paired `graph_no_path` candidates and
`--policy-mode no_path_information`.  That intervention removes explicit path
prompts, path score, and entity-path hard filtering; resolvable comparison
filtering remains active.  Empty regeneration lists are preserved as explicit
per-question records.

## 5. Tune once, before any test analysis

Complete graph candidates and restricted-regeneration caches on tune-500 for
both Llama3-8B and Qwen2.5-7B across all three datasets, then run:

```bash
python scripts/tune_scorer.py \
  --dataset hotpotqa \
  --dataset 2wikimultihopqa \
  --dataset musique \
  --model llama3-8b-instruct \
  --model qwen2.5-7b-instruct \
  --retriever bm25
```

The tuner now replays the formal post-filter selection domain, including
restricted-regeneration survivors and explicit soft fallback.  It must write
one pooled weight vector and `test_data_used=false`.  Do not replace it with a
per-dataset or per-backbone vector in the main tables.

Freeze sensitivity files without looking at test outcomes:

```bash
python scripts/generate_weight_sensitivity.py \
  --weights artifacts/scoring/global_pooled_tune/weights.json \
  --output-dir artifacts/scoring/global_pooled_tune/sensitivity
```

## 6. Full GCRO and paired candidate controls

After Phase 5, run full GCRO on a named selection:

```bash
python scripts/run_gcro.py \
  --dataset hotpotqa \
  --selection test \
  --retriever bm25 \
  --model llama3-8b-instruct
```

The runner consumes the frozen regeneration prepass; it does not silently
generate a different fallback candidate after tuning.

Materialize the two controlled predictions without new model calls:

```bash
python scripts/materialize_candidate_control_predictions.py \
  --mode multi_prompt_no_graph \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --candidates artifacts/candidates/no_graph/llama3-8b-instruct/bm25/hotpotqa/test/candidates.jsonl \
  --model-id llama3-8b-instruct \
  --retriever bm25 \
  --output artifacts/method_runs/multi_prompt_no_graph/llama3-8b-instruct/bm25/hotpotqa/test/predictions.jsonl

python scripts/materialize_candidate_control_predictions.py \
  --mode graph_score_no_filter \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --question-results artifacts/method_runs/gcro/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --model-id llama3-8b-instruct \
  --retriever bm25 \
  --output artifacts/method_runs/graph_score_no_filter/llama3-8b-instruct/bm25/hotpotqa/test/predictions.jsonl
```

When a root prepared split is passed to these offline scripts, first
materialize the exact subset or supply the matching root split whose ID set is
identical to the input artifact.

## 7. Baselines

Use `run_baselines.py` for Base LLM, Naive RAG, CoT-RAG, SC, ToT, and the
author-released graph systems.  Example after model gateway factories exist:

```bash
python scripts/run_baselines.py \
  --input artifacts/data/hotpotqa/materialized/prompt_baselines_shared.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/prompt_baselines_shared.json \
  --retrieval artifacts/retrieval/bm25/hotpotqa/prompt_baselines_shared.jsonl \
  --output runs/hotpotqa/prompt-baselines.jsonl \
  --checkpoint-dir runs/checkpoints/hotpotqa/prompt-baselines \
  --resume-checkpoints \
  --method cot_rag \
  --method self_consistency \
  --method tot_5_request \
  --model-id llama3-8b-instruct \
  --gateway-factory deployment_adapter:create_gateway \
  --batched-gateway-factory deployment_adapter:create_native_batch_gateway
```

SC and ToT each produce the frozen generation seeds 42/43/44 as separate
replicates.  Strict ToT must retain request layout `[3,1,3,3,1]`, five physical
requests, eleven completions, and all six terminal candidates.  A sixth answer
synthesis request is invalid.

The unified runner can freshly replay GCRO-family selection over frozen artifacts.  For the formal
`graph_score_no_filter` cost row, run that method **alone** so both the result artifact and its usage
ledger contain exactly one deterministic row/marker per published question:

```bash
export GCRO_EXECUTOR_CONFIG=/absolute/path/to/gcro-executor.local.json
python scripts/run_baselines.py \
  --input artifacts/data/hotpotqa/prepared/test.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --retrieval artifacts/retrieval/bm25/hotpotqa/test.jsonl \
  --output artifacts/method_runs/graph_score_no_filter/llama3-8b-instruct/bm25/hotpotqa/test/fresh_replay_results.jsonl \
  --usage-output artifacts/method_runs/graph_score_no_filter/llama3-8b-instruct/bm25/hotpotqa/test/fresh_replay_usage.jsonl \
  --candidates-output artifacts/method_runs/graph_score_no_filter/llama3-8b-instruct/bm25/hotpotqa/test/fresh_replay_candidates.jsonl \
  --method graph_score_no_filter \
  --model-id llama3-8b-instruct \
  --gcro-executor-factory gcro.baselines.artifact_executor:artifact_executor_from_env

python scripts/evaluate_predictions.py \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --predictions artifacts/method_runs/graph_score_no_filter/llama3-8b-instruct/bm25/hotpotqa/test/fresh_replay_results.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --output results/hotpotqa/graph-score-no-filter-fresh.qa.json \
  --scores-output results/hotpotqa/graph-score-no-filter-fresh.qa.scores.jsonl
```

Copy `configs/gcro_executor.template.json`, fill only matching artifact paths,
and keep the local copy untracked.  The executor reconstructs the policy from
question text and never loads prepared gold annotations.  It recomputes graph
scores and aggregation for every question and records that observed component wall time while
keeping model requests, completions, tokens, and model latency at zero.  This is still not total
system cost; compose its upstream ledgers in Phase 13.  Do not use the cached
`materialize_candidate_control_predictions.py` pass as a latency source.

For GraphRAG/LightRAG, use the pinned localhost runtime described in
`docs/OFFICIAL_GRAPH_RUNTIME.md`.  After fetching the exact locked commits,
create only their isolated environments and validate both factories without a
model request:

```bash
GCRO_PYTHON_311=/home/gaiyiming/miniconda3/envs/embedding/bin/python \
  bash scripts/create_graph_baseline_envs.sh

/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/graphrag-3.1.2/bin/python \
  scripts/validate_official_runtime_factory.py --family graphrag
/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/lightrag-1.5.7/bin/python \
  scripts/validate_official_runtime_factory.py --family lightrag

python scripts/build_official_adapter_config.py \
  --output /data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/official_adapters.phase_budgets.json \
  --workspace-root /data/gaiyiming/gcro_tcss_revision_20260905/runs/official-baseline-workspaces-phase-budgets
```

Pass the resulting file with `--official-adapter-config`. Adapted runs receive
the whole per-question distractor pool; controlled runs receive exactly the
common ranked evidence. Never share a graph workspace between questions.

## 8. Main evaluation, E6, and statistics

Evaluate each prediction artifact against the matching prepared selection:

```bash
python scripts/evaluate_predictions.py \
  --examples artifacts/data/hotpotqa/materialized/prompt_baselines_shared.jsonl \
  --predictions runs/hotpotqa/prompt-baselines.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/prompt_baselines_shared.json \
  --output results/hotpotqa/prompt-baselines.qa.json \
  --scores-output results/hotpotqa/prompt-baselines.scores.jsonl
```

Evaluate round-zero diversity from the flat candidate ledgers or GCRO question
results:

```bash
python scripts/evaluate_candidates.py \
  --candidates runs/hotpotqa/prompt-baselines.candidates.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/prompt_baselines_shared.json \
  --output results/hotpotqa/prompt-baselines.diversity.json
```

Merge question-score artifacts only after verifying their manifests, then run
paired inference:

```bash
python scripts/merge_jsonl_artifacts.py \
  --input results/hotpotqa/gcro.scores.jsonl \
  --input results/hotpotqa/baselines.scores.jsonl \
  --identity-fields dataset,method,model_id,retriever,replicate_id,question_id \
  --stage merge_qa_question_scores \
  --output results/merged/main-question-scores.jsonl

python scripts/run_statistics.py \
  --scores results/merged/main-question-scores.jsonl \
  --metric exact_match \
  --comparison-family prompt_baselines \
  --output results/statistics/main-em.json
```

The statistics runner averages stochastic replicates per question for the
paired estimate, separately reports seed mean/sample-SD, enforces exact SC/ToT
seed sets, and applies Holm only to the frozen primary family.

Candidate diversity likewise retains the raw distinct-answer count `D`, adds the size-normalized
ratio `D/n`, and reports an exact common-five sensitivity for strict ToT. The latter is the mean
over its six leave-one-out five-terminal subsets; methods already producing five candidates use
their observed `D` unchanged.

After both five-variant ablation score merges exist, validate the complete grid and publish paired
Full-minus-ablation EM/F1 estimates (positive deltas favor Full):

```bash
python scripts/validate_ablation_grid.py \
  --scores results/ablations/llama3-8b-instruct/bm25/hotpotqa/all_variant_scores.jsonl \
  --scores results/ablations/llama3-8b-instruct/bm25/musique/all_variant_scores.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --selection-ids artifacts/data/musique/ids/test.json \
  --output results/ablations/full_vs_ablation.paired.json
```

The validator fails unless both test-1000 datasets, all five variants, Llama-3 8B, BM25, and one
deterministic replicate are present. Its report and sidecar manifest retain the exact input hashes,
per-method means, paired 95% bootstrap intervals, and within-dataset/metric Holm correction.

## 9. Constraint table and Gates

```bash
python scripts/evaluate_constraints.py \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --question-results artifacts/method_runs/gcro/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --model-id llama3-8b-instruct \
  --retriever bm25 \
  --output results/hotpotqa/constraints.json
```

Materialize the published initial Gate subset used by Gates 1--3. The complete
tune split is accepted for a Gate decision only by that Gate's separately
flagged, once-only inconclusive-expansion mode:

```bash
python scripts/materialize_selection.py \
  --prepared artifacts/data/hotpotqa/prepared/tune.jsonl \
  --ids artifacts/data/hotpotqa/ids/gate_hotpotqa.json \
  --output artifacts/data/hotpotqa/materialized/gate_hotpotqa.jsonl
```

Gate 1 accepts only a clean `run_gcro` artifact for the exact matrix context
(`hotpotqa/gate_hotpotqa/llama3-8b-instruct/bm25`). Its examples must be the
materialized selection above:

```bash
python scripts/evaluate_gates.py \
  --output results/gates/gate1-hotpotqa.json \
  gate1 \
  --examples artifacts/data/hotpotqa/materialized/gate_hotpotqa.jsonl \
  --question-results artifacts/method_runs/gcro/llama3-8b-instruct/bm25/hotpotqa/gate_hotpotqa/question_results.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/gate_hotpotqa.json
```

For Gate 2, first compute round-zero diversity from the single
`run_baselines_candidates` ledger containing exactly GCRO, no-graph
multi-prompt, and all three SC replicates. Do not pass
`--include-regeneration`:

```bash
python scripts/run_statistics.py \
  --scores results/gates/gate2-hotpotqa.scores.jsonl \
  --metric exact_match \
  --comparison-family gate2 \
  --output results/statistics/gate2-hotpotqa-em.json

python scripts/evaluate_candidates.py \
  --candidates runs/hotpotqa/gate2.candidates.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/gate_hotpotqa.json \
  --output results/gates/gate2-hotpotqa.diversity.json

python scripts/evaluate_gates.py \
  --output results/gates/gate2-hotpotqa.json \
  gate2 \
  --statistics results/statistics/gate2-hotpotqa-em.json \
  --diversity results/gates/gate2-hotpotqa.diversity.json \
  --selection-ids artifacts/data/hotpotqa/ids/gate_hotpotqa.json
```

### Gate 1 and Gate 2 once-only inconclusive expansions

Gate 1 and Gate 2 each start with the ordered 300 IDs in `gate_hotpotqa`.
If, and only if, the corresponding manifest-backed initial decision has
`status=inconclusive`, that Gate may be run once more on the complete published
HotpotQA `gate_expanded` selection of 1,000 questions. Its first 500 IDs
are the frozen tune set; the remaining 500 come from source-permutation
positions `[1500:2000]`, after excluding tune `[0:500]` and held-out test
`[500:1500]`. The initial 300 remain the exact ordered prefix. The separate
`gate_dev` root prevents expanded observations from entering scorer tuning.

Use the independent fail-closed campaign modes rather than assembling the
expanded runs by hand:

```bash
/data/gaiyiming/gcro_tcss_revision_20260905/environment/venv/bin/python \
  scripts/run_campaign.py \
  --mode gate1-inconclusive-expansion \
  --phase A \
  --workers 32 \
  --resume \
  --initial-gate1-decision \
    /data/gaiyiming/gcro_tcss_revision_20260905/results/gates/gate1_hotpotqa.json

/data/gaiyiming/gcro_tcss_revision_20260905/environment/venv/bin/python \
  scripts/run_campaign.py \
  --mode gate2-inconclusive-expansion \
  --phase A \
  --workers 32 \
  --resume \
  --initial-gate2-decision \
    /data/gaiyiming/gcro_tcss_revision_20260905/results/gates/gate2_hotpotqa.json
```

The commands show Phase A. After its successful freeze verification and
completion, rerun the matching command with `--phase B` and then `--phase C`,
performing the Section 0.1 verification immediately before each launch.

The two initial paths above are the stable ordinary-Phase-C handoffs. The
stable follow-up decisions are, respectively:

- `/data/gaiyiming/gcro_tcss_revision_20260905/results/gates/gate1_hotpotqa_dev1000.json`
- `/data/gaiyiming/gcro_tcss_revision_20260905/results/gates/gate2_hotpotqa_dev1000.json`

Each mode must validate the initial artifact and sidecar, the frozen
configuration/matrix hashes, the exact ordered 300-to-1000 prefix relation, and
that no previous expansion has occurred before it constructs a plan. Gate 1
therefore keeps `gcro`, `llama3-8b-instruct`, and `bm25`; Gate 2 keeps
`self_consistency`, `multi_prompt_no_graph`, and `gcro` with the same
`llama3-8b-instruct` and `bm25` context. Scorer weights and all Gate thresholds
also remain unchanged. Neither mode may schedule `test`, `backbone_32b`, a new
method, or a new model/retriever. If the dev-1000 decision is still
`inconclusive`, preserve it, report the Gate as unresolved, and stop; it cannot
trigger another expansion.

The expansion follows the original 1,000-question plan while keeping all
held-out test IDs excluded. Its 500 new development observations are used
only for the Gate decision; scorer weights remain those from tune-500.

Gate 3 is one HotpotQA development decision on the same published
`gate_hotpotqa` tune-prefix 300 used by Gates 1 and 2. The large and small
statistics artifacts must use those identical IDs. The primary decision and
gain-drop trigger are both GCRO versus controlled LightRAG. GCRO versus the
no-graph multi-prompt control is reported only as a mechanism diagnostic and
cannot affect the status. The large stratum is fixed to
`qwen2.5-32b-instruct/bm25`, while the explicit small reference must be one of
the primary-QA backbones:

```bash
python scripts/run_statistics.py \
  --scores results/statistics/qwen2.5-32b-instruct/gate_hotpotqa/hotpotqa.scores.jsonl \
  --comparison-family gate3 \
  --output results/statistics/qwen2.5-32b-instruct/gate_hotpotqa/hotpotqa-em.json

python scripts/run_statistics.py \
  --scores results/statistics/llama3-8b-instruct/gate_hotpotqa/hotpotqa.scores.jsonl \
  --comparison-family gate3 \
  --gate3-small-reference \
  --output results/statistics/llama3-8b-instruct/gate_hotpotqa/hotpotqa-em.json

python scripts/evaluate_gates.py \
  --output results/gates/gate3-hotpotqa.json \
  gate3 \
  --statistics results/statistics/qwen2.5-32b-instruct/gate_hotpotqa/hotpotqa-em.json \
  --small-backbone-statistics results/statistics/llama3-8b-instruct/gate_hotpotqa/hotpotqa-em.json \
  --small-backbone-model-id llama3-8b-instruct \
  --selection-ids artifacts/data/hotpotqa/ids/gate_hotpotqa.json
```

If and only if that manifest-backed decision has `status=inconclusive`, run
the same large/small methods and statistics on the complete published
HotpotQA `gate_expanded` selection, then supply both the flag and the original decision:

```bash
python scripts/run_statistics.py \
  --scores results/statistics/qwen2.5-32b-instruct/gate_expanded/hotpotqa.scores.jsonl \
  --comparison-family gate3 \
  --gate3-inconclusive-expansion \
  --output results/statistics/qwen2.5-32b-instruct/gate_expanded/hotpotqa-em.json

python scripts/run_statistics.py \
  --scores results/statistics/llama3-8b-instruct/gate_expanded/hotpotqa.scores.jsonl \
  --comparison-family gate3 \
  --gate3-small-reference \
  --gate3-inconclusive-expansion \
  --output results/statistics/llama3-8b-instruct/gate_expanded/hotpotqa-em.json

python scripts/evaluate_gates.py \
  --output results/gates/gate3-hotpotqa-dev1000.json \
  gate3 \
  --statistics results/statistics/qwen2.5-32b-instruct/gate_expanded/hotpotqa-em.json \
  --small-backbone-statistics results/statistics/llama3-8b-instruct/gate_expanded/hotpotqa-em.json \
  --small-backbone-model-id llama3-8b-instruct \
  --selection-ids artifacts/data/hotpotqa/ids/gate_expanded.json \
  --inconclusive-expansion \
  --initial-decision results/gates/gate3-hotpotqa.json
```

The expansion validator requires the original status, its artifact sidecar,
the unchanged config/matrix hashes, and the exact 300-ID prefix relationship.
There is no Gate CLI path from an observed result to test-1000 or
`backbone_32b`; after a second inconclusive interval, report it and stop.

For the formal campaign, do not assemble those commands by hand. The only
orchestrated expansion entry point is the separate fail-closed mode below
(replace the selected small model consistently if Llama3-8B was chosen):

```bash
/data/gaiyiming/gcro_tcss_revision_20260905/environment/venv/bin/python \
  scripts/run_campaign.py \
  --mode gate3-inconclusive-expansion \
  --phase A \
  --workers 32 \
  --resume \
  --gate3-small-reference-model qwen2.5-7b-instruct \
  --official-adapter-config \
    /data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/official_adapters.phase_budgets.json \
  --initial-gate3-decision \
    /data/gaiyiming/gcro_tcss_revision_20260905/results/gates/gate3/hotpotqa/decision_small_reference_qwen2.5-7b-instruct.json
```

The command shows Phase A. Run the same mode and frozen arguments with Phase B
and then Phase C only after the corresponding Section 0.1 pre-phase
verification succeeds.

The initial decision path above is the stable handoff from ordinary Phase C.
The follow-up decision is written to
`/data/gaiyiming/gcro_tcss_revision_20260905/results/gates/gate3/hotpotqa/decision_dev1000_small_reference_qwen2.5-7b-instruct.json`.
The mode validates the initial decision and sidecar before constructing its
plan, schedules only HotpotQA `gate_expanded`, reuses the frozen scorer weights, and
never schedules `test` or `backbone_32b`. Ordinary `--mode standard` does not
contain a hidden expansion. A dev-1000 decision cannot itself trigger this
mode again.

`--dataset`, `--model-id`, and `--retriever` on Gate 2/3 are assertion-only:
they cannot override or relabel the matrix context. Every Gate validates the
upstream sidecar stage and SHA-256 chain, exact ordered/set ID hashes, model,
retriever, selection, dataset, and clean method pair. Each decision is written
as an `evaluate_gate_decision` JSON artifact with its own sidecar and all input
hashes. Thresholds remain frozen in `base.yaml`.

## 10. KG quality and blinded triple precision

Export exactly the frozen 500-triple sample with its published test IDs and
source retrieval artifact.  Send only the packet to two annotators; retain the
sealed key separately:

```bash
python scripts/export_triple_audit.py \
  --graphs artifacts/graphs/fixed_qwen25_7b/bm25/2wikimultihopqa/test/records.jsonl \
  --retrieval artifacts/retrieval/bm25/2wikimultihopqa/test.jsonl \
  --selection-ids artifacts/data/2wikimultihopqa/ids/test.json \
  --packet audits/kg-triples.packet.jsonl \
  --key audits/private/kg-triples.key.jsonl
```

The final KG evaluator must receive that exact key; it rejects a same-sized but
different annotation sample. Automatic 2Wiki results report conservative
family-mapped relation recall, a strict lexical lower bound, reasoning-chain
coverage, and entity coverage; they never report automatic precision. Add the
completed blinded label file with `--annotations` for the manual precision and
agreement block:

```bash
python scripts/evaluate_kg_quality.py \
  --examples artifacts/data/2wikimultihopqa/prepared/test.jsonl \
  --graphs artifacts/graphs/fixed_qwen25_7b/bm25/2wikimultihopqa/test/records.jsonl \
  --selection-ids artifacts/data/2wikimultihopqa/ids/test.json \
  --audit-key audits/private/kg-triples.key.jsonl \
  --annotations audits/kg-triples.completed.jsonl \
  --output results/2wikimultihopqa/kg-quality.json
```

## 11. Ablation and graph noise

Run all five preregistered ablations on HotpotQA and MuSiQue:

```bash
python scripts/run_ablation.py \
  --dataset hotpotqa \
  --selection test \
  --retriever bm25 \
  --model llama3-8b-instruct
```

Deletion and injection are separate full-pipeline experiments:

```bash
python scripts/run_noise.py \
  --dataset hotpotqa \
  --selection test \
  --retriever bm25 \
  --model llama3-8b-instruct \
  --kind deletion

python scripts/run_noise.py \
  --dataset hotpotqa \
  --selection test \
  --retriever bm25 \
  --model llama3-8b-instruct \
  --kind injection
```

`run_noise.py` rounds each target over the complete published selection, then
uses a rate-independent deterministic edge-slot ordering. The 10/20/30% cells
are therefore nested and globally realize distinct perturbation levels even
when individual question graphs are small. `build_noise_tidy.py` rejects a
grid whose achieved totals or nested operation IDs do not satisfy that
contract.

The injection truth marker is evaluation-only.  Injected edges expose ordinary
provenance fields to prompts/constraints, so the system cannot detect them from
an empty source or `evidence_verified=false`.  Use `build_noise_tidy.py` to
verify the complete 0/10/20/30 grid and combine QA, constraint, independent
NLI, actual perturbation rate, and confidence intervals before plotting.
For each grid cell, derive the reliability input from that cell's paired
`question_results.jsonl` and `graphs.jsonl`, then use the checked noise mode:

```bash
python scripts/prepare_reliability_inputs.py \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --graphs artifacts/noise/deletion/10pct/llama3-8b-instruct/bm25/hotpotqa/test/graphs.jsonl \
  --input artifacts/noise/deletion/10pct/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --retriever bm25 --input-kind gcro_question_results \
  --output-root runs/reliability-inputs/noise/deletion/10pct/hotpotqa

.venv/official-baselines/minicheck-b58b9fa/bin/python scripts/run_reliability.py \
  --predictions runs/reliability-inputs/noise/deletion/10pct/hotpotqa/all.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --retrieval artifacts/retrieval/bm25/hotpotqa/test.jsonl \
  --response-output runs/reliability/noise/deletion/10pct/hotpotqa.responses.jsonl \
  --sentence-output runs/reliability/noise/deletion/10pct/hotpotqa.sentences.jsonl \
  --checkpoint-dir runs/checkpoints/reliability/noise/deletion/10pct/hotpotqa \
  --resume --run-mode graph_noise --report-point gcro_final_all \
  --answer-source final --evidence-scope retrieved --model-name flan-t5-large \
  --cache-dir /absolute/path/to/pinned/minicheck/cache
```

The preparation stage rejects a noise graph unless its manifest points to the
same question-results artifact and every embedded per-question graph matches.
Also produce per-question QA scores for that same cell:

```bash
python scripts/evaluate_predictions.py \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --predictions artifacts/noise/deletion/10pct/llama3-8b-instruct/bm25/hotpotqa/test/predictions.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --output results/noise/deletion/10pct/hotpotqa.qa.json \
  --scores-output results/noise/deletion/10pct/hotpotqa.question-scores.jsonl
```

Repeat those three commands for deletion/injection at 00/10/20/30%.  The final
tidy builder requires the paired graph artifact explicitly and rejects an NLI
artifact whose `run_mode`, selection hashes, question-results source hash, or
structural-graph source hash belongs to another cell:

```bash
python scripts/build_noise_tidy.py \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --question-results deletion:0.0=artifacts/noise/deletion/00pct/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --question-results deletion:0.1=artifacts/noise/deletion/10pct/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --question-results deletion:0.2=artifacts/noise/deletion/20pct/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --question-results deletion:0.3=artifacts/noise/deletion/30pct/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --question-results injection:0.0=artifacts/noise/injection/00pct/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --question-results injection:0.1=artifacts/noise/injection/10pct/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --question-results injection:0.2=artifacts/noise/injection/20pct/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --question-results injection:0.3=artifacts/noise/injection/30pct/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --graphs deletion:0.0=artifacts/noise/deletion/00pct/llama3-8b-instruct/bm25/hotpotqa/test/graphs.jsonl \
  --graphs deletion:0.1=artifacts/noise/deletion/10pct/llama3-8b-instruct/bm25/hotpotqa/test/graphs.jsonl \
  --graphs deletion:0.2=artifacts/noise/deletion/20pct/llama3-8b-instruct/bm25/hotpotqa/test/graphs.jsonl \
  --graphs deletion:0.3=artifacts/noise/deletion/30pct/llama3-8b-instruct/bm25/hotpotqa/test/graphs.jsonl \
  --graphs injection:0.0=artifacts/noise/injection/00pct/llama3-8b-instruct/bm25/hotpotqa/test/graphs.jsonl \
  --graphs injection:0.1=artifacts/noise/injection/10pct/llama3-8b-instruct/bm25/hotpotqa/test/graphs.jsonl \
  --graphs injection:0.2=artifacts/noise/injection/20pct/llama3-8b-instruct/bm25/hotpotqa/test/graphs.jsonl \
  --graphs injection:0.3=artifacts/noise/injection/30pct/llama3-8b-instruct/bm25/hotpotqa/test/graphs.jsonl \
  --qa-scores deletion:0.0=results/noise/deletion/00pct/hotpotqa.question-scores.jsonl \
  --qa-scores deletion:0.1=results/noise/deletion/10pct/hotpotqa.question-scores.jsonl \
  --qa-scores deletion:0.2=results/noise/deletion/20pct/hotpotqa.question-scores.jsonl \
  --qa-scores deletion:0.3=results/noise/deletion/30pct/hotpotqa.question-scores.jsonl \
  --qa-scores injection:0.0=results/noise/injection/00pct/hotpotqa.question-scores.jsonl \
  --qa-scores injection:0.1=results/noise/injection/10pct/hotpotqa.question-scores.jsonl \
  --qa-scores injection:0.2=results/noise/injection/20pct/hotpotqa.question-scores.jsonl \
  --qa-scores injection:0.3=results/noise/injection/30pct/hotpotqa.question-scores.jsonl \
  --reliability-responses deletion:0.0=runs/reliability/noise/deletion/00pct/hotpotqa.responses.jsonl \
  --reliability-responses deletion:0.1=runs/reliability/noise/deletion/10pct/hotpotqa.responses.jsonl \
  --reliability-responses deletion:0.2=runs/reliability/noise/deletion/20pct/hotpotqa.responses.jsonl \
  --reliability-responses deletion:0.3=runs/reliability/noise/deletion/30pct/hotpotqa.responses.jsonl \
  --reliability-responses injection:0.0=runs/reliability/noise/injection/00pct/hotpotqa.responses.jsonl \
  --reliability-responses injection:0.1=runs/reliability/noise/injection/10pct/hotpotqa.responses.jsonl \
  --reliability-responses injection:0.2=runs/reliability/noise/injection/20pct/hotpotqa.responses.jsonl \
  --reliability-responses injection:0.3=runs/reliability/noise/injection/30pct/hotpotqa.responses.jsonl \
  --output results/noise/hotpotqa-llama3-8b-bm25.tidy.jsonl
```

## 12. Independent reliability

Reliability is a full `test`-1000 experiment, not the
`prompt_baselines_shared`-500 experiment.  The baseline artifact supplied here
must therefore contain every published test ID for every method/replicate being
reported.  First attach the same frozen structural predicate to the baseline
and GCRO sources.  These commands validate all input manifests, the exact
published IDs, and graph lineage before writing any derived artifact:

```bash
python scripts/prepare_reliability_inputs.py \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --graphs artifacts/graphs/fixed_qwen25_7b/bm25/hotpotqa/test/records.jsonl \
  --input runs/primary/hotpotqa/llama3-8b-instruct/bm25/baselines.jsonl \
  --retriever bm25 \
  --input-kind baseline_results \
  --output-root runs/reliability-inputs/hotpotqa/llama3-8b-instruct/baseline

python scripts/prepare_reliability_inputs.py \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --graphs artifacts/graphs/fixed_qwen25_7b/bm25/hotpotqa/test/records.jsonl \
  --input artifacts/method_runs/gcro/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --retriever bm25 \
  --input-kind gcro_question_results \
  --output-root runs/reliability-inputs/hotpotqa/llama3-8b-instruct/gcro
```

Then invoke MiniCheck separately at each report point.  The baseline command is:

```bash
.venv/official-baselines/minicheck-b58b9fa/bin/python scripts/run_reliability.py \
  --predictions runs/reliability-inputs/hotpotqa/llama3-8b-instruct/baseline/all.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --retrieval artifacts/retrieval/bm25/hotpotqa/test.jsonl \
  --response-output runs/reliability/hotpotqa/llama3-8b-instruct/baseline-final.responses.jsonl \
  --sentence-output runs/reliability/hotpotqa/llama3-8b-instruct/baseline-final.sentences.jsonl \
  --checkpoint-dir runs/checkpoints/reliability/hotpotqa/llama3-8b-instruct/baseline-final \
  --resume --report-point baseline_final --answer-source final \
  --evidence-scope retrieved --model-name flan-t5-large \
  --cache-dir /absolute/path/to/pinned/minicheck/cache
```

Run the three required GCRO sources (pre-filter, non-fallback final, and all
final answers) and the separate fallback source:

```bash
.venv/official-baselines/minicheck-b58b9fa/bin/python scripts/run_reliability.py \
  --predictions runs/reliability-inputs/hotpotqa/llama3-8b-instruct/gcro/all.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --retrieval artifacts/retrieval/bm25/hotpotqa/test.jsonl \
  --response-output runs/reliability/hotpotqa/llama3-8b-instruct/gcro-pre-filter.responses.jsonl \
  --sentence-output runs/reliability/hotpotqa/llama3-8b-instruct/gcro-pre-filter.sentences.jsonl \
  --checkpoint-dir runs/checkpoints/reliability/hotpotqa/llama3-8b-instruct/gcro-pre-filter \
  --resume --report-point gcro_pre_filter --answer-source candidates \
  --evidence-scope retrieved --model-name flan-t5-large \
  --cache-dir /absolute/path/to/pinned/minicheck/cache

.venv/official-baselines/minicheck-b58b9fa/bin/python scripts/run_reliability.py \
  --predictions runs/reliability-inputs/hotpotqa/llama3-8b-instruct/gcro/non_fallback.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --retrieval artifacts/retrieval/bm25/hotpotqa/test.jsonl \
  --response-output runs/reliability/hotpotqa/llama3-8b-instruct/gcro-final-non-fallback.responses.jsonl \
  --sentence-output runs/reliability/hotpotqa/llama3-8b-instruct/gcro-final-non-fallback.sentences.jsonl \
  --checkpoint-dir runs/checkpoints/reliability/hotpotqa/llama3-8b-instruct/gcro-final-non-fallback \
  --resume --report-point gcro_final_non_fallback --answer-source final \
  --evidence-scope retrieved --model-name flan-t5-large \
  --cache-dir /absolute/path/to/pinned/minicheck/cache

.venv/official-baselines/minicheck-b58b9fa/bin/python scripts/run_reliability.py \
  --predictions runs/reliability-inputs/hotpotqa/llama3-8b-instruct/gcro/all.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --retrieval artifacts/retrieval/bm25/hotpotqa/test.jsonl \
  --response-output runs/reliability/hotpotqa/llama3-8b-instruct/gcro-final-all.responses.jsonl \
  --sentence-output runs/reliability/hotpotqa/llama3-8b-instruct/gcro-final-all.sentences.jsonl \
  --checkpoint-dir runs/checkpoints/reliability/hotpotqa/llama3-8b-instruct/gcro-final-all \
  --resume --report-point gcro_final_all --answer-source final \
  --evidence-scope retrieved --model-name flan-t5-large \
  --cache-dir /absolute/path/to/pinned/minicheck/cache

.venv/official-baselines/minicheck-b58b9fa/bin/python scripts/run_reliability.py \
  --predictions runs/reliability-inputs/hotpotqa/llama3-8b-instruct/gcro/fallback.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --retrieval artifacts/retrieval/bm25/hotpotqa/test.jsonl \
  --response-output runs/reliability/hotpotqa/llama3-8b-instruct/gcro-fallback.responses.jsonl \
  --sentence-output runs/reliability/hotpotqa/llama3-8b-instruct/gcro-fallback.sentences.jsonl \
  --checkpoint-dir runs/checkpoints/reliability/hotpotqa/llama3-8b-instruct/gcro-fallback \
  --resume --report-point gcro_fallback --answer-source final \
  --evidence-scope retrieved --model-name flan-t5-large \
  --cache-dir /absolute/path/to/pinned/minicheck/cache
```

If `fallback.jsonl` is empty, do not invoke MiniCheck on it and omit that input
from the merge; the evaluator emits a zero-count, not-estimable fallback row.
Otherwise merge all five response artifacts with the report point in the
identity, then evaluate against the same published test IDs:

```bash
python scripts/merge_jsonl_artifacts.py \
  --input runs/reliability/hotpotqa/llama3-8b-instruct/baseline-final.responses.jsonl \
  --input runs/reliability/hotpotqa/llama3-8b-instruct/gcro-pre-filter.responses.jsonl \
  --input runs/reliability/hotpotqa/llama3-8b-instruct/gcro-final-non-fallback.responses.jsonl \
  --input runs/reliability/hotpotqa/llama3-8b-instruct/gcro-final-all.responses.jsonl \
  --input runs/reliability/hotpotqa/llama3-8b-instruct/gcro-fallback.responses.jsonl \
  --identity-fields report_point,observation_id \
  --stage merge_reliability_response_points \
  --output runs/reliability/hotpotqa/llama3-8b-instruct/combined.responses.jsonl

python scripts/evaluate_reliability.py \
  --external-scores runs/reliability/hotpotqa/llama3-8b-instruct/combined.responses.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --output results/reliability/hotpotqa-llama3-8b.json
```

The evaluator accepts only this `merge_reliability_response_points` manifest
with identity fields `report_point,observation_id`; it writes the JSON report
and an `evaluate_reliability` sidecar manifest.

The four-point table retains each method/replicate mean. Its primary nontrivial inference first
aggregates within `question_id`: GCRO pre-filter averages its five candidates, and a stochastic
baseline averages its frozen final-answer replicates. It then bootstraps aligned questions with the
configured fixed seed and reports GCRO-pre-filter minus baseline-final deltas and 95% intervals for
groundedness, unsupported-answer rate, and all-observation SVR. Positive is favorable only for
groundedness; negative is favorable for unsupported rate and SVR. Candidate instances and random
seeds are therefore never treated as independent questions.

Pre-filter uses candidates; all other points use final answers.  Never pool
evidence scopes.  Structural violations require a conclusive hard predicate
failure; inconclusive comparisons are reported separately as unresolved.
Non-fallback final SVR is labeled zero by construction.

Export one globally balanced 100-observation packet across all three datasets,
both primary backbones, and the two frozen audit report points. The three
published 100-ID selections are sampling frames; they do not imply 300 or 600
human labels. Evaluate verifier/human agreement only after two independent
blind annotations and complete adjudication:

```bash
python scripts/export_global_reliability_audit.py \
  --external-scores hotpotqa:llama3-8b-instruct=runs/reliability/hotpotqa/llama3-8b-instruct/combined.responses.jsonl \
  --external-scores hotpotqa:qwen2.5-7b-instruct=runs/reliability/hotpotqa/qwen2.5-7b-instruct/combined.responses.jsonl \
  --external-scores 2wikimultihopqa:llama3-8b-instruct=runs/reliability/2wikimultihopqa/llama3-8b-instruct/combined.responses.jsonl \
  --external-scores 2wikimultihopqa:qwen2.5-7b-instruct=runs/reliability/2wikimultihopqa/qwen2.5-7b-instruct/combined.responses.jsonl \
  --external-scores musique:llama3-8b-instruct=runs/reliability/musique/llama3-8b-instruct/combined.responses.jsonl \
  --external-scores musique:qwen2.5-7b-instruct=runs/reliability/musique/qwen2.5-7b-instruct/combined.responses.jsonl \
  --audit-selection-ids hotpotqa=artifacts/data/hotpotqa/ids/reliability_human_audit.json \
  --audit-selection-ids 2wikimultihopqa=artifacts/data/2wikimultihopqa/ids/reliability_human_audit.json \
  --audit-selection-ids musique=artifacts/data/musique/ids/reliability_human_audit.json \
  --packet audits/reliability-global-100.packet.jsonl \
  --key audits/private/reliability-global-100.key.jsonl

python scripts/evaluate_global_reliability_audit.py \
  --packet audits/reliability-global-100.packet.jsonl \
  --key audits/private/reliability-global-100.key.jsonl \
  --annotations audits/reliability-global-100.completed.jsonl \
  --output results/reliability/global-human-alignment.json
```

The evaluator validates the sealed key against all six current score hashes,
all three selection hashes, the deterministic selected-identity hash, and the
balanced stratum counts before joining labels.

## 13. Scorer validity, sensitivity, E2, and costs

Build five round-zero held-out candidate rows from full GCRO question results,
then evaluate clustered AUC, point-biserial correlation, and oracle gap:

```bash
python scripts/build_candidate_analysis.py \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --question-results artifacts/method_runs/gcro/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --model-id llama3-8b-instruct \
  --retriever bm25 \
  --output results/hotpotqa/candidate-analysis.jsonl

python scripts/evaluate_scorer.py \
  --candidate-scores results/hotpotqa/candidate-analysis.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --output results/hotpotqa/scorer-validity.json
```

System-level weight sensitivity must use
`evaluate_weight_sensitivity_system.py`; it replays the formal filtered/
regenerated/fallback selection set and vote aggregation.  The candidate-level
top-score helper is diagnostic only. Pass the tuned setting and every generated
one-weight-at-a-time setting (two are shown below only to illustrate the repeated
argument):

```bash
python scripts/evaluate_weight_sensitivity_system.py \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --question-results artifacts/method_runs/gcro/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --model-id llama3-8b-instruct \
  --retriever bm25 \
  --weight-setting tuned=artifacts/scoring/global_pooled_tune/sensitivity/tuned.json \
  --weight-setting reward_document_support_x0p5=artifacts/scoring/global_pooled_tune/sensitivity/reward_document_support_x0p5.json \
  --scores-output results/hotpotqa/weight-sensitivity-system-scores.jsonl \
  --output results/hotpotqa/weight-sensitivity-system.json
```

For E2, build both BM25 and BGE+reranker feature artifacts for all datasets,
merge only the matching dataset/model pair, then call `evaluate_e2.py`. Both
feature sides and the evaluator must receive the same published test ID file;
the evaluator rejects a shared subset that is smaller than that file:

```bash
python scripts/build_candidate_analysis.py \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --question-results artifacts/method_runs/gcro/llama3-8b-instruct/bge_rerank/hotpotqa/test/question_results.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --model-id llama3-8b-instruct \
  --retriever bge_rerank \
  --output results/hotpotqa/candidate-analysis-bge-rerank.jsonl

python scripts/merge_jsonl_artifacts.py \
  --input results/hotpotqa/candidate-analysis.jsonl \
  --input results/hotpotqa/candidate-analysis-bge-rerank.jsonl \
  --identity-fields dataset,model_id,retriever,question_id,candidate_index \
  --stage merge_e2_candidate_analysis \
  --output results/hotpotqa/e2-features.jsonl

python scripts/evaluate_e2.py \
  --features results/hotpotqa/e2-features.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --model-id llama3-8b-instruct \
  --output results/hotpotqa/e2.json
```

The script uses
GroupKFold(question), L2 logistic regression, question-clustered delta-AUC CI,
calibration/log-loss, and question-block permutation.

All three evaluators validate the input artifact manifests before reading rows.
Their human-readable JSON summaries are mirrored into manifest-backed
`*.artifact.jsonl` reports (or an explicit `--artifact-output`) containing the
input hashes and the ordered/set hashes of the published IDs.

Compose GCRO costs from flat stage ledgers:

```bash
python scripts/compose_usage_ledger.py \
  --source kg=artifacts/graphs/fixed_qwen25_7b/bm25/hotpotqa/test/usage.jsonl \
  --source candidates=artifacts/candidates/graph/llama3-8b-instruct/bm25/hotpotqa/test/usage.jsonl \
  --source regeneration=artifacts/candidates/restricted/standard/graph/llama3-8b-instruct/bm25/hotpotqa/test/usage.jsonl \
  --source selection=artifacts/method_runs/gcro/llama3-8b-instruct/bm25/hotpotqa/test/runtime_usage.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --question-results artifacts/method_runs/gcro/llama3-8b-instruct/bm25/hotpotqa/test/question_results.jsonl \
  --method gcro \
  --dataset hotpotqa \
  --reasoning-model-id llama3-8b-instruct \
  --retriever bm25 \
  --replicate-id deterministic \
  --kg-cost-policy charge_full_per_backbone \
  --output results/cost/gcro-hotpotqa-llama3-8b.jsonl
```

Compose the formal no-filter graph-score cost from the same fixed KG and graph-candidate ledgers,
plus the dedicated fresh replay from Phase 7.  There is deliberately no regeneration component:

```bash
python scripts/compose_usage_ledger.py \
  --source kg=artifacts/graphs/fixed_qwen25_7b/bm25/hotpotqa/test/usage.jsonl \
  --source candidates=artifacts/candidates/graph/llama3-8b-instruct/bm25/hotpotqa/test/usage.jsonl \
  --source selection=artifacts/method_runs/graph_score_no_filter/llama3-8b-instruct/bm25/hotpotqa/test/fresh_replay_usage.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --question-results artifacts/method_runs/graph_score_no_filter/llama3-8b-instruct/bm25/hotpotqa/test/fresh_replay_results.jsonl \
  --method graph_score_no_filter \
  --dataset hotpotqa \
  --reasoning-model-id llama3-8b-instruct \
  --retriever bm25 \
  --replicate-id deterministic \
  --kg-cost-policy charge_full_per_backbone \
  --output results/cost/graph-score-no-filter-hotpotqa-llama3-8b.jsonl
```

The composer rejects a cached materializer output, a mixed-method baseline run, missing/duplicate
published IDs, or any mismatch between the executor's graph/candidate/retrieval hashes and the
component ledgers.  The replay usage manifest must also bind directly to the exact baseline result
bytes through `baseline_results`.  Treat `fresh_replay_usage.jsonl` only as the selection component:
do not pass it directly to `evaluate_costs.py` or `build_accuracy_cost_tidy.py`, and do not include
it alongside the composed graph-score ledger.  Both reporting scripts reject that partial ledger.
Evaluate `fresh_replay_results.jsonl` itself for the formal graph-score QA rows; the accuracy-cost
join compares its generation-source hash with the composed cost ledger and rejects QA copied from
the Phase 6 cached materializer.

The following commands are a **single-context diagnostic** for that no-filter run.  They are useful
for checking the composition and lineage chain, but they are not a formal comparison-family cost
result:

```bash
python scripts/evaluate_costs.py \
  --comparison-family diagnostic \
  --usage results/cost/graph-score-no-filter-hotpotqa-llama3-8b.jsonl \
  --output results/cost/graph-score-no-filter-hotpotqa-llama3-8b.summary.json

python scripts/build_accuracy_cost_tidy.py \
  --comparison-family diagnostic \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --qa-scores results/hotpotqa/graph-score-no-filter-fresh.qa.scores.jsonl \
  --usage results/cost/graph-score-no-filter-hotpotqa-llama3-8b.jsonl \
  --cost-metric requests_per_question \
  --cost-metric input_tokens_per_question \
  --cost-metric output_tokens_per_question \
  --cost-metric pipeline_wall_clock_seconds_per_question \
  --output results/cost/graph-score-no-filter-hotpotqa-llama3-8b.tidy.jsonl
```

For a BGE+reranker run, also add
`--source retrieval=artifacts/retrieval/bge_rerank/hotpotqa/test.usage.jsonl`;
the deterministic BM25 pass has no model-call ledger.  The BGE source retains
separate embedding and reranking request, input-token, and latency rows.

`charge_full_per_backbone` makes a conservative per-system comparison.
`shared_report_separately` emits fixed extractor rows under
`gcro__shared_kg`; do not concatenate the same shared KG ledger once per
backbone.  The original model is always retained as `source_model_id`.

Formal cost reporting is locked to one named comparison family at a time.  The validator reads the
family directly from `configs/experiment_matrix.yaml` and requires every configured
dataset x selection x backbone x retriever x method cell.  Deterministic methods have exactly one
`deterministic` replicate; SC and ToT have exactly seeds 42, 43, and 44.  The expected system-context
counts are:

| `--comparison-family` | selection | expected contexts |
|---|---|---:|
| `primary_qa` | `test` | 78 |
| `prompt_baselines` | `prompt_baselines_shared` | 30 |
| `gate3_large_backbone` | `gate_hotpotqa` | 3 |
| `stronger_backbone` | `backbone_32b` | 9 |
| `stronger_backbone_full_optional` | `test` | 6 |
| `retrieval_robustness` | `test` | 18 |

Stage only the exact ledgers, their manifest sidecars, and QA-score artifacts for a family in
dedicated input directories.
The following is the copyable formal primary-table invocation; the null-delimited arrays preserve
paths safely, and any missing, duplicate, overlapping, or extra grid cell is rejected:

```bash
mapfile -d '' -t PRIMARY_USAGE < <(
  find results/cost/formal/primary_qa/ledger-inputs \
    -maxdepth 1 -type f -name '*.jsonl' -print0 | sort -z
)
PRIMARY_USAGE_ARGS=()
for ledger in "${PRIMARY_USAGE[@]}"; do
  PRIMARY_USAGE_ARGS+=(--usage "$ledger")
done

python scripts/evaluate_costs.py \
  --comparison-family primary_qa \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --selection-ids artifacts/data/2wikimultihopqa/ids/test.json \
  --selection-ids artifacts/data/musique/ids/test.json \
  "${PRIMARY_USAGE_ARGS[@]}" \
  --output results/cost/formal/primary_qa/summary.json

mapfile -d '' -t PRIMARY_QA < <(
  find results/cost/formal/primary_qa/qa-inputs \
    -maxdepth 1 -type f -name '*.jsonl' -print0 | sort -z
)
PRIMARY_QA_ARGS=()
for scores in "${PRIMARY_QA[@]}"; do
  PRIMARY_QA_ARGS+=(--qa-scores "$scores")
done

python scripts/build_accuracy_cost_tidy.py \
  --comparison-family primary_qa \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --selection-ids artifacts/data/2wikimultihopqa/ids/test.json \
  --selection-ids artifacts/data/musique/ids/test.json \
  "${PRIMARY_QA_ARGS[@]}" \
  "${PRIMARY_USAGE_ARGS[@]}" \
  --cost-metric requests_per_question \
  --cost-metric input_tokens_per_question \
  --cost-metric output_tokens_per_question \
  --cost-metric pipeline_wall_clock_seconds_per_question \
  --output results/cost/formal/primary_qa/accuracy-cost.jsonl
```

Use the same command shape with the corresponding family name and its canonical selection IDs for
E6, Gate 3/stronger-backbone, the optional full-32B table, or retrieval robustness.  A directory
must contain source artifacts only, not previously aggregated/tidy outputs.  `gcro` and
`graph_score_no_filter` cells must be complete `compose_usage_ledger.py` outputs; the latter must
come from its dedicated fresh single-method replay.  Shared fixed-extractor rows are validated as
separate `__shared_kg` groups and are not mistaken for missing or extra system methods.

Finally plot only from the generated formal tidy artifact.
Requests and completions remain separate (ToT is 5 versus 11); missing token or
currency measurements stay null rather than being imputed.

Every new QA-score and cost ledger carries a canonical `generation_source_sha256`.
For GCRO this is the `run_gcro` question-result artifact, for ordinary baselines it is the exact
`run_baselines` result artifact, and for the formal graph-score control it is the dedicated fresh
single-method replay.  Cost evaluation and the tidy join reject legacy or cross-run combinations
whose source hashes are absent or unequal.

## 14. Release checks

Before copying a number into the paper, verify:

1. the prediction, score, usage, and annotation artifacts have manifests and
   matching input hashes;
2. tune/test and all named subsets use their published ID files;
3. routing uses question text only;
4. hard-set contraction excludes soft-only questions and reports both indexed
   instances and unique normalized answers;
5. stochastic replicates are not pooled as extra candidates;
6. deterministic methods were not rerun with arbitrary seeds;
7. automatic KG precision is absent;
8. reliability evaluator/scorer independence is recorded;
9. every primary p-value belongs to the frozen Holm family;
10. any claim pivot follows the Gate artifact rather than a manually chosen threshold; and
11. every reported family cost artifact says `formal_grid_validated=true` and records its expected
    and observed system-context counts.

Use `scripts/export_table.py` for machine-derived CSV/LaTeX tables and keep all
legacy manuscript numbers labeled unverified until this artifact chain is
complete.


## v6 调参命名空间失败后的 v7 启动边界

v6 的 13 组首轮候选和 10 组 restricted 再生已完成，b90 CPU 调参因池分组名与原题号不一致退出。保留 v6 failed attempt、两条失败 receipt/log、源码 freeze/archive 和完整产物备份。只有在两处精确调参表达式修复及新证明门禁测试通过后，才能使用独立 generation import 协议导入全部原字节；不得直接同目录跨 freeze resume，也不得为了新代码重复模型生成。

发布 `scripts/audit_generation_artifact_import.py` 证明，再创建挂载该证明的新 freeze、完整 verify，最后 Supervisor `--resume`。详细来源与闭包规则见 [COMPATIBLE_ARTIFACT_IMPORT.md](COMPATIBLE_ARTIFACT_IMPORT.md)。所有原 manifest、items、usage 保持原位且 SHA 不变；新权重和下游结果属于 v7。最终报告须区分 v6 请求 journal 与 v7 新 journal，导入成本只累计一次。

## v7 QA 验收协议名失败后的 v8 启动边界

v7 已完成调参、Gate1、Gate2 基线和 QA；失败发生在 C 对成功 QA 产物的后验验收。仅将 `run_campaign.py` 两处旧 metric_protocol 名称同步为 producer 已有的新名称，其他业务代码和全部科学配置保持原字节。先运行 producer/validator 契约回归，再完整封存既有 artifacts、runs、results、audits；发布独立 `audit_validation_artifact_import.py` 证明，挂载 v8 freeze 并 verify 后由 Supervisor `--resume` 接续。保留 v7 的权重、Gate1 pivot、1500 baseline 结果与 QA 原文件，无额外模型请求或调参。完整边界见 [COMPATIBLE_ARTIFACT_IMPORT.md](COMPATIBLE_ARTIFACT_IMPORT.md)。

## v8 多样性来源验收失败后的 v9 启动边界

v8 无模型调用，已完成 c30 统计与 c35 多样性，失败仅为 c35 后验来源映射遗漏候选 sidecar。补齐 `candidates_manifest:0` 精确 SHA 检查，并执行 producer→validator 契约回归；原统计、多样性及其他 51 项已完成结果保持原字节。封存 v8 库存及失败证据后，发布独立 diversity validation import、挂载 v9 freeze、完整 verify，由原 Supervisor 策略接续。不修改四层祖先证明或任何科学计算；详细边界见 [COMPATIBLE_ARTIFACT_IMPORT.md](COMPATIBLE_ARTIFACT_IMPORT.md)。

### v10 native numeric short-answer compatibility

v9 completed the formal Gate2 decision and Qwen32 300-question Gate3 baseline/QA/statistics.
The Qwen7 batch has 387 committed question-method checkpoints (129 questions), then stopped on
the complete native answer `{"answer":2011}`. The one-line parser repair preserves JSON numeric
lexemes as answer text; it leaves all generation, model, budget, and QA settings intact. Archive
the full v9 artifact inventory and failed receipts; replay old/new parsing of every committed
native answer; publish `audit_native_numeric_import.py` proof and freeze v10 before resuming.
The first 57 complete tasks and all partial checkpoints are imported unchanged. Never rerun
completed tasks to replace their outcomes. Uncommitted native attempts follow the existing fresh
attempt rule; preserve their workspaces and explicitly disclose unknown historical overhead when
the original provider usage was not persisted. See the exact boundary and limitation in
[COMPATIBLE_ARTIFACT_IMPORT.md](COMPATIBLE_ARTIFACT_IMPORT.md) and
[OFFICIAL_GRAPH_RUNTIME.md](OFFICIAL_GRAPH_RUNTIME.md).

### Latest boundary: launch_v10 → launch_v11

Standard A–C and the single Gate2 development-1000 expansion completed in v10 (71 tasks).
Gate2 remains inconclusive; no further expansion is permitted. Gate1 remains pivot and Gate3
remains diagnose, so the original full matrix and fixed 300-question 32B self-extraction diagnostic
remain required. None of these development decisions is a held-out test result.

The first full-D BM25 command failed before retrieval or model work because the orchestrator
passed 32 workers to the BM25 CLI. Only the full planner's BM25 worker argument changes to one;
BGE and model tasks retain the existing worker count. Preserve all 57,447 current artifact files,
including completed Qwen7 results and the entire expanded Gate2 round. The v10 backup is
`archived_runs/launch_v10/preserved_artifacts.tar.gz`, SHA-256
`c7338fba44fac6ef3f658457806d9a65e7abd5f963fef12cf99d0cc6ef84ef47`.

After the narrow source/receipt/closure proof and offline CLI tests pass, publish
`audit_full_bm25_worker_import.py` output under
`evidence/compatible_import/launch_v10_to_v11/import_proof.json`, then publish
`evidence/input_freeze/formal_campaign_inputs.launch_v11.json` with journal root
`evidence/model_requests/launch_v11`. Archive and verify that source freeze before the identical
independent supervisor invocation with `--model-annotations --resume`. Ordinary cross-freeze
resume remains prohibited. The previous six proofs are immutable and independently validated.

The final report must distinguish the complete 1000-question expansion from a hypothetical
700-new-question-only run, B no-graph engineering generation from C fresh method generation,
and measured method usage from the unknown cost of 11 old uncommitted native attempts.
The generic expanded Gate2 rationale is inaccurate about meaningful positive improvement:
the measured interval upper bound 0.003 is below the frozen +0.005 margin. Keep the numeric
result and correct inconclusive decision unchanged; explicitly explain the wording limitation.
