# Baseline and reliability runbook

This layer is ready for model wiring but intentionally performs no implicit inference.  The normal
model gateway, native-`n` ToT gateway, GCRO pipeline executor, author-released graph workers, and
MiniCheck cache are explicit connection points.  If any required connection is absent, the runner
raises instead of substituting a cheaper or method-breaking approximation.

## Unified methods

Every method implements `Baseline.run(BaselineInput) -> BaselineResult`.  The registry accepts the
following canonical names (CLI aliases are convenience only):

| Name | Evidence and decoding | Calls represented by the result |
|---|---|---|
| `base_llm` | question only, temperature 0 | one generation |
| `naive_rag` | shared ranked evidence, temperature 0 | one generation |
| `cot_rag` | same evidence plus step-by-step instruction, temperature 0 | one generation |
| `self_consistency` | CoT-RAG, temperature 0.7, five samples | five generations for each of seeds 42/43/44; the runner writes three result rows |
| `tot_official_structure` | author-released generate/vote/select BFS structure, custom QA task | configuration-dependent native batch requests, repeated at seeds 42/43/44 by default |
| `tot_5_request` | fixed two-depth BFS | exactly five HTTP requests and eleven completions per seed, repeated at seeds 42/43/44 by default |
| `multi_prompt_no_graph` | exact GCRO five-strategy generator with `include_graph=False` and the same JSON-repair policy | five deterministic generations plus explicit repairs |
| `graph_score_no_filter` | graph-conditioned five strategies and graph scoring, no hard filter | delegated to the GCRO pipeline executor |
| `graphrag_adapted`, `lightrag_adapted` | author source, native graph construction/query, whole per-question distractor pool | external worker must report indexing and query usage |
| `graphrag_controlled`, `lightrag_controlled` | author source/native graph construction with common evidence, backbone and final-answer generation budget | external worker must report indexing and query usage |
| `full_gcro` (alias `gcro`) | graph-conditioned five strategies, graph scoring and routed hard filtering | delegated to the GCRO pipeline executor; report label is `gcro` |

`BaselineInput` contains only `question_id`, question text, dataset name, retriever name, public
documents and ranked evidence. It has no answers, support labels, gold types, triples or
decompositions. The JSONL
projection accepts either:

```json
{
  "question_id": "...",
  "question": "...",
  "dataset": "hotpotqa",
  "pool_documents": [{"document_id": "...", "title": "...", "text": "..."}],
  "evidence_documents": [{"document_id": "...", "title": "...", "text": "...", "rank": 1}]
}
```

or the canonical aliases `documents` and `retrieval_hits`.  Evidence must be an exact subset of the
pool.  The runner never replaces missing BM25 evidence with the whole pool.  It copies an allowlist
of document fields, so an `is_supporting` flag or other gold metadata present in the prepared row
cannot reach a baseline.

## Model gateway connection

The ordinary gateway factory is a zero-argument callable returning `gcro.models.base.ModelGateway`.
It is selected with `--gateway-factory package.module:factory`.  Until the deployment convention is
provided, omitting this option instantiates the fail-closed `UserModelAdapter`.

ToT additionally needs `BatchedCompletionGateway.generate_batch(request, n=...)`.  One invocation
of that method must be one physical provider/HTTP request returning exactly `n` completions.  The
adapter records input tokens once for the request and output tokens per completion.  The provided
single-completion wrapper rejects `n>1`; it never expands a native batch into hidden calls.

The strict ToT schedule is:

1. root generation with `n=3` — one request;
2. one joint vote over those three thoughts;
3. retain two parents and request `n=3` from each — two requests;
4. one joint vote over six final branches.

Thus the request layout is `[3, 1, 3, 3, 1]`: five HTTP requests, eleven total completions (nine
sampled thoughts and two vote completions).  Every final-depth branch must already contain a final
answer; a sixth synthesis call is forbidden.  Results retain all six terminal candidates for the
candidate-diversity analysis.  This is an official-structure adaptation, not an exact reproduction
of an official QA task: the Princeton release contains Game24, Creative Writing and Crosswords, not
the present distractor QA datasets.

An example invocation shape, to be used only after the factories exist, is:

```bash
python scripts/run_baselines.py \
  --input artifacts/baseline_inputs.jsonl \
  --retrieval artifacts/retrieval/bm25/hotpotqa/prompt_baselines_shared.jsonl \
  --output runs/baselines.jsonl \
  --method base_llm --method naive_rag --method cot_rag \
  --method self_consistency --method tot_5_request \
  --tot-seeds 42,43,44 \
  --model-id YOUR_BACKBONE \
  --gateway-factory your_adapter:create_gateway \
  --batched-gateway-factory your_adapter:create_native_batch_gateway
```

Canonical retrieval caches contain one hit per JSONL row, so `--retrieval` groups and joins them by
`question_id`, validates per-question scope, contiguous ranks, a maximum top-5 budget and exact
document membership.  Prepared and retrieval ID sets must match for the baseline runner.  If
`--retrieval` is omitted, every prepared row must already contain explicit `retrieval_hits` or
`evidence_documents`; evidence-using methods otherwise stop.  Adapted graph methods still receive
the full prepared question pool, while controlled graph methods receive only this same joined top-5.

In addition to the nested result artifact, the runner writes a flat
question/method/replicate/trace usage ledger next to it (`baselines.usage.jsonl` for
`baselines.jsonl`). Override this with `--usage-output`. Every row is a real `usage.trace` stage;
the runner never inserts a synthetic `baseline_total` row. Its compatibility field `calls` means
physical requests, while separate `requests` and `completions` fields preserve native batching
(strict ToT totals five versus eleven). `trace_index` and `request_id` preserve repeated stages,
and the runner refuses a result unless requests, completions, tokens and latency reconstruct its
declared total exactly. Each non-artifact-backed question/method/replicate also receives one
zero-call `baseline_method_end_to_end` marker measured around the complete fresh method execution.
This is the common wall-clock quantity used for cross-method inference-time comparisons; provider
trace latency remains available separately and is not mislabeled as end-to-end time. The same
detailed traces also remain nested in the main result artifact.

The runner also writes `baselines.candidates.jsonl` by default (override with
`--candidates-output`). Each flat row carries question, report/registry method, model, retriever,
replicate, generation seed/round, candidate index/ID, answer and selection flag. The three SC seeds
therefore each retain five rows, each strict-ToT seed retains all six terminal rows, and the
no-graph pair retains five rows without identity collisions. Official graph usage appears as
separate `official_indexing` and `official_online_query` flat rows, so neither phase is hidden or
double-counted.

Candidate-diversity reports preserve raw `D` (distinct normalized answers) and also report `D/n`.
Because strict ToT has six terminal answers while the multi-prompt methods have five, the common-
budget sensitivity is an exact five-of-six rarefaction: ToT averages `D` over all six leave-one-out
five-answer subsets. For every method with exactly five candidates this rarefied value is its raw
`D`; one-candidate CoT has no five-candidate rarefaction value. Raw `D`, `D/n`, and rarefied `D`
are kept as separate estimands rather than substituted for one another.

For long runs, pass `--checkpoint-dir runs/checkpoints`. Each successful
question/method/replicate is atomically written with result, usage and candidates. Restart with the
identical inputs/configuration plus `--resume-checkpoints`; manifests are hash-validated before
reuse. For the included artifact-backed GCRO executor, hashes of its executor config, frozen stages,
weights and optional config override are folded into both the run config and checkpoint input
hashes. A non-empty checkpoint directory is otherwise rejected.

The self-consistency runner derives five recorded per-request seeds within each of the three
generation-seed replicates.  Statistics must operate on the three replicate rows; combining all
fifteen samples into one vote would erase the required between-seed variance.
ToT is also stochastic at generation temperature 0.7, so the runner creates three separate ToT
replicates from `--tot-seeds` (default `42,43,44`). Cost rows stay per seed; they must not be summed
into a fictitious single-question run.

Formal cost tables are not assembled from an arbitrary list of available ledgers.  Pass a named
`--comparison-family` to `evaluate_costs.py` and `build_accuracy_cost_tidy.py`; they resolve the
exact dataset, named selection, backbone, retriever, method, and replicate grid from
`configs/experiment_matrix.yaml`.  They require one deterministic replicate or the exact SC/ToT
seeds 42/43/44 and exact published question-ID coverage in every cell.  The default `diagnostic`
mode intentionally accepts a single run and must not be cited as a complete family comparison.

## Full GCRO and the no-filter ablation

`GCROExecutor.execute(GCROExecutionRequest)` is the only seam into the main graph pipeline.  The
request carries explicit Boolean interventions rather than relying on a method-name convention:

| Method | graph-conditioned prompts | graph scoring | hard filtering |
|---|---:|---:|---:|
| `graph_score_no_filter` | yes | yes | no |
| `full_gcro` | yes | yes | yes |

The executor returns `GCROExecutionOutput`. It must expose exactly five generation-round-zero
candidates indexed 0 through 4 in shared strategy order `evidence_first`, `path_guided`,
`entity_anchored`, `decomposition`, `verify_then_answer`; additional restricted-regeneration
candidates may follow. Every initial candidate records `json_repair_calls` under the same configured
cap as `multi_prompt_no_graph` (default one). The no-graph implementation reuses the canonical
`CandidateGenerator`, so parsing, repair prompt, repair decoding and metering are identical. The
adapter checks that selected IDs refer to returned candidates. The included
`ArtifactBackedGCROExecutor` calls `GCROPipeline.run_question` or
`score_without_hard_filter` over frozen graph, retrieval, candidate, regeneration and tuned-weight
artifacts. It resolves every object by `question_id`, verifies that the public ranked evidence
matches the cached retrieval byte-for-byte, and reconstructs only a gold-empty `QAExample` for the
pipeline's structural API.  Each invocation names and measures its fresh local selection component:
`constraint_scoring_aggregation_component` for full GCRO and
`graph_scoring_aggregation_no_filter_component` for the no-filter control.  The baseline ledger
records one wall-clock marker per question with zero requests, completions, tokens, and model
latency; the measured local time is stored separately as `component_wall_clock_seconds`.

For every freshly executed non-artifact baseline, the runner likewise writes exactly one
`baseline_method_end_to_end` marker per question.  That marker is the sole input to comparative
pipeline wall-clock summaries.  Official GraphRAG/LightRAG phase traces use `latency_seconds` only
for summed provider-response elapsed time; their internal indexing/query wall clocks are retained
as audit-only `official_phase_wall_clock_seconds` metadata and are never added to the end-to-end
marker.  Provider time may exceed elapsed wall-clock when requests overlap.

Configure that bridge with an untracked JSON file:

```json
{
  "experiment_config": "/repo/configs/experiment.yaml",
  "retrieval": "/runs/retrieval.jsonl",
  "graphs": "/runs/graphs.jsonl",
  "candidates": "/runs/candidates.jsonl",
  "regeneration_candidates": "/runs/regeneration-candidates.jsonl",
  "weights": "/runs/tune/scorer-weights.json",
  "model_id": "YOUR_BACKBONE",
  "dataset": "hotpotqa",
  "split": "test",
  "retriever": "bm25"
}
```

Set `GCRO_EXECUTOR_CONFIG` to that file and pass
`--gcro-executor-factory gcro.baselines:artifact_executor_from_env`. This replay step performs no
new model request; its generation and graph-extraction costs (plus regeneration for full GCRO) must
be composed from the original stage ledgers.  Its observed selection wall time is retained rather
than replaced by a synthetic model call or a zero-cost total.

## Locked author-released sources

`vendor/baselines.lock.json` is the machine-readable source record.

| Component | Official source | Lock | Source license |
|---|---|---|---|
| GraphRAG | <https://github.com/microsoft/graphrag> | `v3.1.2`, `243637c4eb94e34c3a5e5c7d871a725e8d6b77fc` | MIT |
| LightRAG | <https://github.com/HKUDS/LightRAG> | `v1.5.7`, `28ff1b05f2ac3f3e6fa14dd2cd33656579bd0c9c` | MIT |
| Tree of Thoughts | <https://github.com/princeton-nlp/tree-of-thought-llm> | `v0.1.0`, `63c309f4a6ea67e2ce0ee6d753706f257db45c26` | MIT |
| MiniCheck | <https://github.com/Liyan06/MiniCheck> | commit `b58b9fa69acbd1015ec970fa65dd752413a053d2` (no release/tag) | Apache-2.0 code |

Fetches and environment creation are deliberately separate:

```bash
bash scripts/fetch_official_baselines.sh
bash scripts/create_baseline_envs.sh
```

When only GraphRAG and LightRAG are needed, use the focused installer and keep its Python 3.11
interpreter explicit:

```bash
GCRO_PYTHON_311=/home/gaiyiming/miniconda3/envs/embedding/bin/python \
  bash scripts/create_graph_baseline_envs.sh
```

The fetch script creates detached exact-commit checkouts under `vendor/official/`. If a destination
already exists at another commit or has tracked/untracked changes, it stops and never resets or
overwrites it. The environment scripts repeat the clean-worktree check before installation, then
create separate interpreters under
`/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/` by default:

- GraphRAG 3.1.2 uses Python 3.11 and installs from the pinned local checkout;
- LightRAG 1.5.7 uses Python 3.11 and installs from the pinned local checkout (the full multi-
  baseline installer includes its `api` extra; the focused graph installer installs the native
  local-store core needed by the worker);
- the legacy ToT environment installs the author-pinned `openai==0.27.7` stack separately;
- MiniCheck installs from the exact vendored commit. Set `GCRO_MINICHECK_WITH_VLLM=1` only for an
  upstream MiniCheck model that actually needs vLLM.

Override interpreter discovery with `GCRO_PYTHON_311` and `GCRO_PYTHON_310`.  Each environment writes
an `environment.freeze.txt`; copy it to the run artifact.  MiniCheck upstream dependencies and some
Hugging Face revisions are not fully pinned, so also record the realized model snapshot revision and
file hashes.  The repository's Apache license is a code license and must not be presented as the
license for every MiniCheck weight.

## GraphRAG/LightRAG external-worker contract

The main environment does not import either graph package.  `SubprocessJSONTransport` sends exactly
one JSON object on stdin and requires exactly one JSON object on stdout; worker diagnostics belong
on stderr.  Commands are argv lists and are never passed through a shell.  Configure them in an
untracked JSON file:

```json
{
  "graphrag_adapted": {
    "command": [
      "/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/graphrag-3.1.2/bin/python",
      "/home/gaiyiming/Paper/code/src/gcro/baselines/workers/graphrag_worker.py",
      "--runtime-factory", "gcro_official_runtime:create_graphrag_runtime",
      "--factory-path", "/home/gaiyiming/Paper/code/deployments/official_baselines",
      "--workspace-root", "/data/gaiyiming/gcro_tcss_revision_20260905/runs/official-baseline-workspaces/graphrag",
      "--source-dir", "/data/gaiyiming/gcro_tcss_revision_20260905/vendor/official/graphrag"
    ],
    "timeout_seconds": 7200,
    "environment": {"PROVIDER_CONFIG_FILE": "/untracked/provider.json"}
  },
  "lightrag_controlled": {
    "command": [
      "/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/lightrag-1.5.7/bin/python",
      "/home/gaiyiming/Paper/code/src/gcro/baselines/workers/lightrag_worker.py",
      "--runtime-factory", "gcro_official_runtime:create_lightrag_runtime",
      "--factory-path", "/home/gaiyiming/Paper/code/deployments/official_baselines",
      "--workspace-root", "/data/gaiyiming/gcro_tcss_revision_20260905/runs/official-baseline-workspaces/lightrag",
      "--source-dir", "/data/gaiyiming/gcro_tcss_revision_20260905/vendor/official/lightrag"
    ]
  }
}
```

Generate the complete four-method file with `scripts/build_official_adapter_config.py`, then pass it
with `--official-adapter-config`. Missing commands remain fail-closed. The included workers invoke
the pinned author APIs directly; the bundled runtime factories provide only measured localhost
model/embedding adapters and local configuration. Secrets stay in the untracked environment/config
rather than artifacts. See `docs/OFFICIAL_GRAPH_RUNTIME.md` for exact setup, validation and metering
semantics.

The request is an allowlisted, gold-free envelope with protocol version, method, setting, question,
documents, source commit, generation budget, corpus hash, question-pool hash and workspace key. Adapted methods receive
the complete per-question distractor pool.  Controlled methods receive exactly the shared ranked
evidence budget. The declared maximum source-document budget must equal the envelope document count
(full pool for adapted, joined top-k for controlled). The question-pool hash binds `question_id` to
the full allowed pool; the workspace
key additionally binds report method, exact indexed corpus, and document order/ranks. This prevents
response, LLM, vector or graph-cache reuse across questions or methods even when document pools
match.

The v2 runtime applies the request's 256-token generation ceiling to the native final answer only.
Native indexing/extraction/community/map/keyword calls have an independently recorded 4096-token
ceiling and retain native schemas. Llama-3-8B intermediate summary/map context is 2048 tokens,
while final context remains 6000; larger-context Qwen models retain 6000 intermediate context.
The old all-stages-256 and one-finding community compression were diagnostic configurations and
are superseded. Both adapted and controlled final queries use native `response_type` short-answer
JSON formatting, with LightRAG also using its native `user_prompt`. No answer-selection model or
extra synthesis call is added, full raw output is preserved, and all native processing costs remain
in the official ledgers. See `docs/OFFICIAL_GRAPH_RUNTIME.md` for the stage budget table.

The worker response must echo:

- protocol/request/method/setting/question IDs, corpus hash, question-pool hash and workspace key;
- the exact reviewed source commit;
- `indexed_document_ids` in request order and an in-pool `used_document_ids` subset;
- `per_question_workspace=true`, `gold_fields_received=false`, and
  `native_graph_construction_used=true`;
- `native_author_query_used=true` for adapted runs, or `common_budget_applied=true` for controlled
  runs;
- the exact applied model ID, temperature, maximum output tokens, seed and evidence budget, plus
  `generation_budget_verified=true`;
- answer, candidates, selected IDs, model ID, and measured requests/completions/tokens/latency with
  exact `indexing` and `online_query` breakdowns.

Any mismatch aborts the item.  This is intentionally stronger than trusting a worker label.

The included GraphRAG worker creates a fresh workspace (and refuses an existing one), passes one row
per pool document to pinned `graphrag.api.build_index(input_documents=...)`, rejects workflow
overrides and non-local cache/storage/vector paths, and uses declared native `local_search` or
`global_search`. It resolves source/entity/relationship/report context provenance back to actual
document IDs, so `used_document_ids` is not copied from the indexed set. Filtering a graph built over all
questions at query time is invalid because entity/community summaries can leak out-of-pool text.
GraphRAG structured extraction also requires a provider that reliably follows JSON schemas.

The included LightRAG worker forces a fresh local directory/workspace and the
JSON/NanoVectorDB/NetworkX local backends. It initializes, inserts only envelope documents with
their exact IDs, runs official `aquery_llm` (the complete API underlying `aquery`), derives used IDs
from structured query-context file paths, and always finalizes. `naive`/`bypass` are rejected. The
embedding model must be identical at indexing and query time.

Both runtime factories receive `request` and `workspace_dir` keyword arguments. They expose
`model_id`, `temperature`, `max_output_tokens`, `seed`, `enforces_generation_budget=True`, and a
cumulative `usage_meter` with `reset()`/`summary()`. The summary returns measured requests,
completions, input tokens and output tokens; workers snapshot it after indexing and again after the
native query. GraphRAG additionally needs a fully isolated `GraphRagConfig`; LightRAG needs callable
`llm_model_func` and `embedding_func`. The checked-in localhost deployment is
`deployments/official_baselines/gcro_official_runtime.py`; it fails closed when a response omits
service token usage and performs no retry hidden from the physical-request counter.

Controlled workers still preserve each author's native graph construction but apply the common
document, backbone, temperature and output budget.  If a worker exposes only retrieved context to a
shared generator, name that fact in metadata; it is a controlled retriever-plus-common-generator,
not the complete native QA pipeline.  Conversely, `basic` GraphRAG, LightRAG `naive`, fast indexing,
or disabling required graph steps cannot be labeled adapted full systems.

Native graph indexing has a variable number of LLM calls.  It is not methodologically sound to cap
indexing plus query at five calls and still call either system complete.  Report indexing and online
query costs separately.  GraphRAG's global community design can be degenerate on a roughly ten-
passage distractor pool; this belongs in Limitations even when the code executes correctly.

## MiniCheck reliability protocol

MiniCheck is an evaluator, never a retriever or answer generator.  `MiniCheckVerifier` wraps the
upstream four-output API:

```python
pred_labels, max_support_probs, used_chunks, support_prob_per_chunk = scorer.score(
    docs=docs,
    claims=claims,
)
```

The wrapper preserves all four outputs under `NLIPairScore`.  The reliability layer imports no GCRO
scorer, candidate feature, graph or constraint object.  It duplicates the selected evidence premise
for each answer sentence, then writes two distinct artifacts:

- sentence level: verifier label, support probability, used chunks and per-chunk probabilities;
- response level: `all_sentences_supported`, minimum sentence support probability, supported
  sentence rate and sentence count.

The formal runner first converts the public question plus the saved answer to complete declarative
claims with the frozen `question_answer_declarative_claims_v1` prompt in
`src/gcro/reliability/claims.py`. This handles entity/date fragments and yes/no answers, including
negation. The conversion uses Qwen2.5-7B at temperature 0, seed 42, one measured request and a
768-token evaluation-output limit; it receives no evidence, gold annotation, graph, candidate score,
or method identity. MiniCheck then evaluates these claims against the selected evidence. The
original answer remains unchanged in the response artifact. Every factual assertion in a longer
answer is requested as a separate claim; the all-claims/minimum-probability aggregation is retained.

`--claim-mode qa_verbalized` is the default. `--claim-mode answer_sentences_diagnostic` explicitly
retains the former bare-answer behavior for diagnostics and marks it non-formal. Converted pairs
are cached by exact question, answer and frozen protocol; use `--claim-cache-dir` to share one cache
across compatible evaluations. Each response retains the conversion, and a companion
`*.claim_conversions.jsonl` records the unique QA conversions and measured original provider usage.
This auxiliary usage is evaluation preprocessing and must be excluded from reasoning-method cost
tables. Deduplicate reused physical conversion costs by `usage.physical_call_id`, not by answer text.
Checkpoint reuse validates the original question, answer, conversion protocol and exact NLI claims.

Synthetic validation at `smoke/takeover-baseline-audit/minicheck_qa_verbalized.json` preserved all
eight supplied QA meanings in six unique conversions. Bare answers classified 5/8 synthetic pairs
correctly; Q/A templates and declarative claims each classified 7/8. The Q/A template missed a true
negative answer, while declarative claims retained its negation. MiniCheck itself still confused
an opening date with a closing date. These are diagnostics, not benchmark accuracy estimates;
the preregistered human audit must inspect both claim faithfulness and verifier decisions.

The response artifact also exposes `entailed=all_sentences_supported` and
`entailment_score=minimum_support_probability` for the existing four-point summary code.  MiniCheck's
maximum across chunks is retained inside each sentence score; the code never takes a maximum across
answer sentences.  An empty answer is explicitly response-level unsupported with probability zero
and does not invoke the verifier.

Use the isolated MiniCheck interpreter after the model cache and tokenizer resource are available:

```bash
.venv/official-baselines/minicheck-b58b9fa/bin/python scripts/run_reliability.py \
  --predictions runs/reliability-inputs/hotpotqa/llama3-8b-instruct/baseline/all.jsonl \
  --selection-ids artifacts/data/hotpotqa/ids/test.json \
  --examples artifacts/data/hotpotqa/prepared/test.jsonl \
  --retrieval artifacts/retrieval/bm25/hotpotqa/test.jsonl \
  --response-output runs/reliability.responses.jsonl \
  --sentence-output runs/reliability.sentences.jsonl \
  --checkpoint-dir runs/checkpoints/reliability/baseline-final \
  --resume \
  --report-point baseline_final \
  --answer-source final \
  --evidence-scope retrieved \
  --model-name flan-t5-large \
  --cache-dir /absolute/path/to/pinned/minicheck/cache
```

MiniCheck is checkpointed atomically per observation. The runner places checkpoints below a
namespace derived from the verifier ID, complete run configuration, and hashes of the prediction,
example, and optional retrieval inputs. `--resume` (also accepted as `--resume-checkpoints`) reuses
only checkpoints whose observation identity, answer/evidence hashes, evaluator, evidence scope,
threshold, and provenance still match. Without the resume flag, a compatible non-empty namespace
fails closed. Response- and sentence-level artifacts are written only after every observation
checkpoint has been validated and the source-file hashes have been rechecked.

The main configuration uses NLTK sentence tokenization.  Install the exact Punkt resource required
by the realized NLTK release in a recorded local data directory (some newer NLTK releases also ask
for `punkt_tab`) and record its version/hash.  `--sentence-splitter regex` is a deterministic fallback
for diagnostics and must be labeled as such, not silently mixed into the main result.

Run reliability separately for each preregistered report point.  `gcro_pre_filter` uses
`--answer-source candidates`; final-answer points use `final`.  `retrieved`, `gold_evidence`, and
`allowed_pool` are different evidence scopes and must never be pooled into one metric.  Gold evidence
must be supplied explicitly as `gold_evidence_documents`; the runner refuses to infer it from a
hidden support flag.  Structural-violation labels come from the separate constraint analysis.  If
they are absent, `run_reliability.py` does not fabricate `false`; merge the explicit labels before
calling the existing four-point summary.

Every response and sentence row carries top-level `model_id`, `retriever`, `replicate_id`,
`candidate_id`, `candidate_index`, `generation_round`, `run_mode`, both published-selection hashes,
and the generation/structural-graph source hashes. Candidate identity fields are null for a
final-answer observation. The `gcro_pre_filter` path accepts only `method=gcro` and exactly
generation-round-zero candidate indices 0 through 4 in the five-strategy order;
restricted-regeneration candidates are excluded. Structural fields
preserve three distinct facts: `structural_applicable` says whether a hard constraint applies,
`structural_violation` records an applicable conclusive infeasibility, and `structural_unresolved`
records an applicable but non-conclusive analysis. The triplet is either complete and internally
consistent or absent; missing values remain missing rather than being silently converted to
`false`.

The P0 reliability table uses the full published `test` selection. The
`prompt_baselines_shared` subset is reserved for the E6 generation-budget comparison and cannot be
mixed with this table. Every reliability invocation requires the same `--selection-ids`; complete
points are exact joins, while non-fallback and fallback inputs are checked subsets whose union is
validated against final-all during aggregation.

For the baseline-final versus GCRO-pre-filter comparison, inference is paired by question. GCRO's
five candidate decisions are averaged within a question before resampling; stochastic baseline
replicates are likewise averaged within that question. The report preserves the original group
means and adds fixed-seed paired-bootstrap deltas (`gcro_pre_filter - baseline_final`) with 95%
intervals for groundedness, unsupported-answer rate, and SVR on the explicit all-observation
denominator. A positive delta favors GCRO only for groundedness; negative favors GCRO for the two
error rates.

## Remaining connection points

No experiment or model call is performed by the implementation itself.  Before a real run, supply:

1. a normal `ModelGateway` factory for Base/RAG/CoT/SC/five-strategy generation;
2. a native-`n` `BatchedCompletionGateway` factory for strict ToT;
3. an artifact-executor JSON file for the included GCRO bridge;
4. the generated four-method command JSON for the bundled GraphRAG/LightRAG localhost runtime;
5. a pinned MiniCheck weight cache, its license/revision/hash, and a recorded NLTK resource;
6. prepared JSONL rows containing both the full distractor pool and explicit ranked BM25 evidence.

Do not launch the full matrix until small tune-only smoke calls have verified JSON schemas, token
accounting, document isolation and the five-request ToT trace.  Those smoke calls become separate
artifacts and do not authorize prompt changes after test runs begin.
