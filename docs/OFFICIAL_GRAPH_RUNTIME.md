# Pinned GraphRAG/LightRAG localhost runtime

This deployment layer connects the existing one-shot workers to the five services documented in
`/home/gaiyiming/Paper/模型调用文档.md`. It does not implement retrieval or generation itself:

- Microsoft GraphRAG `v3.1.2` still runs `graphrag.api.build_index` with
  `IndexingMethod.Standard`, including community construction/report generation, followed by its
  official `global_search`;
- HKUDS LightRAG `v1.5.7` still runs `LightRAG.ainsert` and `LightRAG.aquery_llm` in a graph mode
  (`mix` by default);
- provider functions are registered only through GraphRAG's public
  `register_completion`/`register_embedding` extension points and LightRAG's documented
  `llm_model_func`/`EmbeddingFunc` constructor points;
- the pinned source directories are never patched. Both workers independently reject a dirty or
  wrong-commit checkout before running.

The runtime module is
`deployments/official_baselines/gcro_official_runtime.py`. It lazily imports each official package,
so the same module is usable from the two mutually isolated environments.

## Frozen services and generation enforcement

The model ID in the worker request selects exactly one endpoint:

| model ID | default base URL |
|---|---|
| `llama3-8b-instruct` | `http://localhost:28100/v1` |
| `qwen2.5-7b-instruct` | `http://localhost:28101/v1` |
| `qwen2.5-32b-instruct` | `http://localhost:28102/v1` |
| `bge-base-en-v1.5` | `http://localhost:28103/v1` |

The runtime now separates native processing from final answer generation. Earlier diagnostic
configuration forced every call to 256 output tokens and constrained community reports to one
finding; that configuration is superseded and must not be used for formal adapted or controlled
runs. The v2 runtime removes every community wire-schema length/item constraint and retains the
unchanged official Pydantic schema and native prompts.

| Stage | Output ceiling | Llama-3-8B context data ceiling | Preserved behavior |
|---|---:|---:|---|
| Native indexing, extraction, description/community generation | 4096 tokens | 2048 tokens for summaries/reports; native 384-token extraction chunks | Official schema and workflow; community max_length remains native 2000 words |
| Native global-search map / LightRAG query keywords | 4096 tokens | 2048 tokens for GraphRAG map data | Native map/keyword generation; global map max_length remains native 1000 words |
| Native final answer | 256 tokens | 6000 tokens | Official graph search selects the answer; only final output formatting is adapted |

The intermediate context ceiling is `min(6000, model_context - 4096 - 2048)`, reserving
2048 tokens for native prompt overhead. Thus the two Qwen backbones retain 6000 intermediate
context-data tokens. All stages use the same selected backbone, temperature and seed. Source-document
scope is unchanged: adapted receives the complete pool, controlled receives shared evidence.
Intermediate calls and indexing costs are fully measured, with no hidden retries.

GraphRAG's final reducer is identified by the public streaming-provider interface used by
`global_search`; every non-streaming native completion is an indexing or map call. The HTTP
transport itself remains non-streaming. LightRAG's worker explicitly changes from indexing to query
phase, and the pinned native `response_format={"type":"json_object"}` keyword-call signal distinguishes query keywords from the final answer (the older `keyword_extraction` flag is deprecated).
Every physical chat response records stage, applied output ceiling, measured tokens, finish reason,
and provider response ID in `provider_chat_budgets`. The synthetic smoke asserts exactly one final
call at 256 and larger-budget intermediate calls.

Both native final-answer APIs receive the frozen `native_query_short_answer_json_v1` format via
`response_type`; LightRAG additionally receives it through its native `user_prompt` field. The
final-answer HTTP payload additionally enforces `response_format={"type":"json_object"}`.
This is applied after final-stage detection, so LightRAG keywords retain their native JSON format
and 4096-token budget; native indexing/map schemas remain unchanged. Runtime manifests and chat
budget traces record the wire format. The
format requests exactly `{"answer":"<short entity/date/number/phrase/yes-no>"}` without explanation
or references. A deterministic JSON-field parser extracts the answer; it never chooses an answer
from prose and makes no additional model call. The complete native response remains in
`metadata.native_raw_response` and `candidate.raw_text`. Runtime manifests explicitly record
preserved native indexing/search and modified final formatting. This avoids comparing long
cited graph-baseline prose against short gold answers in EM/F1.

## Native abstention and failure policy

An input can be valid while the native graph algorithm cannot produce a graph. The worker accepts
only the pinned GraphRAG `extract_graph` ValueErrors with exact messages "No entities detected
during extraction" / "No relationships detected during extraction", or a `create_communities`
`EmptyNetworkError`/`EmptyNetwork`. These produce `answer="unknown"`, no used document IDs,
`metadata.method_failure=true`, `failure_kind="native_empty_graph"`, `abstained=true`,
`native_query_skipped=true`, and `native_graph_construction_succeeded=false`. The original errors,
their Python types, complete indexing cost, and a strictly zero online-query cost remain in the
result. The adapter independently validates this whitelist; it cannot disguise an HTTP, OOM,
configuration, or other unexpected error as an abstention. Those errors still interrupt for recovery.

The two pinned upstream canned no-context responses also map deterministically to `unknown`, with
`metadata.native_no_answer=true` and `abstained=true`. This is separate from an indexing method
failure: any native query work already performed is retained, and no fallback generation occurs.
Malformed final-answer JSON is still a contract error. Both kinds of abstention remain in the
evaluation denominator and receive zero QA credit; neither is reported as a successful native
answer. Report their failure/abstention rates alongside QA. The original minimal synthetic bridge
example is retained as `--case bridge_minimal_empty`; its known no-relationship failure was
reproduced with the unchanged official code and validated through the full abstention path.

The v9 Gate3 Qwen7 run exposed a distinct serialization case: the final native output was the
complete JSON object `{"answer":2011}`. It is an actual numeric answer, not an empty answer or an
abstention. The v10 parser reads JSON number tokens using `parse_int=str, parse_float=str`, retaining
their exact lexical spelling (including `2011.0`, `-0`, and `1e3`) without rounding or selecting a
new answer. The entire runtime file differs from v9 by this single parsing expression; native
generation prompts, wire format, budgets, and string handling are unchanged. Boolean, null, empty,
container, nonstandard NaN/Infinity, and malformed JSON values retain the existing error path.
Previously committed native answers must replay identically under both versions before import.

The v9 crash also establishes a measurement limit: official provider envelopes/meters were only
held in worker memory, and a completed workspace marker stores a response hash rather than a full
response. Of 140 Qwen7 LightRAG workspace attempts, 129 have committed method checkpoints; 10 more
completed native computation and one failed during numeric parsing. Their native caches and all
workspace files are retained, but those 11 uncommitted attempts cannot provide exact historical
tokens/HTTP totals/finish reasons. Resume follows the existing checkpoint rule and reruns these
uncommitted logical units in fresh workspaces. Do not infer usage from cache size, fill unknown
values with zero, choose the better answer across attempts, or claim exact cumulative execution
cost. Formal saved-result usage and unmeasured recovery overhead must be distinguished.

BGE document text is embedded as-is. Only query embeddings receive the required prefix:

```text
Represent this sentence for searching relevant passages: 
```

Both GraphRAG's index/query embedding configurations and LightRAG's context-aware `EmbeddingFunc`
keep this distinction. Every returned vector must have exactly 768 numeric elements.

## Metering definition

One `MeasuredUsageMeter` is shared by all completion and embedding provider objects created during
one worker item.

- `requests` is the number of physical HTTP dispatches to a chat or embedding endpoint.
- `completions` is the number of successfully parsed provider responses. One batched embedding
  HTTP response is one completion, consistent with the project's request/completion ledger.
- `input_tokens` and `output_tokens` are accumulated only from the provider's `usage` object;
  embeddings contribute zero output tokens. Missing/malformed usage aborts the item. There is no
  tokenizer estimate or character-count fallback.
- the transport makes one attempt. A provider failure aborts the one-shot item rather than hiding
  an additional physical request behind an SDK retry.
- GraphRAG's public global-search reducer consumes a streaming provider interface. The adapter
  still sends exactly one `stream=false` HTTP request, meters the complete service `usage`, and
  exposes the unchanged response content as one `LLMCompletionChunk` async iterator. This is an
  interface-shape bridge, not HTTP streaming, a retry, or an extra completion.
- the existing worker snapshots the cumulative meter immediately after indexing and after query,
  producing non-overlapping `official_indexing` and `official_online_query` rows.
- each phase's `latency_seconds` is the cumulative-meter difference in summed provider-response
  elapsed time, matching direct model-call traces; it can exceed wall-clock when waits overlap.
- worker-observed indexing/query wall clocks are retained only as audit metadata under
  `official_phase_wall_clock_seconds`. The baseline runner's single per-question
  `baseline_method_end_to_end` marker is the sole comparative method wall-clock input, so phase
  timings cannot be double-counted.

Within a fresh per-question workspace, author-native caching remains enabled. A cache hit is not a
physical model request and therefore adds no provider count or tokens.

## Fixed deployment settings

Both `adapted` and `controlled` settings use the same runtime. Their evidence scope is enforced by
the outer baseline request: adapted indexes the complete distractor pool; controlled indexes only
the common ranked evidence budget. Neither setting shares a workspace or graph with another
question or method.

GraphRAG uses local input/output/cache/reporting/LanceDB paths below its worker-created workspace,
standard indexing, global community search, 768-dimensional vectors, 384-token chunks with
64-token overlap, and the separate context/output ceilings listed above. The Standard workflow must contain
`extract_graph`, `create_communities`, and `create_community_reports`; the no-model validator checks
this explicitly. The official default prompts are used. LightRAG uses the forced
JSON/NanoVectorDB/NetworkX/JSON-status stores in the worker, `mix` query mode, top-5 graph/vector
retrieval, the same chunk settings and phase budgets, and its official prompts with the declared final-format fields.

LightRAG's optional internal reranker is intentionally disabled. The deployed `/rerank` endpoint
does not expose token usage, so enabling it would make the formal phase token total unknowable.
This does not switch to `naive`/`bypass`: native graph construction and the `mix` graph+vector query
remain mandatory. BGE+reranker retrieval robustness is measured separately by the project's frozen
retrieval pipeline.

The operational settings can be overridden only through the explicit environment keys emitted by
the config builder. GraphRAG `global` and LightRAG `mix` are method-integrity choices and fail
closed if changed. Record any permitted override as a new experimental configuration; do not alter
settings after reading test outcomes.

## Create the two isolated environments

The focused installer writes environments, pip/runtime caches, temporary build/runtime files, and freezes under
`/data/gaiyiming/gcro_tcss_revision_20260905` by default. On this machine the available Python 3.11
interpreter is in the `embedding` Conda environment:

```bash
cd /home/gaiyiming/Paper/code
GCRO_PYTHON_311=/home/gaiyiming/miniconda3/envs/embedding/bin/python \
  bash scripts/create_graph_baseline_envs.sh
```

It first verifies both commits and clean worktrees, then installs from the local paths. It does not
download/load weights or call any model endpoint. The realized dependency sets are recorded at:

```text
/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/graphrag-3.1.2/environment.freeze.txt
/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/lightrag-1.5.7/environment.freeze.txt
```

## No-model factory validation

These commands instantiate only the deployment configuration/runtime object. A valid result has
all provider usage fields equal to zero:

```bash
/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/graphrag-3.1.2/bin/python \
  scripts/validate_official_runtime_factory.py --family graphrag

/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/lightrag-1.5.7/bin/python \
  scripts/validate_official_runtime_factory.py --family lightrag
```

## Build the worker-command configuration

Create a new untracked file; the builder refuses to overwrite an existing one:

```bash
/data/gaiyiming/gcro_tcss_revision_20260905/environment/venv/bin/python \
  scripts/build_official_adapter_config.py \
  --output /data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/official_adapters.phase_budgets.json \
  --workspace-root /data/gaiyiming/gcro_tcss_revision_20260905/runs/official-baseline-workspaces-phase-budgets
```

The JSON contains all four method keys and exact argv arrays:

```text
graphrag_adapted
graphrag_controlled
lightrag_adapted
lightrag_controlled
```

Pass it to `scripts/run_baselines.py --official-adapter-config`. Workers allocate a fresh atomic
attempt directory below the frozen root, task namespace, method, model, and logical question key.
An existing attempt directory is never reused or deleted. The baseline runner resumes only a
validated committed method checkpoint; a workspace completion marker alone is insufficient.

Before use, reproduce the builder inputs and compare every field without a model call:

```bash
python scripts/validate_official_adapter_config.py \
  --config /data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/official_adapters.phase_budgets.json \
  --workspace-root /data/gaiyiming/gcro_tcss_revision_20260905/runs/official-baseline-workspaces-phase-budgets
```

## Required pre-formal smoke

Factory validation proves API/class compatibility but does not prove model behavior. Before the
formal matrix, run a separately named one-question smoke workspace and retain its worker stdout,
stderr, adapter JSON hash, source commit/status, and environment freeze. Confirm all of the
following before publishing any formal artifact:

1. GraphRAG's structured entity/community responses validate against the official schemas;
2. both indexing and online-query breakdowns contain at least one physical request/completion;
3. service token totals exactly reconstruct both phase totals;
4. BGE vectors have dimension 768 and the query prefix appears only on query calls;
5. `indexed_document_ids` preserve request order and `used_document_ids` come from native context
   provenance;
6. the workspace contains only the one request's corpus and lies below the configured run root.

Do not copy a smoke workspace into a formal run and do not relax a schema or budget in response to
test-set behavior.

The default synthetic smoke driver uses a fabricated Paris question. Its optional `--case bridge_year`
checks a date answer, and `--case bridge_minimal_empty` retains the original empty-graph example.
Build a dedicated adapter file
with a smoke-only workspace root, then execute the four methods separately:

```bash
python scripts/build_official_adapter_config.py \
  --output /data/gaiyiming/gcro_tcss_revision_20260905/smoke/official-workers/official_adapters.json \
  --workspace-root /data/gaiyiming/gcro_tcss_revision_20260905/smoke/official-workers/workspaces

for method in graphrag_adapted graphrag_controlled lightrag_adapted lightrag_controlled; do
  python scripts/smoke_official_baseline_worker.py \
    --method "$method" \
    --adapter-config /data/gaiyiming/gcro_tcss_revision_20260905/smoke/official-workers/official_adapters.json \
    --output "/data/gaiyiming/gcro_tcss_revision_20260905/smoke/official-workers/results/${method}.json"
done

python scripts/validate_official_worker_smoke.py \
  --results-dir /data/gaiyiming/gcro_tcss_revision_20260905/smoke/official-workers/results \
  --adapter-config /data/gaiyiming/gcro_tcss_revision_20260905/smoke/official-workers/official_adapters.json \
  --output /data/gaiyiming/gcro_tcss_revision_20260905/smoke/official-workers/validation_summary.json
```

For publication evidence, wrap each command with `scripts/run_with_evidence.py` as shown in the
main runbook. Every deliberate rerun needs new adapter/output/workspace paths because creation is
exclusive and earlier failures are evidence, not scratch space.

Before that one-question native-pipeline smoke, the provider-only check below can validate the
deployed interface. It makes exactly three physical calls per family (one tiny completion, one
document embedding, and one query embedding), writes its compact record under `/data`, and does not
index or query a corpus:

```bash
/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/graphrag-3.1.2/bin/python \
  scripts/smoke_official_runtime_endpoints.py \
  --family graphrag \
  --workspace /data/gaiyiming/gcro_tcss_revision_20260905/smoke/official-runtime/graphrag

/data/gaiyiming/gcro_tcss_revision_20260905/environment/official-baselines/lightrag-1.5.7/bin/python \
  scripts/smoke_official_runtime_endpoints.py \
  --family lightrag \
  --workspace /data/gaiyiming/gcro_tcss_revision_20260905/smoke/official-runtime/lightrag
```

Workspace creation is fail-closed, so use a new explicit path for a deliberate rerun. These smoke
records are diagnostics and must not be mixed into formal experiment outputs.
