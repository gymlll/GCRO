# Model adapter contract

All model-dependent code targets interfaces in `gcro.models.base`.  The deployment adapter returns
the raw text, token counts reported by the serving stack (or `null` if unavailable), measured
provider-response elapsed time, model identifier, finish reason, physical request count, completion
count, and retry history for every call. Comparative method wall-clock is measured independently
around the complete per-question method execution; it is never inferred by summing provider waits.

The user adapter must implement:

- `generate(request) -> GenerationResponse`
- `embed(texts, model_id) -> EmbeddingResponse` for the BGE robustness experiment
- `rerank(query, documents, model_id) -> RerankResponse` for BGE reranking

Structured JSON repair is orchestrated by the pipeline, not hidden inside transport code.  A failed
call, missing usage field, or retry must remain visible in the usage ledger.
Physical request counts and total retry latency remain reportable when a retry succeeds.  Because
the local service exposes token usage only for the final successful response, any row with an
unmeasured failed attempt makes token and currency *per-question* aggregates explicitly `null`;
the observed successful-response token totals are retained and labeled as incomplete.  This avoids
quietly presenting partial retry usage as a complete cost measurement.

`user_adapter.py` is pinned to the locally deployed services:

- `llama3-8b-instruct` at `http://localhost:28100/v1`;
- `qwen2.5-7b-instruct` at `http://localhost:28101/v1`;
- `qwen2.5-32b-instruct` at `http://localhost:28102/v1`;
- `bge-base-en-v1.5` at `http://localhost:28103/v1`;
- `bge-reranker-base` at `http://localhost:28104`.

The corresponding explicit overrides are `GCRO_LLAMA3_8B_BASE_URL`,
`GCRO_QWEN25_7B_BASE_URL`, `GCRO_QWEN25_32B_BASE_URL`, `GCRO_BGE_BASE_URL`, and
`GCRO_BGE_RERANKER_BASE_URL`.  The BGE query prefix is applied by the retrieval layer and never to
document embeddings.  The transport does not fabricate missing usage or silently switch models.
Run `scripts/smoke_model_services.py` before formal artifacts and preserve its output manifest.
