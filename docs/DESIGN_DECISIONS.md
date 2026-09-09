# Frozen design decisions and runtime-resolved values

This file separates decisions fixed by the revision plan from values produced or resolved at
runtime.  Model services and official-baseline factories are now connected; no experiment stage
silently substitutes a missing dependency.

## Fixed by the experiment plan

- The three labeled development splits are the sampling frames; official unlabeled test splits are
  not used.
- Each dataset has a deterministic seed-42 tune/test split of 500/1,000 IDs.
- Retrieval is BM25 top-5 **inside each question's distractor pool**.  If a pool has fewer than five
  documents, `effective_k=min(5, pool_size)` is logged.
- Qwen2.5-7B is the fixed graph extractor.  Its cached graph is shared across reasoning backbones.
- Routing reads question text only. Entity-choice and yes/no comparisons take precedence over the
  generic entity/yes-no surface rules, while comparative questions requesting a numeric value,
  date, or unconstrained difference are explicitly routed to `soft_only` because the hard
  comparison predicate cannot verify those answer forms.
- Only `entity_path` and `comparison` are hard-policy branches.  Soft-only instances never enter the
  hard-set contraction claim.
- Five candidate instances are preserved as an indexed multiset through analysis.
- Filtering precedes normalized-answer aggregation.
- Empty hard sets get restricted regeneration and then soft fallback.
- Deterministic methods use temperature 0.  Self-consistency alone uses temperature 0.7, five
  samples, and three seeds.
- Reliability uses an external NLI verifier plus a blinded human audit, not the GCRO overlap score.
- 2Wiki gold triples are incomplete reasoning annotations; automatic KG evaluation reports recall
  and coverage, never precision.
- Edge deletion and unsupported edge injection are separate stress tests at 0/10/20/30%. Operation
  counts are rounded once over the complete published selection and assigned by one deterministic,
  rate-independent edge-slot order; higher levels are nested supersets of lower levels. This avoids
  per-question rounding turning nominal 10% perturbations into zero on small graphs.
- Weight tuning replays the same post-filter/regeneration/fallback candidate domain used by the
  final system. Restricted regeneration is cached before tuning, so test-time selection cannot
  silently create a new candidate population.
- The no-path ablation removes rendered paths, the path-alignment score, and entity-path hard
  filtering; comparison filtering remains because it is a distinct structural predicate.
- Injected edges are inference-blinded: visible provenance resembles ordinary extracted edges,
  while synthetic truth IDs remain evaluation-only.

## Primary defaults chosen for a runnable implementation

These choices do not change the proposed experiments and remain YAML-configurable:

- BM25 uses `k1=1.5`, `b=0.75`, and a Unicode word tokenizer.
- Query-graph connectivity traverses relation edges in either direction while retaining the
  original triple direction for scoring and explanations.
- BFS depth is 2, hard entity-path length is at most 3, and at most 20 ranked paths enter a prompt.
- One restricted candidate is generated in one regeneration round before soft fallback.  Every call
  is logged so the policy can be changed without hiding its cost.
- The five candidate strategies and restricted regeneration use the same rank-ordered document
  references `D1` through `Dn` in evidence headers and graph triple source labels. Document text,
  titles, entities and graph paths are unchanged. The exact short-reference-to-original-ID mapping
  is saved with request/candidate metadata, and only known exact references are restored after JSON
  parsing; unknown citations are retained verbatim for downstream validation. Candidate output is
  compact single-line JSON with reasoning instructed to use at most 20 English words, while answers,
  distinct document citations and complete entity names remain intact. The existing one JSON repair
  is explicitly instructed to compress serialization/reasoning and preserve these contents using
  the same original evidence context. The answer budget stays 256 tokens, and no candidate is made
  feasible or discarded based on compliance with this presentation instruction. Original initial
  and repair outputs and their finish reasons are retained separately from restored citations.
- After the configured positive repair allowance is actually exhausted, a final response with
  `finish_reason=length` may use `candidate_eof_prefix_recovery_v1`. Recovery requires the entire
  visible response to be a legal prefix of the candidate JSON schema and a closed, nonempty answer.
  It preserves complete fields/list items, plus the precisely decoded already-emitted prefix of an
  unfinished free-text reasoning string; it never completes an answer, entity, citation, escape,
  or unseen word. Unknown/duplicate keys, invalid escapes, interior syntax/type errors and extra
  objects are rejected. A field name ending in an incomplete escape is conservatively rejected.
  Missing optional fields retain the existing empty defaults. This is not lossless recovery of the
  whole candidate: missing auxiliary content can change the existing soft-score inputs. The existing
  verbosity penalty sees the retained observed reasoning. The hard predicates, scorer formulas,
  five initial slots, regeneration policy, 256-token budget and model call counts are unchanged.
  Raw initial/final responses, incomplete/missing/recovered fields and parsing protocol are retained.
  Reported recovery rates cover candidates saved in each formal `run_baselines` result, including
  saved regeneration candidates; they exclude standalone Gate generation/selection artifacts and
  cannot be interpreted as campaign-wide independent-call rates or graph-pruning counts.
- The primary answer-group rule is vote count, then mean scorer value, then maximum score, then
  earliest candidate index, then normalized answer.  Alternative rules are implemented for
  sensitivity analysis.
- The three HotpotQA Gates use the same published 300-ID tune prefix so Gate-driven decisions cannot
  contaminate the held-out test set.  For each Gate independently, and only when its manifest-backed
  initial decision is `inconclusive`, one follow-up analysis extends that ordered prefix to the
  published `gate_expanded` development selection of 1,000 questions, as required by the original
  revision plan. Its first 500 IDs are the unchanged tune selection; the remaining 500 are previously
  unused development IDs at positions 1500–1999 in the same seed-42 source permutation. The test IDs
  at positions 500–1499 are excluded. Its distinct `gate_dev` root split and
  `source_unused_plus_tune` parent record this union explicitly; the original tune-500 weights remain
  frozen and the extra Gate questions never enter weight tuning. Methods, model identities,
  retriever, scorer weights, and Gate thresholds stay frozen; neither `test` nor `backbone_32b` is
  eligible. A second inconclusive result is terminal and is reported as unresolved. The earlier
  implementation's tune-500 ceiling was corrected before the formal campaign; unused development
  observations provide the planned expansion without using any held-out test observation. The
  conditional Gate-3 self-extraction diagnostic still reuses the original 300 Gate IDs exactly; the
  separate 32B and ToT controlled comparisons reuse the first 500 deterministic test-subset IDs and
  are not Gate expansions.
- Scorer weights are selected once from the pooled tune candidates (`global_pooled_tune`) and frozen
  for test evaluation.  Per-dataset and per-backbone scopes are available only as labeled sensitivity
  analyses, which avoids silently tuning on each reported test domain.
- Scorer validity, end-to-end weight sensitivity, and E2 require an explicit published test-ID
  artifact. Their manifest-backed inputs, dataset/model/retriever context, and exact question set are
  checked before statistics are computed; E2 additionally requires the full same set independently
  on both BM25 and BGE+reranker sides.
- GraphRAG v3.1.2, LightRAG v1.5.7, Tree-of-Thoughts v0.1.0, and the audited MiniCheck commit are
  locked by exact source commits in `vendor/baselines.lock.json`. They run in isolated environments.
- The primary 2Wiki relation recall accepts only exact normalized relations or a frozen conservative
  same-direction paraphrase family. Strict lexical recall is always reported alongside it as a
  lower bound; no learned semantic matcher sees the test set.
- Document KG extraction retains its configured output budget, schema, prompt, and one repair.
  If parsing still raises `StructuredOutputError` after that repair, the document is explicitly
  marked `structured_output_failed_after_repair` and contributes zero accepted facts. Other
  retrieved documents are still extracted and merged, and the question remains in every published
  selection and QA denominator. This is distinct from a successfully parsed empty extraction.
  Every initial/repair response retains its raw text, byte SHA-256, request/model identity, finish
  reason, token usage and validation error in the graph artifact. Network/environment exceptions
  still abort the stage. Query analysis, candidate generation, hard policies, and final-answer QA
  scoring are unchanged; document extraction failure is not a native-baseline final abstention.
  Formal KG reports expose failures per all attempted documents, affected questions per all
  selected questions, repair frequency and explicit `finish_reason=length` truncation frequency.
  Missing historical traces or finish reasons are disclosed, never inferred as zero failures.
- Question-only query analysis uses a bounded-whitespace grammar compiled from its unchanged,
  question-specific JSON schema. The prompt, 512-token output limit, seed and one repair remain
  unchanged. After initial output and the actual configured repair both raise `StructuredOutputError`,
  an explicit `analysis_failed` record retains both raw responses, request/model IDs, finish reasons,
  real token usage and errors; it has no inferred seeds and `comparison=None`. Network, grammar,
  configuration and environment errors still propagate. A valid empty analysis is a success and
  is reported separately from format failure. Document extraction still proceeds for that question.
  An empty query graph uses the existing hard rules: entity-path decisions remain infeasible with
  `conclusive=True`, while absent comparison information is inconclusive. Empty hard sets still
  trigger the existing regeneration followed by soft fallback; routing and scorer formulas do not
  change. Query-analysis failures/repairs are reported per all questions separately from document
  extraction rates. Format-induced candidate elimination is not evidence of semantic graph validity.
- Formal execution is bound to one manifest-backed input freeze covering the complete code/config
  inventory, the paper experiment-plan directory, dataset source bytes, model-calling documentation,
  and the validated official-adapter configuration.  Before every campaign phase or conditional
  Gate-expansion phase, that freeze is revalidated through the evidence wrapper and both its log and
  verification artifact are retained.  Any drift is a hard version boundary: stop the campaign,
  review the change, create a new versioned output root/namespace and a new freeze, and restart the
  compatible artifact chain.  `--resume` is only interruption recovery within one unchanged freeze;
  it must never reuse outputs across a source, configuration, data, or paper-plan change.

## Runtime-resolved and learned values

- Model transport is pinned to the five localhost endpoints in
  `/home/gaiyiming/Paper/模型调用文档.md`; exact returned model identities and service usage are
  checked on every request.  Explicit URL overrides are recorded configuration changes.
- Final scorer weights are deliberately not hard-coded.  They are learned once from the frozen
  pooled tune-500 artifacts, published with their trials and complete input-hash chain, then
  required unchanged by all held-out runs.  Zero placeholders remain invalid.
- MiniCheck uses the pinned `flan-t5-large` snapshot and audited upstream source commit from the
  isolated reliability environment.  Its direct local cache path is supplied explicitly; the
  runner never downloads or substitutes weights.
- GraphRAG/LightRAG LLM and embedding factories are implemented in the isolated official runtime.
  Their author-released source commits, environments, request manifests, workspaces, and measured
  usage are validated before an artifact can be reused.

Any missing runtime value fails closed with an actionable error; no stage falls back to a different
model, method, dataset, or result silently.
