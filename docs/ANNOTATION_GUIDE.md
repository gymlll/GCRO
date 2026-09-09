# GCRO manual annotation guide

This guide covers the three manual studies in the revision: question-only router validation,
extracted-triple precision, and the 100-observation reliability alignment audit. Annotation is
performed on blinded packets. Each corresponding `*.key.jsonl` file contains analysis-only fields
or automatic outputs and must remain sealed until all initial human labels are frozen.

Accepted labels are `yes` and `no` (the evaluator also accepts their Boolean/0/1 equivalents). Leave
a field blank only while annotation is incomplete. Explain genuinely ambiguous cases in `notes` and
resolve them during adjudication; do not create a third label after the protocol has started.

The router study is the exception to the binary-label rule: it uses the six route labels defined
below.

## Question-only router audit

The packet contains every frozen tune question from HotpotQA, 2WikiMultiHopQA, and MuSiQue, with no
gold answer, stored router prediction, predicted constraint policy, or analysis-only dataset label.
For the optional independent human router audit, two annotators label the intended constraint
route independently using exactly one of the labels below. These route labels combine a comparison
reasoning flag with an answer surface type; they are not six mutually exclusive answer forms.
The experiment plan requires tune-set router validation but does not require this additional
double-annotated study before automatic experiments may proceed.

- `comparison`: an explicit comparison or ordering between alternatives asks for an entity choice
  or a yes/no conclusion; this label takes precedence over `entity` and `yes_no`;
- `yes_no`: the requested answer is yes or no;
- `number`: the requested answer is a count or other numeric value;
- `date`: the requested answer is a date, year, month, or other temporal value;
- `entity`: the requested answer is a named or otherwise identifiable entity, including a person,
  place, organization, work, or event;
- `unknown`: the question alone does not determine one of the five preceding surface types.

First identify whether the question explicitly asks for a comparison. For example, "Which was
released first, Film A or Film B?" and "Who is older, Ada and Bea?" are `comparison` even though their
answers name an entity. "Are Ada and Bea the same nationality?" is also `comparison`. A question that
only requires comparing facts internally, without requesting a comparative conclusion, retains its
ordinary answer-surface label. Numeric/date-valued comparisons such as "How many years older is Ada
than Bea?" remain `number`/`date`, because the hard comparison predicate only supports entity choices
and yes/no conclusions; an unconstrained difference is `unknown`. For all other questions, label
the expected answer form without considering answer correctness or the stored router prediction.

Automatic agreement with benchmark reasoning metadata or answer-derived surface labels must state
the label source and its coverage. It is not an independent human-accuracy estimate. Model-assisted
labels must likewise be identified as model annotations and never reported as human judgments.

Annotators fill `annotator_1_route_label` and `annotator_2_route_label` without seeing each other's
work. If they disagree, preserve both labels and write the resolved label to
`adjudicated_route_label`. The evaluation reports six-way route-label accuracy and confusion,
collapsed constraint-policy accuracy and confusion, label/policy support, and inter-annotator
Cohen's kappa. These labels are evaluation-only: they must never replace, tune, or otherwise feed
the frozen question-only router used for inference.

## Extracted-triple audit

The annotation unit is one directed triple `(head, relation, tail)` paired with the full retrieval
document used during extraction. The packet also shows the extractor's claimed evidence span only
as a locator. Always judge it against the full displayed source document: a claimed span that is
not present in or not supported by that document is `no`. The sealed key retains the automatic
verbatim-span check, but annotators never see that flag.
The planned sample is 500 triples, frozen by `experiment_matrix.kg_quality.manual_triples` (the
evaluator still rejects values outside the preregistered 300--500 range). Two annotators work
independently. Give them separate copies or hide the other annotator's columns so neither can see
the other's decisions.

For every triple, label all three criteria independently:

1. `relation_supported`: Does the supplied source evidence state or unambiguously entail the
   relation between the displayed head and tail? Judge only against the supplied evidence, not world
   knowledge. A plausible but unstated fact is `no`.
2. `direction_correct`: Is the directed reading `head --relation--> tail` correct? Symmetric
   relations may be accepted in either direction only when they are genuinely symmetric. Reversed
   birth place, employer, parent, date, comparison, and part/whole relations are `no`.
3. `entity_normalization_correct`: Do the head and entity-valued tail refer to the entities named in
   the evidence without conflating distinct entities? Benign capitalization, punctuation, and a
   clearly supported alias are acceptable. Over-merging people/organizations, unresolved pronouns,
   or attaching a value to the wrong entity is `no`.

A triple counts as correct only when all three criteria are `yes`. After both label sets are frozen,
an adjudicator reviews disagreements without changing the two original columns and writes the final
all-criteria decision to `adjudicated_overall_correct`. The report contains each annotator's triple
precision, per-criterion and overall raw agreement, Cohen's kappa, and adjudicated precision when
adjudication is complete.

Do not compute automatic extraction precision against 2Wiki evidences. Those evidences are incomplete
reasoning annotations. Automatic 2Wiki evaluation is restricted to gold-relation recall, complete
reasoning-chain coverage, and gold-entity coverage.

## Reliability audit

The reliability study contains **100 observations in total**, not 100 observations for each
dataset/backbone cell. The global exporter consumes all six completed dataset/backbone score
artifacts plus the three published `reliability_human_audit` 100-ID sampling frames. It then applies
the frozen SHA-256 ranking and balances the final 100 observations (difference at most one) across
the 12 dataset × backbone × report-point strata. The two report points are `baseline_final` and
`gcro_pre_filter`. Within each dataset/backbone cell a question may appear at most once, so paired
methods or multiple GCRO candidates are never presented as independent human observations.

Missing strata, duplicate observation identities, nonstandard run modes, altered selection frames,
or a score/selection hash mismatch cause export or evaluation to fail. There is one blinded packet,
one sealed key, and one adjudicated reliability report for the whole campaign.

Set `human_supported=yes` only when the retrieved evidence entails the answer claim. Use `no` when
the evidence contradicts it, does not contain enough information, supports only part of a compound
claim, or refers to a different entity. Fluency, plausibility, and answer correctness against the
benchmark are not substitutes for evidential support.

The optional second human annotator fills `human_annotator_2_supported` independently. If the two
humans disagree, preserve both original labels and place the resolved label in
`adjudicated_supported`. The evaluator compares the adjudicated label when present (otherwise the
first human label) with the sealed external-NLI decision and reports confusion counts, accuracy, F1,
and Cohen's kappa. It separately reports inter-human kappa when second labels are available.

Structural reliability labels distinguish evidence of a violation from failure to resolve a hard
predicate. A violation is counted only when the predicate is applicable, conclusive, and infeasible;
an applicable but inconclusive comparison is reported separately as `structural_unresolved` (also
described as structurally unverifiable). The four-point table includes both all-observation and
hard-applicable denominators for this rate. This reporting distinction does not change online hard
filtering: inconclusive comparisons remain fail-closed during candidate selection.

## Blinding and data handling

- Never send the key file to annotators. It exposes method/report-point identity, fallback status,
  structural-violation/unresolved status, external-NLI scores, or analysis-only router fields.
- Do not reorder or edit `blind_id`; it is the only join key used after labels are frozen.
- Do not inspect benchmark gold answers during reliability annotation. This study asks whether
  evidence supports a claim, not whether the claim obtains EM credit.
- Do not use the GCRO overlap/graph score as an annotation aid. Reliability evaluation must remain
  independent of the optimization objective.
- Record a short rationale in `notes` for every disagreement or difficult entity normalization.
- Archive the original blind packet, both independent label files, the adjudication file, and the
  sealed key with hashes in the experiment artifacts.

## Suggested commands (after artifacts exist)

```bash
python scripts/export_router_audit.py \
  --examples hotpotqa.tune.jsonl --examples 2wiki.tune.jsonl --examples musique.tune.jsonl \
  --packet router.packet.jsonl --key router.key.jsonl

python scripts/evaluate_router.py \
  --examples hotpotqa.tune.jsonl --examples 2wiki.tune.jsonl --examples musique.tune.jsonl \
  --packet router.packet.jsonl --key router.key.jsonl \
  --annotations router.packet.labeled.jsonl --output router.json

python scripts/export_triple_audit.py --graphs GRAPH.jsonl --retrieval RETRIEVAL.jsonl \
  --packet triple.packet.jsonl --key triple.key.jsonl --seed 42

python scripts/export_global_reliability_audit.py \
  --external-scores hotpotqa:llama3-8b-instruct=hotpot-llama8.combined.jsonl \
  --external-scores hotpotqa:qwen2.5-7b-instruct=hotpot-qwen7.combined.jsonl \
  --external-scores 2wikimultihopqa:llama3-8b-instruct=2wiki-llama8.combined.jsonl \
  --external-scores 2wikimultihopqa:qwen2.5-7b-instruct=2wiki-qwen7.combined.jsonl \
  --external-scores musique:llama3-8b-instruct=musique-llama8.combined.jsonl \
  --external-scores musique:qwen2.5-7b-instruct=musique-qwen7.combined.jsonl \
  --audit-selection-ids hotpotqa=artifacts/data/hotpotqa/ids/reliability_human_audit.json \
  --audit-selection-ids 2wikimultihopqa=artifacts/data/2wikimultihopqa/ids/reliability_human_audit.json \
  --audit-selection-ids musique=artifacts/data/musique/ids/reliability_human_audit.json \
  --packet reliability-global-100.packet.jsonl \
  --key private/reliability-global-100.key.jsonl

python scripts/evaluate_kg_quality.py --examples 2wiki.jsonl --graphs graph.jsonl \
  --selection-ids artifacts/data/2wikimultihopqa/ids/test.json \
  --audit-key private/triple.key.jsonl \
  --annotations triple.packet.labeled.jsonl --output kg_quality.json

python scripts/evaluate_global_reliability_audit.py \
  --packet reliability-global-100.packet.jsonl \
  --key private/reliability-global-100.key.jsonl \
  --annotations reliability-global-100.completed.jsonl \
  --output reliability-global-100.json
```

These commands only consume completed artifacts. Each combined score input must be a
`merge_reliability_response_points` artifact built from response-level verifier outputs with the
documented identity key. The global audit key seals all six score artifacts, all three published
selection frames, the exact selected identities, and their stratum counts. Evaluation replays those
hashes before accepting human labels. The external MiniCheck deployment is not part of the online
candidate-selection objective; it is invoked only after answers and evidence are frozen.
