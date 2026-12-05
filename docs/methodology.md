# Research methodology

## Research questions

* **RQ1** — To what extent do AI provider claims align with independent expert assessments and public perceptions?
* **RQ2** — How accurately can different NLP approaches estimate claim–evidence alignment?
* **RQ3** — Does incorporating external evidence improve the faithfulness, usefulness and constraint
  satisfaction of AI model recommendations?

Exploratory: hybrid vs single retrievers; NLI vs embedding similarity for agreement vs contradiction;
expert + public vs either alone; when expert and public evidence disagree; how evidence availability
affects recommendation confidence.

## Definitions

* **Atomic claim** — a single provider proposition specific enough to be evaluated independently, with its
  qualifications kept (comparison target, benchmark, conditions, version, numbers). Vague marketing
  ("our most magical model") is rejected by `validate_claim_text`.
* **Alignment** — whether an evidence passage *agrees with*, *contradicts*, or is *insufficient* to assess a
  claim. Alignment is agreement between statements. It is **not** evidence that either statement is true.
* **Graded alignment** — 0–10, only when the passage allows an assessment; insufficient evidence has a null score.
* **Signed alignment** — support → `score/10`, contradiction → `−(1 − score/10)`, insufficient → excluded.
  Range [−1, 1].

## Pipeline A (offline)

1. **Catalog** — seeded from `data/raw/catalog/model_catalog_seed.yaml` (27 real OpenAI / Anthropic / Google
   releases, identity fields only). Every specification must be filled from official documentation with a
   source reference and `metadata_verified_on`; unknown values stay null.
2. **Provider documents** — configured URLs on allowed domains (robots.txt respected, rate-limited, cached)
   or manual ingestion of `.txt/.md/.html/.json`.
3. **Claim extraction** — LLM (prompt `prompts/claim_extraction.txt`) or a rule-based sentence extractor;
   claims are validated, then reviewed by humans (`claims_review.csv` → `import-claim-review`).
4. **Expert evidence** — arXiv, Semantic Scholar, Crossref APIs (abstract/metadata only), plus manually
   ingested benchmark reports. Independence is `provider` only when an affiliation names a provider; otherwise
   `unknown` until verified — absence of an affiliation is not evidence of independence.
5. **Public evidence** — GitHub issues (REST search), Reddit (official OAuth API only, disabled by default),
   approved CSV/JSONL imports. Usernames are never stored; e-mails/handles are stripped.
6. **Evidence building** — HTML cleaning; public filters (too short, spam, promotional, no model reference,
   off-topic, repeated); near-duplicate clustering (5-gram shingle Jaccard ≥ 0.85, or token-set Jaccard ≥ 0.9
   for short texts); chunking (120 words, 20 overlap); version-aware model-mention detection (longest alias
   first, subject = first mention); keyword category tagging; source-quality features.
7. **Candidate pairs** — for each claim, pooled top-k from BM25, dense and hybrid retrieval, separately for
   expert and public evidence, restricted to passages mentioning the claim's model or its family (natural
   sampling; no manufactured contradictions).
8. **Annotation** — stratified sample (provider × category × source type), two independent annotators per
   pair, predictions hidden; agreement (pairwise Cohen's κ, Krippendorff's α nominal/ordinal/interval,
   graded MAE/Spearman); adjudication of disagreements; original annotations retained.
9. **Splits** — by claim group (near-duplicate claims merged, Jaccard ≥ 0.6), dev 40% / test 60%; dev pairs
   whose evidence cluster appears in test are dropped. Manifest + seed persisted. Optional model-held-out split.
10. **Alignment** — embedding similarity, DeBERTa-v3 NLI (premise = evidence, hypothesis = claim; label map
    read from the checkpoint's `id2label`), LLM judge (JSON, validated, retried, cached, majority over repeats),
    optional fine-tuned DeBERTa (disabled by default; refuses dev/test data). Calibration (thresholds, graded
    maps) is fitted on **dev only**.
11. **Three-way aggregation** — per claim and source type, weights = retrieval-rank discount × source quality ×
    version/qualification factors, divided by duplicate-cluster size. Outputs score, counts, effective n,
    coverage, diversity, disagreement (weighted variance) and confidence. Expert–Public agreement is
    `1 − |CE − CP|`; a passage-level variant compares expert passages with public passages directly via NLI.

## Pipeline B (online)

1. **Requirements** — LLM extraction validated against `UserRequirements`, with a deterministic rule-based
   fallback. Mandatory constraints and preferences are kept apart; nothing is invented; missing workload
   uses a named scenario (light/medium/heavy) recorded as an assumption.
2. **Constraints** — availability, local deployment + hardware, modalities, mandatory tool calling /
   structured output, context window, privacy (local → pass; zero-data-retention → pass; trains on customer
   data without ZDR → fail; otherwise unknown), hard budget (API list price × workload). Local hardware cost
   is not estimated.
3. **Ranking** — `Score(m, u) = Σ w_i(u) · s_i(m, u)` over task capability, expert evidence, public evidence,
   affordability (log-relative), latency, privacy. Default weights 35/20/10/15/10/10, multiplied by stated
   priorities, inactive factors zeroed, renormalised. Missing evidence → prior 0.5 + flag. Deterministic tie-break.
4. **Synthesis** — LLM with internal evidence IDs, or the deterministic template; then citation validation
   (unknown IDs and raw URLs removed); the LLM output is rejected if it does not name the top-ranked model.

## Baselines and ablations (Experiment 3)

* **Baseline A — direct LLM**: query + catalog list, no retrieval; needs a configured LLM.
* **Baseline B — capability-only**: metadata + constraints, evidence weights set to zero.
* **Full system**, plus ablations: expert-only, public-only, no alignment, no hybrid retrieval, no source-quality weighting.

All systems run on the same scenarios; gold acceptable/preferred models are written by annotators from the
frozen catalog before they see system outputs.
