# Project status — handoff document

_Last updated: 2026-12-04. Written so another teammate or another Claude session can continue without losing context.
What to do next, per person, is in **NEXT_STEPS.md**; what the audit fixed is in **IMPLEMENTATION_AUDIT.md**._

## Summary

The Version 1 software is complete, integrated and tested, in demo mode and in research mode.
**Real data has been collected and processed** into a candidate claim–evidence dataset, and the automatic
alignment methods (embedding, DeBERTa NLI) have been run on it. What is still missing is all of the
**human** work: claim review, pair annotation, scenario gold. So there are **no research results yet**. In
research mode every experiment reports `NOT EVALUATED` instead of inventing numbers.

## Status by kind of evidence

| Kind | What it covers |
|---|---|
| Implemented and tested | All modules A–O, 3 experiments + ablations, API (16 endpoints), Streamlit (8 pages), 8 notebooks, CLI. **135 tests pass**. |
| Synthetic demonstration | `data/demo/` fixture: the full pipeline plus experiment smoke runs (`results/*/demo_*`). Not findings. |
| Executed on real data | Catalog (35 releases), claim extraction (430 → 180 shortlist), collection (2,958 sources), evidence (2,988 passages), pairs (1,371), indexes, embedding + NLI predictions on all pairs, three-way aggregation, research-mode recommendations. |
| Human-validated | **Nothing yet.** 0 reviewed claims, 0 annotated pairs, 0 scenario gold. |
| Not evaluated | Experiments 1, 2 and 3, and the ablations, on real data (they need the human labels above); the LLM judge and Baseline A (they need an LLM). |

## Completed modules

Every module below is implemented and tested. See IMPLEMENTATION_CHECKLIST.md for the per-item status.

* **Data contracts and configuration:** schemas, YAML+env config, demo/research modes, redacting logger,
  device detection, seeds, run manifests.
* **Collection:**
  * polite HTTP client;
  * official-page catalog builder (35 releases, verbatim-excerpt provenance, `verify-catalog`);
  * provider, arXiv, Semantic Scholar, Crossref, GitHub, Hugging Face discussions and Reddit (official API) collectors,
    with caching, a circuit breaker and file-locked merges;
  * manual import;
  * claim review.
* **Preprocessing:**
  * cleaning, public-evidence filters, near-duplicate clustering, chunking;
  * version-aware mention matching (subject = first mention);
  * categories and source quality;
  * claim extraction (LLM + rules);
  * pair building;
  * claim-group splitting with leakage checks.
* **Retrieval:** BM25, dense MiniLM + FAISS, hybrid RRF, optional reranker.
* **Alignment:** embedding baseline, DeBERTa NLI, LLM judge, optional fine-tuning, dev-only calibration.
* **Aggregation:** three-way alignment with duplicate clusters. Kish n_eff is computed per cluster, and missing
  evidence stays missing.
* **Recommender:** requirements, cost, tri-state constraints, ranking with breakdown, strategies, template and
  LLM synthesis, citation validation, injection guard, the Baseline A and B systems, and ablations.
* **Annotation:** sampling, assignments, sheets, agreement, adjudication, gold, synthetic simulation (demo only).
* **Evaluation:** Experiments 1–3, ablations, the 60-scenario generator, gold import, CIs, McNemar, blinded
  rating sheets.
* **Interfaces:** FastAPI (16 endpoints), Streamlit (8 pages), 6 notebooks, CLI, scripts, Makefile, CI.
* **Documentation:** README, docs/*, the report template, this file.

## Test results (2026-12-04)

* `pytest -q -m "slow or not slow"`: **135 passed**. This includes the real MiniLM and DeBERTa checkpoints, the
  headless renders of all 8 Streamlit pages in demo **and** research mode, and integrity checks over all
  60 scenarios (citations, constraints, uncertainty, summary consistency).
* `ruff check src api app tests scripts`: clean.
* All API endpoints returned 200 in research mode with no credentials configured.
* `modellens demo --rebuild` succeeds. A research-mode `recommend` runs end to end on real data.

## Demo-mode experiment runs: synthetic, smoke tests only

These are saved under `results/*/demo_*`. They show that the pipelines run; they are **not findings**.

| Experiment | Synthetic-fixture output |
|---|---|
| Retrieval, test split (12 queries) | P@1: BM25 1.00 · dense 0.92 · hybrid 1.00. nDCG@5: 0.98 / 0.88 / 0.96 |
| Alignment, test split (127 pairs; dev 12) | macro-F1: embedding 0.37 · NLI 0.52 [CI 0.38–0.64]. The LLM judge was not run (none configured). |
| Recommendation (12 scenarios, synthetic gold) | top-1: capability-only 0.67 · full 0.42 (McNemar p = 0.25). Top-3 inclusion 1.0. 0 constraint violations. |

These numbers come from a small fixture and from gold that I, Claude, wrote myself. On that fixture the full system
does **not** beat the capability-only baseline on top-1. Nothing was tuned to change this. Check the same
comparison on real data, using dev scenarios only, before freezing the configuration.

## Real data (research mode, collected 2026-12-03/04)

| Stage | Count | Notes |
|---|---|---|
| Catalog | 35 releases (OpenAI 12, Anthropic 11, Google 12) | 33 with official specs; 249 verbatim excerpts re-verified, 0 failures; 17 current candidates. |
| Provider announcements | 34 | Official domains only, with redirect checks. |
| Claims | 430 candidates → **180 shortlisted** | Anthropic 67, OpenAI 62, Google 51. **Unreviewed.** |
| Sources | 2,958 | GitHub 1,536 · Crossref 741 · arXiv 563 · HF discussions 65 · provider 34 · Semantic Scholar 19 |
| Evidence passages | **2,988** | Expert 741, public 2,247. Dropped: 2,278 expert chunks naming no catalog model, 3,041 public chunks with no model reference, 128 past the cutoff, and spam/short/off-topic. 135 near-duplicates linked. |
| Candidate pairs | **1,371** | Expert 611, public 760. 3–14 per claim (median 7). |
| Annotation assignments | 200 pairs × 2 annotators | A1 101 · A2 100 · A3 100 · A4 99 rows; predictions hidden |
| Model predictions | NLI and embedding on all 1,371 | NLI raw: 40 support / 98 contradiction / 1,233 insufficient. After the topic gate (aggregation only): 29 / 53 / 1,289. |

Coverage gaps: there are no expert passages for gpt-6-luna, claude-haiku-5-5, gemini-3.8-flash or gemini-4-carbon,
because the academic literature lags the newest releases. Expert independence is `unknown` for 724 of 741 passages.
Collection is resumable: every request is cached under `data/raw/*/_http_cache/`, and a rerun only fetches
what is missing.

## Important decisions and assumptions

* **Splits:** the dev/test split uses `evidence_policy: drop_from_dev`. Shared evidence would otherwise merge
  every claim into one test group, so dev pairs whose evidence also appears in test are dropped. The number of
  dropped pairs is reported in the split manifest.
* **Constraints:** unknown never counts as pass. Unverified models are listed separately.
* **Local deployment:** never assumed free or private by default. Local hardware cost is not estimated.
* **Privacy:** local deployment passes. API offerings pass only with ZDR. Training on customer data without ZDR
  fails. Anything else is unknown.
* **Expert relevance filter:** expert chunks that name no catalog model are dropped before pairing.
* **Topic gate:** in aggregation only, a support or contradiction whose passage does not address the claim's
  capability counts as insufficient. Raw predictions and Experiment 2 are unaffected. It is a heuristic and is
  ablatable.
* **Missing evidence:** scored with a neutral prior of 0.5 and flagged. It is never scored as 0.
* **Ranking:** ranking weights and source-quality weights are design choices and have not been validated.
* **LLM roles:** every LLM role defaults to rule_based or template. Paid APIs need `ALLOW_PAID_API=true` plus
  configured prices.
* **Local `.env`:** it sets `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` because a stale cached Hugging Face token caused
  HTTP 401 errors on public checkpoints. The token file itself was not touched.

## Known blockers (need people, credentials or compute)

1. **Claim review** of `data/processed/claims_review.csv`: 180 rows, about 150 accepted or edited.
   Do it **before** annotation starts (see below).
2. **Human annotation:** 200 pairs × 2 annotators, plus adjudication. This gates Experiments 1 and 2.
3. **Scenario gold:** two annotators per scenario, before anyone sees system outputs. This gates Experiment 3.
4. **Catalog spot-check** by a person (M1). Values are parsed from official pages and excerpt-verified, but no
   human has checked them yet.
5. **Independence labels** for the expert sources used in annotated pairs.
6. **LLM access**, which is optional: for the LLM judge, Baseline A and LLM requirement extraction. Use notebook 07
   on Colab or Kaggle (needs an `HF_TOKEN` with Llama access), or an API with `ALLOW_PAID_API=true` (see API_SETUP.md).
7. A **Semantic Scholar key** (free) for more expert evidence. Without one, S2 returns 429 errors.

## Exact commands to resume

```bash
source .venv/bin/activate
# The local .env sets DEMO_MODE; `--mode research` selects the real data explicitly.
python -m modellens.cli --mode research verify-catalog
# after the claim review is saved in data/processed/claims_review.csv:
python -m modellens.cli --mode research import-claim-review
python -m modellens.cli --mode research prepare-dataset                 # accepted claims only; IDs are stable
python -m modellens.cli --mode research export-annotations --n 200 --force   # only while no one has started annotating
# everyone annotates -> data/annotated/completed_csv/<A#>.csv, then:
python -m modellens.cli --mode research import-annotations
python -m modellens.cli --mode research build-indexes
python -m modellens.cli --mode research run-alignment --methods embedding nli
python -m modellens.cli --mode research make-scenarios                  # gold sheets -> import-scenario-gold
python -m modellens.cli --mode research evaluate --experiment all
# optional top-up (cached, resumable):
python -m modellens.cli --mode research collect --source expert
python -m modellens.cli --mode research collect --source public
```

The current assignments come from the **unreviewed** shortlist. If the claim review rejects claims, those
pairs disappear from the dataset. Either finish the review first and re-export with `--force` (recommended),
or annotate now and accept that some sheets will be dropped.

## Suggested improvements, in priority order

1. Human claim review, annotation and scenario gold (the blockers above).
1a. Validate the topic gate against the human relevance labels, and report the ablation with and without it.
2. Configure an LLM judge, then run the 3× repeat protocol on dev.
3. Numeric-tolerance handling for NLI, such as a claim/evidence number-comparison feature. Develop it on dev only.
4. A cross-encoder reranker ablation for Experiment 1.
5. Weak labels for fine-tuning, for example from LLM-judge agreement on the non-annotated pool, tagged `weak_label`.
6. Validate the source-quality score against annotators' 1–5 ratings.
7. Model-held-out evaluation, once there are enough releases.
8. App screenshots in the README; caching recommendation results in the API.
