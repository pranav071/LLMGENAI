# Evaluation protocol

All experiments are configuration-driven (`config/evaluation.yaml`), write a run manifest (experiment ID,
timestamp, git commit, dataset version/hash, split, checkpoints, prompt versions, seed, hyper-parameters,
ranking weights, hardware, run time, sample counts) and save into `results/<experiment>/<mode>_<timestamp>/`
(never overwritten). Commands **exit with code 3 and print `NOT EVALUATED`** when gold data is missing.

**Integrity rules.** Test labels are never used to choose models, prompts, thresholds or ranking weights.
Calibration uses dev only (`assert_no_test`). Choose the configuration on dev, freeze it (commit), then run
test once. Report every run you rely on, including those where the proposed method loses.

## Experiment 1 — Retrieval (`evaluate --experiment retrieval`)

* Queries: claims with adjudicated pairs (subset `test`, plus `all` for reference).
* Relevance: pooled human judgements (pairs generated from BM25 + dense + hybrid pools); relevant =
  relevance ≥ 1 (configurable). **Unjudged passages are excluded** from P@k/R@k denominators
  (`unjudged_policy: exclude`); Recall@k is recall relative to the judged pool.
* Metrics: P@1/3/5, R@5/10, MRR, nDCG@5 (graded gains 0/1/2), latency; per source type and category;
  95% bootstrap CIs over queries (1,000 resamples, seeded).
* Outputs: `per_query.jsonl`, `metrics.json/csv`, `failure_cases.json`, `retrieval_comparison.png`.

## Experiment 2 — Alignment (`evaluate --experiment alignment`)

* Data: adjudicated gold; calibration on dev, evaluation on test.
* Methods: embedding similarity, DeBERTa NLI, LLM judge (if configured), fine-tuned DeBERTa (if trained on a
  legitimate disjoint training set).
* Categorical: accuracy, macro P/R/F1, weighted F1, per-class P/R, confusion matrix; bootstrap CIs.
* Graded: MAE, RMSE, Spearman, Pearson — only on pairs where gold and prediction both have a graded score;
  coverage is reported.
* Error analysis tags: negation, numerical mismatch, different benchmark, version mismatch, hardware
  conditions, ambiguous claim, mixed evidence, insufficient context, public anecdote, high-similarity contradiction.
* LLM judge: temperature 0; record judge model + prompt version; `repeats: 3` for nondeterministic judges.

## Experiment 3 — Recommendation (`evaluate --experiment recommendation`, `--experiment ablations`)

1. `python -m modellens.cli make-scenarios` → 60 scenarios (20 coding, 20 research, 20 agent development)
   varying budget, priorities, privacy, workload, local deployment, tools.
2. **Gold before outputs.** At least two annotators per scenario fill `acceptable_models` (`;`-separated model
   IDs, multiple allowed, empty if none should be recommended) and `preferred_model` using only the frozen
   catalog and source materials, *before* seeing any system output. Save
   `data/evaluation/gold_sheets/<ANNOTATOR>.csv`, then `import-scenario-gold`.
3. Systems: Baseline A (direct LLM; only if an LLM is configured), Baseline B (capability-only), full system;
   optional ablations. Same scenarios, same catalog.
4. Automatic metrics: top-1 agreement with the preferred model, top-3 inclusion of an acceptable model,
   constraint-violation rate (audited against *reference* requirements = rule-based extraction + gold
   `mandatory_overrides`, independent of the system), unverified-constraint rate, citation validity, latency.
   Paired comparisons: exact McNemar on top-1 / top-3; bootstrap CIs.
5. Human-rated metrics: each run writes a blinded `human_rating_sheet.csv` (system identity hidden behind
   CRC32 IDs; key in `human_rating_key.json`). Raters score faithfulness, citation correctness, preservation of
   qualifications and disagreements, and usefulness (1–5). Save as `data/evaluation/recommendation_ratings.csv`.
   Until then the dashboard shows "Not evaluated". Do not use the system's own synthesis LLM as the only judge.

## Reporting checklist

- [ ] class distributions and counts per split
- [ ] inter-annotator agreement (κ per pair, α across team, graded agreement)
- [ ] CIs for every headline metric; paired tests for system comparisons
- [ ] the dev configuration that was frozen before test
- [ ] negative and null results
- [ ] limitations (docs/limitations.md)
