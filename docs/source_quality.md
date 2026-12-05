# Source-quality assessment

Implemented in `src/modellens/preprocessing/source_quality.py`. Each evidence passage receives
interpretable features and a score in [0, 1]. **Credibility is computed without looking at whether the
passage agrees with the provider**: a credible source can contradict a claim, a weak source can agree with it
(tested in `tests/test_preprocessing.py::test_source_quality_independent_of_agreement`).

| Feature | How it is detected (V1 heuristics) | Weight |
|---|---|---|
| independent | `independence == independent` (provider / provider-funded → 0; unknown → half credit) | 0.25 |
| methodology described | "we evaluated / measured…", task counts, pass@k, protocol | 0.15 |
| reproducible | harness/code/logs available **and** methodology described | 0.15 |
| correct model version | passage mentions the claim's exact model ID | 0.15 |
| conditions specified | temperature, pass@k, quantisation, GPU/GB, region, prompt settings, token sizes | 0.10 |
| measurable observations | numbers with units (%, ms, s, tokens, points, "x of y") | 0.15 |
| not duplicated | passage is not a near-duplicate of another | 0.05 |

Expert sources start from a base of 0.15; public sources from 0. Unknown features count half.

**How it is used.** In aggregation, a passage's weight is multiplied by its quality score
(`aggregation.use_source_quality`). Ablation: `no_source_quality` in Experiment 3.

**Not validated.** These weights are an initial design choice. They are not fitted to labels, and they must not
be tuned on test data. To study them, correlate the scores with annotators' 1–5 source-quality ratings on dev,
and run the ablation.

Upvotes, stars and reactions are never quality features.
