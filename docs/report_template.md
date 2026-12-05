# ModelLens AI — Experimental report (TEMPLATE)

> Fill only with results from runs in `results/` produced in **research** mode. Cite the run ID for every
> number. Leave a placeholder as `[NOT EVALUATED]` rather than estimating it.

## 1. Data
* Catalog: [N] releases ([n] verified) · cutoff [date]
* Claims: [N] ([per provider]) · Evidence: [N expert] / [N public] · Pairs: [N]
* Annotation: [N] pairs × 2 · κ: [..] · α (nominal): [..] · graded Spearman: [..]
* Splits (by claim group): dev [n] / test [n] · dropped for evidence overlap [n] · labels per split [table]
* Frozen configuration commit: [hash]

## 2. Experiment 1 — Retrieval (run [ID])
| Method | P@1 | P@5 | R@5 (pool) | MRR | nDCG@5 | ms/query |
|---|---|---|---|---|---|---|
| BM25 | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Dense | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Hybrid | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

## 3. Experiment 2 — Alignment (run [ID])
| Method | Acc | Macro-F1 [95% CI] | F1 support | F1 contra | F1 insuff | MAE (coverage) | Spearman |
|---|---|---|---|---|---|---|---|
| Embedding | [ ] | [ ] | [ ] | n/a by design | [ ] | [ ] | [ ] |
| NLI | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| LLM judge ([model], prompt v[ ]) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
Error analysis: [tag counts + 3 qualitative examples]

## 4. RQ1 — Three-way alignment
[CE / CP / EP by provider and category; coverage; largest disagreements; missing evidence]

## 5. Experiment 3 — Recommendation (run [ID])
| System | Top-1 | Top-3 | Violation rate | Citation validity | Faithfulness (human) | Usefulness (human) |
|---|---|---|---|---|---|---|
| A: direct LLM | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| B: capability-only | [ ] | [ ] | [ ] | n/a | [ ] | [ ] |
| Full | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
Paired tests: [McNemar p-values] · Ablations: [table]

## 6. Discussion, limitations, negative results
[ ]
