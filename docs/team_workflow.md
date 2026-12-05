# Team workflow (4 members)

## Responsibilities

| Member | Area | Main modules | Deliverables |
|---|---|---|---|
| **M1 — Data engineering** | catalog, provider claims, expert + public collection, cleaning, dataset docs | `collection/`, `preprocessing/{cleaning,filters,dedup,chunking,evidence_builder,claim_extraction}.py`, `data/raw/catalog/model_catalog_seed.yaml` | verified catalog (27→35 models), ~150 reviewed claims, evidence corpus, dataset card |
| **M2 — Retrieval** | BM25, dense + FAISS, hybrid, retrieval evaluation, relevance pools | `retrieval/`, `preprocessing/pairs.py`, `evaluation/retrieval_eval.py` | indexes, candidate pairs, Experiment 1 |
| **M3 — NLP research** | embedding baseline, LLM judge, NLI, optional fine-tuning, alignment eval, three-way analysis, error analysis | `alignment/`, `aggregation/`, `evaluation/alignment_eval.py`, notebooks 03–04 | Experiment 2, RQ1 analysis |
| **M4 — Recommendation & app** | requirements, constraints, ranking, synthesis, API, frontend, end-to-end eval | `recommender/`, `providers/`, `api/`, `app/`, `evaluation/{recommendation_eval,scenarios}.py` | Experiment 3, demo app |

Everyone: annotation (≈100 pairs each → 200 pairs × 2), scenario gold, review, the write-up.

## Shared data contracts

`src/modellens/schemas.py` is the contract. Changing a field requires a PR reviewed by the member who owns each
consumer. Add fields with defaults; never repurpose an existing field. Every artifact is JSONL of one schema:

| Producer → consumer | File | Schema |
|---|---|---|
| M1 → all | `catalog.jsonl` | `ModelRecord` |
| M1 → M2/M3 | `claims.jsonl`, `evidence.jsonl` | `Claim`, `Evidence` |
| M2 → M3/annotation | `pairs.jsonl` | `ClaimEvidencePair` |
| annotation → M2/M3 | `gold_pairs.jsonl` | `ClaimEvidencePair` (gold fields + `split`) |
| M3 → M4 | `alignment_<method>.jsonl`, `aggregated_alignment.jsonl` | `AlignmentPrediction`, `AggregatedAlignment` |
| M4 → app/API | `Recommendation` objects | `Recommendation` |

## Module interfaces (replace freely behind these)

* Retriever: `search(query, k, source_type=None, model_ids=None) -> list[RetrievalResult]` (`retrieval/base.py`).
* Aligner: `predict(pairs) -> list[AlignmentPrediction]` (`alignment/runner.build_method`).
* LLM: `LLMClient.generate(prompt, system, max_tokens, temperature, sample_index)` (`providers/base.py`).
* Recommender: `Recommender(cfg, store, system).recommend(query, overrides, user_weights, top_k)`.

## Git workflow

* `main` is protected; CI (ruff + fast tests) must pass.
* Branches: `m1/<topic>`, `m2/<topic>`, `m3/<topic>`, `m4/<topic>`; small PRs; one reviewer from another area.
* Never commit `.env`, `data/processed/*` (except `catalog.jsonl`), `data/raw/*`, `artifacts/`, or result
  folders you do not intend to publish (`git add -f` a chosen run deliberately).
* Commit the frozen configuration (and its hash in the report) **before** running any test-set evaluation.

## Integration checkpoints

1. **Week 1** — catalog verified; demo runs for everyone (`make demo && make test`).
2. **Week 2** — real evidence + claims; pairs built; annotation assignments exported.
3. **Week 3** — 200 pairs double-annotated + adjudicated; scenario gold done (before any system outputs are shared).
4. **Week 4** — dev-set choices frozen; Experiments 1–3 on test; ablations; dashboard shows real results.
5. **Week 5** — error analysis, write-up, demo.

## Running things independently

```bash
make test                                   # everyone, before every PR
python -m pytest tests/test_retrieval.py    # M2
python -m pytest tests/test_alignment_aggregation.py -m "slow or not slow"   # M3 (slow loads NLI)
python -m pytest tests/test_recommender.py tests/test_api_eval.py            # M4
python -m modellens.cli demo --rebuild      # full synthetic pipeline in ~1–2 min on CPU
```
