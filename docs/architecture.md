# Architecture

ModelLens has two pipelines that share one package (`src/modellens`) and one set of data contracts
(`src/modellens/schemas.py`). Expensive work (collection, embedding, NLI) is done offline in Pipeline A and
cached; the online recommender (Pipeline B) reads those artifacts.

```mermaid
flowchart LR
  subgraph A["Pipeline A — offline evidence & research"]
    CAT[Model catalog<br/>collection/catalog.py] --> CL[Atomic claims<br/>preprocessing/claim_extraction.py]
    PROV[Provider docs<br/>collection/providers.py] --> CL
    EXP[Expert evidence<br/>collection/expert.py] --> EB
    PUB[Public evidence<br/>collection/public.py] --> EB
    EB[Clean · filter · dedup · chunk · quality<br/>preprocessing/evidence_builder.py] --> PAIRS
    CL --> PAIRS[Candidate pairs<br/>preprocessing/pairs.py]
    PAIRS --> ANN[Annotation<br/>annotation/*] --> GOLD[Gold + claim-level splits<br/>preprocessing/splitting.py]
    EB --> IDX[BM25 · dense FAISS · hybrid RRF<br/>retrieval/*]
    PAIRS --> AL[Alignment: embedding · NLI · LLM judge<br/>alignment/*] --> AGG[Three-way aggregation<br/>aggregation/three_way.py]
    GOLD --> EVAL[Experiments 1–3<br/>evaluation/*]
  end
  subgraph B["Pipeline B — online recommendation (recommender/pipeline.py)"]
    Q[User query] --> REQ[Requirement extraction<br/>LLM or rule-based] --> CON[Hard constraints<br/>pass / fail / unknown]
    CON --> RANK[Transparent weighted ranking]
    RET[Task-aware retrieval] --> RANK
    RANK --> SYN[Grounded synthesis<br/>LLM or template] --> CIT[Citation validation<br/>+ injection guard]
  end
  IDX --> RET
  AGG --> RANK
  CIT --> UI[FastAPI · Streamlit]
```

## Live Evidence Advisor

A third, online layer (`src/modellens/live/`) feeds the Pipeline B ranker:
- Gemini requirement extraction,
- live Artificial Analysis and Hugging Face evidence,
- a grounding-checked Gemini explanation.

It plugs into `Recommender.recommend(..., live=...)`. With `live=None` the research pipeline is unchanged.
See [live_integration.md](live_integration.md).

## Package layout

| Module | Responsibility | Owner (see team_workflow.md) |
|---|---|---|
| `schemas.py` | Pydantic data contracts for every artifact | all |
| `config.py` | YAML + env config, data-mode paths, credential status (booleans only) | all |
| `collection/` | polite HTTP (robots.txt, rate limits, cache), catalog seed, provider/expert/public collectors, manual import, claim review | M1 |
| `preprocessing/` | cleaning, filters, dedup, chunking, model-mention matching, source quality, claim extraction, pair building, splitting | M1 / M3 |
| `retrieval/` | BM25, dense (Sentence-Transformers + FAISS), hybrid RRF, optional cross-encoder reranker | M2 |
| `alignment/` | embedding baseline, DeBERTa NLI, LLM judge, optional fine-tuning, dev-only calibration | M3 |
| `aggregation/` | Claim–Expert, Claim–Public, Expert–Public aggregation | M3 |
| `recommender/` | requirements, cost, constraints, ranking, strategies, synthesis, citations, pipeline + baselines | M4 |
| `annotation/` | sampling/assignment, sheets (no predictions), agreement, adjudication, demo-only simulation | all |
| `evaluation/` | metrics, Experiments 1–3, scenarios | M2 / M3 / M4 |
| `providers/` | LLM abstraction: HF local, OpenAI-compatible, Anthropic, rule-based; caching and budget guard | M4 |
| `storage/` | `DataStore` (read-only view of a data root), SQLite KV cache | all |
| `workflows.py`, `cli.py` | orchestration and command line | all |
| `api/` | FastAPI (lazy state; `/docs` for OpenAPI) | M4 |
| `app/` | Streamlit (8 pages) | M4 |

## Data modes

* `demo` → `data/demo/` — a **synthetic** fixture (fictional "Demo Provider A/B/C" models, example.org URLs,
  `data_provenance = synthetic_fixture` everywhere). It exercises every code path and is never research evidence.
* `research` → `data/processed/`, `data/annotated/`, `data/evaluation/` — real collected data.

Select with `DEMO_MODE=true|false`, `MODELLENS_DATA_MODE`, or `--mode` on the CLI. Indexes and predictions
are kept per mode under `artifacts/{indexes,predictions}/<mode>/`; results under `results/<experiment>/<mode>_<timestamp>/`.

## Key design decisions

* **Tri-state constraints.** Each mandatory constraint is `pass`, `fail` or `unknown`. A model is *eligible*
  only if all pass; *unverified* models (some unknown, none failing) are listed separately and never ranked
  as if they passed.
* **Missing ≠ negative.** A view with no usable evidence is `missing`; the ranker uses a neutral prior (0.5)
  and flags it in the breakdown; it is never scored as contradiction or support.
* **Duplicates share weight.** Near-duplicate passages form one cluster that carries the weight of one
  passage; the effective sample size (Kish) is computed over clusters, so reposts cannot raise confidence.
* **Credibility ≠ agreement.** Source-quality features never look at whether a passage agrees with a claim.
* **No test leakage.** Calibration functions call `assert_no_test`; splits are by claim group, and dev pairs
  whose evidence also appears in test are dropped (`evidence_policy: drop_from_dev`).
* **Untrusted evidence.** Retrieved text is escaped and passages that look like prompt injections are
  withheld from LLM prompts; generated citations must match retrieved evidence IDs and URLs are rewritten
  from the evidence store.
* **No paid calls by default.** `BudgetGuard` refuses paid providers unless `ALLOW_PAID_API=true` *and*
  prices are configured; spending stops at `MAX_API_BUDGET_USD`.
