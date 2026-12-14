# ModelLens AI

**Task-aware, evidence-grounded AI model recommendation** — an NLP research project (Columbia MS AI, NLP course).
The application name is configurable (`config/default.yaml → app.name`).

Providers publish claims about coding, reasoning, latency, cost and so on. Leaderboards rank by benchmarks.
Neither tells *you* which model fits *your* task, budget and privacy constraints, or whether independent
experts and developers agree with the provider. ModelLens:

1. retrieves **official provider claims**, **independent expert evidence** and **public developer experience**,
2. estimates **claim–evidence alignment** with NLP (embedding baseline, DeBERTa NLI, LLM-as-a-judge),
3. aggregates a **three-way alignment** (Claim–Expert, Claim–Public, Expert–Public),
4. applies your **hard constraints** (pass / fail / *unknown* — unknown is never a pass),
5. **ranks** eligible models transparently and writes an **evidence-cited** recommendation with
   implementation strategy, alternatives, trade-offs and limitations.

It is not a wrapper that sends your query to an LLM. Retrieval, alignment, filtering, ranking and evaluation
are explicit, testable modules.

> **Current status (2026-12-03): Version 1 software is complete and tested. The research results are NOT yet
> obtained.** The full pipeline has been demonstrated only on a **synthetic fixture** (fictional models and
> evidence). Real data collection, human annotation and the real experiments remain to be done. See
> [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Research questions

* **RQ1** — How well do provider claims align with independent expert assessments and public perceptions?
* **RQ2** — How accurately do different NLP approaches estimate claim–evidence alignment?
* **RQ3** — Does incorporating external evidence improve the faithfulness, usefulness and constraint
  satisfaction of model recommendations?

Exploratory questions: hybrid vs single retrievers; NLI vs embedding similarity; expert + public vs either
alone; when experts and the public disagree; how evidence availability affects confidence.
→ [docs/methodology.md](docs/methodology.md)

## Architecture

```mermaid
flowchart LR
  subgraph A["Pipeline A · offline"]
    C[Catalog] --> CL[Atomic claims]
    P[Provider docs] --> CL
    E[Expert evidence] --> B[Clean · filter · dedup · chunk · quality]
    U[Public evidence] --> B
    B --> PR[Claim–evidence pairs]
    CL --> PR
    PR --> AN[Human annotation · splits]
    B --> IX[BM25 · Dense FAISS · Hybrid RRF]
    PR --> AL[Alignment: embedding · NLI · LLM judge] --> AG[Three-way aggregation]
    AN --> EV[Experiments 1–3]
  end
  subgraph B2["Pipeline B · online"]
    Q[Query] --> R[Requirements] --> K[Hard constraints] --> RK[Ranking] --> S[Grounded synthesis] --> V[Citation validation]
    T[Task-aware retrieval] --> RK
  end
  IX --> T
  AG --> RK
  V --> UI[FastAPI · Streamlit]
```

Details: [docs/architecture.md](docs/architecture.md).

## Live Evidence Advisor (Gemini · Artificial Analysis · Hugging Face)

The app's default page turns a plain-language request into a ranked, cited recommendation. It goes through five
stages:

1. **Google Gemini** extracts structured requirements.
2. Candidates come from the curated research catalog (plus research evidence when present), live
   **Artificial Analysis** benchmarks / speed / prices, and read-only **Hugging Face** model metadata.
3. The project's **existing transparent ranking** scores them.
4. Gemini explains the top three. Every number in that explanation must appear in the evidence, otherwise a
   deterministic explanation is shown instead.
5. Results include citation links, freshness badges, the scoring weights and the trade-offs.

Full design: **[docs/live_integration.md](docs/live_integration.md)**.

```bash
cd ~/ModelLens-AI
source .venv/bin/activate
pip install -r requirements.txt          # adds google-genai + huggingface_hub to an existing venv
# put GEMINI_API_KEY, ARTIFICIAL_ANALYSIS_API_KEY, HF_TOKEN in .env (see .env.example) — all optional
streamlit run app/streamlit_app.py
```

### Deploying to Streamlit Community Cloud

1. Push the repository to GitHub (`.env` and `.streamlit/secrets.toml` are git-ignored, so never force-add them).
2. On <https://share.streamlit.io> choose **Create app**, then select the repo and branch and set the main file path
   to `app/streamlit_app.py`.
3. Under **Advanced settings**, choose Python **3.11**. Then open **Secrets** and paste the three keys in TOML form
   (template: `.streamlit/secrets.toml.example`).
4. Deploy. Cloud installs the lightweight root `requirements.txt`, which has no torch. Retrieval falls back to BM25,
   and the advisor works from the committed catalog plus live evidence. Research evidence (`data/processed/*`
   except the catalog) is not in git, so the expert/public evidence factors show as *missing*, scored with the
   neutral prior and flagged.


Python 3.11 is recommended (3.10+ is supported). Everything runs on CPU; Apple MPS and CUDA are used automatically when present.

```bash
git clone <repo> modellens-ai && cd modellens-ai
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[ml,api,dev]"          # or: bash scripts/setup.sh  |  or: pip install -r requirements-ml.txt
cp .env.example .env                     # all keys optional
python -m modellens.cli validate-config
```

The extras are `ml` (torch, transformers, sentence-transformers, faiss-cpu), `api` (OpenAI/Anthropic SDKs, needed only
when you configure them) and `dev` (pytest, ruff, nbclient). `requirements.txt` is the lightweight app/Cloud set
(no torch); `requirements-ml.txt` adds the neural stack. For a CUDA setup, use `requirements-gpu.txt`. The first
neural run downloads `all-MiniLM-L6-v2` (~90 MB) and `DeBERTa-v3-base-mnli-fever-anli` (~740 MB).

### Environment (`.env`)

| Variable | Purpose |
|---|---|
| `DEMO_MODE` | `true` = synthetic fixture (`data/demo`), `false` = research data (`data/processed`) |
| `LLM_PROVIDER`, `LLM_MODEL` | set all LLM roles at once: `rule_based`, `hf_local`, `openai_compatible`, `anthropic`, `gemini` |
| `ALLOW_PAID_API`, `MAX_API_BUDGET_USD` | paid APIs are refused unless `ALLOW_PAID_API=true` **and** a price is known. The budget is **cumulative across runs** (persistent spend ledger). |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN` | optional; `HF_TOKEN` only for gated checkpoints (e.g. Llama 3.1). Step-by-step instructions are in **[API_SETUP.md](API_SETUP.md)**. |
| `GEMINI_API_KEY`, `ARTIFICIAL_ANALYSIS_API_KEY`, `HF_TOKEN` | Live Evidence Advisor (each optional; fallbacks described in [docs/live_integration.md](docs/live_integration.md)). Also read from Streamlit secrets. `GEMINI_MODEL` overrides the default `gemini-3.5-flash-lite`. |
| `SEMANTIC_SCHOLAR_API_KEY`, `GITHUB_TOKEN`, `REDDIT_CLIENT_ID/SECRET` | optional; higher rate limits / Reddit access |
| `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` | set this if a stale cached HF token makes public downloads fail with 401 |
| `DEVICE` | `auto` (cuda → mps → cpu), or force one |

Keys are read from the environment only. They are never logged (a redaction filter is installed), and the API reports only whether each one is configured.

## Quick start (synthetic demo, no keys, CPU)

```bash
python -m modellens.cli demo --rebuild        # build fixture → evidence → pairs → (synthetic) annotations → alignment → recommendation
streamlit run app/streamlit_app.py            # 8-page app
uvicorn api.main:app --reload                 # API; OpenAPI docs at http://127.0.0.1:8000/docs
python -m modellens.cli evaluate --experiment all   # smoke-test all experiments on the fixture
pytest -q                                     # full test suite (see PROJECT_STATUS.md for the latest count)
```

## Command reference

| Command | What it does |
|---|---|
| `python -m modellens.cli validate-config` | validate YAML + env, list configured roles and credentials (booleans) |
| `… demo [--rebuild] [--query Q]` | full synthetic pipeline + example recommendation |
| `… recommend "<query>" [--system full\|capability_only\|…]` | one recommendation in the current mode |
| `… --mode research collect --source catalog\|providers\|expert\|public\|manual [--limit N] [--dry-run] [--refresh]` | data collection (refused in demo mode). `catalog` parses the stored official pages; `--refresh` re-downloads them |
| `… --mode research verify-catalog` | re-check every catalog value's verbatim excerpt against the stored official page |
| `… --mode research extract-claims [--shortlist 180]` / `import-claim-review` | candidate claims, a balanced review sheet plus a backlog sheet, then import of human decisions |
| `… prepare-dataset [--include-pending]` | evidence building, dedup, quality, candidate pairs, statistics. `--include-pending` uses the unreviewed shortlist (flagged in the manifest) |
| `… export-annotations [--n 200]` / `import-annotations` | annotation sheets / agreement, adjudication, gold, splits |
| `… build-indexes` | BM25 + dense FAISS indexes (cached) |
| `… run-alignment [--methods embedding nli llm_judge]` | alignment predictions + three-way aggregation |
| `… evaluate --experiment retrieval\|alignment\|recommendation\|ablations\|all` | experiments; **exit 3 + "NOT EVALUATED" without gold** |
| `… make-scenarios` / `import-scenario-gold [files]` | 60 recommendation scenarios / human gold |
| `… finetune` | optional DeBERTa fine-tuning (disabled until legitimate training data exists) |
| `… stats` | dataset statistics |

Global options go before the subcommand: `--mode demo|research`, `--config extra.yaml`. The scripts in `scripts/`
and the `Makefile` (`make demo|test|app|api|collect|evaluate MODE=research`) wrap the same commands.

## Real-data workflow (research mode)

See **[NEXT_STEPS.md](NEXT_STEPS.md)** for the team plan. These commands are what has already been run, or what runs next:

```bash
export DEMO_MODE=false
# 1. Catalog from official pages (35 releases; each value has URL + verbatim excerpt)
python -m modellens.cli collect --source catalog && python -m modellens.cli verify-catalog
# 2. Official release announcements (every catalog announcement_url) → candidate claims
python -m modellens.cli collect --source providers
python -m modellens.cli extract-claims            # → data/processed/claims_review.csv (180) + claims_review_backlog.csv
#    HUMANS: accept / edit / reject in claims_review.csv, then
python -m modellens.cli import-claim-review
# 3. Evidence (keyless: arXiv API, Crossref, GitHub issues, HF discussions; keys raise limits / enable Reddit)
python -m modellens.cli collect --source expert
python -m modellens.cli collect --source public
python -m modellens.cli collect --source manual   # approved exports in data/raw/manual/{expert,public}/
python -m modellens.cli prepare-dataset           # add --include-pending before claim review is finished
# 4. Annotation (2 annotators per pair; docs/annotation_guidelines.md)
python -m modellens.cli export-annotations --n 200
python -m modellens.cli import-annotations        # after sheets are in data/annotated/completed_csv/
# 5. Models + experiments
python -m modellens.cli build-indexes
python -m modellens.cli run-alignment --methods embedding nli     # llm_judge: GPU notebook 07 or an API
python -m modellens.cli make-scenarios            # then human gold → import-scenario-gold
python -m modellens.cli evaluate --experiment all # prints NOT EVALUATED (exit 3) where gold is missing
```

Collectors respect robots.txt, use official APIs, rate-limit, retry with backoff, cache responses, and never bypass
authentication or paywalls. Usernames are not stored.

## How the components work

* **Retrieval** (`retrieval/`) — NumPy BM25 (k1 = 1.5, b = 0.75), dense `all-MiniLM-L6-v2` + FAISS inner product on
  normalised vectors (embedding cache), and hybrid RRF (`1/(k+rank)`, k = 60). All three share one result schema,
  metadata filters (source type, model IDs) and deterministic tie-breaking. Expert and public evidence are retrieved
  separately. An optional cross-encoder reranker is off by default.
* **Alignment** (`alignment/`) — the embedding baseline uses a dev-calibrated threshold; it never predicts contradiction.
  DeBERTa NLI takes premise = evidence and hypothesis = claim, with the label map read from the checkpoint and the
  graded score linear in P(entail) − P(contra), calibrated on dev. The LLM judge returns strict JSON, which is
  validated, retried, cached and majority-voted over repeats. Fine-tuning has a joint classification and masked
  regression head.
* **Aggregation** (`aggregation/`) — per-passage weights combine rank, quality, version and qualification factors,
  and each duplicate cluster carries one weight. The output includes signed score, counts, Kish effective n,
  coverage, diversity, disagreement and confidence. Missing evidence stays missing.
* **Recommendation** (`recommender/`) — requirements (LLM or rules), then tri-state constraints, a cost calculator,
  weighted ranking with a per-factor breakdown, implementation strategies, and synthesis (LLM or template) followed
  by citation validation and a prompt-injection guard.

## API

`GET /health · /models · /models/{id} · /claims · /claims/{id} · /evidence · /evidence/{id} · /alignment/{claim_id}
· /experiments · /experiments/{id} · /dataset/statistics` and `POST /requirements/extract · /retrieve ·
/alignment/predict · /recommend · /compare`. Schemas are Pydantic, the OpenAPI docs are at `/docs`, models load
lazily, and the research modules can be imported without the server.

## Frontend

The Streamlit app has nine pages: **Live Evidence Advisor** (default; see above), Overview, AI Model Advisor, Model Comparison, Evidence Explorer, Three-Way Alignment,
Research Experiments, Human Annotation and Dataset Explorer. Demo mode shows a persistent "synthetic" banner. The
experiments page shows only saved runs and displays **Not evaluated** otherwise. The annotation form never shows
predictions. (Screenshots have not been captured yet.)

## Notebooks

`notebooks/01–06` cover dataset analysis, retrieval, alignment, three-way analysis, recommendation evaluation, and
ablations with error analysis. `07_gpu_llm_inference` runs Llama 3.1 8B (4-bit) for the LLM judge, requirement
extraction and Baseline A on a Colab or Kaggle T4. `08_gpu_deberta_finetuning` is the optional fine-tuning run. Both read
`HF_TOKEN` from notebook secrets (process only) and return a zip of cached outputs for the CPU pipeline. They import the package, read saved runs (set `RUN_EVAL = True` to re-run), and
include a Colab/Kaggle setup cell (`MODELLENS_REPO_URL`). Regenerate them with `python scripts/make_notebooks.py [--execute]`.

## Hardware

| Task | CPU | GPU benefit |
|---|---|---|
| Demo, BM25, ranking, API, app | ✓ (seconds) | none |
| MiniLM embeddings / FAISS | ✓ (corpus of thousands: minutes) | moderate |
| DeBERTa-v3-base NLI over ~750 pairs | ✓ (minutes; MPS faster) | T4 recommended for repeats |
| LLM judge / extraction with Llama 3.1 8B local | impractical | T4 with 4-bit (`requirements-gpu.txt`) or an API |
| Fine-tuning DeBERTa | slow | T4 / Colab / Kaggle |

## Repository layout

```text
config/       default, models, sources, ranking, evaluation YAML
prompts/      versioned prompt templates (untrusted-data guarded)
src/modellens schemas · config · collection · preprocessing · retrieval · alignment · aggregation · recommender
              annotation · evaluation · providers · storage · utils · workflows · cli
api/          FastAPI app + routes          app/   Streamlit app, pages, components
notebooks/    01–06 research notebooks      scripts/  setup + CLI wrappers + notebook generator
data/         demo (synthetic) · raw · processed · annotated · evaluation · manifests
artifacts/    indexes · predictions · checkpoints (per mode, git-ignored)
results/      timestamped experiment runs with manifests
docs/         architecture · methodology · annotation guidelines · dataset card · evaluation protocol
              source quality · team workflow · limitations · report template
tests/        77 tests (2 marked slow: real MiniLM / DeBERTa checkpoints)
```

## Team collaboration

There are four roles: data engineering, retrieval, NLP research, and recommendation & app. Branching, data
contracts, interfaces and checkpoints are in [docs/team_workflow.md](docs/team_workflow.md).

## Known limitations

See [docs/limitations.md](docs/limitations.md). The most important points:

* alignment is agreement, not truth;
* demo numbers are synthetic;
* the real catalog is unverified;
* the ranking and source-quality weights are unvalidated design choices;
* the LLM paths have not yet been run against a real LLM.

## License

MIT (code). Collected third-party text keeps its original licence; see [docs/dataset_card.md](docs/dataset_card.md).
