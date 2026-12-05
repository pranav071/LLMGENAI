# Implementation checklist

Legend: ✅ implemented + tested · 🧪 demonstrated on the synthetic fixture · 🌐 executed with real data ·
👥 human-validated · ⏳ not yet done / not evaluated

## Phase 1 — skeleton
- ✅ Repository structure, pyproject, requirements, .env.example, Makefile, CI workflow
- ✅ Shared Pydantic schemas, YAML + env configuration, data modes
- ✅🧪 Synthetic demo fixture (8 fictional models, 22 claims, 47 external sources incl. duplicates, spam, injection, wrong-version)
- ✅ Catalog loading · BM25 · rule-based requirement extraction · hard constraints · deterministic ranking · template synthesis
- ✅🧪 End-to-end vertical slice (CLI `demo`, API `/recommend`, Streamlit Advisor)

## Phase 2 — data pipeline
- ✅ Polite HTTP client (robots.txt, rate limits, retries, cache, no auth bypass)
- ✅🌐 Catalog of 35 real releases built from official pages, with verbatim-excerpt provenance (`verify-catalog`: 249/249) · ⏳👥 human spot-check
- ✅🌐 Provider collector + manual ingestion: 34 official announcements collected
- ✅🌐 Claim extraction + validation + review CSV: 430 candidates, 180 shortlisted · ⏳👥 claim review
- ✅🌐 Expert collectors (arXiv, Semantic Scholar, Crossref): 1,323 sources (Crossref 741, arXiv 563, S2 19); resumable cache + circuit breaker
- ✅🌐 Public collectors (GitHub, HF discussions, Reddit official API, CSV/JSONL import): 1,601 sources; Reddit is off (needs a key)
- ✅🧪🌐 Cleaning, filters (incl. expert no-model-mention), near-dup clustering, chunking, version-aware mentions, categories, source quality: 2,988 real passages
- ✅🧪🌐 Candidate pairs (pooled retrieval, per source type, stable IDs), provenance tags, dataset statistics: 1,371 real pairs
- ✅🧪🌐 Annotation: stratified sampling, assignments for 4 annotators (real sheets exported: 200 pairs × 2), sheets without predictions, import, agreement (κ, α, graded), adjudication, gold, progress · ⏳👥 no human annotations

## Phase 3 — NLP modules
- ✅🧪🌐 Dense retrieval (MiniLM + FAISS, embedding cache, persisted index) · hybrid RRF · optional reranker (off): real indexes built
- ✅🧪🌐 Embedding-similarity alignment (dev-calibrated) · DeBERTa NLI (checkpoint label map, batching, device selection): run on all real pairs · topic gate in aggregation
- ✅ LLM judge (JSON validation, retries, cache, repeats + majority) · ⏳ never run against a real LLM
- ✅ Fine-tuning code (joint head, masked regression, class weights, early stopping) · ⏳ disabled; no training data
- ✅🧪 Three-way aggregation (CE, CP, EP + passage-level EP), duplicate-cluster weighting, missing ≠ contradiction

## Phase 4 — recommendation
- ✅ LLM requirement extraction with validation + fallback · ⏳ not run with a real LLM
- ✅🧪 Evidence-aware ranking, source-quality weighting, uncertainty handling (neutral prior + flags, unverified tier)
- ✅🧪 Grounded synthesis (template) · ✅ LLM synthesis path · ✅ citation validation · ✅ prompt-injection guard

## Phase 5 — evaluation
- ✅🧪 Experiment 1 (retrieval) · Experiment 2 (alignment) · Experiment 3 (recommendation) · ablations
- ✅ 60-scenario generator + gold sheet + gold import (with ID validation) · ⏳👥 no human scenario gold
- ✅ Bootstrap CIs, McNemar paired tests, blinded human-rating sheets · ⏳👥 no human ratings
- ✅ Run manifests, timestamped non-overwriting result folders, figures
- ✅ "NOT EVALUATED" (exit 3) when gold data is missing

## Phase 6 — application & integration
- ✅🧪 FastAPI: all 16 endpoints, lazy state, OpenAPI docs, tests
- ✅🧪 Streamlit: 8 pages, headless-tested (AppTest) incl. form submission and all annotation modes
- ✅🧪 Six notebooks generated from `scripts/make_notebooks.py`, all executed successfully in demo mode
- ✅ Documentation (README, 9 docs, report template)

## Phase 7 — verification
- ✅ `pip install -e .` · `validate-config` · `demo --rebuild` · `evaluate --experiment all` (demo)
- ✅ 77 tests pass (75 fast + 2 slow with real checkpoints); ruff clean
- ✅ API + Streamlit servers launched and probed
- ⏳ Real-data experiments, human annotation, human evaluation (see PROJECT_STATUS.md)
