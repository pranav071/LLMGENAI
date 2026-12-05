# Implementation audit — ModelLens AI

_Audit date: 2026-12-03 to 04. Scope: the master prompt (§1–43), `LLM_Project_Proposal.pdf`, the previous
`PROJECT_STATUS.md`, and every module, page, endpoint, notebook, test and config file in the repository._

**Status legend**

| Mark | Meaning |
|---|---|
| ✅ | implemented and covered by tests |
| 🧪 | demonstrated on the synthetic demo fixture only |
| 🌐 | executed on real collected data |
| 👥 | validated by humans |
| ⚠️ | partial |
| ❌ | missing or blocked |

## 1. What the audit found, and what was fixed

### 1.1 Defects and methodological problems fixed during the audit

| # | Area | Finding | Fix |
|---|---|---|---|
| 1 | Data separation | `collect --source catalog` was allowed in **demo** mode. It would have written real models into the synthetic demo catalog (`data/demo/catalog.jsonl`). | Every collection source is now refused in demo mode. A test covers all four sources. |
| 2 | Catalog | The seed was out of date: 27 releases with **null** specifications. Its documentation URLs had moved: `docs.anthropic.com` → `platform.claude.com`, `platform.openai.com` → `developers.openai.com`, `ai.google.dev` → `aistudio.google.com`. | The catalog was rebuilt as **35 real releases** (OpenAI 12, Anthropic 11, Google 12) from official pages. Every value carries the page URL and a **verbatim excerpt**, which `verify-catalog` re-checks (249 excerpts, 0 failures). Unknown values stay null. |
| 3 | Text extraction | `html_to_text` kept only `p/li/td` elements, so div- and span-built spec cards (OpenAI model pages) were lost. | It falls back to the full main region when block extraction captures less than half of it. Private-use icon glyphs and zero-width characters are now normalised. |
| 4 | Claim extraction | The rule-based extractor produced **1,879** candidates, most of them noise: navigation text, customer testimonials, footnotes. Pronoun-only sentences were mis-attributed; for example, "It costs $8 per million input tokens" on the Opus 5.5 page refers to a different model. | Attribution now requires an explicit mention of a model the document announces. Testimonials, page chrome, methodology notes and run-on text are rejected. The result is **430** candidates, plus a balanced, specificity-ranked review sheet of **180** (target about 150 accepted). |
| 5 | Mention matching | OpenAI pages write "GPT‑4o" and "o3‐mini" with Unicode hyphens (U+2011, U+2010), so mentions of GPT-4o and o3-mini were never detected. | Unicode hyphens and no-break spaces are normalised in a length-preserving way. API IDs and the short Anthropic names ("Opus 4.5") were added as surface forms. |
| 6 | Annotation integrity | Pair IDs (`P000001`, …) and claim IDs (`C0001`, …) were sequential. Re-running `prepare-dataset` or `extract-claims` would silently shift every ID and **misalign existing annotations and review decisions**. | Both IDs are now stable content hashes. Re-exporting the review sheet carries existing decisions over by claim ID. |
| 7 | Concurrency | Two collectors running at once could overwrite each other's merge into `sources.jsonl`. | The merge now takes an exclusive file lock. |
| 8 | LLM providers | No Gemini backend. | Added `providers/gemini_client.py` (REST `generateContent`; the key goes in a header, never the URL). |
| 9 | API safety | `api_limits.max_concurrency` was configured but never used, and there was no requests-per-minute limit. | `RateLimiter` enforces a per-backend semaphore plus a rolling 60 s RPM window. It is used by the OpenAI-compatible, Anthropic and Gemini clients. |
| 10 | API safety | The OpenAI-compatible client retried **every** error, including 400, 401 and 403. A bad request could be re-sent and re-billed. | Shared `post_json` retries only 408/409/425/429/5xx and network errors, and honours `Retry-After`. Any other 4xx fails at once. |
| 11 | API budget | `BudgetGuard` tracked spend per process only, so restarting a script reset the budget. | A persistent JSONL **spend ledger** caps cumulative spend across runs at `MAX_API_BUDGET_USD`. Prices fall back to the verified official list prices in the research catalog. |
| 12 | Proposal gap | The proposal asks for separate **"Expert Opinions"** and **"Public Perceptions"** summaries. `prompts/evidence_summary.txt` existed but nothing used it. | Added `recommender/summaries.py`. It builds an extractive summary by default, or an optional LLM summary with validated citations that falls back when ungrounded. The summaries appear in the API response, the template narrative and the Advisor page. |
| 13 | Public evidence | The proposal names Hugging Face as a public source, but no Hugging Face collector existed. | Added a Hugging Face Hub discussions collector. It uses the public API (robots.txt allows it), skips PRs, reports and hidden posts, and stores no usernames. |
| 14 | Source terms | arXiv: `export.arxiv.org/robots.txt` disallows crawlers, but the API Terms of Use permit programmatic metadata access, and that exception was undocumented. | The exception is now documented in `config/sources.yaml`: API only, one connection, at least 3 s between requests. A circuit breaker stops calling a service after 3 consecutive failures (429s). |
| 15 | Provider collector | There were no publication dates, no redirect or domain check, and catalog announcement URLs were not used. | The collector now uses every catalog `announcement_urls` entry and takes dates from page metadata only (never guessed). It skips redirects off official domains and pages too short to be real content (JS shells). |
| 16 | Workflow | Annotation could not be prepared until claim review was complete. | `prepare-dataset --include-pending` builds pairs from the **unreviewed** shortlist. The manifest records `claims_reviewed: false`. After review, re-running keeps annotations aligned because the IDs are stable. |
| 17 | Compute | The heavy Llama 3.1 8B inference and DeBERTa fine-tuning had no Colab/Kaggle path. | Added `notebooks/07_gpu_llm_inference.ipynb` and `08_gpu_deberta_finetuning.ipynb`. They read the HF token from notebook secrets for the process only (no global login), use 4-bit loading, and bundle cached outputs for the CPU pipeline. |
| 18 | Documentation | There was no API setup guide, and `.env.example` lacked the Gemini and rate-limit settings. | Added `API_SETUP.md` and rewrote `.env.example`. |
| 19 | Frontend | The comparison page showed no provenance and logged Arrow type warnings. Nothing tested the pages automatically. | Added a provenance table (URL plus excerpt per value) and fixed the type warning. `tests/test_streamlit_pages.py` renders all 8 pages headlessly and submits an Advisor query. |
| 20 | Expert evidence | Crossref keyword search returns many papers that never name a catalog model: 2,278 of the expert chunks. They were entering the pair pool as "evidence". | Expert chunks that name no catalog model are dropped (`preprocessing.require_model_mention_expert`), with the count in the dataset manifest. HF discussions posted on a model's own repository keep that model attribution. |
| 21 | Alignment | On real data, DeBERTa NLI labels passages that only *mention* a model ("this work was carried out with the assistance of Claude Opus 5.5") as **contradicting** unrelated capability claims. Missing evidence was turning into contradiction. | Added an aggregation-level **topic gate**. A support or contradiction counts only if the passage addresses the claim's capability category or names its benchmark; otherwise it becomes `insufficient`. Raw predictions on disk are unchanged, and Experiment 2 evaluates them ungated. It can be switched off for ablation (`aggregation.topic_gate`). On the real pairs it re-labelled 45 of 98 contradictions and 11 of 40 supports. |
| 22 | Recommender | The per-candidate summaries de-duplicated passages by "first pair seen". When a passage was paired with several claims, an `insufficient` pairing could hide the `contradiction` shown in the evidence list, so the counts disagreed with the lists. | The summary keeps each passage's most decisive pairing. The integrity test now checks summary counts against the lists across all 60 scenarios. |
| 23 | Retrieval (macOS) | With the real index (2,988 vectors), a threaded FAISS search after torch initialises OpenMP aborted the process (`OMP Error #15`). The demo fixture was too small to trigger it. | Dense scoring is an exact NumPy inner product over the persisted FAISS vectors. It gives identical results to `IndexFlatIP`, since every candidate is scored anyway. |
| 24 | Git hygiene | Full official page text plus raw HTML (`data/raw/catalog/official_pages/`) and annotation sheets containing evidence text were not git-ignored. | Both are ignored. `make research-bundle` ships them privately; the catalog keeps only short verbatim excerpts. |
| 25 | Tests | Pages were only tested in demo mode. | Research-mode renders of all 8 pages plus an Advisor submission. They skip when the research bundle is absent. |
| 26 | Data separation (**user-reported**) | With `DEMO_MODE=true` in `.env`, the Streamlit sidebar's **research** choice still loaded the synthetic fixture, because environment overrides were applied *after* the explicit `data_mode` argument. The CLI hid this with a post-hoc patch, and the tests set `MODELLENS_DATA_MODE`, so neither caught it. | The precedence is now explicit argument > `MODELLENS_DATA_MODE` > `DEMO_MODE` > YAML. `DataStore` raises `SyntheticDataInResearchMode` rather than serve synthetic records or the demo directory in research mode, and the app refuses to show data whose mode does not match the selection. Regression tests (`tests/test_data_mode.py`, plus Streamlit tests run under `DEMO_MODE=true`) fail without the fix: 7 of 27. |

### 1.2 Fixed earlier, in the V1 completion pass of the same session

* **Aggregation:** duplicate-cluster n_eff inflation (Kish n_eff is now computed over clusters).
* **Mention matching:** mention order could make the comparison target the subject.
* **Requirement extraction:** "cheap / inexpensive" was ignored whenever a budget was also given.
* **Scenario gold:** import was missing; it now rejects unknown IDs.
* **CLI:** a parser-variable clash broke `demo`.
* **Streamlit:** metric-key mismatches on the experiments page.
* **Comparison page:** used a non-existent `modalities` field.
* **Notebooks:** import errors.

## 2. Module-by-module status

| Module (master prompt §) | Status | Notes |
|---|---|---|
| A Model catalog (§10) | ✅🌐 | 35 real releases. 33 have values parsed from official pages; 2 (Gemini 1.5 Pro and Flash) have only identity fields because their pages no longer exist. Each value has a URL, access date and excerpt. Dated pricing snapshot. Lifecycle status comes from the providers' deprecation tables. Privacy terms are attached to the **API offering**, not the model. **Needs a human spot-check.** |
| B Provider claim collection (§11) | ✅🌐 | 34 official announcement pages fetched (robots-checked), plus manual ingestion. |
| C Atomic claim extraction (§12) | ✅🌐 ⚠️ | Rule-based extraction ran on real pages: 430 candidates and a 180-claim review sheet. The rules do **not** split compound sentences; the LLM path does, but it needs an LLM. **No claim is human-reviewed yet** 👥❌. |
| D Expert evidence (§13) | ✅🌐 | arXiv, Semantic Scholar and Crossref collectors, plus manual benchmark-report import. Real runs: 1,323 expert sources (Crossref 741, arXiv 563, S2 19); arXiv succeeded at a 6 s delay after earlier 429s; S2 needs a key. Independence is `unknown` unless an affiliation proves otherwise. |
| E Public evidence (§14) | ✅🌐 | GitHub issues and HF discussions (keyless), Reddit (official OAuth only, needs keys), CSV/JSONL import. No usernames are stored. |
| F Dataset construction (§15) | ✅🌐 | Evidence passages, stable-ID candidate pairs from pooled BM25/dense/hybrid retrieval, statistics, dataset card. Real build: 2,988 passages, **1,371 pairs** from the **unreviewed** 180-claim shortlist (flagged in the manifest). |
| G Human annotation (§16) | ✅ 👥❌ | Stratified sampling, 4-annotator assignments (2 per pair), sheets without predictions, import, κ/α/graded agreement, adjudication. **No human labels exist.** |
| H Splits and leakage (§17) | ✅🧪 | Claim-group splits, evidence-overlap policy, manifests, `assert_no_test`. |
| I Retrieval (§18) | ✅🧪🌐 | BM25, MiniLM+FAISS, RRF; optional cross-encoder (off). Indexes can be built on real data. |
| Exp 1 Retrieval eval (§19) | ✅🧪 | Real-data run needs pooled relevance judgments: `NOT EVALUATED`. |
| J Alignment (§20) | ✅🧪🌐 | The embedding baseline and DeBERTa NLI run on real pairs (model predictions, not labels). The LLM judge is implemented but has not been run (no LLM configured). Fine-tuning is implemented, off by default, with a GPU notebook. |
| Exp 2 Alignment eval (§21) | ✅🧪 | Needs human gold: `NOT EVALUATED` on real data. |
| K Three-way alignment (§22) | ✅🧪🌐 | Computed from NLI predictions on the 1,371 real pairs, with the topic gate. Not validated against humans. |
| L Requirement extraction (§23) | ✅🧪 | Rule-based fallback, plus an LLM path (hf_local, OpenAI-compatible, Anthropic, Gemini) with Pydantic validation. |
| M Candidate filtering (§24) | ✅🧪🌐 | Tri-state constraints work against the real catalog. Unknown is never a pass. |
| N Ranking (§25) | ✅🧪🌐 | Transparent breakdown and neutral prior for missing evidence. The weights are design choices. |
| O Grounded synthesis (§26) | ✅🧪 | Template plus LLM path, citation validation, injection guard, expert/public summaries. |
| Exp 3 Recommendation eval (§27) | ✅🧪 | 60 scenarios and Baselines A/B. Needs human scenario gold (`NOT EVALUATED`); Baseline A needs an LLM. |
| Source quality (§28) | ✅🧪 | Interpretable features with an ablation switch. Not validated. |
| Backend API (§29) | ✅🧪 | 16 endpoints, tested. |
| Frontend (§30) | ✅🧪 | 8 pages, headless-tested. Real-data mode works for the catalog, claims and evidence that exist. |
| Notebooks (§31) | ✅🧪 | 6 research notebooks executed in demo mode, plus 2 GPU notebooks (not executed here: no GPU). |
| Providers and config (§32) | ✅ | rule_based/template, hf_local, OpenAI-compatible, Anthropic, Gemini. Caching, rate limits, retries, persistent budget. |
| Hardware (§33) | ✅ | auto/CPU/CUDA/MPS, 4-bit option, GPU notebooks. |
| Tests (§34) | ✅ | See PROJECT_STATUS for the current count. |
| Reproducibility (§35) | ✅ | Run manifests, seeds, timestamped non-overwriting results. |
| Documentation (§36) | ✅ | README, API_SETUP, docs/*, NEXT_STEPS, this audit. |
| Team (§37) | ✅ | `docs/team_workflow.md`, NEXT_STEPS.md, annotation assignments A1–A4. |

## 3. Remaining methodological weaknesses (not fixable without people, data or compute)

1. **Claims are unreviewed.** Rule-based extraction cannot split compound claims or resolve coreference. Human review, or an LLM extraction pass followed by review, is required before any analysis.
2. **The catalog is machine-extracted.** The parsers are layout-specific and every excerpt verifies, but a person must spot-check the values, especially Haiku 5.5's "From $0.10" price and Google's tiered (≤200k-token) prices.
3. **Expert evidence is abstract-level.** arXiv and Semantic Scholar return abstracts, not full papers, so most benchmark details live elsewhere. Independent benchmark reports such as SWE-bench, LMArena and Artificial Analysis should be added by **manual import** after checking each site's terms.
4. **Public evidence is skewed.** GitHub issues are mostly bug reports, which skews public evidence negative and toward integration problems. HF discussions exist only for open-weight models. Reddit needs OAuth keys. Treat Claim–Public alignment as exploratory.
5. **Models in the research period postdate common checkpoints.** The NLI and embedding checkpoints predate many of these model names. That is fine for entailment, but retrieval may miss version-specific mentions. Report this.
6. **Ranking and source-quality weights are not validated.** They are design choices; report the ablations rather than tuning them on test.
7. **The LLM judge, Baseline A and LLM synthesis have not run.** They need an LLM: local Llama on a GPU, or a paid API with explicit authorisation.
