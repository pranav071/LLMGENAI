# Next steps for the four-person team

_Written 2026-12-04. Current counts are in **PROJECT_STATUS.md**; the problems fixed so far are in **IMPLEMENTATION_AUDIT.md**._

The software is complete and the real data is collected: 35 releases, 180 shortlisted claims, 2,988 evidence
passages and 1,371 candidate pairs, with annotation sheets already exported. What remains is the research itself,
which needs **people**. Do the steps in
order: each one feeds the next. "M1–M4" are the roles in `docs/team_workflow.md`. Annotation and scenario
gold are shared by all four members (A1–A4).

## 0. Everyone, day 1 (about 30 min)

```bash
git clone <repo> && cd modellens-ai
bash scripts/setup.sh            # or: python3.11 -m venv .venv && .venv/bin/pip install -e ".[ml,dev]"
source .venv/bin/activate
cp .env.example .env             # leave every key blank for now
make demo && make test           # synthetic demo + fast tests must pass
streamlit run app/streamlit_app.py
```

The collected research data (`data/processed/`, `data/annotated/`) is **not in git**, because it contains
third-party text. M1 runs `make research-bundle` and shares `modellens_research_data.zip` privately, for
example in a team Drive folder. Everyone unzips it at the repository root.

## 1. Catalog spot-check (M1, about 2 h): gates everything else

The catalog has 35 releases. It was parsed from official pages, and every value carries a verbatim excerpt.

1. Run `python -m modellens.cli --mode research verify-catalog`. It must report `"ok": true`.
2. Open the Streamlit **Model Comparison** page in research mode and expand **Provenance**. For at least 10
   models, compare price, context window and status against the live official page.
3. Check these on purpose:
   * Claude Haiku 5.5 is listed "From $0.10": a starting price.
   * Google's Gemini 3.x/4 prices are the ≤200k-token tier.
   * The Gemma entries represent their whole family.
   * Gemini 1.5 Pro and Flash have no surviving official spec page.
4. Correct a record only through the seed: add a `manual:` entry with a verbatim quote. Then run
   `collect --source catalog`. A record you verify by hand gets `verification_method: human` and is never
   overwritten.

## 2. Claim review (M1 leads; all four split it, about 3 h each)

File: `data/processed/claims_review.csv`. It holds 180 shortlisted claims, balanced across models.
`claims_review_backlog.csv` holds the rest.

* **decision:** `accept`, `edit` or `reject`.
* **edit** when a sentence has two claims (split one into `edited_claim_text`; pull the other from the
  backlog), when a qualification is missing, or when the category is wrong.
* **reject** when the claim:
  * cannot be checked;
  * is a pure feature announcement;
  * is about a different model;
  * repeats another claim.
* Fill in `reviewer` (A1–A4). Target: **about 150 accepted or edited**. If fewer than 150 survive, pull from the backlog.

```bash
python -m modellens.cli --mode research import-claim-review
python -m modellens.cli --mode research prepare-dataset   # pairs for accepted claims only (IDs stay stable)
python -m modellens.cli --mode research export-annotations --n 200 --force   # re-sample from reviewed claims
python -m modellens.cli --mode research build-indexes && python -m modellens.cli --mode research run-alignment --methods embedding nli
```

**Finish the claim review before anyone starts annotating.** The sheets in `data/annotated/assignments/` were
built from the *unreviewed* shortlist so the team could see the format. `--force` is safe until the first
completed sheet exists.

## 3. Evidence top-up (M1 + M2, half a day, can run during claim review)

```bash
# Already collected: Crossref and arXiv (all 168 queries each; arXiv worked at a 6 s delay on 2026-12-04).
# Re-running only fetches requests that are not cached.
python -m modellens.cli --mode research collect --source expert
python -m modellens.cli --mode research collect --source public
```

* Get a free `SEMANTIC_SCHOLAR_API_KEY` and a read-only `GITHUB_TOKEN` (see API_SETUP.md). They remove most
  429 errors.
* **Independent benchmark reports** (SWE-bench, LMArena, Artificial Analysis, papers' result tables). First
  check each site's terms. Then save the relevant page text as `.txt` in `data/raw/manual/expert/`, with a
  `<file>.meta.json` sidecar holding `url`, `title`, `author_or_org`, `publication_date` and `independence`.
  Run `collect --source manual`.
* **Independence:** sources default to `unknown`. M1 sets `independence` for the expert sources used in the
  annotated pairs.
* Rebuild: `prepare-dataset`. There are currently **1,371 pairs** (target 600–800). After the claim review, expect
  about 1,100. The volume is fine; the gap is **expert coverage of the newest releases** (none yet for GPT-6 Luna,
  Claude Haiku 5.5, Gemini 3.8 Flash and Gemini 4 Carbon), so manual benchmark imports matter most.

## 4. Annotation (everyone, about 6 h each over 1 week)

Sheets are already in `data/annotated/assignments/A1.csv` … `A4.csv`: 200 pairs, 2 annotators each, about 100
rows per person. They are regenerated in step 2 after the claim review.

* Your sheet is `data/annotated/assignments/<A#>.csv`, or use the Streamlit **Human Annotation** page.
  Predictions are hidden.
* Read `docs/annotation_guidelines.md` first. Annotate 10 practice pairs together, then work independently.
* **Do not discuss pairs until both annotations are in.**
* Save as `data/annotated/completed_csv/<A#>.csv`. Then M3 runs:

```bash
python -m modellens.cli --mode research import-annotations    # agreement (κ, α, graded), adjudication sheet, gold, splits
# adjudicate disagreements in data/annotated/adjudication.csv (two people who were not the original pair), then re-run import
```

The export refuses to overwrite assignments once annotation has started (`--force` overrides it, but only by team decision).

## 5. Scenario gold for Experiment 3 (everyone, before anyone sees system outputs)

```bash
python -m modellens.cli --mode research make-scenarios     # 60 scenarios + data/evaluation/scenario_gold_sheet.csv
```

* Two annotators per scenario. Using **only** the frozen catalog and the source pages, mark the acceptable
  models and the preferred one. Save copies to `data/evaluation/gold_sheets/<A#>.csv`.
* Run `python -m modellens.cli --mode research import-scenario-gold data/evaluation/gold_sheets/*.csv`.

## 6. Models and experiments (M2, M3, M4)

```bash
python -m modellens.cli --mode research build-indexes
python -m modellens.cli --mode research run-alignment --methods embedding nli     # CPU / MPS is fine
# LLM judge + Baseline A + LLM requirement extraction: notebooks/07_gpu_llm_inference.ipynb on Colab or Kaggle (T4),
# or an API (API_SETUP.md; ALLOW_PAID_API=true, small MAX_API_BUDGET_USD). Tune prompts on DEV ONLY.
python -m modellens.cli --mode research evaluate --experiment retrieval        # M2: needs pooled relevance (from annotation)
python -m modellens.cli --mode research evaluate --experiment alignment        # M3
python -m modellens.cli --mode research evaluate --experiment recommendation   # M4
python -m modellens.cli --mode research evaluate --experiment ablations
```

**Freeze rule:** commit the configuration and record its commit hash *before* the first test-set evaluation.
Never change prompts, thresholds or weights after seeing test numbers. If you must, report it as a new,
post-hoc run.

## 7. Write-up (everyone)

Fill `docs/report_template.md` with run IDs from `results/*/research_*`. Report negative results. For
example, on the synthetic fixture the full system did **not** beat the capability-only baseline on top-1.
Check whether that also holds on real data.

## Who does what this week

| Member | This week | Blocking for |
|---|---|---|
| M1 | catalog spot-check, claim review lead, evidence top-up, independence labels, `research-bundle` | everyone |
| M2 | evidence top-up (manual benchmark imports), indexes, retrieval relevance pool review | Exp 1 |
| M3 | annotation logistics and agreement, NLI and embedding runs, GPU notebook 07 (judge) | Exp 2, RQ1 |
| M4 | scenario gold logistics, Baseline A via notebook 07 or API, app checks in research mode | Exp 3 |
