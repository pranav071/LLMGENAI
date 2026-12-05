# Dataset card — ModelLens claim–evidence dataset

> **Status (2026-12-04):** real data has been collected (2026-12-03/04) and processed into candidate pairs.
> **Not yet done:** human claim review, human annotation, and independence verification. Every count below
> is real collected data; none of it is human-validated. The synthetic demo fixture lives separately in
> `data/demo/`.

## Components

| File (research mode) | Content | Provenance tag |
|---|---|---|
| `data/processed/catalog.jsonl` | model releases + dated specifications | `manual_import` / `real_collected` |
| `data/processed/sources.jsonl` | source documents (text permitted for research analysis) | `real_collected` / `manual_import` |
| `data/processed/claims.jsonl` | reviewed atomic provider claims | — (`verification_status`) |
| `data/processed/evidence.jsonl` | cleaned, deduplicated, chunked evidence passages + quality features | as source |
| `data/processed/pairs.jsonl` | candidate claim–evidence pairs (natural sampling) | — |
| `data/annotated/completed/*.jsonl` | independent human annotations | `human_annotated` |
| `data/annotated/gold_pairs.jsonl` | adjudicated gold + split | `human_annotated` |
| `data/evaluation/scenarios.jsonl`, `scenario_gold.jsonl` | recommendation scenarios + human gold | generated / `human_annotated` |
| `data/raw/**` | raw collector outputs + HTTP cache (not committed) | — |
| `data/manifests/*.json` | collection logs, split manifests | — |

Synthetic fixture: `data/demo/**`, every record tagged `synthetic_fixture`. Weak labels (if introduced for
fine-tuning) must be tagged `weak_label` and never mixed into gold.

## Targets vs actual

| Item | Target | Actual (research, 2026-12-04) |
|---|---|---|
| Model releases | 20–35 | **35**: OpenAI 12, Anthropic 11, Google 12. 33 have values parsed from official pages, with 249 verbatim excerpts re-verified; 17 are current candidates. A human spot-check is pending. |
| Atomic claims | ~150 | 430 rule-extracted candidates from 34 official announcements. **180** are shortlisted for review (Anthropic 67, OpenAI 62, Google 51). **0 human-reviewed.** |
| Source documents | — | 2,958: GitHub 1,536, Crossref 741, arXiv 563, HF discussions 65, provider pages 34, Semantic Scholar 19 |
| Evidence passages | — | **2,988**: expert 741, public 2,247. 135 near-duplicates are linked. 2,278 expert chunks were dropped because they name no catalog model; 128 were dropped as published after the 2026-11-30 cutoff. |
| Candidate pairs | 600–800 | **1,371** from the unreviewed 180-claim shortlist (expert 611, public 760; median 7 per claim). About 1,100 are expected after claim review. Pairs come from pooled BM25, dense and hybrid retrieval with k=1 per source type. |
| Human-annotated pairs | ≥ 200 (2 annotators each) | **0.** 200 pairs are assigned (A1 101, A2 100, A3 100, A4 99; 2 annotators per pair). |
| Expert coverage gaps | — | No expert passages for gpt-6-luna, claude-haiku-5-5, gemini-3.8-flash or gemini-4-carbon. The academic literature lags the newest releases. |
| Independence | — | 724 of 741 expert passages are `unknown` and 17 are `independent`. Manual verification is needed. |

## Collection

* Dates: collection ran 2026-12-03 to 2026-12-04. The research cutoff is `research_cutoff_date: 2026-11-30`
  (`config/default.yaml`).
* Official specification pages, fetched 2026-12-03:
  * Anthropic: `platform.claude.com` models overview, pricing, deprecations and data retention.
  * OpenAI: `developers.openai.com` model pages, pricing and data controls.
  * Google: `aistudio.google.com` `.md` docs; Gemma from `deepmind.google`.
* arXiv: used **via its API only**, under the API Terms of Use. `export.arxiv.org/robots.txt` disallows crawling, but
  the API terms permit programmatic metadata access at one request every 3 s or slower; see `config/sources.yaml`.
* Sources: official provider documentation (allowed domains in `config/sources.yaml`), arXiv / Semantic
  Scholar / Crossref APIs (metadata + abstracts), GitHub issues API, Hugging Face Hub discussions API, Reddit official API (if enabled),
  approved manual imports.
* Access: robots.txt respected for web pages; official APIs used under their terms; no authentication,
  paywall or CAPTCHA bypassing; requests rate-limited and cached.

## Personal data

Usernames are not stored. E-mail addresses and @handles are stripped from public text. Only organisation
names are kept in `author_or_org` for public sources (if at all). Popularity (upvotes, reactions) is kept as
metadata only and is never used as a quality signal.

## Known biases and limitations

* **Selection bias:** query-driven retrieval finds what is searchable in English on a few platforms;
  developer forums over-represent coding use cases and strong opinions.
* **Temporal bias:** evidence dates vary; older evidence may concern superseded versions (flagged by the
  version-aware matcher, but not perfectly).
* **Provider-adjacent evidence:** independence is unknown for many papers until verified by hand.
* **Abstract-only expert evidence:** abstracts summarise; they may omit the conditions that matter.
* **Candidate sampling:** pairs come from retrieval, so evidence the retrievers miss is never annotated.
* **Labels:** alignment is agreement between texts, not ground truth about model capability.
* **Public skew:** GitHub issues are mostly bug and integration reports, so public evidence leans negative and
  toward tooling. HF discussions exist only for open-weight models.
* **Recency gap:** expert evidence concentrates on older releases (GPT-4o, Gemini 2.x, Claude 3.5). The newest
  releases have little or no independent literature yet.

## Licensing

Code: MIT. Collected third-party text keeps its original licence (arXiv metadata CC0; abstracts, posts and
issues under their platforms' terms). `data/processed/` is git-ignored; share it inside the team only and
publish identifiers + labels rather than full texts.
