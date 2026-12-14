# Live Evidence Advisor: Gemini, Artificial Analysis and Hugging Face

The Live Evidence Advisor (`app/pages/live_advisor.py`, the app's default page) adds three live, external evidence
services to the existing research system. **No other external API is used.** The offline research pipeline
(collection, alignment, experiments, notebooks) does not depend on this layer, and its results are unchanged.

## Data flow

```
 natural-language prompt  +  UI controls (budget, accuracy, speed, cost, privacy, custom weights)
          │
          ▼
 ① Gemini requirement extraction ── google-genai SDK, JSON constrained by a Pydantic schema
          │   numbers must be traceable to the prompt; failure → rule-based extractor
          ▼   UI controls override extracted values
 ② Evidence gathering
     • curated research catalog       data/processed/catalog.jsonl (official prices, specs, verification dates)
     • research evidence (if present) claims / expert & public passages / precomputed NLI alignment
     • Artificial Analysis             GET /api/v2/language/models/free  (Intelligence Index, prices, speed, TTFT)
     • Hugging Face Hub (read-only)    model_info + config.json + model card for open-weight models
          │
          ▼
 ③ Normalise & validate ── typed schemas, range checks (dropped, never coerced), exact-only model matching,
          │                retrieval timestamps, stale-cache flags
          ▼
 ④ EXISTING transparent ranking (recommender/pipeline.py, ranking.py, constraints.py, cost.py)
          │   + catalog gap filling + one extra factor `benchmark_evidence`
          ▼
 ⑤ Gemini explanation of the top 3 ── evidence pack in, JSON out; citations validated; any number not in the
          │                           pack rejects the text → deterministic template instead
          ▼
 ⑥ Streamlit: top-3 cards · comparison table · benchmark/price charts · weights & factor breakdown ·
             clickable numbered citations · freshness badges · trade-offs · errors and fallbacks
```

Code: `src/modellens/live/` (`advisor.py` orchestrates). Config: `config/live.yaml`. Prompts:
`prompts/live_requirements.txt`, `prompts/live_explanation.txt`.

## How live evidence enters the scoring

The scoring method is unchanged: `Score(m) = Σ wᵢ·sᵢ(m)`, weights normalised over active factors, priorities
multiply default weights, and missing evidence gets a neutral prior of 0.5 and is flagged.
`Recommender.recommend(..., live=LiveScoring)` changes only two things:

| Mechanism | Rule |
|---|---|
| **Gap filling** | Used only when the curated catalog has **no** value. AA list price fills price; AA mean output speed becomes a latency tier (≥150 tok/s fast, ≥60 medium, else slow); HF `config.json` fills `max_position_embeddings`. Catalog values always win. Every fill is listed under *Sources → catalog gaps filled*. |
| **`benchmark_evidence` factor** | Score = AA Intelligence Index ÷ highest index in the AA dataset. Default weight 0.20 (`config/live.yaml`), boosted by *accuracy priority* like `task_capability`. A model with no AA match is scored with the neutral prior and flagged as missing. |

With `live=None`, which is every research experiment, factors and scores are bit-identical
(`tests/test_live_integration.py::test_recommender_unchanged_without_live_and_extended_with_live`).

**Model matching** (`live/matching.py`) uses explicit overrides plus *exact* equality of the normalised catalog id
with an AA slug, and checks that the provider matches the AA creator. Prefix and fuzzy matches are refused because
`claude-sonnet-4` must not receive the benchmarks of `claude-sonnet-4-6`. The table shows the exact AA variant
measured, for example a specific reasoning-effort setting.

## Grounding policy (no invented benchmarks or prices)

1. **Requirements:** budget, request volume, token volume, VRAM and context values from Gemini are kept only when
   they appear in the prompt, allowing the stated unit conversions (per day ×30, per year ÷12, pages ×600, k ×1000).
   Anything else is dropped and listed under "Not stated".
2. **Explanations:** Gemini receives only an evidence pack. It holds the top 3 with factor contributions, the cost
   estimate, catalog facts, AA metrics, HF metadata and constraint results, each with a citation id
   (`AA:`, `HF:`, `CAT:`, `SCORE:`, `EV:`).
   - Unknown citation ids are removed.
   - Models outside the ranking are dropped.
   - **Any number in the explanation that is not in the pack** (within rounding, or as a percentage) rejects the
     whole explanation, and the deterministic template explanation is shown instead.
   - The deterministic version is always available for comparison.

## Caching, cost and rate limits

| Service | Cache | Limits / cost controls |
|---|---|---|
| Gemini (`gemini-3.5-flash-lite`, override with `GEMINI_MODEL`) | identical prompt → on-disk cache, 7 days | 45 s timeout, max 30 calls per browser session, `max_output_tokens` caps. A typical request uses 2 calls, about 4–5k input and 2k output tokens. |
| Artificial Analysis (free tier) | 12 h on disk; a stale copy is served (and flagged) on failure | 100 requests per 24 h. One refresh is about 4 paginated requests. Handles 429 `Retry-After`, retries 5xx, explains 401/403/404/410. |
| Hugging Face Hub | 24 h on disk; stale fallback | read-only metadata calls only; gated repos give metadata plus a note |

Caches live in `artifacts/cache/live/` (git-ignored). The *Refresh live data* toggle bypasses them.

## Failure modes

| Failure | Behaviour |
|---|---|
| No Gemini key / API error / quota / schema mismatch | rule-based extractor and deterministic explanation; a warning names the cause |
| Gemini explanation contains an unsupported number | rejected; template shown; reason displayed |
| AA unavailable or rate-limited | stale cache (flagged), or `benchmark_evidence` missing (neutral prior) for all models |
| HF repo gated / missing | metadata note; the context gap stays unknown (constraints remain *unverified*, never *pass*) |
| Research evidence absent (e.g. Streamlit Cloud) | expert/public factors are missing (neutral prior, flagged); the catalog and live evidence still rank |

## Credentials

- They are read by `live/credentials.py`: environment / `.env` first, then Streamlit secrets.
  `GOOGLE_API_KEY` is accepted for Gemini.
- They are sent only to their own service: Gemini through the SDK client, AA through the `x-api-key` header,
  HF through `HfApi(token=...)`.
- The UI shows only *configured / not configured*.
- Log records pass through `utils/logging.redact`, which removes key-shaped strings and the literal configured values.
- Error messages are sanitised and never echo response bodies.
- `.env`, `.env.*` and `.streamlit/secrets.toml` are git-ignored.
- `.env.example` and `.streamlit/secrets.toml.example` contain placeholders only, and a test asserts that no
  key-shaped string exists in tracked config or source.

## Attribution

Benchmark, latency and pricing figures come from [Artificial Analysis](https://artificialanalysis.ai/), and the page
credits them wherever they appear, as AA's terms require. Open-weight metadata comes from the
[Hugging Face Hub](https://huggingface.co/).
