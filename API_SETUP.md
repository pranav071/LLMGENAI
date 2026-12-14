# API and credential setup

**You need no keys at all** to run the demo, the Streamlit app, the FastAPI backend, the tests, or the
research pipeline steps that use keyless sources:

* the official-page catalog;
* provider announcement pages;
* arXiv and Crossref;
* GitHub (unauthenticated);
* Hugging Face discussions;
* the embedding baseline;
* DeBERTa NLI.

Keys only unlock:

* an LLM for the LLM judge, LLM requirement and claim extraction, LLM synthesis, and Baseline A (direct LLM);
* higher collection rate limits;
* Reddit.

```bash
cp .env.example .env      # then fill in only the lines you need; .env is git-ignored
python -m modellens.cli validate-config   # shows which credentials are set (booleans only, never values)
```

## Safety switches (read first)

| Variable | Default | Effect |
|---|---|---|
| `ALLOW_PAID_API` | `false` | Every request to a hosted LLM is refused until this is `true`. Endpoints on localhost (Ollama, vLLM) count as free. |
| `MAX_API_BUDGET_USD` | `0` | Caps **cumulative** estimated spend across all runs. Before each call, the worst-case estimate is checked against the ledger `artifacts/cache/<mode>/api_spend_ledger.jsonl`. |
| `config/default.yaml → api_limits` | 2 concurrent requests; 30, 30 and 10 requests/min (OpenAI, Anthropic, Gemini); 3 retries | Client-side rate limiting. Only 408/409/429/5xx and network errors are retried. Any other 4xx error fails at once, so it is never re-sent. |
| Prices | `config/models.yaml → api_pricing_per_million_tokens`, otherwise the official list price in the research catalog | A model with no known price is refused. |

LLM responses are cached in SQLite (`artifacts/cache/<mode>/llm_cache.sqlite`), so re-running an experiment
does not pay twice. Keys are read from the environment only. They are never written to logs, results or
API responses: `/health` shows booleans only.

Recommended first paid setup: a budget of a few dollars, a cheap model, and the judge run on the **dev**
split only.

```bash
ALLOW_PAID_API=true MAX_API_BUDGET_USD=3 LLM_PROVIDER=gemini LLM_MODEL=gemini-3.8-flash \
  python -m modellens.cli --mode research run-alignment --methods llm_judge
```

---

## 1. OpenAI (or any OpenAI-compatible endpoint)

1. Sign in at <https://platform.openai.com>. Open **Settings → API keys → Create new secret key**. Use a
   project-scoped key.
2. Under **Settings → Limits**, set a monthly budget for the project. This is a second safeguard.
3. In `.env`:
   ```
   OPENAI_API_KEY=...
   LLM_PROVIDER=openai_compatible
   LLM_MODEL=gpt-6-luna          # any model id from developers.openai.com/api/docs/models
   ALLOW_PAID_API=true
   MAX_API_BUDGET_USD=5
   ```

**Free local alternative:** set `OPENAI_BASE_URL=http://localhost:11434/v1` for Ollama, or point it at a vLLM
server. Use `LLM_MODEL=llama3.1:8b` (Ollama) or the served model name. No key and no paid flag are needed.

## 2. Anthropic (Claude)

1. Either sign in through your browser with `ant auth login` (Anthropic CLI; it uses a Claude Console
   account, which is separate from claude.ai), or create a key at <https://platform.claude.com> under
   **API keys** and set `ANTHROPIC_API_KEY=...`.
2. Install the SDK extra: `pip install -e '.[api]'`.
3. In `.env`: `LLM_PROVIDER=anthropic`, `LLM_MODEL=claude-haiku-5-5` (cheapest) or `claude-opus-5-5`,
   `ALLOW_PAID_API=true`, `MAX_API_BUDGET_USD=5`.

## 3. Google Gemini

1. Go to <https://aistudio.google.com>, open **Get API key**, and create a key in a Google Cloud project.
2. In `.env`: `GEMINI_API_KEY=...`, `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.8-flash`, `ALLOW_PAID_API=true`.

The code treats Gemini as paid even on the free tier. Google's pricing page says that on the free tier,
"Content used to improve our products". Do not send confidential data, annotation data or any test split
through a free-tier key. A billing-enabled (paid-tier) key avoids that.

### Gemini in the Live Evidence Advisor

The Live Advisor uses the official `google-genai` SDK with `GEMINI_API_KEY` (or Streamlit secret). It does **not**
need `LLM_PROVIDER`/`ALLOW_PAID_API`, because these calls are bounded separately:
- a per-session call cap,
- `max_output_tokens` caps,
- a 7-day response cache.

The default model is `gemini-3.5-flash-lite` (`GEMINI_MODEL` overrides it). The prompt you type is sent to Google,
so the same free-tier caveat applies: do not paste confidential material when using a free-tier key.

## 3b. Artificial Analysis (Live Advisor benchmarks, speed, prices)

1. Create a key at <https://artificialanalysis.ai/data-api> (the free tier is sufficient).
2. In `.env`: `ARTIFICIAL_ANALYSIS_API_KEY=...`

The client calls the documented V2 endpoint `GET https://artificialanalysis.ai/api/v2/language/models/free` with
header `x-api-key`. The legacy `/api/v2/data/llms/models` was retired on 2026-11-04 and returns **410**.
- The free tier allows **100 requests per 24 h**. One refresh is about 4 paginated requests and is cached for 12 h.
- Attribution to Artificial Analysis is required and is shown in the app.

## 3c. Hugging Face Hub (Live Advisor open-weight metadata)

1. At <https://huggingface.co/settings/tokens>, create a **fine-grained, read-only** token.
2. In `.env`: `HF_TOKEN=...`

The integration only calls `model_info`, downloads `config.json` and loads the model card. It never creates,
uploads to or modifies a repository, and a test enforces this. For gated repositories such as `google/gemma-3-27b-it`,
files need a licence acceptance, so the app shows the metadata with a note.

## 4. Local Hugging Face inference (Llama 3.1 8B Instruct)

1. Create a Hugging Face account. Request access at
   <https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct> and accept the licence; approval is usually quick.
2. Create a **read** token at <https://huggingface.co/settings/tokens>.
3. Put the token in **this project's `.env`** as `HF_TOKEN=...`. Do not run `huggingface-cli login`: that
   command changes your global credentials, and this project never touches them.
4. An 8B model needs a GPU (about 16 GB in fp16, about 6 GB in 4-bit). Use `notebooks/07_gpu_llm_inference.ipynb`
   on Colab or Kaggle (T4). It writes cached predictions that the CPU pipeline reads.
5. To run locally on a GPU machine: `pip install -r requirements-gpu.txt`, set `LLM_PROVIDER=hf_local`, and set
   `load_in_4bit: true` in `config/default.yaml → llm.generation` if VRAM is limited.

If a stale token in your global HF cache causes HTTP 401 errors on **public** models, set
`HF_HUB_DISABLE_IMPLICIT_TOKEN=1` in `.env`. That applies only to this project.

## 5. Semantic Scholar (expert evidence; optional)

Request a key at <https://www.semanticscholar.org/product/api#api-key-form>, which is free. Then set
`SEMANTIC_SCHOLAR_API_KEY=...`. Without a key, the shared pool often returns HTTP 429. The collector then
logs the failure and skips that query.

## 6. GitHub (public evidence; optional)

Unauthenticated search allows 10 requests per minute, which is enough for small runs. For more, go to
**GitHub → Settings → Developer settings → Fine-grained tokens** and create a token with **public
repositories read-only** access and no other scopes. Set `GITHUB_TOKEN=...`. The limit becomes 30 per minute.

## 7. Reddit (public evidence; optional)

Reddit content is collected **only** through the official OAuth API:

1. Go to <https://www.reddit.com/prefs/apps> and choose **create another app**, type **script**.
2. Set `REDDIT_CLIENT_ID` (the string under the app name), `REDDIT_CLIENT_SECRET` and `REDDIT_USER_AGENT`.
3. Set `public.reddit.enabled: true` in `config/sources.yaml`.

Read Reddit's Data API terms before collecting. Usernames are never stored.

## 8. Crossref and arXiv

Neither needs a key. Crossref: `CONTACT_EMAIL` is optional and opts you into the polite pool; leave it
blank to omit. arXiv: the API Terms of Use ask for at most one request every 3 seconds over a single
connection, and the collector enforces this.

## Troubleshooting

* `PaidAPINotAllowed`: set `ALLOW_PAID_API=true`.
* `BudgetExceeded … No price configured`: add the model to `config/models.yaml → api_pricing_per_million_tokens`.
* `BudgetExceeded … cumulative spend`: raise `MAX_API_BUDGET_USD`, or inspect the ledger file.
* An LLM role silently uses the deterministic fallback: the CLI logs `LLM for role … unavailable`. Experiments
  use strict mode and stop instead of switching methods.
