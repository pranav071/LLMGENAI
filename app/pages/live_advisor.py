"""Live Advisor: natural-language prompt -> requirement extraction -> catalog + dataset evidence + Artificial Analysis
+ Hugging Face -> existing transparent scoring -> grounded explanation. Always uses the REAL research catalog."""

import html
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from components.charts import score_breakdown
from components.common import CSS, _cfg, _recommender, _store, fmt_usd

from modellens.live import LiveAdvisor, credential_status
from modellens.live.evidence import date_freshness, freshness
from modellens.live.grounding import CITE_RE

MODE = "research"
UNSET = "From prompt"
EXAMPLES = {
    "Security agent": "I want to build an AI agent that analyzes cybersecurity vulnerabilities and calls scanning tools. "
                      "My monthly budget is $50. Accuracy is very important, latency is moderately important, and our "
                      "vulnerability data is confidential.",
    "Research + RAG": "I'm a graduate student analyzing research papers, generating Python code and building a RAG "
                      "application over a large PDF collection. My budget is $20 per month and quality matters more than speed.",
    "Support at scale": "We need an inexpensive model to triage about 20,000 customer support tickets per day into JSON. "
                        "Response speed is critical; accuracy is moderately important.",
    "On-prem coding": "Our source code is proprietary and must never leave our servers. We need a self-hosted coding "
                      "assistant that fits on a single 80 GB GPU, with tool calling for our CI scripts.",
    "Long contracts": "Our legal team reviews 400-page contracts and needs reliable clause extraction. Accuracy is "
                      "critical, cost is a secondary concern, and documents are confidential client material.",
}
FRESH_CLASS = {"fresh": "ml-pass", "aging": "ml-unknown", "stale": "ml-fail", "unknown": ""}
LIVE_CSS = """
<style>
 .ml-hero {border:1px solid #D9E2EC; border-radius:12px; padding:1rem 1.2rem; background:linear-gradient(180deg,#F7FAFC,#FFFFFF);}
 .ml-rank {font-size:0.78rem; letter-spacing:0.06em; text-transform:uppercase; color:#5F6B7A;}
 .ml-score {font-size:2rem; font-weight:650; line-height:1.1;}
 .ml-kv {display:flex; justify-content:space-between; font-size:0.9rem; padding:0.12rem 0; border-bottom:1px dashed #EEF1F4;}
 .ml-cite a {text-decoration:none; font-size:0.78em; vertical-align:super;}
 .ml-src {font-size:0.88rem; padding:0.3rem 0; border-bottom:1px solid #F0F2F5;}
</style>"""

st.markdown(CSS + LIVE_CSS, unsafe_allow_html=True)
st.title("Live Evidence Advisor")
st.markdown("Describe your task in plain language. Requirements are extracted from your text, candidates come "
            "from the curated **ModelLens research catalog**, scored with the project's **transparent ranking**, using "
            "live benchmark/speed/price data from **Artificial Analysis** and open-weight metadata from **Hugging Face**. "
            "The top three are then explained — every number in the explanation is checked against the evidence.")

# ------------------------------------------------------------------ service status (booleans only, never values)
status = credential_status()
llm_ready = status.pop("Google Gemini", False)  # used silently when configured; never shown in the UI
cfg = _cfg(MODE)
sc = st.columns(4)
for col, (svc, ok) in zip(sc, status.items(), strict=False):
    col.markdown(f'<span class="ml-pill {"ml-pass" if ok else "ml-fail"}">{svc}: {"configured" if ok else "not configured"}</span>',
                 unsafe_allow_html=True)
if not all(status.values()):
    st.info("Some services are not configured. The advisor still works: missing live evidence is scored with a neutral prior. Set keys in `.env` or "
            "Streamlit secrets (see `.env.example`).")

try:
    store = _store(MODE)
    if not store.exists():
        raise FileNotFoundError(store.paths.catalog)
except Exception as e:  # noqa: BLE001
    st.error(f"The research catalog (data/processed/catalog.jsonl) could not be loaded: {e}")
    st.stop()


def advisor() -> LiveAdvisor:
    """One advisor per browser session, so the LLM call cap is per session; heavy parts are cached resources."""
    if "live_advisor" not in st.session_state:
        st.session_state["live_advisor"] = LiveAdvisor(cfg, _recommender(MODE, "full"))
    return st.session_state["live_advisor"]


# ------------------------------------------------------------------ input
if "live_query" not in st.session_state:
    st.session_state["live_query"] = EXAMPLES["Security agent"]
ex = st.columns(len(EXAMPLES))
for col, (label, text) in zip(ex, EXAMPLES.items(), strict=False):
    if col.button(label, help=text, width="stretch"):
        st.session_state["live_query"] = text

with st.form("live"):
    query = st.text_area("Your task, constraints and priorities", key="live_query", height=110)
    st.caption("Controls left on *From prompt* use what is extracted from your text. Set them to override.")
    a, b, c, d, e = st.columns(5)
    budget = a.number_input("Monthly budget (USD)", min_value=0.0, value=0.0, step=10.0, help="0 = use the prompt")
    acc = b.selectbox("Accuracy priority", [UNSET, "high", "medium", "low"])
    speed = c.selectbox("Speed priority", [UNSET, "high", "medium", "low"])
    cost = d.selectbox("Cost priority", [UNSET, "high", "medium", "low"])
    privacy = e.selectbox("Privacy", [UNSET, "none", "confidential", "strict_offline"],
                          help="strict_offline = data must stay on your hardware (local open-weight models only)")
    b, c = st.columns([1, 1])
    use_gemini = llm_ready
    refresh = b.toggle("Refresh live data", value=False,
                       help="Bypass the cache (AA cache 12 h, HF 24 h). The AA free tier allows 100 requests/day.")
    with c.expander("Custom scoring weights (optional)"):
        dw = {**cfg["ranking"]["default_weights"], "benchmark_evidence": cfg["live"]["scoring"]["benchmark_weight"]}
        use_custom = st.checkbox("Use custom weights (replaces defaults and priority multipliers)")
        wc = st.columns(4)
        custom = {k: wc[i % 4].slider(k.replace("_", " "), 0.0, 1.0, float(v), 0.05) for i, (k, v) in enumerate(dw.items())}
    go_btn = st.form_submit_button("Recommend", type="primary", width="stretch")

if go_btn:
    ov = {"monthly_budget_usd": budget or None, "accuracy_priority": None if acc == UNSET else acc,
          "latency_priority": None if speed == UNSET else speed, "cost_priority": None if cost == UNSET else cost,
          "privacy_requirement": None if privacy == UNSET else privacy}
    if privacy == "strict_offline":
        ov["local_deployment_required"] = True
    try:
        with st.status("Running the evidence pipeline…", expanded=False) as s:
            s.write("Extracting requirements, gathering live evidence, scoring, explaining…")
            res = advisor().run(query, overrides={k: v for k, v in ov.items() if v is not None},
                                user_weights=custom if use_custom else None, use_gemini=use_gemini, force_refresh=refresh)
            s.update(label=f"Done in {res.timings.get('total_s', 0):.1f} s", state="complete")
        st.session_state["live_result"] = res
    except ValueError as e:
        st.error(str(e))
        st.stop()
    except Exception as e:  # noqa: BLE001 - never show a traceback (could contain request details)
        from modellens.utils.logging import redact

        st.error(f"The recommendation could not be completed: {redact(type(e).__name__)}. Please retry.")
        st.stop()

res = st.session_state.get("live_result")
if res is None:
    st.stop()
rec, bundle = res.rec, res.bundle
fh, ah = cfg["live"]["freshness"]["fresh_hours"], cfg["live"]["freshness"]["aging_hours"]
order = {cid: i + 1 for i, cid in enumerate(res.citations)}


def linkify(text: str) -> str:
    """Escape text, then turn [AA:x] citation tokens into numbered clickable links."""
    def sub(m: re.Match) -> str:
        out = []
        for cid in (p.strip() for p in m.group(1).split(",")):
            c = res.citations.get(cid)
            if c is None:
                continue
            label = f"[{order[cid]}]"
            out.append(f'<span class="ml-cite"><a href="{html.escape(c.url)}" target="_blank" title="{html.escape(c.title)}">{label}</a></span>'
                       if c.url else f'<span class="ml-cite" title="{html.escape(c.title)}">{label}</span>')
        return "".join(out)
    return CITE_RE.sub(sub, html.escape(text))


def fresh_pill(level: str, text: str) -> str:
    return f'<span class="ml-pill {FRESH_CLASS[level]}">{html.escape(text)}</span>'


# ------------------------------------------------------------------ warnings
for svc, msg in res.errors.items():
    if svc.lower().startswith("gemini"):
        continue  # LLM fallbacks are silent: the deterministic path is shown instead
    st.warning(f"**{svc}:** {msg}")

with st.expander("Extracted requirements", expanded=False):
    r = res.requirements
    rows = [("Task", r.task_type + (f" (+ {', '.join(r.secondary_tasks)})" if r.secondary_tasks else "")),
            ("Monthly budget", fmt_usd(r.monthly_budget_usd) if r.monthly_budget_usd else "not stated"),
            ("Accuracy / speed / cost priority", f"{r.accuracy_priority or '—'} / {r.latency_priority or '—'} / {r.cost_priority or '—'}"),
            ("Privacy", r.privacy_requirement or "not stated"), ("Local deployment required", str(r.local_deployment_required)),
            ("Capabilities", ", ".join(r.required_capabilities) or "—"),
            ("Min. context", f"{r.min_context_tokens:,} tokens" if r.min_context_tokens else "—"),
            ("Mandatory constraints", "; ".join(r.mandatory_constraints) or "—"),
            ("Assumptions", "; ".join(r.assumptions) or "—"), ("Not stated", "; ".join(r.unknown_requirements) or "—")]
    st.dataframe(pd.DataFrame(rows, columns=["requirement", "value"]), hide_index=True, width="stretch")
    if res.gemini_extraction and res.gemini_extraction.get("evidence_quotes"):
        st.caption("Evidence quotes: " + " · ".join(f"“{q}”" for q in res.gemini_extraction["evidence_quotes"]))

if rec.no_eligible_reason:
    st.error(f"**No fully verified model.** {rec.no_eligible_reason}")
if not rec.ranked:
    if rec.unverified:
        st.subheader("Could qualify, but not verified")
        st.markdown("These models pass every constraint that **can** be checked, but at least one mandatory "
                    "constraint is *unknown* in the curated catalog. ModelLens never treats unknown as a pass, so "
                    "check the items below before choosing one.")
        st.dataframe(pd.DataFrame([{
            "model": c.model_name, "provider": c.provider, "deployment": c.deployment,
            "passed": ", ".join(ch.constraint for ch in c.constraint_checks if ch.status == "pass"),
            "unknown (verify yourself)": "; ".join(f"{ch.constraint}: {ch.detail}" for ch in c.constraint_checks
                                                   if ch.status == "unknown"),
            "licence (HF)": (bundle.models[c.model_id].hf.license
                             if c.model_id in bundle.models and bundle.models[c.model_id].hf else None),
        } for c in sorted(rec.unverified, key=lambda c: (c.deployment != "local", -(c.total_score or 0)))]),
            hide_index=True, width="stretch")
    st.stop()

# ------------------------------------------------------------------ top-3 cards
top = rec.ranked[: rec.top_k]
st.subheader(f"Top {len(top)} recommendations")
cols = st.columns(len(top))
for i, (col, c) in enumerate(zip(cols, top, strict=False)):
    ev = bundle.models.get(c.model_id)
    aa = ev.aa if ev else None
    m = {x.model_id: x for x in res.scoring.models}[c.model_id]
    lvl, age = freshness(aa.retrieved_at, fh, ah) if aa else ("unknown", "no AA data")
    kv = [("Est. monthly cost", fmt_usd(c.cost.monthly_cost_usd if c.cost else None)),
          ("AA Intelligence Index", f"{aa.intelligence_index:g}" if aa and aa.intelligence_index is not None else "—"),
          ("Output speed", f"{aa.output_tokens_per_second:g} tok/s" if aa and aa.output_tokens_per_second else "—"),
          ("Context window", f"{m.context_window:,}" if m.context_window else "—"),
          ("Deployment", c.deployment or "—")]
    col.markdown(
        f'<div class="ml-card"><div class="ml-rank">#{i + 1} · {html.escape(c.provider)}</div>'
        f'<h3 style="margin:0.15rem 0 0.3rem 0">{html.escape(c.model_name)}</h3>'
        f'<div class="ml-score">{c.total_score:.3f}</div><div class="ml-muted">suitability score (0–1)</div>'
        + "".join(f'<div class="ml-kv"><span>{k}</span><b>{html.escape(v)}</b></div>' for k, v in kv)
        + f'<div style="margin-top:0.5rem">{fresh_pill(lvl, "AA data " + age)}'
        + (f'<span class="ml-pill ml-unknown">missing: {", ".join(f.replace("_", " ") for f in c.missing_evidence_factors)}</span>'
           if c.missing_evidence_factors else "") + "</div></div>", unsafe_allow_html=True)

tabs = st.tabs(["Explanation & trade-offs", "Comparison", "Benchmarks & pricing", "Scoring & weights",
                "Sources & freshness", "Constraints", "Pipeline details"])

# ------------------------------------------------------------------ explanation
with tabs[0]:
    if res.explanation:
        ex = res.explanation
        st.markdown(f'<div class="ml-hero">{linkify(ex["summary"])}</div>', unsafe_allow_html=True)
        for me in ex["models"]:
            name = next((c.model_name for c in top if c.model_id == me["model_id"]), me["model_id"])
            st.markdown(f"#### {html.escape(name)}")
            st.markdown(f"*{linkify(me['headline'])}*", unsafe_allow_html=True)
            st.markdown(linkify(me["why_recommended"]), unsafe_allow_html=True)
            if me["trade_offs"]:
                st.markdown("**Trade-offs**")
                st.markdown("\n".join(f"- {linkify(t)}" for t in me["trade_offs"]), unsafe_allow_html=True)
            if me.get("best_for"):
                st.caption("Best for: " + me["best_for"])
        if ex["overall_trade_offs"]:
            st.markdown("#### Overall trade-offs")
            st.markdown("\n".join(f"- {linkify(t)}" for t in ex["overall_trade_offs"]), unsafe_allow_html=True)
        if ex["caveats"]:
            st.markdown("#### Caveats")
            st.markdown("\n".join(f"- {linkify(t)}" for t in ex["caveats"]), unsafe_allow_html=True)
        with st.expander("Deterministic explanation (no LLM) for comparison"):
            st.markdown(linkify(res.template_explanation), unsafe_allow_html=True)
    else:
        st.markdown(linkify(res.template_explanation), unsafe_allow_html=True)

# ------------------------------------------------------------------ comparison table
pool = rec.ranked[:8]
rows = []
for rank, c in enumerate(pool, 1):
    ev = bundle.models.get(c.model_id)
    aa, hf = (ev.aa, ev.hf) if ev else (None, None)
    m = {x.model_id: x for x in res.scoring.models}[c.model_id]
    rows.append({"rank": rank, "model": c.model_name, "provider": c.provider, "score": round(c.total_score, 3),
                 "est. $/month": c.cost.monthly_cost_usd if c.cost else None,
                 "input $/1M": m.input_price_per_mtok, "output $/1M": m.output_price_per_mtok,
                 "AA intelligence": aa.intelligence_index if aa else None,
                 "tok/s": aa.output_tokens_per_second if aa else None,
                 "TTFT s": aa.time_to_first_token_s if aa else None,
                 "context": m.context_window, "open weights": m.open_weight, "licence (HF)": hf.license if hf else None,
                 "AA variant": aa.aa_name if aa else None, "deployment": c.deployment})
cdf = pd.DataFrame(rows)
with tabs[1]:
    st.dataframe(cdf, hide_index=True, width="stretch",
                 column_config={"est. $/month": st.column_config.NumberColumn(format="$%.2f"),
                                "input $/1M": st.column_config.NumberColumn(format="$%.2f"),
                                "output $/1M": st.column_config.NumberColumn(format="$%.2f")})
    st.caption("Top eligible models (up to 8). Empty cells = not published by the source (never imputed). "
               "Prices are catalog (official) values; AA prices fill gaps only and are marked in *Sources*. "
               "'AA variant' is the exact configuration Artificial Analysis measured (e.g. reasoning effort).")
    if rec.unverified:
        st.markdown("**Could qualify but unverified** (a mandatory constraint is unknown; unknown is never treated as pass): "
                    + ", ".join(c.model_name for c in rec.unverified))

# ------------------------------------------------------------------ charts
with tabs[2]:
    def hbar(col: str, title: str, fmt: str):
        d = cdf.dropna(subset=[col]).sort_values(col)
        if d.empty:
            st.caption(f"{title}: no data for these models.")
            return
        fig = go.Figure(go.Bar(x=d[col], y=d["model"], orientation="h", marker_color="#3366CC",
                               text=[fmt.format(v) for v in d[col]], textposition="outside"))
        fig.update_layout(title=title, height=60 + 34 * len(d), margin=dict(l=10, r=40, t=40, b=10),
                          plot_bgcolor="white", xaxis=dict(gridcolor="#EEF1F4"))
        st.plotly_chart(fig, width="stretch")
    g1, g2 = st.columns(2)
    with g1:
        hbar("AA intelligence", "Artificial Analysis Intelligence Index (higher is better)", "{:g}")
        hbar("tok/s", "Output speed, tokens/second (higher is faster)", "{:g}")
    with g2:
        hbar("est. $/month", "Estimated monthly cost, USD (lower is cheaper)", "${:,.2f}")
        hbar("TTFT s", "Time to first token, seconds (lower is better)", "{:g}")
    d = cdf.dropna(subset=["AA intelligence", "est. $/month"])
    if len(d) >= 2:
        fig = go.Figure(go.Scatter(x=d["est. $/month"], y=d["AA intelligence"], mode="markers+text", text=d["model"],
                                   textposition="top center", marker=dict(size=11, color="#3366CC")))
        fig.update_layout(title="Cost vs. intelligence (top-left is better value)", xaxis_title="est. USD / month (log)",
                          xaxis_type="log", yaxis_title="AA Intelligence Index", height=420, plot_bgcolor="white")
        st.plotly_chart(fig, width="stretch")
    st.caption("Benchmark, speed and pricing data: [Artificial Analysis](https://artificialanalysis.ai/) "
               f"(Intelligence Index v{bundle.aa_index_version or '?'}). Speeds are AA measurements of the listed variant.")

# ------------------------------------------------------------------ scoring
with tabs[3]:
    w = {f.factor: f.weight for f in top[0].factors}
    st.markdown("**Effective weights for this request** (defaults × your priority multipliers, normalised over active factors)")
    st.dataframe(pd.DataFrame([{"factor": k.replace("_", " "), "weight": round(v, 3),
                                "default": (cfg["ranking"]["default_weights"] | {"benchmark_evidence": cfg["live"]["scoring"]["benchmark_weight"]}).get(k)}
                               for k, v in w.items()]), hide_index=True, width="stretch")
    st.latex(r"\text{Score}(m) = \sum_i w_i \, s_i(m), \quad s_i \in [0,1],\ \text{missing } s_i \to 0.5 \text{ (flagged)}")
    for c in top:
        st.markdown(f"**{c.model_name}** — total {c.total_score:.3f}")
        st.plotly_chart(score_breakdown([f.model_dump() for f in c.factors]), width="stretch", key=f"live_bd_{c.model_id}")
        st.dataframe(pd.DataFrame([{"factor": f.factor, "weight": f.weight, "score": f.score, "contribution": f.contribution,
                                    "missing → prior": f.missing, "explanation": f.explanation} for f in c.factors]),
                     hide_index=True, width="stretch")
    st.caption("Weights are configurable design choices (config/ranking.yaml, config/live.yaml), not validated optima. "
               "benchmark_evidence = AA Intelligence Index ÷ the highest index in the AA dataset.")

# ------------------------------------------------------------------ sources & freshness
with tabs[4]:
    if bundle.aa_fetched_at:
        lvl, age = freshness(bundle.aa_fetched_at, fh, ah)
        st.markdown(f"Artificial Analysis dataset: {bundle.aa_n_models} models, retrieved {fresh_pill(lvl, age)} "
                    f"({'cache' if bundle.aa_from_cache else 'live request'}{', STALE fallback' if bundle.aa_stale else ''})"
                    + (f" · quota remaining {bundle.aa_rate_limit.get('x-ratelimit-remaining')}/{bundle.aa_rate_limit.get('x-ratelimit-limit')}"
                       if bundle.aa_rate_limit.get("x-ratelimit-remaining") else ""), unsafe_allow_html=True)
    for cid, c in res.citations.items():
        if c.kind == "catalog":
            m = {x.model_id: x for x in store.models}[cid.split(":", 1)[1]]
            lvl, age = date_freshness(m.metadata_verified_on)
        elif c.retrieved_at:
            lvl, age = freshness(c.retrieved_at, fh, ah)
            age = "retrieved " + age
        else:
            lvl, age = "unknown", "computed for this request"
        link = f'<a href="{html.escape(c.url)}" target="_blank">{html.escape(c.title)}</a>' if c.url else html.escape(c.title)
        st.markdown(f'<div class="ml-src">[{order[cid]}] <code>{html.escape(cid)}</code> {link} {fresh_pill(lvl, age)}'
                    + (f' <span class="ml-muted">{html.escape(c.note)}</span>' if c.note else "") + "</div>",
                    unsafe_allow_html=True)
    prov = {c.model_name: res.scoring.provenance.get(c.model_id) for c in pool if res.scoring.provenance.get(c.model_id)}
    if prov:
        st.markdown("##### Catalog gaps filled from live sources")
        for name, notes in prov.items():
            st.markdown(f"- **{html.escape(name)}**: " + "; ".join(linkify(n) for n in notes), unsafe_allow_html=True)

# ------------------------------------------------------------------ constraints
with tabs[5]:
    rows = [{"model": c.model_name, "eligibility": c.eligibility, "constraint": ch.constraint, "status": ch.status,
             "detail": ch.detail} for c in rec.ranked + rec.unverified + rec.excluded for ch in c.constraint_checks]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for c in top:
        if c.cost:
            st.caption(f"**{c.model_name}**: {fmt_usd(c.cost.monthly_cost_usd)} — {c.cost.assumption}")

# ------------------------------------------------------------------ pipeline
with tabs[6]:
    st.markdown("`prompt → requirement extraction → catalog + dataset evidence + Artificial Analysis + Hugging Face → "
                "normalise & validate → transparent scoring → explanation (grounding check)`")
    st.json({"timings_s": res.timings,
             "llm_calls_this_session": [{k: v for k, v in u.items() if k != "model"} for u in res.gemini_usage],
             "aa_matched_models": sum(1 for e in bundle.models.values() if e.aa),
             "hf_models": [e.hf.repo_id for e in bundle.models.values() if e.hf]}, expanded=False)
    with st.expander("Evidence pack used for the explanation"):
        st.json(res.pack, expanded=False)
    for lim in rec.limitations:
        st.markdown(f"- {lim}")

st.markdown('<div class="ml-muted" style="margin-top:1.5rem">Benchmark, latency and pricing data © '
            '<a href="https://artificialanalysis.ai/" target="_blank">Artificial Analysis</a>. Open-weight metadata from the '
            '<a href="https://huggingface.co/" target="_blank">Hugging Face Hub</a>. Recommendations are decision support for an academic demonstration, not guarantees.</div>',
            unsafe_allow_html=True)
