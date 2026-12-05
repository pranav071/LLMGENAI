import html

import pandas as pd
import streamlit as st
from components.charts import score_breakdown
from components.common import (
    LABEL_CLASS,
    STATUS_CLASS,
    banner,
    cfg,
    fmt,
    fmt_usd,
    pill,
    recommender,
    require_data,
    setup_page,
)

from modellens.schemas import TASK_TYPES

setup_page("AI Model Advisor")
banner()
s = require_data()

EXAMPLES = [
    "I want to build an AI agent that analyzes cybersecurity vulnerabilities. I have a monthly budget of $50. "
    "Accuracy is very important, latency is moderately important, and my data is confidential.",
    "I am a graduate student who needs an AI model for analyzing research papers, generating code, and building RAG "
    "applications. My budget is $20 per month.",
    "I need an inexpensive model for processing thousands of customer support requests every day.",
    "Our code is confidential and must never leave our servers. We need a local coding model that runs on one 24 GB GPU.",
]
UNSET = "Not specified"

if "advisor_query" not in st.session_state:
    st.session_state["advisor_query"] = EXAMPLES[0]
ex = st.columns(len(EXAMPLES))
for i, e in enumerate(EXAMPLES):
    if ex[i].button(f"Example {i + 1}", help=e, width="stretch"):
        st.session_state["advisor_query"] = e

with st.form("advisor"):
    query = st.text_area("Describe your task and constraints", key="advisor_query", height=110)
    st.caption("Optional structured inputs override what is extracted from the text. "
               "Leave them as *Not specified* to avoid inventing requirements.")
    a, b, c, d = st.columns(4)
    task = a.selectbox("Task", [UNSET, *TASK_TYPES])
    budget = b.number_input("Monthly budget (USD, 0 = not specified)", min_value=0.0, value=0.0, step=5.0)
    workload = c.selectbox("Workload scenario", [UNSET, "light", "medium", "heavy"],
                           help="Used only if the text gives no volume. See config/ranking.yaml.")
    privacy = d.selectbox("Privacy", [UNSET, "none", "confidential", "strict_offline"])
    a, b, c, d = st.columns(4)
    acc = a.selectbox("Accuracy priority", [UNSET, "high", "medium", "low"])
    lat = b.selectbox("Latency priority", [UNSET, "high", "medium", "low"])
    cost = c.selectbox("Cost priority", [UNSET, "high", "medium", "low"])
    local = d.selectbox("Local deployment", [UNSET, "required", "not required"])
    vram = a.number_input("Local GPU memory (GB, 0 = not specified)", min_value=0.0, value=0.0, step=4.0)
    system = b.selectbox("System", ["full", "capability_only", "expert_only", "public_only", "no_alignment"],
                         help="'full' = proposed system; 'capability_only' = Baseline B (no external evidence)")
    with st.expander("Custom priority weights (optional — replaces the defaults before priority multipliers)"):
        dw = cfg()["ranking"]["default_weights"]
        use_custom = st.checkbox("Use custom weights")
        wcols = st.columns(len(dw))
        custom = {k: wcols[i].slider(k.replace("_", " "), 0.0, 1.0, float(v), 0.05) for i, (k, v) in enumerate(dw.items())}
    go = st.form_submit_button("Recommend", type="primary", width="stretch")

if not go and "advisor_result" not in st.session_state:
    st.stop()

if go:
    ov = {"task_type": None if task == UNSET else task, "monthly_budget_usd": budget or None,
          "workload_hint": None if workload == UNSET else workload, "privacy_requirement": None if privacy == UNSET else privacy,
          "accuracy_priority": None if acc == UNSET else acc, "latency_priority": None if lat == UNSET else lat,
          "cost_priority": None if cost == UNSET else cost,
          "local_deployment_required": {UNSET: None, "required": True, "not required": False}[local],
          "available_vram_gb": vram or None}
    try:
        with st.spinner("Extracting requirements, filtering, retrieving evidence, ranking…"):
            rec = recommender(system).recommend(query, overrides={k: v for k, v in ov.items() if v is not None},
                                                user_weights=custom if use_custom else None)
        st.session_state["advisor_result"] = rec
    except ValueError as e:
        st.error(f"Could not produce a recommendation: {e}")
        st.stop()
rec = st.session_state["advisor_result"]

# ------------------------------------------------------------------ requirements
with st.expander("Extracted requirements", expanded=False):
    r = rec.requirements
    st.json(r.model_dump(mode="json", exclude={"task_description"}), expanded=False)
    if r.assumptions:
        st.caption("Assumptions: " + "; ".join(r.assumptions))

if rec.no_eligible_reason:
    st.error(f"**No eligible model.** {rec.no_eligible_reason}")

# ------------------------------------------------------------------ top candidates
if rec.ranked:
    st.subheader(f"Top {min(len(rec.ranked), rec.top_k)} eligible models")
    cols = st.columns(min(len(rec.ranked), rec.top_k))
    for i, (col, c) in enumerate(zip(cols, rec.ranked[: rec.top_k], strict=False)):
        with col:
            conf = "—" if c.evidence_confidence is None else f"{c.evidence_confidence:.2f}"
            st.markdown(
                f'<div class="ml-card"><div class="ml-muted">#{i + 1} · {html.escape(c.provider)} · {c.deployment}</div>'
                f'<h3 style="margin:0.2rem 0">{html.escape(c.model_name)}</h3>'
                f'<div style="font-size:1.8rem;font-weight:600">{c.total_score:.3f}</div>'
                f'<div class="ml-muted">suitability score</div><hr style="margin:0.5rem 0">'
                f'<div>Est. monthly cost: <b>{fmt_usd(c.cost.monthly_cost_usd if c.cost else None)}</b></div>'
                f'<div>Evidence confidence: <b>{conf}</b></div>'
                f'<div>Claim–Expert: <b>{fmt(c.alignment.get("claim_expert"))}</b> · Claim–Public: '
                f'<b>{fmt(c.alignment.get("claim_public"))}</b></div>'
                + (f'<div class="ml-muted">Missing: {", ".join(c.missing_evidence_factors)}</div>'
                   if c.missing_evidence_factors else "") + "</div>", unsafe_allow_html=True)

    tabs = st.tabs(["Recommendation", "Score breakdown", "Evidence", "Constraints & cost", "Alternatives"])
    with tabs[0]:
        st.markdown(rec.narrative)
        st.caption(f"Synthesis: {rec.synthesis_method} · system: {rec.system} · latency: {fmt(rec.latency_ms, 0)} ms"
                   + (f" · removed unsupported citations: {', '.join(rec.removed_citations)}" if rec.removed_citations else ""))
    with tabs[1]:
        for c in rec.ranked[: rec.top_k]:
            st.markdown(f"**{c.model_name}** — total {c.total_score:.3f}")
            st.plotly_chart(score_breakdown([f.model_dump() for f in c.factors]), width="stretch",
                            key=f"bd_{c.model_id}")
            st.dataframe(pd.DataFrame([{"factor": f.factor, "weight": round(f.weight, 3), "score": round(f.score, 3),
                                        "contribution": round(f.contribution, 3), "missing → prior": f.missing,
                                        "explanation": f.explanation} for f in c.factors]),
                         hide_index=True, width="stretch")
        st.caption("Weights are configurable design choices (config/ranking.yaml), not validated optima. Hatched = "
                   "missing evidence scored with a neutral prior — not evidence of poor performance.")
    with tabs[2]:
        pick = st.selectbox("Model", [c.model_name for c in rec.ranked[: rec.top_k]])
        c = next(x for x in rec.ranked if x.model_name == pick)
        sc1, sc2 = st.columns(2)
        for col, label, summ in ((sc1, "Expert opinions", c.expert_summary), (sc2, "Public perceptions", c.public_summary)):
            with col:
                st.markdown(f"##### {label}")
                if summ is None:
                    st.caption("Not computed.")
                else:
                    st.markdown(html.escape(summ.text), unsafe_allow_html=False)
                    st.caption(f"{summ.n_passages} passage(s) · method: {summ.method}"
                               + (f" · removed citations: {', '.join(summ.removed_citations)}" if summ.removed_citations else ""))
        for title, items in (("Supporting evidence", c.supporting_evidence),
                             ("Contradicting / qualifying evidence", c.contradicting_evidence)):
            st.markdown(f"##### {title}")
            if not items:
                st.caption("None retrieved (absence of evidence is not evidence of absence).")
            for e in items:
                url = rec.citations.get(e.evidence_id) or e.source_url
                link = f' · <a href="{html.escape(url)}" target="_blank">source</a>' if url else ""
                st.markdown(
                    f'<div class="{LABEL_CLASS[e.label]}"><b>[{e.evidence_id}]</b> {pill(e.source_type)}'
                    f'{pill(e.label)}{pill("score " + fmt(e.alignment_score, 1))}{pill("quality " + fmt(e.quality_score))}'
                    f'{link}<br><span class="ml-muted">Claim: {html.escape(e.claim_text or "—")}</span><br>'
                    f'{html.escape(e.evidence_text[:600])}</div>', unsafe_allow_html=True)
        st.caption("Public comments are reported experiences, not verified facts.")
    with tabs[3]:
        rows = []
        for c in rec.ranked + rec.unverified + rec.excluded:
            for ch in c.constraint_checks:
                rows.append({"model": c.model_name, "eligibility": c.eligibility, "constraint": ch.constraint,
                             "status": ch.status, "detail": ch.detail})
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch")
        for c in rec.ranked[: rec.top_k]:
            if c.cost:
                st.caption(f"**{c.model_name}**: {fmt_usd(c.cost.monthly_cost_usd)} — {c.cost.assumption}")
    with tabs[4]:
        alt = rec.ranked[rec.top_k:]
        if alt:
            st.markdown("**Other eligible models**")
            st.dataframe(pd.DataFrame([{"model": c.model_name, "provider": c.provider, "score": c.total_score,
                                        "cost": fmt_usd(c.cost.monthly_cost_usd if c.cost else None)} for c in alt]),
                         hide_index=True, width="stretch")
        if rec.unverified:
            st.markdown("**Could qualify but unverified** (a mandatory constraint is unknown — not treated as pass)")
            for c in rec.unverified:
                unk = [f"{ch.constraint}: {ch.detail}" for ch in c.constraint_checks if ch.status == "unknown"]
                st.markdown(f"- **{c.model_name}** — " + "; ".join(unk))
        if rec.excluded:
            st.markdown("**Excluded**")
            for c in rec.excluded:
                fails = [ch.constraint for ch in c.constraint_checks if ch.status == "fail"]
                st.markdown(f"- {c.model_name} " + " ".join(pill(f, STATUS_CLASS["fail"]) for f in fails),
                            unsafe_allow_html=True)
else:
    st.markdown(rec.narrative)

st.subheader("Implementation strategy")
for sgy in rec.implementation_strategies:
    st.markdown(f"- {sgy}")
st.subheader("Limitations and uncertainty")
for lim in rec.limitations:
    st.markdown(f"- {lim}")
