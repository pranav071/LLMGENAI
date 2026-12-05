import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from components.charts import SERIES, alignment_triangle
from components.common import banner, cfg, fmt, fmt_usd, require_data, setup_page

from modellens.aggregation.three_way import model_task_alignment
from modellens.schemas import TASK_TYPES, AggregatedAlignment

setup_page("Model Comparison")
banner()
s = require_data()

names = {m.model_name: m for m in s.models}
default = [m.model_name for m in s.candidates()[:3]]
sel = st.multiselect("Select 2–4 models", list(names), default=default, max_selections=4)
task = st.selectbox("Task context (for task suitability and alignment)", TASK_TYPES,
                    index=TASK_TYPES.index("coding"))
if len(sel) < 2:
    st.info("Select at least two models.")
    st.stop()
models = [names[n] for n in sel]
agg = [AggregatedAlignment.model_validate(a) for a in s.aggregated()]
cats = cfg()["aggregation"]["task_categories"].get(task)


def yn(v):
    return "unknown" if v is None else ("yes" if v else "no")


rows = {}
for m in models:
    al = {v: model_task_alignment(agg, m.model_id, cats, v) for v in ("claim_expert", "claim_public", "expert_public")}
    price = (f"{fmt_usd(m.input_price_per_mtok)} / {fmt_usd(m.output_price_per_mtok)}"
             if m.input_price_per_mtok is not None else "unknown")
    rows[m.model_name] = {
        "Provider": m.provider, "Family": m.model_family or "—", "Availability": m.availability,
        "API price in/out per 1M tokens": price, "Context window": fmt(m.context_window, none="unknown"),
        "Max output": fmt(m.max_output_tokens, none="unknown"), "Input modalities": ", ".join(m.modalities_input) if m.modalities_input else "unknown",
        "Tool calling": yn(m.tool_calling), "Structured output": yn(m.structured_output),
        "Open weights": yn(m.open_weight), "Local deployment": yn(m.local_deployment),
        "Deployment options": "; ".join(f"{o.name} (ZDR: {yn(o.zero_data_retention_available)})"
                                        for o in m.deployment_options) or "unknown",
        "Latency tier": m.latency_tier or "unknown",
        "Provider-stated tiers": ", ".join(f"{k}={v}" for k, v in (m.capability_tiers or {}).items()) or "—",
        f"Claim–Expert ({task})": fmt(al["claim_expert"]["score"], none="no evidence"),
        f"Claim–Public ({task})": fmt(al["claim_public"]["score"], none="no evidence"),
        f"Expert–Public ({task})": fmt(al["expert_public"]["score"], none="no evidence"),
        "Claims": sum(1 for c in s.claims if c.model_id == m.model_id),
        "Evidence passages": sum(1 for e in s.evidence if m.model_id in e.model_ids),
        "Metadata verified": str(m.metadata_verified_on or "NOT VERIFIED"),
        "Verification method": m.verification_method or "none",
        "Retirement": m.retirement_date or "—",
    }
    rows[m.model_name]["_al"] = al
table = pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk != "_al"} for k, v in rows.items()}).astype(str)
st.dataframe(table, width="stretch")

with st.expander("Provenance: official source and verbatim excerpt for every catalog value"):
    prov = [{"model": m.model_name, "fields": ", ".join(r.fields), "excerpt": r.excerpt, "url": r.url,
             "accessed": str(r.accessed or "")}
            for m in models for r in list(m.source_refs) + [x for d in m.deployment_options for x in d.source_refs]]
    if prov:
        st.dataframe(pd.DataFrame(prov), hide_index=True, width="stretch",
                     column_config={"url": st.column_config.LinkColumn("url")})
        st.caption("Values were parsed automatically from the stored official pages; `verify-catalog` re-checks every "
                   "excerpt. A human spot-check is still required before the dataset is frozen.")
    else:
        st.caption("No source references (demo fixture or unverified records).")

st.subheader("Three-way alignment by model")
cols = st.columns(len(models))
for col, m in zip(cols, models, strict=False):
    al = rows[m.model_name]["_al"]
    col.plotly_chart(alignment_triangle(al["claim_expert"]["score"], al["claim_public"]["score"],
                                        al["expert_public"]["score"], m.model_name), width="stretch",
                     key=f"tri_{m.model_id}")

st.subheader("Evidence coverage")
fig = go.Figure()
for i, view in enumerate(("claim_expert", "claim_public")):
    fig.add_trace(go.Bar(name=view.replace("_", "–"), x=[m.model_name for m in models],
                         y=[rows[m.model_name]["_al"][view]["n_claims_with_evidence"] for m in models],
                         marker_color=SERIES[i]))
fig.update_layout(barmode="group", height=320, yaxis_title=f"{task} claims with usable evidence",
                  margin=dict(l=10, r=10, t=20, b=10))
st.plotly_chart(fig, width="stretch")
st.caption("Scores in [-1, 1]: +1 = evidence agrees with provider claims, -1 = contradicts. 'no evidence' is missing, "
           "not negative. Expert–Public = 1 − |CE − CP|.")
