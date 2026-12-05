import plotly.express as px
import streamlit as st
from components.charts import alignment_triangle, heatmap
from components.common import aggregated_df, banner, require_data, setup_page

from modellens.utils.io import read_json

setup_page("Three-Way Alignment Dashboard")
banner()
s = require_data()
df = aggregated_df()
if df.empty:
    st.info("**Not evaluated** — no aggregated alignment found. Run `python -m modellens.cli run-alignment`.")
    st.stop()
meta = read_json(s.paths.predictions / "aggregation_meta.json", {})
st.caption(f"Aggregation over **{meta.get('method', '?')}** predictions. Scores in [-1, 1]; Expert–Public = 1 − |CE − CP|. "
           "Missing evidence is shown as missing, never as contradiction.")

views = {"claim_expert": "Claim–Expert", "claim_public": "Claim–Public", "expert_public": "Expert–Public"}
usable = df[~df["missing"]]

# provider-level triangles
st.subheader("Provider-level alignment")
provs = sorted(df["provider"].dropna().unique())
cols = st.columns(max(1, len(provs)))
for col, p in zip(cols, provs, strict=False):
    sub = usable[usable["provider"] == p]
    vals = {v: (sub[sub["view"] == v]["score"].mean() if (sub["view"] == v).any() else None) for v in views}
    col.plotly_chart(alignment_triangle(vals["claim_expert"], vals["claim_public"], vals["expert_public"], p),
                     width="stretch", key=f"tri_{p}")

c1, c2, c3 = st.columns(3)
for col, (v, name) in zip((c1, c2, c3), views.items(), strict=False):
    sub = df[df["view"] == v]
    col.metric(f"{name} — mean", "—" if sub["score"].dropna().empty else f"{sub['score'].mean():+.2f}",
               help="Mean over claims with usable evidence")
    col.caption(f"{int((~sub['missing']).sum())}/{len(sub)} claims with usable evidence")

st.subheader("Provider × category")
view = st.radio("View", list(views), format_func=views.get, horizontal=True)
sub = usable[usable["view"] == view]
if sub.empty:
    st.caption("No usable evidence for this view.")
else:
    st.plotly_chart(heatmap(sub, "provider", "category", "score", f"{views[view]} by provider and category"),
                    width="stretch")

st.subheader("Expert vs public alignment per claim")
wide = df.pivot_table(index=["claim_id", "model_name", "category"], columns="view", values="score").reset_index()
if {"claim_expert", "claim_public"} <= set(wide.columns):
    both = wide.dropna(subset=["claim_expert", "claim_public"])
    if both.empty:
        st.caption("No claim has both expert and public evidence.")
    else:
        fig = px.scatter(both, x="claim_expert", y="claim_public", color="category", hover_data=["claim_id", "model_name"],
                         range_x=[-1.05, 1.05], range_y=[-1.05, 1.05], height=420)
        fig.add_shape(type="line", x0=-1, y0=-1, x1=1, y1=1, line=dict(dash="dot", color="#9AA5B1"))
        st.plotly_chart(fig, width="stretch")

st.subheader("Largest disagreements")
claims = s.claim_index
ep = df[(df["view"] == "expert_public") & ~df["missing"]].sort_values("score").head(8)
for _, r in ep.iterrows():
    ce = df[(df.claim_id == r.claim_id) & (df.view == "claim_expert")]["score"].iloc[0]
    cp = df[(df.claim_id == r.claim_id) & (df.view == "claim_public")]["score"].iloc[0]
    st.markdown(f"- **{r.claim_id}** ({r.model_name}, {r.category}): CE {ce:+.2f} vs CP {cp:+.2f} — "
                f"_{claims[r.claim_id].claim_text if r.claim_id in claims else ''}_")
if ep.empty:
    st.caption("No claims with both expert and public evidence.")

st.subheader("Missing evidence and contradiction frequency")
c1, c2 = st.columns(2)
cov = df[df["view"] != "expert_public"].groupby(["model_name", "view"])["missing"].apply(lambda x: (~x).mean()).reset_index()
cov.columns = ["model", "view", "share of claims with evidence"]
c1.plotly_chart(px.bar(cov, x="model", y="share of claims with evidence", color="view", barmode="group", height=360),
                width="stretch")
cf = df[df["view"] != "expert_public"].groupby("category")[["n_support", "n_contradiction", "n_insufficient"]].sum().reset_index()
c2.plotly_chart(px.bar(cf, x="category", y=["n_support", "n_contradiction", "n_insufficient"], height=360,
                       color_discrete_sequence=["#2E8B57", "#C0392B", "#9AA5B1"]), width="stretch")
