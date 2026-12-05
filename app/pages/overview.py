import pandas as pd
import streamlit as st
from components.charts import bar
from components.common import banner, cfg, require_data, setup_page

setup_page(f"{cfg()['app']['name']}")
st.markdown("#### Task-aware, evidence-grounded AI model recommendation")
banner()
s = require_data()
stats = s.statistics()

st.markdown(
    "ModelLens compares **official provider claims** with **independent expert assessments** and **public developer "
    "experiences**, estimates how well they align using NLP (retrieval + NLI / LLM-judge alignment), applies your hard "
    "constraints, and ranks models with a transparent, evidence-cited breakdown. Alignment is *agreement between "
    "statements*, not proof that either statement is true.")

c = st.columns(6)
c[0].metric("Model releases", stats["n_models"])
c[1].metric("Provider claims", stats["n_claims"])
c[2].metric("Evidence passages", stats["n_evidence"])
c[3].metric("Claim–evidence pairs", stats["n_pairs"])
c[4].metric("Annotated pairs", stats["n_annotated_pairs"],
            help="Synthetic simulated annotations in demo mode" if stats["synthetic"] else "Human annotations")
c[5].metric("Gold pairs", stats["n_gold_pairs"])

st.caption(f"Providers: {', '.join(stats['providers']) or '—'} · Mode: **{s.mode}** (`{s.paths.data_dir.name}/`) · Evidence retrieved: "
           f"{stats['evidence_collection_dates'].get('min') or '—'} → {stats['evidence_collection_dates'].get('max') or '—'}"
           f" · Alignment methods with saved predictions: {', '.join(stats['prediction_methods']) or 'none'}")

st.subheader("Research pipeline")
st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#F6F8FA", color="#C9D1D9", fontname="Helvetica", fontsize=11];
  subgraph cluster_a { label="Pipeline A — offline evidence & research"; color="#D0D7DE"; fontname="Helvetica";
    cat [label="Model catalog"]; claims [label="Atomic claims"]; ev [label="Expert + public\\nevidence"];
    clean [label="Clean · dedup\\nchunk · quality"]; pairs [label="Claim–evidence\\npairs"]; ann [label="Human\\nannotation"];
    idx [label="BM25 · dense\\nhybrid indexes"]; align [label="Alignment\\n(emb · NLI · judge)"]; agg [label="Three-way\\naggregation"];
    cat -> claims -> pairs; ev -> clean -> pairs; pairs -> ann; clean -> idx; pairs -> align -> agg; }
  subgraph cluster_b { label="Pipeline B — online recommendation"; color="#D0D7DE"; fontname="Helvetica";
    q [label="User query"]; req [label="Requirement\\nextraction"]; con [label="Hard constraints\\npass/fail/unknown"];
    ret [label="Task-aware\\nretrieval"]; rank [label="Transparent\\nranking"]; syn [label="Grounded synthesis\\n+ citation check"];
    q -> req -> con -> rank; ret -> rank -> syn; }
  idx -> ret; agg -> rank;
}""")

st.subheader("Dataset coverage")
col1, col2 = st.columns(2)
cp = stats["claims_per_category"]
if cp:
    col1.plotly_chart(bar(list(cp), list(cp.values()), "Claims per category"), width="stretch")
es = stats["evidence_per_source_type"]
if es:
    col2.plotly_chart(bar(list(es), list(es.values()), "Evidence passages per source type", color="#E3872D"),
                      width="stretch")
cm = stats["claims_per_model"]
if cm:
    names = {m.model_id: m.model_name for m in s.models}
    df = pd.DataFrame({"model": [names.get(k, k) for k in cm], "claims": list(cm.values()),
                       "evidence": [sum(1 for e in s.evidence if k in e.model_ids) for k in cm]})
    st.dataframe(df.sort_values("claims", ascending=False), hide_index=True, width="stretch")
