import json

import pandas as pd
import plotly.express as px
import streamlit as st
from components.common import banner, require_data, setup_page

from modellens.utils.io import read_json

setup_page("Dataset Explorer")
banner()
s = require_data()
stats = s.statistics()

c = st.columns(4)
c[0].metric("Sources", len(s.sources))
c[1].metric("Evidence passages", stats["n_evidence"])
c[2].metric("Duplicates linked", sum(1 for e in s.evidence if e.duplicate_of))
c[3].metric("Gold pairs", stats["n_gold_pairs"])

ev = pd.DataFrame([{"evidence_id": e.evidence_id, "source_type": e.source_type, "category": e.category,
                    "independence": e.independence, "quality": e.quality_score, "words": len(e.evidence_text.split()),
                    "n_models": len(e.model_ids), "duplicate": e.duplicate_of is not None,
                    "published": e.publication_date, "provenance": e.data_provenance} for e in s.evidence])
pairs = pd.DataFrame([p.model_dump(mode="json", include={"pair_id", "claim_id", "model_id", "provider", "category",
                                                          "source_type", "annotation_status", "split",
                                                          "alignment_label", "label_provenance"})
                      for p in s.adjudicated_pairs()] or [{}])

tabs = st.tabs(["Distributions", "Quality", "Annotation coverage", "Catalog", "Export", "Limitations"])
with tabs[0]:
    a, b = st.columns(2)
    if not ev.empty:
        a.plotly_chart(px.histogram(ev, x="category", color="source_type", barmode="group", height=360,
                                    title="Evidence by category and source type"), width="stretch")
        b.plotly_chart(px.histogram(ev, x="words", color="source_type", nbins=30, height=360,
                                    title="Passage length (words)"), width="stretch")
    fam = pd.DataFrame([{"provider": m.provider, "family": m.model_family or "—"} for m in s.models])
    a.plotly_chart(px.histogram(fam, x="family", color="provider", height=360, title="Model families"),
                   width="stretch")
    cl = pd.DataFrame([{"provider": c.provider, "category": c.category} for c in s.claims])
    if not cl.empty:
        b.plotly_chart(px.histogram(cl, x="category", color="provider", height=360, title="Claims by category"),
                       width="stretch")
with tabs[1]:
    rep = read_json(s.paths.data_dir / "dataset_statistics.json", {})
    if rep.get("evidence_report"):
        st.markdown("**Evidence-building report** (filters, deduplication)")
        st.json(rep["evidence_report"], expanded=False)
    if not ev.empty:
        st.plotly_chart(px.box(ev, x="source_type", y="quality", color="independence", height=360,
                               title="Source-quality score (credibility features, independent of agreement)"),
                        width="stretch")
with tabs[2]:
    if "split" in pairs and pairs["split"].notna().any():
        st.dataframe(pd.crosstab(pairs["split"].fillna("excluded (overlap)"), pairs["alignment_label"].fillna("—")),
                     width="stretch")
        st.caption("Splits are by claim group; dev pairs whose evidence also appears in test are dropped (see "
                   "split_manifest.json).")
        st.json(read_json(s.paths.annotations_dir / "split_manifest.json", {}), expanded=False)
    else:
        st.info("No gold annotations yet.")
    st.caption(f"Label provenance: {pairs['label_provenance'].value_counts().to_dict() if 'label_provenance' in pairs else {}}")
with tabs[3]:
    cat = pd.DataFrame([m.model_dump(mode="json", exclude={"source_refs", "privacy", "notes"}) for m in s.models])
    st.dataframe(cat, width="stretch", hide_index=True)
with tabs[4]:
    st.caption("Exports include only permissible fields (identifiers, labels, metadata). Full passage text of "
               "third-party sources is not offered for redistribution in research mode.")
    if s.is_synthetic:
        st.download_button("evidence.jsonl (synthetic)", "\n".join(e.model_dump_json() for e in s.evidence),
                           "evidence_synthetic.jsonl")
    st.download_button("evidence_metadata.csv", ev.to_csv(index=False), "evidence_metadata.csv", "text/csv")
    st.download_button("gold_pairs_labels.csv", pairs.to_csv(index=False), "gold_pairs_labels.csv", "text/csv")
    st.download_button("claims.jsonl", "\n".join(json.dumps(c.model_dump(mode="json")) for c in s.claims), "claims.jsonl")
with tabs[5]:
    from pathlib import Path

    doc = Path(__file__).resolve().parents[2] / "docs" / "limitations.md"
    st.markdown(doc.read_text() if doc.exists() else "See docs/limitations.md")
