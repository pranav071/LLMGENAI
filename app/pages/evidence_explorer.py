import html

import streamlit as st
from components.common import LABEL_CLASS, banner, fmt, pill, require_data, setup_page

setup_page("Evidence Explorer")
banner()
s = require_data()

methods = s.available_prediction_methods()
preds = {m: {p.pair_id: p for p in s.predictions(m)} for m in methods}
gold = {p.pair_id: p for p in s.adjudicated_pairs()}
models = s.model_index

f1, f2, f3, f4 = st.columns(4)
prov = f1.multiselect("Provider", sorted({m.provider for m in s.models}))
mods = f2.multiselect("Model", sorted(models), format_func=lambda x: models[x].model_name)
cats = f3.multiselect("Claim category", sorted({c.category for c in s.claims}))
stype = f4.multiselect("Source type", ["expert", "public"])
f5, f6, f7 = st.columns(3)
method = f5.selectbox("Alignment method", methods or ["(none)"])
lab = f6.multiselect("Predicted alignment class", ["support", "contradiction", "insufficient"])
dates = sorted({str(e.publication_date) for e in s.evidence if e.publication_date})
date_from = f7.selectbox("Published on/after", ["any", *dates])

claims = [c for c in s.claims if (not prov or c.provider in prov) and (not mods or c.model_id in mods)
          and (not cats or c.category in cats)]
st.caption(f"{len(claims)} claims match")
pmap = preds.get(method, {})
for c in claims:
    pairs = [p for p in s.pairs if p.claim_id == c.claim_id and (not stype or p.source_type in stype)]
    shown = []
    for p in pairs:
        pr = pmap.get(p.pair_id)
        ev = s.evidence_index.get(p.evidence_id)
        if lab and (pr is None or pr.label not in lab):
            continue
        if date_from != "any" and (ev is None or ev.publication_date is None or str(ev.publication_date) < date_from):
            continue
        shown.append((p, pr, ev))
    if not shown and (lab or stype or date_from != "any"):
        continue
    with st.expander(f"[{c.claim_id}] {models[c.model_id].model_name if c.model_id in models else c.model_id} · "
                     f"{c.category} — {c.claim_text[:110]}"):
        st.markdown(f"**Provider claim:** {html.escape(c.claim_text)}")
        meta = [f"type: {c.claim_type}", f"benchmark: {c.benchmark or '—'}", f"vs: {c.comparison_target or '—'}",
                f"status: {c.verification_status}"]
        st.markdown(" ".join(pill(x) for x in meta), unsafe_allow_html=True)
        if c.conditions:
            st.caption("Qualifications preserved: " + "; ".join(c.conditions))
        if c.original_excerpt:
            st.caption(f"Original excerpt: “{c.original_excerpt[:400]}”" + (f" — {c.source_url}" if c.source_url else ""))
        if not shown:
            st.caption("No candidate evidence passages.")
        for p, pr, ev in shown:
            label = pr.label if pr else "insufficient"
            g = gold.get(p.pair_id)
            gl = (f'{pill("gold: " + (g.alignment_label or "—") + " " + fmt(g.alignment_score, 1), "ml-pass")}'
                  if g and g.alignment_label else "")
            prov_note = " (synthetic)" if g and g.label_provenance == "synthetic_fixture" else ""
            url = ev.source_url if ev else None
            link = f' <a href="{html.escape(url)}" target="_blank">source ↗</a>' if url else ""
            q = ev.quality_score if ev else None
            flags = []
            if pr and pr.version_mismatch:
                flags.append("version mismatch")
            if pr and pr.qualification_mismatch:
                flags.append("qualification mismatch")
            if ev and ev.duplicate_of:
                flags.append(f"duplicate of {ev.duplicate_of}")
            st.markdown(
                f'<div class="{LABEL_CLASS[label]}"><b>{p.evidence_id}</b> {pill(p.source_type)}'
                f'{pill(f"{method}: {label}")}{pill("score " + fmt(pr.alignment_score if pr else None, 1))}'
                f'{pill("conf " + fmt(pr.confidence if pr else None))}{pill("quality " + fmt(q))}'
                f'{pill(ev.independence if ev else "?")}{gl}{prov_note}{link}<br>'
                f'<span class="ml-muted">{html.escape((ev.title or "") if ev else "")} · '
                f'{ev.publication_date if ev and ev.publication_date else "date unknown"}'
                f'{" · " + ", ".join(flags) if flags else ""}</span><br>{html.escape(p.evidence_text)}</div>',
                unsafe_allow_html=True)
st.caption("Predicted labels measure textual agreement between the claim and the passage; they are not verdicts on "
           "truth. Gold labels come from double annotation + adjudication (synthetic in demo mode).")
