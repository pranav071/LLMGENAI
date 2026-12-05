"""Human annotation. The independent annotation form NEVER shows model predictions or other annotators' labels."""

from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from components.common import banner, cfg, clear_caches, require_data, setup_page
from pydantic import ValidationError

from modellens.annotation.adjudication import disagreements, progress
from modellens.schemas import Annotation
from modellens.utils.io import read_json, read_models, write_models

setup_page("Human Annotation")
banner()
s = require_data()
d = s.paths.annotations_dir
asg = read_json(d / "assignments.json", {}).get("assignments", {})
# In demo mode the "completed" annotations are SYNTHETIC; UI annotations go to a sandbox so they never mix.
out_dir = (d / "ui_sandbox") if s.is_synthetic else (d / "completed")

if s.is_synthetic:
    st.warning("Demo mode: annotations you enter here are saved to a sandbox (`annotations/ui_sandbox/`) and are not "
               "used by any experiment. The demo's 'completed' annotations are simulated and labelled synthetic.")
if not asg:
    st.info("No assignments yet. Create them with:")
    st.code("python -m modellens.cli export-annotations --n 200", language="bash")
    st.stop()

mode = st.radio("Mode", ["Annotate (independent)", "Progress", "Disagreements & adjudication", "Import / export"],
                horizontal=True)
pairs = {p.pair_id: p for p in s.pairs}


def load_mine(ann: str) -> dict[str, Annotation]:
    f = out_dir / f"{ann}.jsonl"
    return {a.pair_id: a for a in read_models(f, Annotation)} if f.exists() else {}


if mode.startswith("Annotate"):
    ann = st.selectbox("Annotator ID", sorted(asg))
    mine = load_mine(ann)
    ids = [i for i in asg[ann] if i in pairs]
    todo = [i for i in ids if i not in mine]
    st.progress(len(mine) / max(1, len(ids)), text=f"{len(mine)}/{len(ids)} done")
    show_done = st.checkbox("Revisit completed items")
    pool = ids if show_done else todo
    if not pool:
        st.success("All assigned pairs are annotated.")
        st.stop()
    pid = st.selectbox("Pair", pool)
    p = pairs[pid]
    prev = mine.get(pid)
    st.markdown(f"**Model:** `{p.model_id}` · **Category:** {p.category} · **Evidence type:** {p.source_type}")
    c1, c2 = st.columns(2)
    c1.markdown("##### Provider claim")
    c1.info(p.claim_text)
    c2.markdown("##### Evidence passage")
    c2.warning(p.evidence_text)
    if p.source_url:
        st.caption(f"Source: {p.source_url}")
    st.caption("Guidelines: docs/annotation_guidelines.md. Judge whether the passage agrees with the claim, not whether "
               "either is true. Insufficient evidence has NO graded score.")
    with st.form(f"ann_{ann}_{pid}"):
        a, b = st.columns(2)
        rel = a.radio("Relevance", [0, 1, 2], index=prev.relevance if prev else 2, horizontal=True,
                      format_func={0: "0 irrelevant", 1: "1 partial", 2: "2 direct"}.get)
        labels = ["support", "contradiction", "insufficient"]
        label = b.radio("Alignment class", labels, horizontal=True,
                        index=labels.index(prev.alignment_label) if prev and prev.alignment_label else 2)
        a, b, c = st.columns(3)
        score = a.slider("Graded alignment 0–10 (ignored if insufficient)", 0, 10,
                         int(prev.alignment_score) if prev and prev.alignment_score is not None else 5)
        conf = b.slider("Your confidence (1–5)", 1, 5, prev.confidence if prev and prev.confidence else 3)
        sq = c.slider("Source quality (1–5)", 1, 5, prev.source_quality if prev and prev.source_quality else 3)
        a, b, c = st.columns(3)
        mixed = a.checkbox("Mixed evidence", prev.mixed_evidence if prev else False)
        qual = b.checkbox("Qualification mismatch", prev.qualification_mismatch if prev else False)
        ver = c.checkbox("Model-version mismatch", prev.version_mismatch if prev else False)
        rationale = st.text_input("Short rationale", prev.rationale if prev and prev.rationale else "")
        if st.form_submit_button("Save", type="primary"):
            try:
                new = Annotation(pair_id=pid, annotator_id=ann, relevance=rel,
                                 alignment_label=label if not (rel == 0 and label != "insufficient") else "insufficient",
                                 alignment_score=None if label == "insufficient" else float(score), mixed_evidence=mixed,
                                 confidence=conf, source_quality=sq, qualification_mismatch=qual, version_mismatch=ver,
                                 rationale=rationale or None, annotated_at=datetime.now(timezone.utc))
            except ValidationError as e:
                st.error(str(e))
                st.stop()
            mine[pid] = new
            write_models(out_dir / f"{ann}.jsonl", list(mine.values()))
            clear_caches()
            st.success("Saved.")
            st.rerun()

elif mode == "Progress":
    anns = s.annotations() if not s.is_synthetic else [a for k in asg for a in load_mine(k).values()]
    pr = progress(asg, anns)
    st.dataframe(pd.DataFrame(pr.get("per_annotator", pr)).T if isinstance(pr, dict) else pr, width="stretch")
    ag = read_json(d / "agreement.json")
    if ag:
        st.markdown("##### Inter-annotator agreement (last `import-annotations` run)"
                    + (" — SYNTHETIC simulated annotators" if s.is_synthetic else ""))
        st.json(ag, expanded=False)

elif mode.startswith("Disagreements"):
    anns = s.annotations()
    dis = disagreements(anns)
    st.markdown(f"**{len(dis)}** double-annotated pairs disagree on the alignment class or relevance.")
    st.caption("Adjudication: fill `final_*` columns in `adjudication_todo.csv`, save as `adjudication.csv`, then run "
               "`python -m modellens.cli import-annotations`. Original independent annotations are always kept.")
    by = {}
    for a in anns:
        by.setdefault(a.pair_id, []).append(a)
    for pid in dis[:50]:
        p = pairs.get(pid)
        if not p:
            continue
        with st.expander(f"{pid} — {p.claim_text[:90]}"):
            st.markdown(f"**Claim:** {p.claim_text}\n\n**Evidence:** {p.evidence_text}")
            st.dataframe(pd.DataFrame([{"annotator": a.annotator_id, "relevance": a.relevance, "label": a.alignment_label,
                                        "score": a.alignment_score, "rationale": a.rationale} for a in by[pid]]),
                         hide_index=True, width="stretch")

else:
    st.markdown("**Export** assignment sheets (no predictions) — already in "
                f"`{(d / 'assignments').relative_to(s.paths.root) if (d / 'assignments').is_relative_to(s.paths.root) else d}`")
    ann = st.selectbox("Annotator sheet", sorted(asg), key="exp_ann")
    f = d / "assignments" / f"{ann}.csv"
    if f.exists():
        st.download_button(f"Download {ann}.csv", f.read_bytes(), file_name=f"{ann}.csv", mime="text/csv")
    st.markdown("**Import** a completed sheet")
    up = st.file_uploader("Completed CSV (same columns as the export)", type="csv")
    who = st.selectbox("Annotator of uploaded sheet", sorted(asg), key="imp_ann")
    if up is not None and st.button("Import"):
        if s.is_synthetic:
            st.error("Importing is disabled in demo mode (synthetic data). Switch to research mode.")
        else:
            target = d / "completed_csv" / f"{who}.csv"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(up.getvalue())
            from modellens.workflows import import_annotations

            res = import_annotations(cfg())
            clear_caches()
            st.json(res, expanded=False)
