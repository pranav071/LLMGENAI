from pathlib import Path

import pandas as pd
import streamlit as st
from components.common import banner, current_mode, latest, not_evaluated, require_data, runs, setup_page

from modellens.utils.io import read_json, read_jsonl

setup_page("Research Experiments")
banner()
s = require_data()
mode = current_mode()
st.caption("Only results saved by `python -m modellens.cli evaluate` are shown. Nothing is filled in by hand. "
           + ("**Demo-mode runs use the synthetic fixture: they are smoke tests, not findings.**" if s.is_synthetic else ""))


def manifest_box(m: dict) -> None:
    with st.expander("Run manifest (configuration, seed, data version, hardware)"):
        st.json({k: v for k, v in m.items() if not k.startswith("_")}, expanded=False)


def ci(m: dict) -> str:
    if not isinstance(m, dict):
        return "—" if m is None else f"{m:.3f}"
    if m.get("mean") is None:
        return "—"
    lo, hi = (m.get("ci95") or [None, None])
    return f"{m['mean']:.3f}" + (f" [{lo:.2f}, {hi:.2f}]" if lo is not None else "")


tabs = st.tabs(["Exp 1 · Retrieval", "Exp 2 · Alignment", "Exp 3 · Recommendation", "Ablations", "Methodology", "All runs"])

with tabs[0]:
    m, met = latest("retrieval")
    if not m:
        not_evaluated("no completed retrieval run.", f"python -m modellens.cli --mode {mode} evaluate --experiment retrieval")
    else:
        st.markdown(f"Run `{m['experiment_id']}` · {m.get('timestamp', '')}")
        summary = met.get("summary", met)
        for subset, block in summary.items():
            if not isinstance(block, dict) or "methods" not in block:
                continue
            st.markdown(f"**Subset: {subset}** — {block['n_queries']} queries, {block['n_judged_pairs']} judged pairs")
            rows = [{"method": meth, **{k: ci(v) for k, v in d["overall"].items()}} for meth, d in block["methods"].items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            bst = [{"method": meth, "source_type": st_, **{k: ci(v) for k, v in vals.items()}}
                   for meth, d in block["methods"].items() for st_, vals in (d.get("by_source_type") or {}).items()]
            if bst:
                with st.expander(f"{subset}: per source type"):
                    st.dataframe(pd.DataFrame(bst), hide_index=True, width="stretch")
        png = Path(m["_dir"]) / "retrieval_comparison.png"
        if png.exists():
            st.image(str(png))
        st.caption("Recall@k is recall relative to the judged pool (unjudged passages excluded), not exhaustive recall.")
        fc = read_json(Path(m["_dir"]) / "failure_cases.json", [])
        if fc:
            with st.expander(f"Failure cases ({len(fc)})"):
                st.json(fc[:20], expanded=False)
        manifest_box(m)

with tabs[1]:
    m, met = latest("alignment")
    if not m:
        not_evaluated("no completed alignment run (requires gold labels).",
                      f"python -m modellens.cli --mode {mode} evaluate --experiment alignment")
    else:
        sz = met.get("split_sizes", {})
        st.markdown(f"Run `{m['experiment_id']}` · test pairs: {sz.get('test', '?')} · dev pairs (calibration only): "
                    f"{sz.get('dev', '?')} · test label distribution: {met.get('test_label_distribution')} · "
                    f"label provenance: {', '.join(met.get('label_provenance', []))}")
        if met.get("skipped_methods"):
            st.caption("Not run: " + "; ".join(f"**{k}** — {v}" for k, v in met["skipped_methods"].items()))
        rows = []
        for meth, d in met["methods"].items():
            c = d.get("classification", {})
            g = d.get("graded", {})
            rows.append({"method": meth, "accuracy": c.get("accuracy"), "macro F1": c.get("macro_f1"),
                         "macro F1 95% CI": str([round(x, 3) for x in c.get("macro_f1_ci95", [])]) if c.get("macro_f1_ci95") else "—",
                         "weighted F1": c.get("weighted_f1"), "MAE": g.get("mae"), "Spearman": g.get("spearman"),
                         "graded coverage": g.get("coverage")})
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        png = Path(m["_dir"]) / "confusion_matrices.png"
        if png.exists():
            st.image(str(png))
        for meth, d in met["methods"].items():
            pc = d.get("classification", {}).get("per_class")
            if pc:
                with st.expander(f"{meth}: per-class metrics and error tags"):
                    st.dataframe(pd.DataFrame(pc).T.round(3), width="stretch")
                    if d.get("error_tag_counts"):
                        st.markdown("Error-analysis tags (heuristic)")
                        st.json(d["error_tag_counts"], expanded=False)
                    if d.get("error_examples"):
                        st.dataframe(pd.DataFrame(d["error_examples"]).astype(str), hide_index=True, width="stretch")
        st.caption("Embedding similarity measures relatedness, not agreement: it is not expected to detect contradiction.")
        manifest_box(m)

for tab, exp, label in ((tabs[2], "recommendations", "recommendation"), (tabs[3], "ablations", "ablations")):
    with tab:
        m, met = latest(exp)
        if not m:
            not_evaluated(f"no completed {label} run (requires scenario gold).",
                          f"python -m modellens.cli --mode {mode} evaluate --experiment {label}")
            continue
        st.markdown(f"Run `{m['experiment_id']}` · scenarios: {met.get('n_scenarios', '?')}")
        rows = [{"system": k, **{kk: (str([round(x, 2) for x in vv]) if isinstance(vv, list) else vv)
                                 for kk, vv in v.items() if not isinstance(vv, dict)}}
                for k, v in met["systems"].items()]
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        if met.get("paired_tests"):
            with st.expander("Paired comparisons (exact McNemar on top-1)"):
                st.json(met["paired_tests"], expanded=False)
        if met.get("skipped_systems") or met.get("skipped"):
            st.warning(f"Skipped systems: {met.get('skipped_systems') or met.get('skipped')}")
        hr = met.get("human_rated")
        st.markdown("**Human-rated metrics** (faithfulness, usefulness, qualification preservation): "
                    + ("see below" if isinstance(hr, dict) and hr.get("status") != "not evaluated" else "_Not evaluated_ — "
                       "complete the blinded sheet `human_rating_sheet.csv` in the run folder."))
        if isinstance(hr, dict) and hr.get("status") != "not evaluated":
            st.json(hr, expanded=False)
        out = Path(m["_dir"]) / "outputs.jsonl"
        if out.exists():
            with st.expander("Per-scenario outputs"):
                st.dataframe(pd.DataFrame(read_jsonl(out)).astype(str), width="stretch")
        manifest_box(m)

with tabs[4]:
    doc = Path(__file__).resolve().parents[2] / "docs" / "evaluation_protocol.md"
    st.markdown(doc.read_text() if doc.exists() else "See docs/evaluation_protocol.md")

with tabs[5]:
    allr = [r for e in ("retrieval", "alignment", "recommendations", "ablations") for r in runs(e)]
    if allr:
        st.dataframe(pd.DataFrame([{k: r.get(k) for k in ("experiment_id", "experiment", "data_mode", "timestamp",
                                                          "status", "git_commit", "seed", "dataset_version")}
                                   for r in allr]), hide_index=True, width="stretch")
    else:
        st.caption("No runs yet.")
