"""Experiment 1 — retrieval evaluation (BM25 vs dense vs hybrid RRF).

Queries are claims; relevance judgments are the adjudicated human relevance labels of pooled
candidate pairs (pool = union of top results from all three methods). Recall@k is recall
RELATIVE TO THE JUDGED POOL. With ``unjudged_policy=exclude`` unjudged passages are removed from
each ranked list before scoring (condensed-list evaluation); with ``nonrelevant`` they count as
non-relevant. Retrieval has no tuned parameters here, so all gold queries may be used; the
headline numbers are reported on the test split and on all gold queries.
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from modellens.evaluation import MissingGoldData
from modellens.evaluation.metrics import (
    bootstrap_ci,
    mean_or_none,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from modellens.preprocessing.model_mentions import ModelMatcher
from modellens.retrieval.factory import build_retriever
from modellens.storage import DataStore
from modellens.utils.io import write_json, write_jsonl
from modellens.utils.runs import RunTimer, base_manifest, new_run_dir, write_manifest


def _query_metrics(ranked: list[str], judged: dict[str, int], thr: int, ks: list[int], policy: str) -> dict:
    if policy == "exclude":
        ranked = [d for d in ranked if d in judged]
    relevant = {d for d, r in judged.items() if r >= thr}
    m = {f"P@{k}": precision_at_k(ranked, relevant, k) for k in ks}
    m.update({f"R@{k}": recall_at_k(ranked, relevant, k) for k in ks})
    m["MRR"] = reciprocal_rank(ranked, relevant)
    m["nDCG@5"] = ndcg_at_k(ranked, {d: float(r) for d, r in judged.items()}, 5)
    m["n_relevant"] = len(relevant)
    return m


def run(cfg: dict, split: str = "test") -> dict:
    store = DataStore(cfg)
    gold = store.adjudicated_pairs()
    gold = [p for p in gold if p.relevance_label is not None]
    if not gold:
        raise MissingGoldData("No adjudicated relevance judgments. Annotate pairs first "
                              "(export-annotations -> annotate -> import-annotations).")
    ecfg = cfg["evaluation"]["retrieval"]
    ks, thr, policy = ecfg["ks"], ecfg["relevance_threshold"], ecfg["unjudged_policy"]
    matcher = ModelMatcher(store.models)
    run_id, run_dir = new_run_dir(store.paths.results, "retrieval", store.mode)
    methods = {}
    for m in ("bm25", "dense", "hybrid"):
        r = build_retriever(cfg, store.evidence, m)
        if r.name == m:
            methods[m] = r
    if "dense" not in methods:
        methods.pop("hybrid", None)
    per_query, summary = [], {}
    with RunTimer() as timer:
        for subset in ([split, "all"] if split != "all" else ["all"]):
            pairs = gold if subset == "all" else [p for p in gold if p.split == subset]
            judged: dict[str, dict[str, int]] = defaultdict(dict)
            meta: dict[str, dict] = {}
            for p in pairs:
                judged[p.claim_id][p.evidence_id] = p.relevance_label
                meta[p.claim_id] = {"category": p.category, "model_id": p.model_id}
            queries = [c for c in sorted(judged) if any(v >= thr for v in judged[c].values())]
            summary[subset] = {"n_queries": len(queries), "n_judged_pairs": len(pairs), "methods": {}}
            for name, ret in methods.items():
                rows = []
                for cid in queries:
                    claim = store.claim_index[cid]
                    for stype in (None, "expert", "public"):
                        t0 = time.perf_counter()
                        res = ret.search(claim.claim_text, k=max(ks), source_type=stype,
                                         model_ids=matcher.related(claim.model_id), query_id=cid)
                        lat = (time.perf_counter() - t0) * 1000
                        jd = {d: r for d, r in judged[cid].items()
                              if stype is None or store.evidence_index[d].source_type == stype}
                        if stype and not any(v >= thr for v in jd.values()):
                            continue
                        qm = _query_metrics([r.evidence_id for r in res], jd, thr, ks, policy)
                        rows.append({"subset": subset, "method": name, "claim_id": cid, "source_type": stype or "all",
                                     "category": meta[cid]["category"], "latency_ms": lat, **qm,
                                     "ranked": [r.evidence_id for r in res]})
                per_query += rows
                allrows = [r for r in rows if r["source_type"] == "all"]
                agg = {}
                for metric in [f"P@{k}" for k in ks] + [f"R@{k}" for k in ks] + ["MRR", "nDCG@5", "latency_ms"]:
                    vals = [r[metric] for r in allrows if r[metric] is not None]
                    lo, hi = bootstrap_ci(vals, np.mean, cfg["evaluation"]["alignment"]["bootstrap_samples"], seed=cfg["seed"])
                    agg[metric] = {"mean": mean_or_none(vals), "ci95": [lo, hi], "n": len(vals)}
                by_st = {st: {m: mean_or_none([r[m] for r in rows if r["source_type"] == st]) for m in ("P@5", "R@5", "MRR")}
                         for st in ("expert", "public")}
                by_cat = defaultdict(list)
                for r in allrows:
                    by_cat[r["category"]].append(r["P@5"])
                summary[subset]["methods"][name] = {"overall": agg, "by_source_type": by_st,
                                                    "by_category_P@5": {k: mean_or_none(v) for k, v in by_cat.items()}}
    failures = [r for r in per_query if r["method"] == "hybrid" and r["source_type"] == "all" and r["P@5"] == 0][:20]
    write_jsonl(run_dir / "per_query.jsonl", per_query)
    write_json(run_dir / "metrics.json", summary)
    write_json(run_dir / "failure_cases.json", failures)
    _table(summary).to_csv(run_dir / "metrics.csv", index=False)
    man = base_manifest("retrieval", run_id, cfg, store.paths.root, split=split,
                        models={"dense": cfg["retrieval"]["dense"]["model"]},
                        hyperparameters={"bm25": cfg["retrieval"]["bm25"], "rrf_k": cfg["retrieval"]["hybrid"]["rrf_k"],
                                         "ks": ks, "relevance_threshold": thr, "unjudged_policy": policy},
                        execution_time_s=timer.elapsed, metrics_file="metrics.json", predictions_file="per_query.jsonl",
                        sample_counts={s: {"queries": v["n_queries"], "judged_pairs": v["n_judged_pairs"]} for s, v in summary.items()},
                        known_limitations=["Recall is relative to the judged pool (not exhaustive judgments).",
                                           "Pool built from the same three methods being compared (pooling bias toward them, equal across methods)."]
                        + (["SYNTHETIC demo fixture: numbers are smoke-test outputs, not findings."] if store.is_synthetic else []))
    write_manifest(run_dir, man)
    _plot(summary, run_dir)
    return {"run_id": run_id, "dir": str(run_dir), "summary": summary}


def _table(summary: dict):
    import pandas as pd

    rows = []
    for subset, s in summary.items():
        for m, d in s["methods"].items():
            row = {"subset": subset, "method": m, "n_queries": s["n_queries"]}
            for k, v in d["overall"].items():
                row[k] = v["mean"]
                row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = v["ci95"]
            rows.append(row)
    return pd.DataFrame(rows)


def _plot(summary: dict, run_dir) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subset = next(iter(summary))
    methods = summary[subset]["methods"]
    if not methods:
        return
    metrics = ["P@1", "P@5", "R@5", "MRR", "nDCG@5"]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    w = 0.8 / len(methods)
    for i, (m, d) in enumerate(methods.items()):
        means = [d["overall"][k]["mean"] or 0 for k in metrics]
        err = [[(d["overall"][k]["mean"] or 0) - (d["overall"][k]["ci95"][0] or d["overall"][k]["mean"] or 0) for k in metrics],
               [(d["overall"][k]["ci95"][1] or d["overall"][k]["mean"] or 0) - (d["overall"][k]["mean"] or 0) for k in metrics]]
        ax.bar(np.arange(len(metrics)) + i * w, means, w, yerr=err, capsize=2, label=m)
    ax.set_xticks(np.arange(len(metrics)) + w * (len(methods) - 1) / 2, metrics)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Retrieval ({subset} split, n={summary[subset]['n_queries']} queries)")
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(run_dir / "retrieval_comparison.png", dpi=150)
    plt.close(fig)
