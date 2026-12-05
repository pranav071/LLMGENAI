"""Experiment 2 — claim-evidence alignment evaluation.

Each method is calibrated on the DEV split only (thresholds / graded-score mapping) and
evaluated once on the held-out TEST split. Graded metrics use only test pairs with a valid human
graded score (coverage is reported). Error-analysis tags are heuristic and transparent.
"""

from __future__ import annotations

import re

import numpy as np

from modellens.alignment.runner import MethodUnavailable, build_method
from modellens.evaluation import MissingGoldData
from modellens.evaluation.metrics import LABELS, bootstrap_ci, classification_metrics, graded_metrics
from modellens.storage import DataStore
from modellens.utils.io import write_json, write_jsonl
from modellens.utils.logging import get_logger
from modellens.utils.runs import RunTimer, base_manifest, new_run_dir, write_manifest

log = get_logger(__name__)
NUM = re.compile(r"\d+(?:\.\d+)?")


def error_tags(pair, gold_label: str, pred_label: str, store: DataStore, sim: float | None = None) -> list[str]:
    tags = []
    c, e = pair.claim_text.lower(), pair.evidence_text.lower()
    if re.search(r"\b(not|no|never|fails?|worse|below|cannot|didn'?t|isn'?t)\b", e):
        tags.append("negation")
    cn, en = set(NUM.findall(c)), set(NUM.findall(e))
    if cn and en and not (cn & en):
        tags.append("numerical_mismatch")
    claim = store.claim_index.get(pair.claim_id)
    if claim and claim.benchmark and claim.benchmark.lower() not in e:
        tags.append("different_benchmark")
    ev = store.evidence_index.get(pair.evidence_id)
    if ev and pair.model_id not in ev.model_ids:
        tags.append("different_model_version")
    if re.search(r"\b(gpu|gb|quantiz|\d+-bit|laptop|hardware)\b", e):
        tags.append("hardware_conditions")
    if claim and claim.claim_type == "capability" and not claim.numeric_values:
        tags.append("ambiguous_provider_claim")
    if pair.mixed_evidence:
        tags.append("mixed_evidence")
    if len(e.split()) < 15:
        tags.append("insufficient_context")
    if pair.source_type == "public":
        tags.append("public_anecdotal")
    if gold_label == "contradiction" and sim is not None and sim >= 0.6:
        tags.append("high_similarity_contradiction")
    return tags


def run(cfg: dict, methods: list[str] | None = None) -> dict:
    store = DataStore(cfg)
    gold = [p for p in store.adjudicated_pairs() if p.alignment_label is not None]
    test = [p for p in gold if p.split == "test"]
    dev = [p for p in gold if p.split == "dev"]
    if not test:
        raise MissingGoldData("No adjudicated TEST pairs. Annotate and import annotations first; "
                              "the evaluation will not run on unlabelled or synthetic-free placeholders.")
    methods = methods or ["embedding", "nli", "llm_judge", "finetuned"]
    run_id, run_dir = new_run_dir(store.paths.results, "alignment", store.mode)
    results, versions, skipped, calibration = {}, {}, {}, {}
    sims = {}
    with RunTimer() as timer:
        for m in methods:
            try:
                aligner = build_method(cfg, m, store)
            except MethodUnavailable as e:
                skipped[m] = str(e)
                continue
            if dev and hasattr(aligner, "calibrate"):
                calibration[m] = aligner.calibrate(dev)
            preds = aligner.predict(test)
            versions[m] = aligner.version
            if m == "embedding":
                sims = {p.pair_id: p.raw_similarity for p in preds}
            write_jsonl(run_dir / f"predictions_{m}.jsonl", preds)
            gl = [p.alignment_label for p in test]
            pl = [p.label for p in preds]
            cls = classification_metrics(gl, pl)
            pairs_idx = list(range(len(test)))
            boot = cfg["evaluation"]["alignment"]["bootstrap_samples"]
            from sklearn.metrics import f1_score

            cls["macro_f1_ci95"] = bootstrap_ci(pairs_idx, lambda idx, gl=gl, pl=pl: f1_score([gl[i] for i in idx], [pl[i] for i in idx],
                                                                                 labels=LABELS, average="macro", zero_division=0),
                                                boot, seed=cfg["seed"])
            cls["accuracy_ci95"] = bootstrap_ci(pairs_idx, lambda idx, gl=gl, pl=pl: float(np.mean([gl[i] == pl[i] for i in idx])),
                                                boot, seed=cfg["seed"])
            eligible = [(g.alignment_score, p.alignment_score) for g, p in zip(test, preds)
                        if g.alignment_score is not None and p.alignment_score is not None]
            gr = graded_metrics([a for a, _ in eligible], [b for _, b in eligible])
            gr["coverage"] = {"gold_graded": sum(1 for g in test if g.alignment_score is not None),
                              "both_graded": len(eligible)}
            errors = []
            for g, p in zip(test, preds):
                if g.alignment_label != p.label:
                    errors.append({"pair_id": g.pair_id, "gold": g.alignment_label, "pred": p.label,
                                   "claim": g.claim_text, "evidence": g.evidence_text, "source_type": g.source_type,
                                   "tags": error_tags(g, g.alignment_label, p.label, store, sims.get(g.pair_id))})
            tag_counts: dict[str, int] = {}
            for e in errors:
                for t in e["tags"]:
                    tag_counts[t] = tag_counts.get(t, 0) + 1
            results[m] = {"classification": cls, "graded": gr, "n_errors": len(errors), "error_tag_counts": tag_counts,
                          "error_examples": errors[:15]}
            log.info("%s: macro-F1 %.3f on %d test pairs", m, cls["macro_f1"], len(test))
    from collections import Counter

    summary = {"split_sizes": {"dev": len(dev), "test": len(test)},
               "test_label_distribution": dict(Counter(p.alignment_label for p in test)),
               "label_provenance": sorted({str(p.label_provenance) for p in test}), "methods": results,
               "skipped_methods": skipped, "calibration_on_dev": calibration}
    write_json(run_dir / "metrics.json", summary)
    _table(results).to_csv(run_dir / "metrics.csv", index=False)
    _plot_confusions(results, run_dir)
    man = base_manifest("alignment", run_id, cfg, store.paths.root, split="test", models=versions,
                        prompt_versions={"llm_judge": cfg["alignment"]["llm_judge"]["prompt_version"]},
                        hyperparameters={"calibration": "dev split only", "nli_max_length": cfg["alignment"]["nli"]["max_length"]},
                        execution_time_s=timer.elapsed, metrics_file="metrics.json",
                        sample_counts=summary["split_sizes"] | {"test_labels": summary["test_label_distribution"]},
                        known_limitations=["Embedding similarity cannot express contradiction by construction.",
                                           "LLM-judge confidence is self-reported."]
                        + (["SYNTHETIC demo fixture labels: numbers are smoke-test outputs, not findings."] if store.is_synthetic else []))
    write_manifest(run_dir, man)
    return {"run_id": run_id, "dir": str(run_dir), "summary": {k: v for k, v in summary.items() if k != "methods"},
            "macro_f1": {m: r["classification"]["macro_f1"] for m, r in results.items()}}


def _table(results: dict):
    import pandas as pd

    rows = []
    for m, r in results.items():
        c, g = r["classification"], r["graded"]
        rows.append({"method": m, "n": c["n"], "accuracy": c["accuracy"], "macro_precision": c["macro_precision"],
                     "macro_recall": c["macro_recall"], "macro_f1": c["macro_f1"], "weighted_f1": c["weighted_f1"],
                     "macro_f1_ci_lo": c["macro_f1_ci95"][0], "macro_f1_ci_hi": c["macro_f1_ci95"][1],
                     "graded_n": g.get("n"), "mae": g.get("mae"), "rmse": g.get("rmse"), "spearman": g.get("spearman")})
    return pd.DataFrame(rows)


def _plot_confusions(results: dict, run_dir) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not results:
        return
    fig, axes = plt.subplots(1, len(results), figsize=(3.6 * len(results), 3.4), squeeze=False)
    for ax, (m, r) in zip(axes[0], results.items()):
        cm = np.array(r["classification"]["confusion_matrix"]["matrix"])
        ax.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="black" if cm[i, j] < cm.max() / 2 else "white")
        ax.set_xticks(range(3), ["sup", "con", "ins"])
        ax.set_yticks(range(3), ["sup", "con", "ins"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("gold")
        ax.set_title(f"{m} (macro-F1 {r['classification']['macro_f1']:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(run_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)
