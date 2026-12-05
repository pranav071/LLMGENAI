"""Metric implementations: retrieval (P@k, R@k, MRR, nDCG), classification, graded, bootstrap CIs,
paired tests."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

LABELS = ["support", "contradiction", "insufficient"]


# ---------------------------------------------------------------- retrieval
def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for d in ranked[:k] if d in relevant) / k


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    return sum(1 for d in ranked[:k] if d in relevant) / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], gains: dict[str, float], k: int) -> float | None:
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    if idcg <= 0:
        return None
    dcg = sum((2 ** gains.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    return dcg / idcg


# ---------------------------------------------------------------- classification / regression
def classification_metrics(gold: list[str], pred: list[str]) -> dict:
    if not gold:
        return {"n": 0}
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=LABELS, zero_division=0)
    return {
        "n": len(gold),
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(gold, pred, labels=LABELS, average="weighted", zero_division=0)),
        "per_class": {lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, lab in enumerate(LABELS)},
        "confusion_matrix": {"labels": LABELS, "matrix": confusion_matrix(gold, pred, labels=LABELS).tolist()},
        "gold_distribution": {lab: int(sum(g == lab for g in gold)) for lab in LABELS},
    }


def graded_metrics(gold: list[float], pred: list[float]) -> dict:
    n = len(gold)
    if n == 0:
        return {"n": 0}
    g, p = np.asarray(gold, float), np.asarray(pred, float)
    out = {"n": n, "mae": float(np.abs(g - p).mean()), "rmse": float(np.sqrt(((g - p) ** 2).mean()))}
    if n >= 3 and np.std(g) > 0 and np.std(p) > 0:
        out["spearman"] = float(spearmanr(g, p).statistic)
        out["pearson"] = float(pearsonr(g, p).statistic)
    else:
        out["spearman"] = out["pearson"] = None
    return out


# ---------------------------------------------------------------- uncertainty
def bootstrap_ci(values: Sequence, stat: Callable[[Sequence], float], n_boot: int = 1000, ci: float = 0.95,
                 seed: int = 13) -> tuple[float | None, float | None]:
    vals = list(values)
    if len(vals) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(vals), len(vals))
        try:
            v = stat([vals[i] for i in idx])
        except (ValueError, ZeroDivisionError):
            continue
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            stats.append(v)
    if not stats:
        return None, None
    lo, hi = np.percentile(stats, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(lo), float(hi)


def mean_or_none(xs: Sequence[float | None]) -> float | None:
    v = [x for x in xs if x is not None]
    return float(np.mean(v)) if v else None


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict:
    """Exact McNemar test on paired binary outcomes (same scenarios)."""
    b = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    c = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)
    n = b + c
    p = float(binomtest(b, n, 0.5).pvalue) if n > 0 else 1.0
    return {"a_only": b, "b_only": c, "p_value": p}
