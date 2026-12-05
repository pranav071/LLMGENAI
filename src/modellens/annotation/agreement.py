"""Inter-annotator agreement: Cohen's kappa (fixed annotator pairs), Krippendorff's alpha (whole team,
missing-data tolerant), and graded-score agreement (interval alpha, Spearman/Pearson, MAE)."""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score

from modellens.schemas import Annotation

LABEL_CODES = {"support": 0, "contradiction": 1, "insufficient": 2}


def _alpha(matrix: np.ndarray, level: str) -> float | None:
    try:
        import krippendorff
    except ImportError:
        return None
    if np.sum(~np.isnan(matrix)) < 2 or matrix.shape[1] < 2:
        return None
    try:
        return float(krippendorff.alpha(reliability_data=matrix, level_of_measurement=level))
    except (ValueError, ZeroDivisionError):
        return None


def agreement_report(annotations: list[Annotation]) -> dict:
    by_item: dict[str, dict[str, Annotation]] = defaultdict(dict)
    for a in annotations:
        by_item[a.pair_id][a.annotator_id] = a
    annotators = sorted({a.annotator_id for a in annotations})
    items = sorted(by_item)
    double = [i for i in items if len(by_item[i]) >= 2]
    rep: dict = {"n_annotations": len(annotations), "n_items": len(items), "n_double_annotated": len(double),
                 "annotators": annotators, "pairwise_cohen_kappa": {}, "provenance": sorted({a.label_provenance for a in annotations})}
    for a1, a2 in itertools.combinations(annotators, 2):
        common = [i for i in items if a1 in by_item[i] and a2 in by_item[i]]
        lab = [(by_item[i][a1].alignment_label, by_item[i][a2].alignment_label) for i in common
               if by_item[i][a1].alignment_label and by_item[i][a2].alignment_label]
        if len(lab) >= 5:
            x, y = zip(*lab)
            k = cohen_kappa_score(x, y) if len(set(x) | set(y)) > 1 else None
            rep["pairwise_cohen_kappa"][f"{a1}-{a2}"] = {"kappa": None if k is None or np.isnan(k) else round(float(k), 4),
                                                        "n": len(lab)}
    def mat(fn):
        m = np.full((len(annotators), len(items)), np.nan)
        for j, i in enumerate(items):
            for r, a in enumerate(annotators):
                if a in by_item[i]:
                    v = fn(by_item[i][a])
                    if v is not None:
                        m[r, j] = v
        return m
    rep["krippendorff_alpha_label_nominal"] = _alpha(mat(lambda a: LABEL_CODES.get(a.alignment_label)), "nominal")
    rep["krippendorff_alpha_relevance_ordinal"] = _alpha(mat(lambda a: a.relevance), "ordinal")
    rep["krippendorff_alpha_graded_interval"] = _alpha(mat(lambda a: a.alignment_score), "interval")
    g = [(by_item[i][x].alignment_score, by_item[i][y].alignment_score) for i in double
         for x, y in itertools.combinations(sorted(by_item[i]), 2)
         if by_item[i][x].alignment_score is not None and by_item[i][y].alignment_score is not None]
    if len(g) >= 3:
        a, b = map(np.array, zip(*g))
        rep["graded"] = {"n": len(g), "mae": round(float(np.abs(a - b).mean()), 4),
                         "spearman": round(float(spearmanr(a, b).statistic), 4) if np.std(a) and np.std(b) else None,
                         "pearson": round(float(pearsonr(a, b).statistic), 4) if np.std(a) and np.std(b) else None}
    lab_agree = [len({v.alignment_label for v in by_item[i].values()}) == 1 for i in double]
    rep["raw_label_agreement"] = round(float(np.mean(lab_agree)), 4) if lab_agree else None
    return rep
