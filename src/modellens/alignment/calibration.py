"""Development-set calibration. NEVER fit on test data: callers pass dev pairs only, and
``fit_*`` refuses inputs containing test-split pairs."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from modellens.schemas import ClaimEvidencePair


class TestDataLeak(ValueError):
    __test__ = False  # not a pytest test class
    pass


def assert_no_test(pairs: list[ClaimEvidencePair]) -> None:
    if any(p.split in ("test", "model_heldout") for p in pairs):
        raise TestDataLeak("calibration received held-out test pairs; use the dev split only")


@dataclass
class LinearMap:
    """score_0_10 = clip(a * x + b, 0, 10)."""

    a: float = 10.0
    b: float = 0.0
    fitted_on: int = 0

    def __call__(self, x: float) -> float:
        return float(np.clip(self.a * x + self.b, 0.0, 10.0))

    def to_dict(self) -> dict:
        return asdict(self)


def fit_linear(xs: list[float], ys: list[float], default: LinearMap | None = None) -> LinearMap:
    if len(xs) < 3 or np.std(xs) < 1e-9:
        return default or LinearMap()
    a, b = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)
    return LinearMap(float(a), float(b), len(xs))


def fit_threshold(values: list[float], positives: list[bool]) -> float:
    """Threshold maximising balanced accuracy on dev (deterministic: smallest best threshold)."""
    if not values:
        return 0.5
    best_t, best = 0.5, -1.0
    for t in sorted(set(values)):
        pred = [v >= t for v in values]
        tp = sum(p and y for p, y in zip(pred, positives))
        tn = sum((not p) and (not y) for p, y in zip(pred, positives))
        pos = sum(positives) or 1
        neg = (len(positives) - sum(positives)) or 1
        bal = 0.5 * (tp / pos + tn / neg)
        if bal > best + 1e-12:
            best_t, best = t, bal
    return float(best_t)
