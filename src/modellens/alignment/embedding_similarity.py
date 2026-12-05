"""Approach 1 — embedding cosine-similarity baseline.

Cosine similarity measures SEMANTIC RELATEDNESS, not agreement. "X scores 88%" and "X scores 38%"
are highly similar. This baseline therefore only separates related ("support") from unrelated
("insufficient") passages and never predicts "contradiction" — a documented, expected weakness
that Experiment 2 is designed to expose.
"""

from __future__ import annotations

import numpy as np

from modellens.alignment.base import AlignmentMethod
from modellens.alignment.calibration import LinearMap, assert_no_test, fit_linear, fit_threshold
from modellens.retrieval.embeddings import Embedder
from modellens.schemas import AlignmentPrediction, ClaimEvidencePair


class EmbeddingSimilarityAligner(AlignmentMethod):
    name = "embedding"

    def __init__(self, embedder: Embedder, threshold: float = 0.5, score_map: LinearMap | None = None):
        self.embedder = embedder
        self.threshold = threshold
        self.score_map = score_map or LinearMap(a=10.0, b=0.0)
        self.version = embedder.model_name

    def similarities(self, pairs: list[ClaimEvidencePair]) -> np.ndarray:
        if not pairs:
            return np.zeros(0)
        c = self.embedder.encode([p.claim_text for p in pairs])
        e = self.embedder.encode([p.evidence_text for p in pairs])
        c = c / np.linalg.norm(c, axis=1, keepdims=True).clip(1e-9)
        e = e / np.linalg.norm(e, axis=1, keepdims=True).clip(1e-9)
        return (c * e).sum(axis=1)

    def calibrate(self, dev_pairs: list[ClaimEvidencePair]) -> dict:
        """Fit the relatedness threshold and the 0-10 mapping on DEV gold labels only."""
        assert_no_test(dev_pairs)
        labelled = [p for p in dev_pairs if p.alignment_label is not None]
        sims = self.similarities(labelled)
        self.threshold = fit_threshold(list(map(float, sims)), [p.alignment_label != "insufficient" for p in labelled])
        graded = [(float(s), p.alignment_score) for s, p in zip(sims, labelled) if p.alignment_score is not None]
        self.score_map = fit_linear([g[0] for g in graded], [g[1] for g in graded], self.score_map)
        return {"threshold": self.threshold, "score_map": self.score_map.to_dict(), "n_dev": len(labelled)}

    def predict(self, pairs: list[ClaimEvidencePair]) -> list[AlignmentPrediction]:
        sims = self.similarities(pairs)
        out = []
        for p, s in zip(pairs, sims):
            related = s >= self.threshold
            out.append(self._pred(p, label="support" if related else "insufficient",
                                  alignment_score=self.score_map(float(s)) if related else None,
                                  confidence=None, raw_similarity=float(s),
                                  rationale="cosine similarity (relatedness only, cannot detect contradiction)"))
        return out
