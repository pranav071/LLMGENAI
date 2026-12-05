from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

import numpy as np

from modellens.schemas import Evidence, RetrievalResult


class Retriever(ABC):
    """Common interface. ``search`` supports source-type and model-id metadata filters."""

    name: str = "base"

    def __init__(self, evidence: list[Evidence]):
        self.evidence = evidence
        self._stype = np.array([e.source_type for e in evidence])
        self._models = [set(e.model_ids) for e in evidence]

    def _mask(self, source_type: str | None, model_ids: Iterable[str] | None,
              include_unattributed: bool = False) -> np.ndarray:
        mask = np.ones(len(self.evidence), dtype=bool)
        if source_type:
            mask &= self._stype == source_type
        if model_ids is not None:
            allowed = set(model_ids)
            mask &= np.array([bool(ms & allowed) or (include_unattributed and not ms) for ms in self._models])
        return mask

    @abstractmethod
    def scores(self, query: str) -> np.ndarray:
        """Score every evidence passage for ``query`` (higher = more relevant)."""

    def search(self, query: str, k: int = 10, source_type: str | None = None,
               model_ids: Iterable[str] | None = None, query_id: str | None = None,
               include_unattributed: bool = False) -> list[RetrievalResult]:
        if not self.evidence:
            return []
        s = self.scores(query).astype(float)
        mask = self._mask(source_type, model_ids, include_unattributed)
        idx = np.where(mask)[0]
        if idx.size == 0:
            return []
        # stable tie-break on evidence_id for determinism
        order = sorted(idx, key=lambda i: (-s[i], self.evidence[i].evidence_id))[:k]
        return [self._result(i, r + 1, s[i], query_id) for r, i in enumerate(order)]

    def _result(self, i: int, rank: int, score: float, query_id: str | None) -> RetrievalResult:
        e = self.evidence[i]
        return RetrievalResult(query_id=query_id, evidence_id=e.evidence_id, evidence_text=e.evidence_text, rank=rank,
                               score=float(score), method=self.name, source_url=e.source_url,
                               source_type=e.source_type, model_ids=e.model_ids,
                               metadata={"category": e.category, "title": e.title, "quality_score": e.quality_score,
                                         "duplicate_of": e.duplicate_of, "synthetic": e.data_provenance == "synthetic_fixture"})
