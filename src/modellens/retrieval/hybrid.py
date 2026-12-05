"""Hybrid retrieval via Reciprocal Rank Fusion: RRF(d) = sum_m 1 / (k + rank_m(d))."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from modellens.retrieval.base import Retriever
from modellens.schemas import Evidence, RetrievalResult


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked id lists. Ties are broken by id for determinism."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for r, did in enumerate(ranking, 1):
            scores[did] = scores.get(did, 0.0) + 1.0 / (k + r)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridRetriever(Retriever):
    name = "hybrid"

    def __init__(self, evidence: list[Evidence], retrievers: list[Retriever], rrf_k: int = 60, depth: int = 50,
                 reranker=None):
        super().__init__(evidence)
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.depth = depth
        self.reranker = reranker

    def scores(self, query: str) -> np.ndarray:  # fused over the full corpus (used rarely)
        id_pos = {e.evidence_id: i for i, e in enumerate(self.evidence)}
        out = np.zeros(len(self.evidence))
        rankings = [[r.evidence_id for r in ret.search(query, k=self.depth)] for ret in self.retrievers]
        for did, s in rrf_fuse(rankings, self.rrf_k):
            out[id_pos[did]] = s
        return out

    def search(self, query: str, k: int = 10, source_type: str | None = None,
               model_ids: Iterable[str] | None = None, query_id: str | None = None,
               include_unattributed: bool = False) -> list[RetrievalResult]:
        rankings = [
            [r.evidence_id for r in ret.search(query, k=self.depth, source_type=source_type, model_ids=model_ids,
                                               include_unattributed=include_unattributed)]
            for ret in self.retrievers
        ]
        fused = rrf_fuse(rankings, self.rrf_k)
        id_pos = {e.evidence_id: i for i, e in enumerate(self.evidence)}
        results = [self._result(id_pos[did], r + 1, s, query_id) for r, (did, s) in enumerate(fused)]
        if self.reranker is not None:
            results = self.reranker.rerank(query, results)
        return results[:k]
