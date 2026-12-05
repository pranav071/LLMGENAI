"""Optional cross-encoder reranker (disabled by default: retrieval.reranker.enabled)."""

from __future__ import annotations

from modellens.schemas import RetrievalResult
from modellens.utils.device import resolve_device


class CrossEncoderReranker:
    def __init__(self, model: str, device: str = "auto"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model, device=resolve_device(device))

    def rerank(self, query: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
        if not results:
            return results
        scores = self.model.predict([(query, r.evidence_text) for r in results])
        order = sorted(range(len(results)), key=lambda i: (-float(scores[i]), results[i].evidence_id))
        out = []
        for rank, i in enumerate(order, 1):
            out.append(results[i].model_copy(update={"rank": rank, "score": float(scores[i]),
                                                     "method": results[i].method + "+rerank"}))
        return out
