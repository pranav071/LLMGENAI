from __future__ import annotations

from modellens.config import get_paths
from modellens.retrieval.base import Retriever
from modellens.retrieval.bm25 import BM25Retriever
from modellens.retrieval.embeddings import Embedder, EmbeddingUnavailable
from modellens.schemas import Evidence
from modellens.utils.logging import get_logger

log = get_logger(__name__)


def make_embedder(cfg: dict) -> Embedder:
    d = cfg["retrieval"]["dense"]
    return Embedder(d["model"], device=cfg.get("device", "auto"), batch_size=d["batch_size"],
                    normalize=d["normalize"], cache_dir=get_paths(cfg).indexes)


def build_retriever(cfg: dict, evidence: list[Evidence], method: str = "hybrid", strict: bool = False) -> Retriever:
    """method in {bm25, dense, hybrid}. If dense is unavailable and strict=False, hybrid degrades to BM25
    (logged, and the returned retriever's ``name`` reflects the method actually used)."""
    r = cfg["retrieval"]
    bm25 = BM25Retriever(evidence, k1=r["bm25"]["k1"], b=r["bm25"]["b"])
    if method == "bm25":
        return bm25
    try:
        from modellens.retrieval.dense import DenseRetriever

        dense = DenseRetriever(evidence, make_embedder(cfg), index_dir=get_paths(cfg).indexes)
    except (EmbeddingUnavailable, ImportError) as e:
        if strict:
            raise
        log.warning("dense retrieval unavailable (%s); falling back to BM25", e)
        return bm25
    if method == "dense":
        return dense
    if method != "hybrid":
        raise ValueError(f"unknown retrieval method {method!r}")
    from modellens.retrieval.hybrid import HybridRetriever

    reranker = None
    if r["reranker"]["enabled"]:
        from modellens.retrieval.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker(r["reranker"]["model"], cfg.get("device", "auto"))
    return HybridRetriever(evidence, [bm25, dense], rrf_k=r["hybrid"]["rrf_k"], depth=r["hybrid"]["candidate_depth"],
                           reranker=reranker)
