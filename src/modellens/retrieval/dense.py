"""Dense semantic retrieval: Sentence-Transformer embeddings + FAISS inner-product index.

Embeddings are L2-normalised so inner product == cosine similarity. The FAISS index and the id
order are persisted under artifacts/indexes/<mode>/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from modellens.retrieval.base import Retriever
from modellens.retrieval.embeddings import Embedder
from modellens.schemas import Evidence


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, evidence: list[Evidence], embedder: Embedder, index_dir: Path | None = None):
        super().__init__(evidence)
        self.embedder = embedder
        self.index_dir = index_dir
        self.index = None
        self._vecs: np.ndarray | None = None
        self._build()

    def _build(self) -> None:
        import faiss

        ids = [e.evidence_id for e in self.evidence]
        if self.index_dir:
            ip, mp = self.index_dir / "dense.faiss", self.index_dir / "dense_ids.json"
            if ip.exists() and mp.exists():
                meta = json.loads(mp.read_text())
                if meta.get("ids") == ids and meta.get("model") == self.embedder.model_name:
                    self.index = faiss.read_index(str(ip))
                    self._vecs = self.index.reconstruct_n(0, self.index.ntotal) if self.index.ntotal else None
                    return
        vecs = self.embedder.encode([e.evidence_text for e in self.evidence]) if self.evidence else np.zeros((0, 384))
        dim = vecs.shape[1] if vecs.size else 384
        self.index = faiss.IndexFlatIP(dim)
        if vecs.size:
            self.index.add(vecs.astype(np.float32))
        self._vecs = vecs.astype(np.float32) if vecs.size else None
        if self.index_dir:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.index, str(self.index_dir / "dense.faiss"))
            (self.index_dir / "dense_ids.json").write_text(json.dumps({"model": self.embedder.model_name, "ids": ids}))

    def scores(self, query: str) -> np.ndarray:
        n = len(self.evidence)
        if n == 0:
            return np.zeros(0)
        q = self.embedder.encode([query]).astype(np.float32)[0]
        # Every candidate is scored (the hybrid fuses full rankings), so the exact flat inner-product
        # search is a single matrix-vector product. It is done in NumPy rather than with index.search:
        # on macOS faiss and torch load separate OpenMP runtimes and a threaded faiss search after torch
        # aborts the process (OMP Error #15). Results are identical to IndexFlatIP.
        return (self._vecs @ q).astype(np.float64)
