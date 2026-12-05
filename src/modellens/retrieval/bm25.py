"""Okapi BM25 (lexical baseline) with configurable k1 / b, implemented with NumPy."""

from __future__ import annotations

import math
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

from modellens.retrieval.base import Retriever
from modellens.schemas import Evidence
from modellens.utils.text import tokenize


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, evidence: list[Evidence], k1: float = 1.5, b: float = 0.75):
        super().__init__(evidence)
        self.k1, self.b = k1, b
        docs = [tokenize(e.evidence_text + " " + (e.title or "")) for e in evidence]
        self.doc_len = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if len(docs) else 0.0
        self.tf: list[Counter] = [Counter(d) for d in docs]
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        # BM25+ style non-negative idf
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, c in enumerate(self.tf):
            for t, f in c.items():
                self.postings.setdefault(t, []).append((i, f))

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.evidence))
        if not self.evidence:
            return s
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / (self.avgdl or 1.0))
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, f in self.postings[t]:
                s[i] += idf * f * (self.k1 + 1) / (f + norm[i])
        return s

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"k1": self.k1, "b": self.b, "ids": [e.evidence_id for e in self.evidence]}, fh)
