"""Sentence-Transformer embedding with an on-disk cache keyed by (model, text hash)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from modellens.utils.device import resolve_device
from modellens.utils.logging import get_logger

log = get_logger(__name__)
_MODELS: dict[tuple[str, str], object] = {}


class EmbeddingUnavailable(RuntimeError):
    pass


def load_st_model(name: str, device: str = "auto"):
    dev = resolve_device(device)
    key = (name, dev)
    if key not in _MODELS:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise EmbeddingUnavailable("sentence-transformers not installed (pip install -e '.[ml]')") from e
        try:
            _MODELS[key] = SentenceTransformer(name, device=dev)
        except Exception as e:  # network / missing checkpoint
            raise EmbeddingUnavailable(f"cannot load embedding model {name}: {e}") from e
    return _MODELS[key]


class Embedder:
    def __init__(self, model: str, device: str = "auto", batch_size: int = 64, normalize: bool = True,
                 cache_dir: Path | None = None):
        self.model_name = model
        self.device = device
        self.batch_size = batch_size
        self.normalize = normalize
        self.cache_dir = cache_dir
        self._cache: dict[str, np.ndarray] = {}
        self._cache_file = None
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
            safe = model.replace("/", "__")
            self._cache_file = cache_dir / f"emb_{safe}.npz"
            if self._cache_file.exists():
                data = np.load(self._cache_file)
                self._cache = {k: data[k] for k in data.files}

    @staticmethod
    def _key(text: str) -> str:
        return "h" + hashlib.sha1(text.encode("utf-8")).hexdigest()

    def encode(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        missing = [(i, t) for i, (k, t) in enumerate(zip(keys, texts)) if k not in self._cache]
        if missing:
            model = load_st_model(self.model_name, self.device)
            vecs = model.encode([t for _, t in missing], batch_size=self.batch_size,
                                normalize_embeddings=self.normalize, show_progress_bar=False, convert_to_numpy=True)
            for (i, _), v in zip(missing, vecs):
                self._cache[keys[i]] = v.astype(np.float32)
            if self._cache_file is not None and len(missing) > 0:
                np.savez(self._cache_file, **self._cache)
        return np.stack([self._cache[k] for k in keys]) if keys else np.zeros((0, 1), dtype=np.float32)
