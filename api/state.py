"""Lazily-initialised shared state for the API (config, datastore, recommenders, retrievers)."""

from __future__ import annotations

import threading

from modellens.config import load_config
from modellens.storage import DataStore


class AppState:
    def __init__(self):
        self._lock = threading.Lock()
        self._cfg = None
        self._store = None
        self._recommenders: dict[str, object] = {}
        self._retrievers: dict[str, object] = {}

    def override(self, cfg: dict) -> None:
        """Use a specific config (tests / alternative data roots)."""
        with self._lock:
            self._cfg, self._store = cfg, None
            self._recommenders.clear()
            self._retrievers.clear()

    @property
    def cfg(self) -> dict:
        if self._cfg is None:
            self._cfg = load_config()
        return self._cfg

    @property
    def store(self) -> DataStore:
        if self._store is None:
            self._store = DataStore(self.cfg)
        return self._store

    def recommender(self, system: str = "full"):
        from modellens.recommender import Recommender

        with self._lock:
            if system not in self._recommenders:
                self._recommenders[system] = Recommender(self.cfg, self.store, system=system)
            return self._recommenders[system]

    def retriever(self, method: str):
        from modellens.retrieval import build_retriever

        with self._lock:
            if method not in self._retrievers:
                self._retrievers[method] = build_retriever(self.cfg, self.store.evidence, method)
            return self._retrievers[method]


state = AppState()
