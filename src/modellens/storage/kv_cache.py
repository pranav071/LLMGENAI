"""SQLite key-value cache for expensive deterministic calls (LLM outputs, HTTP fetches)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


class KVCache:
    def __init__(self, path: str | Path, namespace: str = "default", enabled: bool = True):
        self.enabled = enabled
        self.namespace = namespace
        self._lock = threading.Lock()
        if enabled:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(path), check_same_thread=False)
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS kv (ns TEXT, k TEXT, v TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP,"
                " PRIMARY KEY (ns, k))"
            )
            self._conn.commit()

    @staticmethod
    def make_key(*parts: Any) -> str:
        raw = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        with self._lock:
            row = self._conn.execute("SELECT v FROM kv WHERE ns=? AND k=?", (self.namespace, key)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO kv (ns, k, v) VALUES (?, ?, ?)", (self.namespace, key, json.dumps(value))
            )
            self._conn.commit()
