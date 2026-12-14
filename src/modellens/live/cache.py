"""Small on-disk JSON cache with TTL for live API responses (survives Streamlit restarts).

Entries are stored with the UTC time they were fetched so the UI can show evidence freshness, and a
stale entry can still be served (flagged) when the live service is unavailable.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class JsonCache:
    _lock = threading.Lock()

    def __init__(self, directory: str | Path, enabled: bool = True):
        self.dir = Path(directory)
        self.enabled = enabled

    @staticmethod
    def key(*parts: Any) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:40]

    def _path(self, namespace: str, key: str) -> Path:
        return self.dir / namespace / f"{key}.json"

    def get(self, namespace: str, key: str, ttl_hours: float | None) -> tuple[Any, datetime] | None:
        """(value, fetched_at) if present and younger than ttl (ttl None = any age)."""
        if not self.enabled:
            return None
        p = self._path(namespace, key)
        if not p.exists():
            return None
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            fetched = datetime.fromisoformat(rec["fetched_at"])
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            return None
        if ttl_hours is not None and utcnow() - fetched > timedelta(hours=ttl_hours):
            return None
        return rec["value"], fetched

    def set(self, namespace: str, key: str, value: Any, fetched_at: datetime | None = None) -> datetime:
        fetched_at = fetched_at or utcnow()
        if not self.enabled:
            return fetched_at
        p = self._path(namespace, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"fetched_at": fetched_at.isoformat(), "value": value}, default=str)
        with JsonCache._lock:  # atomic replace so a concurrent reader never sees a partial file
            fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp, p)
        return fetched_at
