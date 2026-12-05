"""Polite HTTP client: robots.txt compliance, per-domain rate limiting, retries with backoff,
and an on-disk response cache (so interrupted collection runs resume without re-fetching).

It never attempts to bypass authentication, paywalls or CAPTCHAs: any 401/403/429-after-retries
response is recorded as unavailable and skipped.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from modellens.utils.logging import get_logger

log = get_logger(__name__)


class FetchError(RuntimeError):
    pass


class PoliteClient:
    def __init__(self, user_agent: str, cache_dir: Path, min_delay_s: float = 2.0, timeout_s: float = 30,
                 max_retries: int = 3, respect_robots: bool = True):
        self.ua = user_agent
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_delay = min_delay_s
        self.timeout = timeout_s
        self.max_retries = max_retries
        self.respect_robots = respect_robots
        self._last: dict[str, float] = {}
        self._robots: dict[str, RobotFileParser | None] = {}
        self._client = httpx.Client(headers={"User-Agent": user_agent}, timeout=timeout_s, follow_redirects=True)

    def _cache_path(self, url: str, params: dict | None, headers_key: str = "") -> Path:
        key = hashlib.sha256(json.dumps([url, params or {}, headers_key], sort_keys=True).encode()).hexdigest()[:24]
        return self.cache_dir / f"{key}.json"

    def allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            rp = RobotFileParser()
            try:
                r = self._client.get(base + "/robots.txt")
                if r.status_code >= 400:
                    self._robots[base] = None  # no robots.txt -> allowed
                else:
                    rp.parse(r.text.splitlines())
                    self._robots[base] = rp
            except httpx.HTTPError:
                self._robots[base] = None
        rp = self._robots[base]
        return True if rp is None else rp.can_fetch(self.ua, url)

    def _wait(self, host: str, delay: float) -> None:
        last = self._last.get(host)
        if last is not None:
            dt = time.monotonic() - last
            if dt < delay:
                time.sleep(delay - dt)
        self._last[host] = time.monotonic()

    def get(self, url: str, params: dict | None = None, headers: dict | None = None, use_cache: bool = True,
            delay: float | None = None, check_robots: bool = True) -> dict:
        """Return {"status", "url", "text", "fetched_at"}; raises FetchError on failure."""
        cp = self._cache_path(url, params, ",".join(sorted((headers or {}).keys())))
        if use_cache and cp.exists():
            return json.loads(cp.read_text())
        if check_robots and not self.allowed(url):
            raise FetchError(f"robots.txt disallows {url}")
        host = urlparse(url).netloc
        err = None
        for attempt in range(self.max_retries):
            self._wait(host, delay if delay is not None else self.min_delay)
            try:
                r = self._client.get(url, params=params, headers=headers)
            except httpx.HTTPError as e:
                err = e
                time.sleep(min(2 ** attempt * 2, 30))
                continue
            if r.status_code in (401, 402, 403):
                raise FetchError(f"{url}: access restricted ({r.status_code}); not bypassing")
            if r.status_code == 429 or r.status_code >= 500:
                retry_after = r.headers.get("retry-after")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else min(2 ** attempt * 5, 60)
                log.info("%s -> %s; backing off %.0fs", host, r.status_code, wait)
                time.sleep(wait)
                err = FetchError(f"status {r.status_code}")
                continue
            if r.status_code >= 400:
                raise FetchError(f"{url}: HTTP {r.status_code}")
            out = {"status": r.status_code, "url": str(r.url), "text": r.text,
                   "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            cp.write_text(json.dumps(out))
            return out
        raise FetchError(f"{url}: failed after {self.max_retries} attempts ({err})")

    def post(self, url: str, data: dict, auth: tuple[str, str] | None = None, headers: dict | None = None) -> dict:
        r = self._client.post(url, data=data, auth=auth, headers=headers)
        if r.status_code >= 400:
            raise FetchError(f"{url}: HTTP {r.status_code}")
        return r.json()
