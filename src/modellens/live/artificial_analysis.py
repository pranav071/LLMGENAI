"""Artificial Analysis V2 Data API client (read-only, documented endpoints).

Endpoint: GET {base_url}/api/v2/language/models/free  (Pro: /api/v2/language/models), header ``x-api-key``.
Envelope: {tier, intelligence_index_version, pagination{page,page_size,total_pages,has_more}, data[...]}.
The legacy /api/v2/data/llms/models endpoint was retired on 2026-11-04 (HTTP 410).

Free tier: 100 requests per 24 h window. Responses are cached on disk (default 12 h) and a stale
cache is served, flagged, when the API fails. Attribution to Artificial Analysis is required and is
shown wherever these numbers are displayed.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import httpx

from modellens.live.cache import JsonCache, utcnow
from modellens.live.evidence import AAMetrics, num
from modellens.utils.logging import get_logger, redact

log = get_logger(__name__)

DOMAIN_INDEXES = {
    "artificial_analysis_finance_and_accounting_index": "finance",
    "artificial_analysis_strategy_and_ops_index": "strategy_ops",
    "artificial_analysis_legal_index": "legal",
    "artificial_analysis_healthcare_and_medical_index": "healthcare",
    "artificial_analysis_engineering_index": "engineering",
    "artificial_analysis_economics_index": "economics",
}


class LiveSourceError(RuntimeError):
    """A live service failed. The message is sanitised (no credentials, no response bodies)."""


class SchemaError(LiveSourceError):
    """The response did not match the documented schema."""


def validate_envelope(d: Any) -> None:
    if not isinstance(d, dict) or not isinstance(d.get("data"), list):
        raise SchemaError("Artificial Analysis: unexpected response (no 'data' list)")
    pag = d.get("pagination")
    if pag is not None and not isinstance(pag, dict):
        raise SchemaError("Artificial Analysis: 'pagination' is not an object")


def parse_model(raw: dict, retrieved_at: datetime, page_url: str, index_version: float | None = None) -> AAMetrics | None:
    """One AA model record -> AAMetrics. Returns None for records without a slug (schema violation)."""
    if not isinstance(raw, dict) or not raw.get("slug"):
        return None
    notes: list[str] = []
    ev = raw.get("evaluations") or {}
    pr = raw.get("pricing") or {}
    v3 = raw.get("performance_v3") or {}
    legacy = raw.get("performance") or {}
    tps = num(v3.get("mean_output_tokens_per_second"), 0, 20000, "output_tokens_per_second", notes)
    ttft = num(v3.get("mean_time_to_first_token_seconds"), 0, 3600, "time_to_first_token_s", notes)
    ttfat = num(v3.get("mean_time_to_first_answer_token_seconds"), 0, 3600, "time_to_first_answer_token_s", notes)
    perf_src = "performance_v3" if any(x is not None for x in (tps, ttft)) else None
    if perf_src is None:  # deprecated block (all-null from 2026-12-10); used only as a fallback
        tps = num(legacy.get("median_output_tokens_per_second"), 0, 20000, "output_tokens_per_second", notes)
        ttft = num(legacy.get("median_time_to_first_token_seconds"), 0, 3600, "time_to_first_token_s", notes)
        ttfat = num(legacy.get("median_time_to_first_answer_token_seconds"), 0, 3600, "time_to_first_answer_token_s", notes)
        perf_src = "performance(deprecated)" if any(x is not None for x in (tps, ttft)) else None
    cost = raw.get("artificial_analysis_intelligence_index_cost") or {}
    per_task = (cost.get("cost_per_task") or {}) if isinstance(cost, dict) else {}
    domains = {}
    for k, short in DOMAIN_INDEXES.items():
        v = num(ev.get(k), 0, 100, k, notes)
        if v is not None:
            domains[short] = v
    creator = raw.get("model_creator") or {}
    return AAMetrics(
        slug=str(raw["slug"]), aa_name=str(raw.get("name") or raw["slug"]),
        creator=creator.get("name") if isinstance(creator, dict) else None,
        release_date=raw.get("release_date"),
        intelligence_index=num(ev.get("artificial_analysis_intelligence_index"), 0, 100, "intelligence_index", notes),
        domain_indexes=domains,
        price_input_per_mtok=num(pr.get("price_1m_input_tokens"), 0, 1000, "price_input", notes),
        price_output_per_mtok=num(pr.get("price_1m_output_tokens"), 0, 5000, "price_output", notes),
        price_cache_hit_per_mtok=num(pr.get("price_1m_cache_hit_tokens"), 0, 1000, "price_cache_hit", notes),
        output_tokens_per_second=tps, time_to_first_token_s=ttft, time_to_first_answer_token_s=ttfat,
        performance_source=perf_src,
        intelligence_index_cost_per_task_usd=num(per_task.get("total_cost"), 0, 10000, "cost_per_task", notes)
        if isinstance(per_task, dict) else None,
        intelligence_index_version=index_version,
        url=page_url.format(slug=raw["slug"]), retrieved_at=retrieved_at, validation_notes=notes,
    )


class ArtificialAnalysisClient:
    def __init__(self, api_key: str | None, cfg: dict, cache: JsonCache, http: httpx.Client | None = None,
                 sleep=time.sleep):
        self.api_key = api_key
        self.cfg = cfg
        self.cache = cache
        self.http = http
        self.sleep = sleep
        self.rate_limit: dict[str, str] = {}

    def _get(self, url: str, params: dict) -> dict:
        headers = {"x-api-key": self.api_key or "", "Accept": "application/json"}
        timeout = float(self.cfg.get("timeout_s", 30))
        last = ""
        for attempt in range(3):
            try:
                r = (self.http.get(url, params=params, headers=headers, timeout=timeout) if self.http
                     else httpx.get(url, params=params, headers=headers, timeout=timeout))
            except httpx.TransportError as e:
                last = type(e).__name__
                self.sleep(min(2 ** attempt, 8))
                continue
            self.rate_limit = {k: v for k, v in r.headers.items()
                               if k.lower() in ("x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset", "x-aa-tier")}
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError as e:
                    raise SchemaError("Artificial Analysis: response is not JSON") from e
            if r.status_code == 429:
                ra = r.headers.get("retry-after", "")
                wait = float(ra) if ra.replace(".", "", 1).isdigit() else 0
                if 0 < wait <= 10 and attempt < 2:
                    self.sleep(wait)
                    continue
                raise LiveSourceError("Artificial Analysis: rate limit reached (HTTP 429); serving cached data if available")
            if r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                self.sleep(min(2 ** attempt, 8))
                continue
            hint = {401: "invalid or missing API key", 403: "endpoint not available for this API tier",
                    404: "endpoint not found", 410: "endpoint retired"}.get(r.status_code, "request rejected")
            raise LiveSourceError(f"Artificial Analysis: HTTP {r.status_code} ({hint})")
        raise LiveSourceError(f"Artificial Analysis: unavailable after 3 attempts ({last})")

    def fetch_all(self, force_refresh: bool = False) -> tuple[list[dict], dict, datetime, bool, bool]:
        """(raw models, envelope meta, fetched_at, from_cache, stale)."""
        ns, key = "artificial_analysis", JsonCache.key(self.cfg["base_url"], self.cfg["endpoint"])
        ttl = float(self.cfg.get("cache_ttl_hours", 12))
        if not force_refresh:
            hit = self.cache.get(ns, key, ttl)
            if hit:
                value, ts = hit
                return value["data"], value["meta"], ts, True, False
        if not self.api_key:
            stale = self.cache.get(ns, key, None)
            if stale:
                return stale[0]["data"], stale[0]["meta"], stale[1], True, True
            raise LiveSourceError("Artificial Analysis: ARTIFICIAL_ANALYSIS_API_KEY is not configured")
        try:
            url = self.cfg["base_url"].rstrip("/") + self.cfg["endpoint"]
            data: list[dict] = []
            meta: dict = {}
            for page in range(1, int(self.cfg.get("max_pages", 10)) + 1):
                d = self._get(url, {"page": page})
                validate_envelope(d)
                data.extend(d["data"])
                meta = {"tier": d.get("tier"), "intelligence_index_version": d.get("intelligence_index_version")}
                if not (d.get("pagination") or {}).get("has_more"):
                    break
            fetched = self.cache.set(ns, key, {"data": data, "meta": meta})
            log.info("Artificial Analysis: fetched %d models (%d pages)", len(data), page)
            return data, meta, fetched, False, False
        except LiveSourceError as e:
            log.warning("%s", redact(str(e)))
            stale = self.cache.get(ns, key, None)
            if stale:
                return stale[0]["data"], stale[0]["meta"], stale[1], True, True
            raise

    def models(self, force_refresh: bool = False) -> dict:
        raw, meta, fetched, from_cache, stale = self.fetch_all(force_refresh)
        version = meta.get("intelligence_index_version")
        parsed = {}
        for r in raw:
            m = parse_model(r, fetched, self.cfg["model_page_url"], version)
            if m is not None:
                parsed[m.slug] = m
        if raw and not parsed:
            raise SchemaError("Artificial Analysis: no record had a 'slug' field")
        idx = [m.intelligence_index for m in parsed.values() if m.intelligence_index is not None]
        return {"models": parsed, "fetched_at": fetched, "from_cache": from_cache, "stale": stale,
                "index_max": max(idx) if idx else None, "index_version": version, "rate_limit": dict(self.rate_limit),
                "retrieved": utcnow()}
