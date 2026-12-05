"""Shared POST-with-retry for REST LLM backends: rate-limited, retries only 429/5xx/network errors."""

from __future__ import annotations

import time

import httpx

from modellens.providers.base import LLMUnavailable, RateLimiter, is_retryable_status


class NonRetryableHTTPError(LLMUnavailable):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def post_json(url: str, body: dict, headers: dict, timeout_s: float, max_retries: int, limiter: RateLimiter,
              label: str, sleep=time.sleep) -> dict:
    last: str = ""
    for attempt in range(max(1, max_retries)):
        try:
            with limiter:
                r = httpx.post(url, json=body, headers=headers, timeout=timeout_s)
        except httpx.TransportError as e:  # connection / timeout: transient
            last = f"{type(e).__name__}"
        else:
            if r.status_code < 400:
                try:
                    return r.json()
                except ValueError:
                    last = "invalid JSON response"
            elif is_retryable_status(r.status_code):
                last = f"HTTP {r.status_code}"
                ra = r.headers.get("retry-after")
                if ra and ra.replace(".", "", 1).isdigit():
                    sleep(min(float(ra), 60))
                    continue
            else:
                # never echo response bodies verbatim: they can contain request fragments
                raise NonRetryableHTTPError(r.status_code, f"{label}: HTTP {r.status_code} (not retried)")
        sleep(min(2 ** attempt, 20))
    raise LLMUnavailable(f"{label} failed after {max_retries} attempts: {last}")
