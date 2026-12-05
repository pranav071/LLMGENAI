from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from modellens.storage.kv_cache import KVCache
from modellens.utils.logging import get_logger

log = get_logger(__name__)


class LLMUnavailable(RuntimeError):
    """The configured backend cannot be used (missing package, credentials, network...)."""


class PaidAPINotAllowed(LLMUnavailable):
    """A paid API call was attempted without ALLOW_PAID_API=true."""


class BudgetExceeded(LLMUnavailable):
    """Estimated spend would exceed MAX_API_BUDGET_USD."""


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


class SpendLedger:
    """Append-only JSONL ledger of paid-API spend that persists ACROSS runs.

    Each line: {"ts", "provider", "model", "input_tokens", "output_tokens", "usd"}. The cumulative
    total is checked against MAX_API_BUDGET_USD so restarting a script cannot reset the budget.
    """

    _lock = threading.Lock()

    def __init__(self, path: Path | None):
        self.path = path

    def total(self) -> float:
        if self.path is None or not self.path.exists():
            return 0.0
        tot = 0.0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                tot += float(json.loads(line).get("usd", 0))
            except (ValueError, json.JSONDecodeError):
                continue
        return tot

    def add(self, provider: str, model: str, input_tokens: int | None, output_tokens: int | None, usd: float) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "provider": provider, "model": model,
               "input_tokens": input_tokens, "output_tokens": output_tokens, "usd": round(usd, 6)}
        with SpendLedger._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


class BudgetGuard:
    """Spend control for paid APIs (estimates from configured prices).

    * refuses every paid call unless ALLOW_PAID_API=true;
    * refuses models without a configured price;
    * refuses a call whose worst-case estimate would push the persistent ledger total (all runs) above
      MAX_API_BUDGET_USD; actual usage is appended to the ledger after each call.
    """

    _lock = threading.Lock()
    spent_usd: float = 0.0  # this process (informational)

    def __init__(self, allow_paid: bool, max_budget_usd: float, pricing: dict[str, dict[str, float]],
                 ledger: SpendLedger | None = None):
        self.allow_paid = allow_paid
        self.max_budget = max_budget_usd
        self.pricing = pricing or {}
        self.ledger = ledger or SpendLedger(None)

    def check(self, model: str, est_input_tokens: int, max_output_tokens: int) -> None:
        if not self.allow_paid:
            raise PaidAPINotAllowed(
                "Paid API calls are disabled. Set ALLOW_PAID_API=true and MAX_API_BUDGET_USD>0 to enable."
            )
        price = self.pricing.get(model)
        if price is None:
            raise BudgetExceeded(
                f"No price configured for {model!r} in config/models.yaml:api_pricing_per_million_tokens; "
                "refusing to make an unbudgeted paid call."
            )
        est = (est_input_tokens * price["input"] + max_output_tokens * price["output"]) / 1e6
        with BudgetGuard._lock:
            spent = max(self.ledger.total(), BudgetGuard.spent_usd) if self.ledger.path else BudgetGuard.spent_usd
            if spent + est > self.max_budget:
                raise BudgetExceeded(
                    f"Estimated cumulative spend {spent + est:.4f} USD exceeds MAX_API_BUDGET_USD={self.max_budget}"
                )

    def record(self, model: str, input_tokens: int | None, output_tokens: int | None, provider: str = "") -> None:
        price = self.pricing.get(model)
        if not price:
            return
        cost = ((input_tokens or 0) * price["input"] + (output_tokens or 0) * price["output"]) / 1e6
        with BudgetGuard._lock:
            BudgetGuard.spent_usd += cost
        self.ledger.add(provider, model, input_tokens, output_tokens, cost)


class RateLimiter:
    """Process-wide limiter per backend: at most ``max_concurrency`` in-flight requests and at most
    ``requests_per_minute`` request starts in any rolling 60 s window."""

    _registry: dict[str, RateLimiter] = {}
    _reg_lock = threading.Lock()

    def __init__(self, requests_per_minute: int | None, max_concurrency: int = 2):
        self.rpm = requests_per_minute or 0
        self.sem = threading.BoundedSemaphore(max(1, int(max_concurrency or 1)))
        self._starts: deque[float] = deque()
        self._lock = threading.Lock()

    @classmethod
    def for_backend(cls, name: str, requests_per_minute: int | None, max_concurrency: int) -> RateLimiter:
        with cls._reg_lock:
            if name not in cls._registry:
                cls._registry[name] = cls(requests_per_minute, max_concurrency)
            return cls._registry[name]

    def _wait_slot(self) -> None:
        if self.rpm <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                while self._starts and now - self._starts[0] >= 60:
                    self._starts.popleft()
                if len(self._starts) < self.rpm:
                    self._starts.append(now)
                    return
                wait = 60 - (now - self._starts[0])
            time.sleep(max(wait, 0.05))

    def __enter__(self):
        self.sem.acquire()
        try:
            self._wait_slot()
        except BaseException:
            self.sem.release()
            raise
        return self

    def __exit__(self, *exc):
        self.sem.release()
        return False


RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


def is_retryable_status(code: int) -> bool:
    """Only throttling / transient server errors are retried; other 4xx (bad request, auth,
    permission, not found) fail immediately so they are not repeated or billed again."""
    return code in RETRYABLE_STATUS or code >= 500


class LLMClient:
    """Base class. Subclasses implement ``_generate``; caching is handled here."""

    provider: str = "base"

    def __init__(self, model: str, cache: KVCache | None = None, max_new_tokens: int = 800,
                 temperature: float = 0.0):
        self.model = model
        self.cache = cache
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    def generate(self, prompt: str, system: str | None = None, max_new_tokens: int | None = None,
                 use_cache: bool = True, sample_index: int = 0) -> LLMResponse:
        """``sample_index`` > 0 bypasses the cache entry of earlier samples (for repeated judging)."""
        mnt = max_new_tokens or self.max_new_tokens
        key = KVCache.make_key(self.name, system, prompt, mnt, self.temperature, sample_index)
        if use_cache and self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                return LLMResponse(**{**hit, "cached": True})
        resp = self._generate(prompt, system, mnt)
        if self.cache is not None:
            self.cache.set(key, {k: v for k, v in resp.__dict__.items() if k != "cached"})
        return resp

    def _generate(self, prompt: str, system: str | None, max_new_tokens: int) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict | None:
    """Parse the first JSON object in an LLM response (tolerates ```json fences and prose)."""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    # find balanced braces
    start = t.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(t)):
            if t[i] == "{":
                depth += 1
            elif t[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
                    break
        start = t.find("{", start + 1)
    return None
