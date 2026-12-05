"""LLM provider layer: budget guard + persistent ledger, rate limiter, retry policy, Gemini client.
All HTTP is mocked; no network or paid calls."""

import time

import httpx
import pytest

from modellens.providers import http_retry
from modellens.providers.base import (
    BudgetExceeded,
    BudgetGuard,
    LLMUnavailable,
    PaidAPINotAllowed,
    RateLimiter,
    SpendLedger,
    is_retryable_status,
)
from modellens.providers.gemini_client import GeminiClient

PRICES = {"m": {"input": 1.0, "output": 2.0}}


def test_paid_calls_refused_by_default(tmp_path):
    g = BudgetGuard(False, 100, PRICES, SpendLedger(tmp_path / "l.jsonl"))
    with pytest.raises(PaidAPINotAllowed):
        g.check("m", 10, 10)


def test_unpriced_model_refused(tmp_path):
    with pytest.raises(BudgetExceeded):
        BudgetGuard(True, 100, PRICES, SpendLedger(tmp_path / "l.jsonl")).check("unknown", 1, 1)


def test_ledger_persists_across_guards(tmp_path):
    led = tmp_path / "ledger.jsonl"
    g1 = BudgetGuard(True, 1.0, PRICES, SpendLedger(led))
    g1.record("m", 400_000, 0, provider="x")  # $0.40
    assert SpendLedger(led).total() == pytest.approx(0.4)
    g2 = BudgetGuard(True, 1.0, PRICES, SpendLedger(led))  # "new run"
    g2.check("m", 100_000, 0)  # 0.4 + 0.1 <= 1.0
    with pytest.raises(BudgetExceeded):
        g2.check("m", 700_000, 0)  # 0.4 + 0.7 > 1.0


def test_retry_policy():
    assert is_retryable_status(429) and is_retryable_status(503) and is_retryable_status(529)
    assert not any(is_retryable_status(c) for c in (400, 401, 403, 404, 422))


class _Resp:
    def __init__(self, code, payload=None, headers=None):
        self.status_code, self._p, self.headers = code, payload or {}, headers or {}

    def json(self):
        return self._p


def test_post_json_does_not_retry_4xx(monkeypatch):
    calls = []
    monkeypatch.setattr(httpx, "post", lambda *a, **k: calls.append(1) or _Resp(401))
    with pytest.raises(http_retry.NonRetryableHTTPError):
        http_retry.post_json("http://x", {}, {}, 1, 3, RateLimiter(None, 1), "t", sleep=lambda s: None)
    assert len(calls) == 1


def test_post_json_retries_429_then_succeeds(monkeypatch):
    seq = [_Resp(429), _Resp(503), _Resp(200, {"ok": True})]
    monkeypatch.setattr(httpx, "post", lambda *a, **k: seq.pop(0))
    assert http_retry.post_json("http://x", {}, {}, 1, 3, RateLimiter(None, 1), "t", sleep=lambda s: None) == {"ok": True}


def test_post_json_gives_up(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp(500))
    with pytest.raises(LLMUnavailable):
        http_retry.post_json("http://x", {}, {}, 1, 2, RateLimiter(None, 1), "t", sleep=lambda s: None)


def test_rate_limiter_rpm(monkeypatch):
    rl = RateLimiter(requests_per_minute=2, max_concurrency=1)
    slept = []
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    def fake_sleep(s):
        slept.append(s)
        clock[0] += s
    monkeypatch.setattr(time, "sleep", fake_sleep)
    for _ in range(3):
        with rl:
            pass
    assert slept and slept[0] == pytest.approx(60, abs=0.1)


def test_gemini_requires_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(LLMUnavailable):
        GeminiClient("gemini-x", guard=BudgetGuard(True, 1, PRICES))


def test_gemini_body_parse_and_guard(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    g = BudgetGuard(True, 1.0, {"gemini-x": {"input": 1.0, "output": 1.0}}, SpendLedger(tmp_path / "l.jsonl"))
    c = GeminiClient("gemini-x", guard=g)
    body = c.build_body("hi", "sys", 50)
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"
    assert body["generationConfig"]["maxOutputTokens"] == 50
    seen = {}

    def fake_post(url, json, headers, timeout):
        seen.update(url=url, headers=headers)
        return _Resp(200, {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": "answer"}]}}],
                           "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2}})
    monkeypatch.setattr(httpx, "post", fake_post)
    r = c.generate("hi", use_cache=False)
    assert r.text == "answer" and r.input_tokens == 3
    assert seen["url"].endswith("/models/gemini-x:generateContent")
    assert "key=" not in seen["url"]  # key goes in a header, never the URL (keeps it out of logs)
    assert SpendLedger(tmp_path / "l.jsonl").total() > 0


def test_gemini_blocked_prompt(monkeypatch):
    with pytest.raises(LLMUnavailable):
        GeminiClient.parse({"promptFeedback": {"blockReason": "SAFETY"}})


def test_factory_without_keys_falls_back(demo_cfg, monkeypatch):
    from modellens.providers.factory import get_llm
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    cfg = {**demo_cfg, "llm": {**demo_cfg["llm"], "synthesis": {"provider": "gemini", "model": "gemini-x"}}}
    assert get_llm(cfg, "synthesis") is None
    with pytest.raises(LLMUnavailable):
        get_llm(cfg, "synthesis", strict=True)
