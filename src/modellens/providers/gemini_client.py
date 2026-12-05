"""Google Gemini API backend (REST ``generateContent`` via httpx; no extra SDK needed).

Key: GEMINI_API_KEY (or GOOGLE_API_KEY). Always treated as paid: the guard requires
ALLOW_PAID_API=true and a configured price even though a free tier exists, because free-tier
content may be used by Google to improve its products (see the pricing page) and confidential
evaluation data should not be sent there by accident.
"""

from __future__ import annotations

from modellens.config import secret
from modellens.providers.base import BudgetGuard, LLMClient, LLMResponse, LLMUnavailable, RateLimiter
from modellens.providers.http_retry import post_json

DEFAULT_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiClient(LLMClient):
    provider = "gemini"

    def __init__(self, model: str, guard: BudgetGuard, base_url: str | None = None, timeout_s: float = 60,
                 max_retries: int = 3, limiter: RateLimiter | None = None, **kw):
        super().__init__(model, **kw)
        self.api_key = secret("GEMINI_API_KEY") or secret("GOOGLE_API_KEY")
        if not self.api_key:
            raise LLMUnavailable("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set")
        self.base_url = (base_url or secret("GEMINI_BASE_URL") or DEFAULT_BASE).rstrip("/")
        self.guard = guard
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.limiter = limiter or RateLimiter(None, 2)

    def build_body(self, prompt: str, system: str | None, max_new_tokens: int) -> dict:
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": max_new_tokens, "temperature": self.temperature}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return body

    @staticmethod
    def parse(data: dict) -> tuple[str, int | None, int | None]:
        cands = data.get("candidates") or []
        if not cands:
            reason = (data.get("promptFeedback") or {}).get("blockReason")
            raise LLMUnavailable(f"Gemini returned no candidates (blockReason={reason})")
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = data.get("usageMetadata") or {}
        return text, usage.get("promptTokenCount"), usage.get("candidatesTokenCount")

    def _generate(self, prompt: str, system: str | None, max_new_tokens: int) -> LLMResponse:
        self.guard.check(self.model, est_input_tokens=len(prompt) // 3, max_output_tokens=max_new_tokens)
        data = post_json(f"{self.base_url}/models/{self.model}:generateContent",
                         self.build_body(prompt, system, max_new_tokens),
                         {"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                         self.timeout_s, self.max_retries, self.limiter, "Gemini API")
        text, tin, tout = self.parse(data)
        self.guard.record(self.model, tin, tout, provider=self.provider)
        return LLMResponse(text=text, model=self.model, provider=self.provider, input_tokens=tin, output_tokens=tout)
