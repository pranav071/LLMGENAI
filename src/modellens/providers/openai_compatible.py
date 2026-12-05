"""Any OpenAI-compatible chat-completions endpoint (OpenAI, vLLM, Ollama /v1, other hosts).

Endpoints on localhost are treated as free; any other host is treated as paid and must pass the
budget guard. Retries only throttling/transient errors; requests are rate-limited per backend.
"""

from __future__ import annotations

from urllib.parse import urlparse

from modellens.config import secret
from modellens.providers.base import BudgetGuard, LLMClient, LLMResponse, LLMUnavailable, RateLimiter
from modellens.providers.http_retry import post_json


class OpenAICompatibleClient(LLMClient):
    provider = "openai_compatible"

    def __init__(self, model: str, guard: BudgetGuard, base_url: str | None = None, timeout_s: float = 60,
                 max_retries: int = 3, limiter: RateLimiter | None = None, **kw):
        super().__init__(model, **kw)
        self.base_url = (base_url or secret("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = secret("OPENAI_API_KEY")
        self.guard = guard
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.limiter = limiter or RateLimiter(None, 2)
        host = urlparse(self.base_url).hostname or ""
        self.is_paid = host not in {"localhost", "127.0.0.1", "0.0.0.0"}
        if self.is_paid and not self.api_key:
            raise LLMUnavailable("OPENAI_API_KEY is not set for a remote OpenAI-compatible endpoint")

    def _generate(self, prompt: str, system: str | None, max_new_tokens: int) -> LLMResponse:
        if self.is_paid:
            self.guard.check(self.model, est_input_tokens=len(prompt) // 3, max_output_tokens=max_new_tokens)
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = {"model": self.model, "messages": messages, "max_tokens": max_new_tokens,
                "temperature": self.temperature}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = post_json(f"{self.base_url}/chat/completions", body, headers, self.timeout_s, self.max_retries,
                         self.limiter, "OpenAI-compatible endpoint")
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMUnavailable("OpenAI-compatible endpoint returned an unexpected payload") from e
        usage = data.get("usage") or {}
        resp = LLMResponse(text=text, model=self.model, provider=self.provider,
                           input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"))
        if self.is_paid:
            self.guard.record(self.model, resp.input_tokens, resp.output_tokens, provider=self.provider)
        return resp
