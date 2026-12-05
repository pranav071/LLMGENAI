"""Anthropic Messages API backend via the official ``anthropic`` SDK (optional dependency).

The model is configurable (config/default.yaml -> llm.<role>.model or LLM_MODEL). Sampling
parameters are not sent: current Claude models reject them, so determinism comes from caching
and from repeating nondeterministic evaluations (alignment.llm_judge.repeats).
"""

from __future__ import annotations

from modellens.providers.base import BudgetGuard, LLMClient, LLMResponse, LLMUnavailable, RateLimiter


class AnthropicClient(LLMClient):
    provider = "anthropic"

    def __init__(self, model: str, guard: BudgetGuard, timeout_s: float = 60, max_retries: int = 3,
                 limiter: RateLimiter | None = None, **kw):
        super().__init__(model, **kw)
        try:
            import anthropic
        except ImportError as e:
            raise LLMUnavailable("the 'anthropic' package is not installed (pip install -e '.[api]')") from e
        self._anthropic = anthropic
        # Zero-arg construction resolves ANTHROPIC_API_KEY or an `ant auth login` profile. The SDK
        # retries only 408/409/429/5xx and connection errors, with backoff.
        try:
            self._client = anthropic.Anthropic(timeout=timeout_s, max_retries=max_retries)
        except Exception as e:  # missing credentials raise at construction in some SDK versions
            raise LLMUnavailable("Anthropic client could not be created (credentials?)") from e
        self.guard = guard
        self.limiter = limiter or RateLimiter(None, 2)

    def _generate(self, prompt: str, system: str | None, max_new_tokens: int) -> LLMResponse:
        self.guard.check(self.model, est_input_tokens=len(prompt) // 3, max_output_tokens=max_new_tokens)
        a = self._anthropic
        kwargs = {"model": self.model, "max_tokens": max_new_tokens,
                  "messages": [{"role": "user", "content": prompt}]}
        if system:
            kwargs["system"] = system
        try:
            with self.limiter:
                resp = self._client.messages.create(**kwargs)
        except a.RateLimitError as e:
            raise LLMUnavailable(f"Anthropic rate limit: {e}") from e
        except a.APIStatusError as e:
            raise LLMUnavailable(f"Anthropic API error {e.status_code}") from e
        except a.APIConnectionError as e:
            raise LLMUnavailable(f"Anthropic connection error: {e}") from e
        if resp.stop_reason == "refusal":
            raise LLMUnavailable("Anthropic model declined the request (stop_reason=refusal)")
        text = "".join(b.text for b in resp.content if b.type == "text")
        self.guard.record(self.model, resp.usage.input_tokens, resp.usage.output_tokens, provider=self.provider)
        return LLMResponse(text=text, model=self.model, provider=self.provider,
                           input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens)
