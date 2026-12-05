from __future__ import annotations

from modellens.config import get_paths
from modellens.providers.base import BudgetGuard, LLMClient, LLMUnavailable, RateLimiter, SpendLedger
from modellens.storage.kv_cache import KVCache
from modellens.utils.logging import get_logger

log = get_logger(__name__)
DETERMINISTIC = {"rule_based", "template", None, ""}


def api_pricing(cfg: dict) -> dict[str, dict[str, float]]:
    """Prices for the budget guard: config/models.yaml first, then verified official list prices
    from the REAL research catalog (never the synthetic demo catalog), keyed by API model id."""
    prices = dict(cfg.get("models", {}).get("api_pricing_per_million_tokens") or {})
    from modellens.schemas import ModelRecord
    from modellens.utils.io import read_models

    real_catalog = get_paths({**cfg, "data_mode": "research"}).catalog
    if real_catalog.exists():
        for m in read_models(real_catalog, ModelRecord):
            if m.api_model_id and m.input_price_per_mtok is not None and m.output_price_per_mtok is not None \
                    and not m.is_synthetic:
                prices.setdefault(m.api_model_id, {"input": m.input_price_per_mtok, "output": m.output_price_per_mtok})
    return prices


def get_llm(cfg: dict, role: str, strict: bool = False) -> LLMClient | None:
    """Return an LLM client for ``role`` or ``None`` (deterministic fallback).

    With ``strict=False`` an unavailable backend is logged and ``None`` returned so the caller
    falls back gracefully; with ``strict=True`` the error propagates (used by experiments, where
    silently swapping methods would corrupt results).
    """
    spec = cfg["llm"].get(role, {})
    provider = spec.get("provider")
    if provider in DETERMINISTIC:
        return None
    gen = cfg["llm"].get("generation", {})
    limits = cfg["api_limits"]
    paths = get_paths(cfg)
    cache = KVCache(paths.cache / "llm_cache.sqlite", namespace=f"llm:{role}", enabled=cfg["cache"]["enabled"])
    guard = BudgetGuard(limits["allow_paid_api"], float(limits["max_budget_usd"] or 0),
                        api_pricing(cfg),
                        ledger=SpendLedger(paths.cache / "api_spend_ledger.jsonl"))
    rpm = (limits.get("requests_per_minute") or {}).get(provider)
    limiter = RateLimiter.for_backend(provider, rpm, limits.get("max_concurrency", 2))
    common = {"cache": cache, "max_new_tokens": gen.get("max_new_tokens", 800),
              "temperature": gen.get("temperature", 0.0)}
    try:
        if provider == "hf_local":
            from modellens.providers.hf_local import HFLocalClient

            return HFLocalClient(spec["model"], device=cfg.get("device", "auto"),
                                 load_in_4bit=gen.get("load_in_4bit", False), **common)
        if provider == "openai_compatible":
            from modellens.providers.openai_compatible import OpenAICompatibleClient

            return OpenAICompatibleClient(spec["model"], guard=guard, base_url=spec.get("base_url"),
                                          timeout_s=limits["timeout_s"], max_retries=limits["max_retries"],
                                          limiter=limiter, **common)
        if provider == "anthropic":
            from modellens.providers.anthropic_client import AnthropicClient

            return AnthropicClient(spec["model"], guard=guard, timeout_s=limits["timeout_s"],
                                   max_retries=limits["max_retries"], limiter=limiter, **common)
        if provider == "gemini":
            from modellens.providers.gemini_client import GeminiClient

            return GeminiClient(spec["model"], guard=guard, base_url=spec.get("base_url"),
                                timeout_s=limits["timeout_s"], max_retries=limits["max_retries"],
                                limiter=limiter, **common)
        raise LLMUnavailable(f"unknown provider {provider!r}")
    except LLMUnavailable as e:
        if strict:
            raise
        log.warning("LLM for role %s unavailable (%s); using deterministic fallback", role, e)
        return None


def load_prompt(cfg: dict, name: str) -> str:
    path = get_paths(cfg).prompts / name
    return path.read_text(encoding="utf-8")
