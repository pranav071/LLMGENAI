"""Inference-provider abstraction (local HF, OpenAI-compatible endpoints, Anthropic, none).

``get_llm(cfg, role)`` returns ``None`` when the role is configured as ``rule_based``/``template``;
callers must then use their deterministic fallback.
"""

from modellens.providers.base import (
    BudgetExceeded,
    LLMClient,
    LLMResponse,
    LLMUnavailable,
    PaidAPINotAllowed,
    extract_json,
)
from modellens.providers.factory import get_llm

__all__ = [
    "BudgetExceeded",
    "LLMClient",
    "LLMResponse",
    "LLMUnavailable",
    "PaidAPINotAllowed",
    "extract_json",
    "get_llm",
]
