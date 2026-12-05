"""Keyword-based capability-category tagger (transparent fallback; an LLM can replace it)."""

from __future__ import annotations

import re

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "coding": ["code", "coding", "program", "debug", "refactor", "repository", "swe-bench", "codebench", "python",
               "compile", "build", "import", "bug", "pull request", "humaneval", "livecodebench"],
    "math_reasoning": ["math", "aime", "gsm8k", "olympiad", "geometry", "algebra", "theorem", "proof", "mathematical"],
    "general_reasoning": ["reasoning", "logic", "gpqa", "mmlu", "reason", "puzzle", "few-shot"],
    "research": ["literature", "research", "paper", "citation", "scientific", "science", "summar", "review", "qa-science"],
    "instruction_following": ["instruction", "format", "ifeval", "system prompt", "word limit", "follow", "json output"],
    "agentic": ["agent", "autonomous", "multi-step", "long-horizon", "episode", "web task", "computer use", "browse"],
    "tool_calling": ["function call", "function-call", "tool call", "tool-call", "tool use", "schema", "parallel tool"],
    "long_context": ["context window", "long-context", "long context", "needle", "haystack", "128k", "1m-token",
                     "900k", "pages"],
    "multimodal": ["image", "vision", "audio", "video", "multimodal", "screenshot", "pdf"],
    "latency": ["latency", "time-to-first-token", "first token", "tokens per second", "tok/s", "throughput", "fast",
                "snappy", "speed", "slow", "interactive"],
    "cost_efficiency": ["cost", "price", "pricing", "cheap", "expensive", "per token", "budget", "value", "invoice"],
    "reliability": ["reliab", "stable", "consisten", "regression", "misroute", "accuracy comparable", "quantiz",
                    "outage", "error rate", "classification"],
}
_PATTERNS = {c: [re.compile(r"(?i)" + re.escape(k)) for k in kws] for c, kws in CATEGORY_KEYWORDS.items()}


def category_scores(text: str) -> dict[str, int]:
    return {c: sum(1 for p in pats if p.search(text or "")) for c, pats in _PATTERNS.items()}


def tag_category(text: str) -> str | None:
    scores = category_scores(text)
    best = max(scores.items(), key=lambda kv: kv[1])
    return best[0] if best[1] > 0 else None
