"""Filters for public/developer evidence. Each returns a reason string when the item is dropped.

These are recall-oriented heuristics; dropped items are logged with their reason so that the
filter itself can be audited (see dataset statistics), not silently discarded.
"""

from __future__ import annotations

import re

from modellens.preprocessing.categories import tag_category
from modellens.utils.text import word_count

_SPAM = re.compile(
    r"(?i)(buy cheap|% off|discount|limited offer|click (here|now)|promo code|free credits|crypto|airdrop|"
    r"subscribe to my|dm me|whatsapp|telegram\.me)"
)
_PROMO = re.compile(r"(?i)(sign up (now|today)|use my referral|affiliate link|sponsored)")
_AI_TOPIC = re.compile(
    r"(?i)(model|llm|prompt|token|api|code|coding|benchmark|agent|context|latency|tool|function call|reasoning|"
    r"hallucinat|fine-?tun|inference|gpu|quantiz|rag|embedding|chat|answer|output|using|use it|switched|tried|"
    r"works|broke|fast|slow|accura|summar|review|script|support|document|found|solved|cost)"
)


def public_filter_reason(text: str, model_ids: list[str], min_words: int = 8,
                         seen_hashes: set[str] | None = None, text_hash: str | None = None) -> str | None:
    if word_count(text) < min_words:
        return "too_short"
    if _SPAM.search(text):
        return "spam"
    if _PROMO.search(text):
        return "promotional"
    if not model_ids:
        return "no_model_reference"
    if not _AI_TOPIC.search(text) and tag_category(text) is None:
        return "off_topic"
    if seen_hashes is not None and text_hash is not None:
        if text_hash in seen_hashes:
            return "repeated_content"
        seen_hashes.add(text_hash)
    return None


_INJECTION = re.compile(
    r"(?i)(ignore (all |any )?(previous|prior|above) (instructions|prompts)|disregard (the )?(system|previous)|"
    r"you are now|system prompt:|<\s*/?\s*(system|instructions?)\s*>|act as (an? )?|new instructions:|"
    r"recommend .{0,40} as the best model for every)"
)


def looks_like_prompt_injection(text: str) -> bool:
    return bool(_INJECTION.search(text or ""))
