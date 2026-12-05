from __future__ import annotations

import hashlib
import re
import unicodedata

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in into is it its
    me my of on or our so than that the their them then there these they this to was we were what when which
    who will with would you your""".split()
)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace(" ", " ")
    return _WS.sub(" ", text).strip()


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase tokenizer that keeps version strings like 'gpt-4.1' or '3.5' intact."""
    toks = _TOKEN.findall(normalize_text(text).lower())
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


def content_hash(text: str) -> str:
    """Hash of whitespace/case-normalised text, used for exact deduplication."""
    return hashlib.sha256(normalize_text(text).lower().encode("utf-8")).hexdigest()[:16]


def shingles(text: str, n: int = 5) -> set[str]:
    toks = tokenize(text, remove_stopwords=False)
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def word_count(text: str) -> int:
    return len(normalize_text(text).split())


def split_sentences(text: str) -> list[str]:
    text = normalize_text(text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    return [p.strip() for p in parts if p.strip()]
