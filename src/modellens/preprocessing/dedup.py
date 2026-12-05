"""Exact (content hash) and near-duplicate (shingle Jaccard) detection.

Returns a mapping item_id -> canonical item_id for duplicates; canonical items map to themselves.
O(n^2) on candidates sharing a shingle bucket, which is fine for corpora of ~10^4 passages.
"""

from __future__ import annotations

from collections import defaultdict

from modellens.utils.text import content_hash, jaccard, shingles, tokenize

SHORT_TEXT_WORDS = 60
SHORT_TEXT_TOKEN_JACCARD = 0.9


def find_duplicates(items: list[tuple[str, str]], threshold: float = 0.85, shingle_size: int = 5) -> dict[str, str]:
    """items: (id, text) in priority order (earlier items become canonical)."""
    canonical: dict[str, str] = {}
    by_hash: dict[str, str] = {}
    sh: dict[str, set[str]] = {}
    tok_sets: dict[str, set[str]] = {}
    buckets: dict[str, list[str]] = defaultdict(list)
    for iid, text in items:
        h = content_hash(text)
        if h in by_hash:
            canonical[iid] = by_hash[h]
            continue
        s = shingles(text, shingle_size)
        toks = set(tokenize(text, remove_stopwords=False))
        cands: set[str] = set()
        for g in list(s)[:200]:
            cands.update(buckets.get(g, ()))
        match = None
        for c in sorted(cands):
            # shingle overlap for long texts; token-set overlap for short reposts with small edits
            if jaccard(s, sh[c]) >= threshold or (
                len(toks) <= SHORT_TEXT_WORDS and len(tok_sets[c]) <= SHORT_TEXT_WORDS
                and jaccard(toks, tok_sets[c]) >= SHORT_TEXT_TOKEN_JACCARD
            ):
                match = c
                break
        if match:
            canonical[iid] = match
            continue
        canonical[iid] = iid
        by_hash[h] = iid
        sh[iid] = s
        tok_sets[iid] = toks
        for g in s:
            buckets[g].append(iid)
    return canonical


def duplicate_rate(canonical: dict[str, str]) -> float:
    if not canonical:
        return 0.0
    return sum(1 for k, v in canonical.items() if k != v) / len(canonical)
