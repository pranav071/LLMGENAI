"""Stratified sampling of pairs for annotation and balanced double assignment (Module G)."""

from __future__ import annotations

import itertools
import random
from collections import defaultdict

from modellens.schemas import ClaimEvidencePair


def stratified_sample(pairs: list[ClaimEvidencePair], n: int, keys: list[str], seed: int) -> list[ClaimEvidencePair]:
    """Proportional allocation across strata (largest-remainder), random within stratum, deterministic."""
    if n >= len(pairs):
        return sorted(pairs, key=lambda p: p.pair_id)
    strata: dict[tuple, list[ClaimEvidencePair]] = defaultdict(list)
    for p in pairs:
        strata[tuple(getattr(p, k) for k in keys)].append(p)
    rng = random.Random(seed)
    total = len(pairs)
    quotas = {s: n * len(v) / total for s, v in strata.items()}
    alloc = {s: int(q) for s, q in quotas.items()}
    remainder = n - sum(alloc.values())
    for s in sorted(quotas, key=lambda s: (-(quotas[s] - alloc[s]), str(s)))[:remainder]:
        alloc[s] += 1
    out = []
    for s in sorted(strata, key=str):
        items = sorted(strata[s], key=lambda p: p.pair_id)
        rng.shuffle(items)
        out.extend(items[: alloc[s]])
    return sorted(out, key=lambda p: p.pair_id)


def assign(pair_ids: list[str], annotators: list[str], per_item: int, seed: int) -> dict[str, list[str]]:
    """Round-robin over annotator combinations so every pair of annotators overlaps (needed for kappa)."""
    combos = list(itertools.combinations(sorted(annotators), per_item))
    rng = random.Random(seed)
    ids = list(pair_ids)
    rng.shuffle(ids)
    out: dict[str, list[str]] = {a: [] for a in annotators}
    for i, pid in enumerate(ids):
        for a in combos[i % len(combos)]:
            out[a].append(pid)
    return {a: sorted(v) for a, v in out.items()}
