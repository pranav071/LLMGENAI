"""Leakage-safe dataset splitting (Module H).

* Pairs are split by claim group, never by pair.
* Near-duplicate claims are merged into one group (union-find over shingle Jaccard).
* Evidence shared across claim groups is handled by one of two policies:
  - "drop_from_dev" (default): pairs in dev/train whose evidence cluster (incl. near-duplicates)
    also occurs in test are removed from dev/train (split=None) and counted in the manifest;
  - "merge_groups": claim groups sharing evidence are merged (strictest, but on real data this can
    collapse most claims of a model into one group).
  Either way, no evidence text appears in both a tuning split and the test split.
* Optional model-held-out partition.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict

from modellens.schemas import Claim, ClaimEvidencePair, Evidence
from modellens.utils.text import jaccard, shingles


class _UF:
    def __init__(self):
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _ev_key(p: ClaimEvidencePair, evidence: dict[str, Evidence]) -> str:
    e = evidence.get(p.evidence_id)
    return (e.duplicate_of or e.evidence_id) if e else p.evidence_id


def claim_groups(pairs: list[ClaimEvidencePair], claims: dict[str, Claim], evidence: dict[str, Evidence],
                 near_dup_jaccard: float = 0.6, merge_shared_evidence: bool = False) -> dict[str, str]:
    """claim_id -> group id."""
    uf = _UF()
    cids = sorted({p.claim_id for p in pairs})
    for c in cids:
        uf.find(c)
    sh = {c: shingles(claims[c].claim_text, 3) if c in claims else set() for c in cids}
    for i, a in enumerate(cids):
        for b in cids[i + 1:]:
            if jaccard(sh[a], sh[b]) >= near_dup_jaccard:
                uf.union(a, b)
    if merge_shared_evidence:
        by_doc: dict[str, set[str]] = defaultdict(set)
        for p in pairs:
            by_doc[_ev_key(p, evidence)].add(p.claim_id)
        for cs in by_doc.values():
            cs = sorted(cs)
            for other in cs[1:]:
                uf.union(cs[0], other)
    return {c: uf.find(c) for c in cids}


def split_pairs(pairs: list[ClaimEvidencePair], claims: dict[str, Claim], evidence: dict[str, Evidence],
                dev_fraction: float, seed: int, near_dup_jaccard: float = 0.6,
                model_heldout: list[str] | None = None, train_fraction: float = 0.0,
                evidence_policy: str = "drop_from_dev") -> tuple[list[ClaimEvidencePair], dict]:
    model_heldout = model_heldout or []
    groups = claim_groups(pairs, claims, evidence, near_dup_jaccard, merge_shared_evidence=evidence_policy == "merge_groups")
    gids = sorted(set(groups.values()))
    rng = random.Random(seed)
    rng.shuffle(gids)
    held = {g for g in gids if any(p.model_id in model_heldout for p in pairs if groups[p.claim_id] == g)}
    rest = [g for g in gids if g not in held]
    # size-aware greedy assignment so pair counts match the requested fractions
    sizes = Counter(groups[p.claim_id] for p in pairs)
    total = sum(sizes[g] for g in rest) or 1
    targets = {"train": train_fraction, "dev": dev_fraction, "test": 1 - dev_fraction - train_fraction}
    assigned: dict[str, str] = {g: "model_heldout" for g in held}
    filled = Counter()
    for g in rest:
        split = max(targets, key=lambda s: targets[s] - filled[s] / total if targets[s] > 0 else -1)
        assigned[g] = split
        filled[split] += sizes[g]
    out = [p.model_copy(update={"split": assigned[groups[p.claim_id]]}) for p in pairs]
    held_keys = {_ev_key(p, evidence) for p in out if p.split in ("test", "model_heldout")}
    dropped = 0
    for i, p in enumerate(out):
        if p.split in ("dev", "train") and _ev_key(p, evidence) in held_keys:
            out[i] = p.model_copy(update={"split": None})
            dropped += 1
    manifest = {
        "evidence_policy": evidence_policy,
        "dev_pairs_dropped_for_evidence_overlap": dropped,
        "seed": seed,
        "group_key": "claim_id (+near-duplicate claims, +shared evidence)",
        "n_groups": len(gids),
        "groups": {g: assigned[g] for g in sorted(assigned)},
        "claim_to_group": groups,
        "pair_counts": {str(k): v for k, v in Counter(p.split for p in out).items()},
        "label_counts": {str(s): dict(Counter(p.alignment_label for p in out if p.split == s)) for s in
                         sorted({p.split for p in out}, key=str)},
        "model_heldout": model_heldout,
    }
    return out, manifest


def check_leakage(pairs: list[ClaimEvidencePair], evidence: dict[str, Evidence] | None = None) -> list[str]:
    """Return a list of human-readable leakage problems (empty = clean)."""
    problems = []
    by_claim = defaultdict(set)
    by_ev = defaultdict(set)
    for p in pairs:
        by_claim[p.claim_id].add(p.split)
        key = p.evidence_id
        if evidence and p.evidence_id in evidence and evidence[p.evidence_id].duplicate_of:
            key = evidence[p.evidence_id].duplicate_of
        by_ev[key].add(p.split)
    for c, s in by_claim.items():
        if len(s - {None}) > 1:
            problems.append(f"claim {c} appears in splits {sorted(s - {None})}")
    for e, s in by_ev.items():
        if {"dev", "test"} <= s or {"train", "test"} <= s:
            problems.append(f"evidence {e} appears in splits {sorted(s - {None})}")
    return problems
