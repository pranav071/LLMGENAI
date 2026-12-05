"""SYNTHETIC annotations for the demo fixture only.

Labels come from the fixture author's intended labels (demo_fixture.FIXTURE_TRUTH), with a
deterministic ~15% disagreement injected for the second simulated annotator so that agreement and
adjudication code paths are exercised. Every record is tagged ``synthetic_fixture`` and these
functions refuse to run outside demo mode.
"""

from __future__ import annotations

import random

from modellens.demo_fixture import FIXTURE_TRUTH
from modellens.schemas import Annotation, ClaimEvidencePair, Evidence


def simulate(pairs: list[ClaimEvidencePair], evidence: dict[str, Evidence], assignments: dict[str, list[str]],
             data_mode: str, seed: int = 13) -> list[Annotation]:
    if data_mode != "demo":
        raise RuntimeError("synthetic annotations may only be generated in demo mode")
    rng = random.Random(seed)
    pidx = {p.pair_id: p for p in pairs}
    out = []
    for i, (ann, ids) in enumerate(sorted(assignments.items())):
        for pid in ids:
            p = pidx[pid]
            src = evidence[p.evidence_id].source_id if p.evidence_id in evidence else None
            rel, label, score, mixed, qual, ver = FIXTURE_TRUTH.get((p.claim_id, src), (0, "insufficient", None, False, False, False))
            if i % 2 == 1 and rng.random() < 0.15:  # simulated disagreement
                if label == "support":
                    label, score = "insufficient", None
                elif label == "contradiction":
                    label, score = "support", 6.0
                else:
                    rel = min(2, rel + 1)
            out.append(Annotation(pair_id=pid, annotator_id=ann, relevance=rel, alignment_label=label,
                                  alignment_score=score, mixed_evidence=mixed, confidence=4, source_quality=3,
                                  qualification_mismatch=qual, version_mismatch=ver,
                                  rationale="SYNTHETIC fixture label", label_provenance="synthetic_fixture"))
    return out
