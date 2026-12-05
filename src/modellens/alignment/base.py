from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone

from modellens.schemas import AlignmentPrediction, ClaimEvidencePair


class AlignmentMethod(ABC):
    name: str = "base"
    version: str = "unversioned"

    @abstractmethod
    def predict(self, pairs: list[ClaimEvidencePair]) -> list[AlignmentPrediction]:
        ...

    def _pred(self, p: ClaimEvidencePair, **kw) -> AlignmentPrediction:
        return AlignmentPrediction(pair_id=p.pair_id, claim_id=p.claim_id, evidence_id=p.evidence_id,
                                   method=self.name, method_version=self.version,
                                   created_at=datetime.now(timezone.utc), **kw)


def map_nli_label(raw: str) -> str:
    """Map a checkpoint's NLI label string to our classes. Raises on unknown labels instead of guessing."""
    r = raw.lower()
    if r.startswith("entail"):
        return "support"
    if r.startswith("contradict"):
        return "contradiction"
    if r.startswith("neutral"):
        return "insufficient"
    raise ValueError(f"unrecognised NLI label {raw!r}; set an explicit label map")


def signed_score(label: str, alignment_score: float | None) -> float:
    """Signed agreement in [-1, 1] used by aggregation; insufficient -> 0 (and excluded from weights)."""
    if label == "insufficient" or alignment_score is None:
        return 0.0
    return max(-1.0, min(1.0, (alignment_score - 5.0) / 5.0))
