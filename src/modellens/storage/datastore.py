"""Read access to the active dataset (demo fixture or real research data).

The online recommender, API, app and notebooks all go through this class, so swapping the
underlying data never requires touching downstream modules.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

from modellens.config import Paths, get_paths, load_config
from modellens.schemas import (
    AlignmentPrediction,
    Annotation,
    Claim,
    ClaimEvidencePair,
    Evidence,
    ModelRecord,
    SourceDocument,
)
from modellens.utils.io import read_jsonl, read_models


class SyntheticDataInResearchMode(RuntimeError):
    """Raised instead of silently serving the synthetic demo fixture as research data."""


class DataStore:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.paths: Paths = get_paths(self.cfg)
        if self.mode == "research":
            demo_dir = (self.paths.root / self.cfg["paths"]["demo"]).resolve()
            if self.paths.data_dir.resolve() == demo_dir:
                raise SyntheticDataInResearchMode(f"research mode resolved to the demo directory {demo_dir}")

    def _guard(self, rows: list, what: str) -> list:
        """In research mode, refuse any record marked as synthetic (no silent fallback to the fixture)."""
        if self.mode == "research":
            bad = sum(1 for r in rows if getattr(r, "is_synthetic", False)
                      or getattr(r, "data_provenance", None) == "synthetic_fixture")
            if bad:
                raise SyntheticDataInResearchMode(
                    f"{bad} synthetic {what} found in research data ({self.paths.data_dir}); refusing to load")
        return rows

    @property
    def mode(self) -> str:
        return self.paths.mode

    @property
    def is_synthetic(self) -> bool:
        return self.mode == "demo"

    # ---- core tables -----------------------------------------------------------------
    @cached_property
    def models(self) -> list[ModelRecord]:
        return self._guard(read_models(self.paths.catalog, ModelRecord), "model records")

    @cached_property
    def model_index(self) -> dict[str, ModelRecord]:
        return {m.model_id: m for m in self.models}

    @cached_property
    def sources(self) -> list[SourceDocument]:
        return read_models(self.paths.sources, SourceDocument)

    @cached_property
    def claims(self) -> list[Claim]:
        return self._guard([c for c in read_models(self.paths.claims, Claim) if c.verification_status != "rejected"],
                           "claims")

    @cached_property
    def claim_index(self) -> dict[str, Claim]:
        return {c.claim_id: c for c in self.claims}

    @cached_property
    def evidence(self) -> list[Evidence]:
        return self._guard(read_models(self.paths.evidence, Evidence), "evidence passages")

    @cached_property
    def evidence_index(self) -> dict[str, Evidence]:
        return {e.evidence_id: e for e in self.evidence}

    @cached_property
    def pairs(self) -> list[ClaimEvidencePair]:
        return read_models(self.paths.pairs, ClaimEvidencePair)

    def annotations(self) -> list[Annotation]:
        out: list[Annotation] = []
        d = self.paths.annotations_dir / "completed"
        if d.exists():
            for f in sorted(d.glob("*.jsonl")):
                out.extend(read_models(f, Annotation))
        return out

    def adjudicated_pairs(self) -> list[ClaimEvidencePair]:
        f = self.paths.annotations_dir / "gold_pairs.jsonl"
        return self._guard(read_models(f, ClaimEvidencePair) if f.exists() else [], "pairs")

    def predictions(self, method: str) -> list[AlignmentPrediction]:
        return read_models(self.paths.predictions / f"alignment_{method}.jsonl", AlignmentPrediction)

    def available_prediction_methods(self) -> list[str]:
        if not self.paths.predictions.exists():
            return []
        return sorted(p.stem.removeprefix("alignment_") for p in self.paths.predictions.glob("alignment_*.jsonl"))

    def aggregated(self) -> list[dict]:
        return read_jsonl(self.paths.predictions / "aggregated_alignment.jsonl")

    def candidates(self) -> list[ModelRecord]:
        return [m for m in self.models if m.recommendation_candidate]

    def statistics(self) -> dict:
        from collections import Counter

        ann = self.annotations()
        return {
            "data_mode": self.mode,
            "synthetic": self.is_synthetic,
            "n_models": len(self.models),
            "n_candidates": len(self.candidates()),
            "n_claims": len(self.claims),
            "n_evidence": len(self.evidence),
            "n_pairs": len(self.pairs),
            "n_annotations": len(ann),
            "n_annotated_pairs": len({a.pair_id for a in ann}),
            "n_gold_pairs": len(self.adjudicated_pairs()),
            "providers": sorted({m.provider for m in self.models}),
            "claims_per_provider": dict(Counter(c.provider for c in self.claims)),
            "claims_per_category": dict(Counter(c.category for c in self.claims)),
            "claims_per_model": dict(Counter(c.model_id for c in self.claims)),
            "evidence_per_source_type": dict(Counter(e.source_type for e in self.evidence)),
            "pairs_per_source_type": dict(Counter(p.source_type for p in self.pairs)),
            "evidence_collection_dates": _date_range([e.retrieved_at for e in self.evidence]),
            "prediction_methods": self.available_prediction_methods(),
        }

    def exists(self) -> bool:
        return Path(self.paths.catalog).exists()


def _date_range(values) -> dict:
    vals = sorted(str(v)[:10] for v in values if v)
    return {"min": vals[0], "max": vals[-1]} if vals else {"min": None, "max": None}
