"""Integrate validated live evidence into the EXISTING transparent ranking.

Two mechanisms, both reported per model in ``provenance``:

1. Gap filling (catalog values always win): when the curated catalog has no price / latency tier /
   context window, the Artificial Analysis price, an AA-speed-derived latency tier, or the Hugging
   Face config context length is used instead, so constraints that were "unknown" can be verified.
2. One additional factor, ``benchmark_evidence`` = AA Intelligence Index / max index in the AA
   dataset. It enters the same weighted sum with its own configurable weight; missing values get the
   same neutral prior + "missing" flag as every other factor. ``accuracy_priority`` boosts it.

The research pipeline never calls this module, so offline experiments are unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from modellens.live.evidence import LiveEvidenceBundle
from modellens.schemas import ModelRecord


@dataclass
class LiveScoring:
    models: list[ModelRecord]
    benchmark: dict[str, float | None]
    benchmark_explanation: dict[str, str]
    latency_explanation: dict[str, str]
    provenance: dict[str, list[str]] = field(default_factory=dict)
    weight: float = 0.2
    factor_name: str = "benchmark_evidence"

    def ranking_cfg(self, rcfg: dict) -> dict:
        """Ranking config with the live factor added to the defaults and to the accuracy priority."""
        p2f = {k: list(v) for k, v in rcfg["priority_to_factor"].items()}
        if self.factor_name not in p2f.get("accuracy_priority", []):
            p2f.setdefault("accuracy_priority", []).append(self.factor_name)
        return {**rcfg, "default_weights": {**rcfg["default_weights"], self.factor_name: self.weight},
                "priority_to_factor": p2f}


def latency_tier_from_speed(tps: float | None, tiers: dict) -> str | None:
    if tps is None:
        return None
    if tps >= tiers.get("fast_min_tps", 150):
        return "fast"
    return "medium" if tps >= tiers.get("medium_min_tps", 60) else "slow"


def build_live_scoring(models: list[ModelRecord], bundle: LiveEvidenceBundle, live_cfg: dict) -> LiveScoring:
    sc = live_cfg.get("scoring", {})
    out_models: list[ModelRecord] = []
    bench: dict[str, float | None] = {}
    bexpl: dict[str, str] = {}
    lexpl: dict[str, str] = {}
    prov: dict[str, list[str]] = {}
    top = bundle.aa_index_max
    for m in models:
        ev = bundle.models.get(m.model_id)
        aa = ev.aa if ev else None
        hf = ev.hf if ev else None
        upd: dict = {}
        notes: list[str] = []
        if aa and sc.get("fill_missing_prices", True) and (m.input_price_per_mtok is None or m.output_price_per_mtok is None) \
                and aa.price_input_per_mtok is not None and aa.price_output_per_mtok is not None:
            upd.update(input_price_per_mtok=aa.price_input_per_mtok, output_price_per_mtok=aa.price_output_per_mtok,
                       pricing_snapshot_date=aa.retrieved_at.date())
            notes.append(f"price ${aa.price_input_per_mtok:g}/${aa.price_output_per_mtok:g} per 1M tokens from "
                         f"Artificial Analysis [AA:{aa.slug}] (catalog had none)")
        if aa and sc.get("fill_missing_latency_tier", True) and m.latency_tier is None:
            tier = latency_tier_from_speed(aa.output_tokens_per_second, sc.get("latency_tiers", {}))
            if tier:
                upd["latency_tier"] = tier
                notes.append(f"latency tier '{tier}' derived from AA output speed {aa.output_tokens_per_second:g} tok/s "
                             f"[AA:{aa.slug}]")
                lexpl[m.model_id] = f"latency tier: {tier} (from AA speed {aa.output_tokens_per_second:g} tok/s)"
        if hf and sc.get("fill_missing_context_window", True) and m.context_window is None and hf.context_length:
            upd["context_window"] = hf.context_length
            notes.append(f"context window {hf.context_length:,} tokens from Hugging Face config.json [HF:{hf.repo_id}]")
        out_models.append(m.model_copy(update=upd) if upd else m)
        if aa and aa.intelligence_index is not None and top:
            bench[m.model_id] = aa.intelligence_index / top
            bexpl[m.model_id] = (f"AA Intelligence Index {aa.intelligence_index:g} / dataset max {top:g} "
                                 f"({aa.aa_name}) [AA:{aa.slug}]")
        else:
            bench[m.model_id] = None
            bexpl[m.model_id] = ("no Artificial Analysis match for this catalog model" if not aa
                                 else "Artificial Analysis has not published an Intelligence Index for this model")
        if notes:
            prov[m.model_id] = notes
    return LiveScoring(models=out_models, benchmark=bench, benchmark_explanation=bexpl, latency_explanation=lexpl,
                       provenance=prov, weight=float(sc.get("benchmark_weight", 0.2)))
