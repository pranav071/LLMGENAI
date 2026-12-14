"""Normalised, validated live evidence (Artificial Analysis + Hugging Face) with provenance.

Every value carries the service it came from, a citable URL and the UTC time it was retrieved.
Out-of-range or malformed values are dropped (and reported in ``validation_notes``), never coerced:
a missing metric is shown as missing, not as zero.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from modellens.live.cache import utcnow

SourceKind = Literal["artificial_analysis", "hugging_face", "catalog", "dataset"]


class Citation(BaseModel):
    """A citable source. ``cid`` is the token the explanation must use, e.g. ``AA:claude-opus-5-5``."""

    cid: str
    kind: SourceKind
    title: str
    url: str | None = None
    retrieved_at: datetime | None = None
    note: str | None = None


class AAMetrics(BaseModel):
    slug: str
    aa_name: str
    creator: str | None = None
    release_date: str | None = None
    intelligence_index: float | None = None
    domain_indexes: dict[str, float] = Field(default_factory=dict)  # finance, legal, engineering, ...
    price_input_per_mtok: float | None = None
    price_output_per_mtok: float | None = None
    price_cache_hit_per_mtok: float | None = None
    output_tokens_per_second: float | None = None
    time_to_first_token_s: float | None = None
    time_to_first_answer_token_s: float | None = None
    performance_source: Literal["performance_v3", "performance(deprecated)"] | None = None
    intelligence_index_cost_per_task_usd: float | None = None
    intelligence_index_version: float | None = None
    url: str
    retrieved_at: datetime
    validation_notes: list[str] = Field(default_factory=list)


class HFMetadata(BaseModel):
    repo_id: str
    url: str
    license: str | None = None
    license_link: str | None = None
    pipeline_tag: str | None = None
    library_name: str | None = None
    architectures: list[str] = Field(default_factory=list)
    model_type: str | None = None
    context_length: int | None = None
    parameters_total: int | None = None
    gated: str | bool | None = None
    downloads: int | None = None
    likes: int | None = None
    last_modified: str | None = None
    base_model: list[str] = Field(default_factory=list)
    card_capabilities: dict[str, str] = Field(default_factory=dict)  # capability -> short verbatim excerpt
    tags: list[str] = Field(default_factory=list)
    retrieved_at: datetime
    notes: list[str] = Field(default_factory=list)


class ModelLiveEvidence(BaseModel):
    model_id: str
    aa: AAMetrics | None = None
    aa_match: str | None = None  # "exact" | "override" | None
    hf: HFMetadata | None = None


class LiveEvidenceBundle(BaseModel):
    models: dict[str, ModelLiveEvidence] = Field(default_factory=dict)
    aa_fetched_at: datetime | None = None
    aa_from_cache: bool = False
    aa_stale: bool = False
    aa_index_max: float | None = None  # max intelligence index across the whole AA dataset (normaliser)
    aa_index_version: float | None = None
    aa_n_models: int = 0
    aa_rate_limit: dict[str, str] = Field(default_factory=dict)
    errors: dict[str, str] = Field(default_factory=dict)  # service -> sanitised error message

    def citations(self) -> dict[str, Citation]:
        out: dict[str, Citation] = {}
        for ev in self.models.values():
            if ev.aa:
                out[f"AA:{ev.aa.slug}"] = Citation(cid=f"AA:{ev.aa.slug}", kind="artificial_analysis",
                                                   title=f"Artificial Analysis — {ev.aa.aa_name}", url=ev.aa.url,
                                                   retrieved_at=ev.aa.retrieved_at)
            if ev.hf:
                out[f"HF:{ev.hf.repo_id}"] = Citation(cid=f"HF:{ev.hf.repo_id}", kind="hugging_face",
                                                      title=f"Hugging Face model card — {ev.hf.repo_id}",
                                                      url=ev.hf.url, retrieved_at=ev.hf.retrieved_at)
        return out


# ------------------------------------------------------------------ validation helpers
def num(value: Any, lo: float, hi: float, name: str, notes: list[str]) -> float | None:
    """A finite number within [lo, hi], else None (with a note). None stays None silently."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        notes.append(f"{name}: non-numeric value dropped")
        return None
    v = float(value)
    if not math.isfinite(v) or v < lo or v > hi:
        notes.append(f"{name}: out-of-range value {v} dropped (valid {lo}..{hi})")
        return None
    return v


# ------------------------------------------------------------------ freshness
FreshLevel = Literal["fresh", "aging", "stale", "unknown"]


def freshness(ts: datetime | None, fresh_hours: float = 24, aging_hours: float = 168,
              now: datetime | None = None) -> tuple[FreshLevel, str]:
    if ts is None:
        return "unknown", "retrieval time unknown"
    now = now or utcnow()
    if ts.tzinfo is None:
        from datetime import timezone

        ts = ts.replace(tzinfo=timezone.utc)
    hours = max(0.0, (now - ts).total_seconds() / 3600)
    age = f"{hours * 60:.0f} min ago" if hours < 1 else (f"{hours:.0f} h ago" if hours < 48 else f"{hours / 24:.0f} days ago")
    level: FreshLevel = "fresh" if hours <= fresh_hours else ("aging" if hours <= aging_hours else "stale")
    return level, age


def date_freshness(d, fresh_days: int = 30, aging_days: int = 180, now: datetime | None = None) -> tuple[FreshLevel, str]:
    """Freshness of a curated catalog date (pricing snapshot / verification date)."""
    if d is None:
        return "unknown", "never verified"
    now = now or utcnow()
    days = (now.date() - d).days
    level: FreshLevel = "fresh" if days <= fresh_days else ("aging" if days <= aging_days else "stale")
    return level, f"verified {d.isoformat()} ({days} days ago)"
