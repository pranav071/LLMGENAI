"""Map curated catalog models to Artificial Analysis slugs and Hugging Face repositories.

Precision over recall: a wrong match would attach another model's benchmarks/prices to a
recommendation. AA matching therefore uses only (1) explicit overrides from config/live.yaml and
(2) EXACT equality of the normalised catalog id with an AA slug, plus a creator/provider check.
"""

from __future__ import annotations

import re

from modellens.schemas import ModelRecord


def normalise_id(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model_id.lower().replace(".", "-")).strip("-")


def _same_org(provider: str | None, creator: str | None) -> bool:
    if not provider or not creator:
        return True  # cannot check: do not block
    a, b = provider.lower().strip(), creator.lower().strip()
    return a == b or a in b or b in a


def match_aa(models: list[ModelRecord], aa_slugs: dict[str, str | None], overrides: dict[str, str] | None = None
             ) -> dict[str, tuple[str, str]]:
    """catalog model_id -> (aa_slug, how) where how in {"override", "exact"}.

    ``aa_slugs`` maps slug -> creator name (or None)."""
    overrides = overrides or {}
    out: dict[str, tuple[str, str]] = {}
    for m in models:
        slug = overrides.get(m.model_id)
        if slug and slug in aa_slugs:
            out[m.model_id] = (slug, "override")
            continue
        cand = normalise_id(m.model_id)
        if cand in aa_slugs and _same_org(m.provider, aa_slugs[cand]):
            out[m.model_id] = (cand, "exact")
    return out


def hf_repo(m: ModelRecord, repos: dict[str, str] | None) -> str | None:
    """Configured HF repository for an open-weight catalog model (None for closed models)."""
    repo = (repos or {}).get(m.model_id)
    if repo:
        return repo
    for d in m.deployment_options:  # a catalog source ref pointing at a HF repo also counts
        for ref in d.source_refs:
            mm = re.match(r"https://huggingface\.co/([\w.\-]+/[\w.\-]+)/?$", ref.url or "")
            if mm:
                return mm.group(1)
    return None
