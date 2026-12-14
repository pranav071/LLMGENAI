"""Hugging Face Hub metadata (READ-ONLY): model info, config.json and the model card.

Only ``HfApi.model_info``, ``hf_hub_download`` (config.json) and ``ModelCard.load`` are used: no
repository is created, uploaded to or modified. Gated repositories (e.g. Gemma 3) expose metadata
but not files without a licence acceptance; that is recorded as a note, not an error.
"""

from __future__ import annotations

import json
import re
from typing import Any

from modellens.live.cache import JsonCache, utcnow
from modellens.live.evidence import HFMetadata
from modellens.utils.logging import get_logger, redact

log = get_logger(__name__)

# documented capability -> pattern searched in the model card text (short verbatim excerpt kept as evidence)
CARD_CAPABILITIES = {
    "tool_calling": r"function[- ]calling|tool[- ]use|tool[- ]calling|calling tools",
    "structured_output": r"structured output|json mode|json schema",
    "long_context": r"context (window|length) of [^.\n]{0,40}|\d{2,4}k (token )?context|\d{2,4}k-token",
    "reasoning": r"reasoning effort|chain[- ]of[- ]thought|reasoning (mode|capabilit)",
    "multilingual": r"multilingual|\d{2,3}\+? languages",
    "vision": r"image (input|understanding)|vision|multimodal",
    "quantization": r"mxfp4|int4|4-bit|quantiz",
}


def card_capabilities(text: str) -> dict[str, str]:
    out = {}
    for cap, pat in CARD_CAPABILITIES.items():
        m = re.search(pat, text or "", flags=re.IGNORECASE)
        if m:
            a, b = max(0, m.start() - 60), min(len(text), m.end() + 60)
            out[cap] = " ".join(text[a:b].split())
    return out


def context_from_config(cfg: dict | None) -> int | None:
    if not isinstance(cfg, dict):
        return None
    for src in (cfg, cfg.get("text_config") or {}):
        for k in ("max_position_embeddings", "max_sequence_length", "n_positions", "seq_length"):
            v = src.get(k) if isinstance(src, dict) else None
            if isinstance(v, int) and 512 <= v <= 100_000_000:
                return v
    return None


class HuggingFaceClient:
    """``api`` / ``download`` / ``load_card`` are injectable for tests (mocked Hub)."""

    def __init__(self, token: str | None, cfg: dict, cache: JsonCache, api: Any = None, download=None, load_card=None):
        self.token = token
        self.cfg = cfg
        self.cache = cache
        self._api, self._download, self._load_card = api, download, load_card

    def _hub(self):
        if self._api is None:
            from huggingface_hub import HfApi, ModelCard, hf_hub_download

            self._api = HfApi(token=self.token)
            self._download = self._download or hf_hub_download
            self._load_card = self._load_card or ModelCard.load
        return self._api

    def _fetch(self, repo_id: str) -> dict:
        api = self._hub()
        notes: list[str] = []
        info = api.model_info(repo_id, expand=["cardData", "config", "gated", "lastModified", "library_name",
                                               "pipeline_tag", "safetensors", "tags", "downloads", "likes"])
        card = info.card_data.to_dict() if getattr(info, "card_data", None) else {}
        config = None
        try:
            path = self._download(repo_id, "config.json", token=self.token)
            with open(path, encoding="utf-8") as fh:
                config = json.load(fh)
        except Exception as e:  # noqa: BLE001 - gated / missing file: metadata still usable
            notes.append("config.json not accessible (gated repository: licence acceptance required)"
                         if "Gated" in type(e).__name__ else f"config.json not available ({type(e).__name__})")
        text = ""
        try:
            text = self._load_card(repo_id, token=self.token).text or ""
        except Exception as e:  # noqa: BLE001
            notes.append(f"model card not available ({type(e).__name__})")
        cfg_api = getattr(info, "config", None) or {}
        archs = (config or {}).get("architectures") or cfg_api.get("architectures") or []
        base = card.get("base_model")
        st = getattr(info, "safetensors", None)
        return {
            "repo_id": repo_id, "url": f"{self.cfg.get('hub_url', 'https://huggingface.co')}/{repo_id}",
            "license": card.get("license"), "license_link": card.get("license_link"),
            "pipeline_tag": getattr(info, "pipeline_tag", None), "library_name": getattr(info, "library_name", None),
            "architectures": list(archs), "model_type": (config or {}).get("model_type") or cfg_api.get("model_type"),
            "context_length": context_from_config(config),
            "parameters_total": getattr(st, "total", None) if st else None,
            "gated": getattr(info, "gated", None), "downloads": getattr(info, "downloads", None),
            "likes": getattr(info, "likes", None),
            "last_modified": str(info.last_modified) if getattr(info, "last_modified", None) else None,
            "base_model": [base] if isinstance(base, str) else list(base or []),
            "card_capabilities": card_capabilities(text),
            "tags": [t for t in (getattr(info, "tags", None) or []) if not t.startswith("arxiv:")][:20],
            "notes": notes,
        }

    def metadata(self, repo_id: str, force_refresh: bool = False) -> HFMetadata:
        ttl = float(self.cfg.get("cache_ttl_hours", 24))
        key = JsonCache.key(repo_id)
        if not force_refresh:
            hit = self.cache.get("hugging_face", key, ttl)
            if hit:
                return HFMetadata(**hit[0], retrieved_at=hit[1])
        try:
            value = self._fetch(repo_id)
        except Exception as e:  # noqa: BLE001
            stale = self.cache.get("hugging_face", key, None)
            if stale:
                md = HFMetadata(**stale[0], retrieved_at=stale[1])
                md.notes.append("live lookup failed; showing cached metadata")
                return md
            from modellens.live.artificial_analysis import LiveSourceError

            name = type(e).__name__
            msg = "repository not found" if "NotFound" in name else ("invalid token" if "401" in str(e) else name)
            log.warning("Hugging Face %s: %s", repo_id, redact(msg))
            raise LiveSourceError(f"Hugging Face: {repo_id}: {msg}") from None
        ts = self.cache.set("hugging_face", key, value)
        return HFMetadata(**value, retrieved_at=ts or utcnow())
