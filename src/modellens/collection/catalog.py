"""Model catalog construction.

Identity fields come from ``data/raw/catalog/model_catalog_seed.yaml``. Specifications come from
official provider pages stored in ``data/raw/catalog/official_pages/`` (see ``official_specs``):
every value carries the page URL and a verbatim excerpt. Unknown stays null.

Records a team member has verified by hand (``verification_method == "human"``) are never overwritten.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml

from modellens.collection.official_specs import QuoteNotFound, build_record, load_pages, verify_catalog
from modellens.config import get_paths
from modellens.schemas import ModelRecord
from modellens.utils.io import read_models, write_models


def official_pages_dir(cfg: dict) -> Path:
    return get_paths(cfg).raw / "catalog" / "official_pages"


def fetch_official_pages(cfg: dict, client, refresh: bool = False, dry_run: bool = False) -> dict:
    """Fetch configured official pages once (robots-checked, rate-limited). Existing files are kept
    unless ``refresh``; HTML is reduced to text, Markdown docs are stored as-is."""
    from modellens.collection.http import FetchError
    from modellens.preprocessing.cleaning import html_to_text

    out_dir = official_pages_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = (cfg["sources"].get("catalog") or {}).get("official_pages") or {}
    stats = {"configured": len(pages), "kept": 0, "fetched": 0, "failed": {}}
    for key, url in pages.items():
        dest = out_dir / f"{key}.txt"
        if dest.exists() and not refresh:
            stats["kept"] += 1
            continue
        if dry_run:
            continue
        try:
            r = client.get(url, use_cache=not refresh)
        except FetchError as exc:
            stats["failed"][key] = str(exc)[:200]
            continue
        is_md = r["url"].endswith((".md", ".md.txt")) or url.endswith((".md", ".md.txt"))
        text, title = (r["text"], None) if is_md else html_to_text(r["text"])
        dest.write_text(f"URL: {r['url']}\nFETCHED: {r['fetched_at']}\nTITLE: {title}\n\n{text}", encoding="utf-8")
        stats["fetched"] += 1
    return stats


def load_seed(path: Path) -> list[dict]:
    return (yaml.safe_load(path.read_text()) or {}).get("models", [])


def build_catalog(cfg: dict) -> dict:
    paths = get_paths(cfg)
    seed_path = paths.raw / "catalog" / "model_catalog_seed.yaml"
    if not seed_path.exists():
        raise FileNotFoundError(f"missing {seed_path}")
    pages = load_pages(official_pages_dir(cfg)) if official_pages_dir(cfg).exists() else {}
    existing = {m.model_id: m for m in read_models(paths.catalog, ModelRecord)} if paths.catalog.exists() else {}
    out, problems, refused = [], {}, []
    for seed in load_seed(seed_path):
        prev = existing.get(seed["model_id"])
        if prev is not None and prev.verification_method == "human":
            out.append(prev)
            continue
        try:
            rec, probs = build_record(seed, pages)
        except QuoteNotFound as exc:
            refused.append(str(exc))
            continue
        out.append(rec)
        if probs:
            problems[rec.model_id] = probs
    if refused:
        raise QuoteNotFound("manual seed quotes not found on official pages:\n" + "\n".join(refused))
    write_models(paths.catalog, out)
    ver = verify_catalog(out, pages)
    return {"models": len(out), "by_provider": {p: sum(m.provider == p for m in out) for p in sorted({m.provider for m in out})},
            "with_official_specs": sum(m.verification_method == "official_page_extraction" for m in out),
            "recommendation_candidates": sum(m.recommendation_candidate and m.availability in ("available", "preview") for m in out),
            "excerpts_verified": ver["excerpts_checked"], "excerpt_failures": len(ver["failures"]),
            "gaps": problems, "file": str(paths.catalog), "snapshot": str(date.today()),
            "note": "automated extraction from official pages; a human spot-check is still required"}


def verify(cfg: dict) -> dict:
    paths = get_paths(cfg)
    models = read_models(paths.catalog, ModelRecord)
    return verify_catalog(models, load_pages(official_pages_dir(cfg)))
