"""Official provider documents: configured URLs on allowed domains + manual ingestion."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from modellens.collection.http import FetchError, PoliteClient
from modellens.preprocessing.cleaning import clean_text, html_to_text
from modellens.schemas import SourceDocument
from modellens.utils.logging import get_logger
from modellens.utils.text import content_hash

log = get_logger(__name__)


def _domain_ok(url: str, allowed: list[str]) -> bool:
    host = urlparse(url).netloc.lower()
    return any(host == d or host.endswith("." + d) for d in allowed)


_DATE_PATTERNS = [
    re.compile(r'<meta[^>]+(?:property|name)="(?:article:published_time|datePublished|publish_date|date)"[^>]+content="(\d{4}-\d{2}-\d{2})'),
    re.compile(r'"datePublished"\s*:\s*"(\d{4}-\d{2}-\d{2})'),
    re.compile(r'<time[^>]+datetime="(\d{4}-\d{2}-\d{2})'),
]


def publication_date(html: str) -> date | None:
    """Publication date from page metadata only (never guessed from text)."""
    for pat in _DATE_PATTERNS:
        m = pat.search(html or "")
        if m:
            try:
                return date.fromisoformat(m.group(1))
            except ValueError:
                continue
    return None


def provider_urls(cfg: dict, models: list | None = None) -> list[tuple[str, list[str]]]:
    """Configured URLs plus every catalog announcement URL, de-duplicated, with the catalog model ids
    each URL announces (used as model attribution for the claims extracted from it)."""
    out: dict[str, list[str]] = {u: [] for u in cfg["sources"]["providers"].get("urls") or []}
    for m in models or []:
        for u in getattr(m, "announcement_urls", []) or []:
            out.setdefault(u, [])
            if m.model_id not in out[u]:
                out[u].append(m.model_id)
    return list(out.items())


def collect_provider_urls(cfg: dict, client: PoliteClient, limit: int | None = None,
                          dry_run: bool = False, models: list | None = None) -> tuple[list[SourceDocument], list[dict]]:
    pc = cfg["sources"]["providers"]
    docs, log_rows = [], []
    for url, announced in provider_urls(cfg, models)[:limit]:
        if not _domain_ok(url, pc["allowed_domains"]):
            log_rows.append({"url": url, "status": "skipped: domain not in allowed_domains"})
            continue
        if dry_run:
            log_rows.append({"url": url, "status": "planned"})
            continue
        try:
            r = client.get(url)
        except FetchError as e:
            log_rows.append({"url": url, "status": f"unavailable: {e}"})
            continue
        if r.get("status") and int(r["status"]) >= 400:
            log_rows.append({"url": url, "status": f"unavailable: HTTP {r['status']}"})
            continue
        if not _domain_ok(r["url"], pc["allowed_domains"]):  # redirected off an official domain
            log_rows.append({"url": url, "status": f"skipped: redirected to {r['url']}"})
            continue
        text, title = html_to_text(r["text"])
        if len(text) < 300:
            log_rows.append({"url": url, "status": "skipped: page text too short (JS-rendered?)", "chars": len(text)})
            continue
        docs.append(SourceDocument(source_id=f"S-prov-{content_hash(url)[:10]}", source_type="provider_official",
                                   url=r["url"], title=title, author_or_org=urlparse(r["url"]).netloc,
                                   publication_date=publication_date(r["text"]),
                                   retrieved_at=datetime.now(timezone.utc), collector="provider_web",
                                   independence="provider", text=text, content_hash=content_hash(text),
                                   model_mentions=announced,
                                   license_note="provider documentation; stored for research analysis only (not redistributed)",
                                   extra={"announced_models": announced, "requested_url": url}))
        log_rows.append({"url": url, "status": "ok", "chars": len(text), "models": announced})
    return docs, log_rows


def ingest_manual(directory: Path, source_type: str, independence: str = "unknown") -> list[SourceDocument]:
    """Manual ingestion of .txt/.md/.html/.json files. A sidecar <file>.meta.json may provide url, title,
    author_or_org, publication_date, independence."""
    docs = []
    if not directory.exists():
        return docs
    for f in sorted(directory.iterdir()):
        if f.suffix.lower() not in {".txt", ".md", ".html", ".htm", ".json"} or f.name.endswith(".meta.json"):
            continue
        meta_file = f.with_suffix(f.suffix + ".meta.json")
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        raw = f.read_text(encoding="utf-8", errors="replace")
        if f.suffix.lower() in {".html", ".htm"}:
            text, title = html_to_text(raw)
            meta.setdefault("title", title)
        elif f.suffix.lower() == ".json":
            obj = json.loads(raw)
            text = obj.get("text", "")
            meta = {**{k: v for k, v in obj.items() if k != "text"}, **meta}
        else:
            text = clean_text(raw)
        docs.append(SourceDocument(
            source_id=f"S-man-{content_hash(f.name + text[:200])[:10]}", source_type=source_type, url=meta.get("url"),
            title=meta.get("title") or f.stem, author_or_org=meta.get("author_or_org"),
            publication_date=meta.get("publication_date"), retrieved_at=datetime.now(timezone.utc),
            collector="manual_import", independence=meta.get("independence", independence), text=text,
            content_hash=content_hash(text), data_provenance="manual_import", license_note=meta.get("license_note")))
    return docs
