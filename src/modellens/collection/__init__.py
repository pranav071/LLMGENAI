"""Evidence collection (Pipeline A, Modules A/B/D/E). Entry point: ``run_collection``."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from modellens.config import get_paths
from modellens.schemas import Claim, ModelRecord, SourceDocument
from modellens.utils.io import read_models, write_json, write_models
from modellens.utils.logging import get_logger

log = get_logger(__name__)


def _client(cfg: dict, kind: str):
    from modellens.collection.http import PoliteClient

    h = cfg["sources"]["http"]
    return PoliteClient(h["user_agent"], get_paths(cfg).raw / kind / "_http_cache", h["min_delay_s"], h["timeout_s"],
                        h["max_retries"])


@contextmanager
def _file_lock(path: Path):
    """Exclusive advisory lock so concurrent collectors cannot overwrite each other's merge."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".lock", "w") as fh:
        try:
            import fcntl

            fcntl.flock(fh, fcntl.LOCK_EX)
        except ImportError:  # Windows: no advisory locking; run collectors one at a time
            pass
        yield


def merge_sources(cfg: dict, new: list[SourceDocument]) -> int:
    """Append to <data>/sources.jsonl, de-duplicating by content hash / source_id (locked)."""
    paths = get_paths(cfg)
    with _file_lock(paths.sources):
        return _merge_locked(paths, new)


def _merge_locked(paths, new: list[SourceDocument]) -> int:
    existing = read_models(paths.sources, SourceDocument) if paths.sources.exists() else []
    seen = {s.content_hash or s.source_id for s in existing} | {s.source_id for s in existing}
    added = []
    for d in new:
        k = d.content_hash or d.source_id
        if k in seen or d.source_id in seen or not d.text.strip():
            continue
        seen.add(k)
        added.append(d)
    write_models(paths.sources, existing + added)
    return len(added)


def run_collection(cfg: dict, source: str, limit: int | None = None, dry_run: bool = False,
                   refresh: bool = False) -> dict:
    # every source (catalog included) writes REAL data; the demo fixture must never receive it
    if cfg["data_mode"] == "demo":
        raise RuntimeError("collection writes real data: run with --mode research (DEMO_MODE=false)")
    paths = get_paths(cfg).ensure()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = Path(paths.root)
    if source == "catalog":
        from modellens.collection.catalog import build_catalog, fetch_official_pages

        fetched = fetch_official_pages(cfg, _client(cfg, "catalog"), refresh=refresh, dry_run=dry_run)
        if dry_run:
            return {"official_pages": fetched}
        return {"official_pages": fetched, **build_catalog(cfg)}
    models = read_models(paths.catalog, ModelRecord)
    if not models:
        raise FileNotFoundError("catalog missing; run `collect --source catalog` first")
    claims = read_models(paths.claims, Claim) if paths.claims.exists() else []
    if not claims and (paths.data_dir / "claims_extracted.jsonl").exists():
        # search queries only: unreviewed candidate claims are fine for deciding WHAT to search for
        claims = read_models(paths.data_dir / "claims_extracted.jsonl", Claim)
    if source == "providers":
        from modellens.collection.providers import collect_provider_urls, ingest_manual

        docs, rows = collect_provider_urls(cfg, _client(cfg, "providers"), limit, dry_run, models=models)
        docs += ingest_manual(root / cfg["sources"]["providers"]["manual_dir"], "provider_official", "provider")
    elif source == "expert":
        from modellens.collection.expert import collect_expert
        from modellens.collection.providers import ingest_manual

        docs, rows = collect_expert(cfg, _client(cfg, "expert"), models, claims, limit, dry_run)
        docs += ingest_manual(root / cfg["sources"]["expert"]["benchmark_reports"]["manual_dir"], "expert")
    elif source == "public":
        from modellens.collection.public import collect_public

        docs, rows = collect_public(cfg, _client(cfg, "public"), models, limit, dry_run)
    elif source == "manual":
        from modellens.collection.providers import ingest_manual
        from modellens.collection.public import import_public_table

        docs, rows = [], []
        man = root / cfg["sources"]["public"]["manual_dir"]
        files = (sorted(man.glob("*.csv")) + sorted(man.glob("*.jsonl"))) if man.exists() else []
        for f in files:
            got = import_public_table(f)
            docs += got
            rows.append({"file": f.name, "n": len(got)})
        docs += ingest_manual(man, "public", "independent")
    else:
        raise ValueError(f"unknown source {source}")
    if dry_run:
        return {"dry_run": True, "planned_requests": len(rows), "sample": rows[:10]}
    raw_file = paths.raw / source / f"{source}_{stamp}.jsonl"
    write_models(raw_file, docs)
    added = merge_sources(cfg, docs)
    write_json(paths.manifests / f"collection_{source}_{stamp}.json",
               {"source": source, "timestamp": stamp, "documents": len(docs), "added": added, "log": rows,
                "raw_file": str(raw_file)})
    ok = sum(1 for r in rows if r.get("status") == "ok")
    return {"source": source, "documents": len(docs), "added_to_sources": added, "requests_ok": ok,
            "requests_failed": sum(1 for r in rows if str(r.get("status", "")).startswith(("unavailable", "auth"))),
            "requests_skipped": sum(1 for r in rows if str(r.get("status", "")).startswith("skipped")),
            "raw_file": str(raw_file)}
