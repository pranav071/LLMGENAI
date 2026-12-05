"""Public / developer evidence: GitHub issues (REST search API), Hugging Face Hub discussions (public
API), Reddit (official OAuth API only), and manual CSV/JSONL import. Usernames are never stored; posts are reported experiences, not
verified facts; popularity (upvotes, reactions) is kept only as metadata, never as quality."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from modellens.collection.http import FetchError, PoliteClient
from modellens.config import secret
from modellens.preprocessing.cleaning import clean_text
from modellens.schemas import ModelRecord, SourceDocument
from modellens.utils.logging import get_logger
from modellens.utils.text import content_hash

log = get_logger(__name__)
PUBLIC_TERMS = ["coding", "hallucination", "latency", "function calling", "context window", "agent"]


def public_queries(models: list[ModelRecord], per_model: int = 3) -> list[tuple[str, str]]:
    return [(m.model_id, f'"{m.model_name}" {t}') for m in models for t in PUBLIC_TERMS[:per_model]]


def github_search(client: PoliteClient, cfg: dict, query: str) -> list[SourceDocument]:
    g = cfg["sources"]["public"]["github"]
    headers = {"Accept": "application/vnd.github+json"}
    if secret("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {secret('GITHUB_TOKEN')}"
    r = client.get(g["endpoint"], params={"q": f"{query} in:title,body is:issue", "per_page": g["max_results_per_query"]},
                   headers=headers, delay=6.0 if "Authorization" not in headers else 2.0, check_robots=False)
    docs = []
    for it in json.loads(r["text"]).get("items", []):
        body = clean_text((it.get("title") or "") + ". " + (it.get("body") or "")[:3000], strip_personal=True)
        docs.append(SourceDocument(
            source_id=f"S-gh-{content_hash(it['html_url'])[:10]}", source_type="public", url=it["html_url"],
            title=it.get("title"), publication_date=(it.get("created_at") or "")[:10] or None,
            retrieved_at=datetime.now(timezone.utc), collector="github", independence="independent", text=body,
            content_hash=content_hash(body), license_note="GitHub issue (public); quote minimally",
            extra={"query": query, "reactions": (it.get("reactions") or {}).get("total_count")}))
    return docs


def _hf_discussion_doc(repo: str, model_id: str, d: dict, cfg: dict) -> SourceDocument | None:
    """One HF discussion -> document (title + opening post). Author fields are dropped."""
    if d.get("isPullRequest") or d.get("isReport"):
        return None
    events = [e for e in d.get("events") or [] if e.get("type") == "comment"]
    if not events or (events[0].get("data") or {}).get("hidden"):
        return None
    raw = ((events[0].get("data") or {}).get("latest") or {}).get("raw") or ""
    body = clean_text((d.get("title") or "") + ". " + raw[:3000], strip_personal=True)
    url = f"https://huggingface.co/{repo}/discussions/{d.get('num')}"
    return SourceDocument(
        source_id=f"S-hf-{content_hash(url)[:10]}", source_type="public", url=url, title=d.get("title"),
        publication_date=(d.get("createdAt") or "")[:10] or None, retrieved_at=datetime.now(timezone.utc),
        collector="huggingface_discussions", independence="independent", text=body, content_hash=content_hash(body),
        model_mentions=[model_id],
        license_note="Hugging Face Hub discussion (public); quote minimally, no usernames stored",
        extra={"repo": repo, "attribution": "posted on the model's own repository", "status": d.get("status"),
               "num_comments_in_thread": len(events)})


def huggingface_discussions(client: PoliteClient, cfg: dict, repo: str, model_id: str,
                            max_items: int) -> list[SourceDocument]:
    """Public Hub API: list discussions, then fetch each thread's opening post."""
    h = cfg["sources"]["public"]["huggingface"]
    base = f"https://huggingface.co/api/models/{repo}/discussions"
    listing = json.loads(client.get(base, params={"p": 0}, delay=h.get("min_delay_s", 1.0))["text"])
    docs = []
    for item in (listing.get("discussions") or [])[:max_items]:
        if item.get("isPullRequest"):
            continue
        try:
            d = json.loads(client.get(f"{base}/{item['num']}", delay=h.get("min_delay_s", 1.0))["text"])
        except (FetchError, ValueError) as e:
            log.info("HF discussion %s/%s unavailable: %s", repo, item.get("num"), e)
            continue
        doc = _hf_discussion_doc(repo, model_id, d, cfg)
        if doc is not None:
            docs.append(doc)
    return docs


def _reddit_token(client: PoliteClient) -> str | None:
    cid, sec = secret("REDDIT_CLIENT_ID"), secret("REDDIT_CLIENT_SECRET")
    if not (cid and sec):
        return None
    data = client.post("https://www.reddit.com/api/v1/access_token", {"grant_type": "client_credentials"},
                       auth=(cid, sec), headers={"User-Agent": secret("REDDIT_USER_AGENT") or client.ua})
    return data.get("access_token")


def reddit_search(client: PoliteClient, cfg: dict, query: str, token: str) -> list[SourceDocument]:
    rc = cfg["sources"]["public"]["reddit"]
    docs = []
    for sub in rc["subreddits"]:
        r = client.get(f"https://oauth.reddit.com/r/{sub}/search", params={"q": query, "restrict_sr": 1, "limit": rc["max_posts_per_query"]},
                       headers={"Authorization": f"bearer {token}"}, delay=2.0, check_robots=False)
        for ch in json.loads(r["text"]).get("data", {}).get("children", []):
            d = ch.get("data", {})
            text = clean_text(f"{d.get('title', '')}. {d.get('selftext', '')[:3000]}", strip_personal=True)
            url = "https://www.reddit.com" + d.get("permalink", "")
            docs.append(SourceDocument(
                source_id=f"S-rd-{content_hash(url)[:10]}", source_type="public", url=url, title=d.get("title"),
                publication_date=datetime.fromtimestamp(d.get("created_utc", 0), timezone.utc).date() if d.get("created_utc") else None,
                retrieved_at=datetime.now(timezone.utc), collector="reddit", independence="independent", text=text,
                content_hash=content_hash(text), license_note="Reddit post via official API; do not redistribute",
                extra={"query": query, "subreddit": sub, "score": d.get("score")}))
    return docs


def import_public_table(path: Path, source_type: str = "public") -> list[SourceDocument]:
    """Approved CSV/JSONL export. Required column: text. Optional: url, title, publication_date,
    author_or_org (organisation, NOT a username), independence."""
    df = pd.read_json(path, lines=True) if path.suffix == ".jsonl" else pd.read_csv(path, dtype=str, keep_default_na=False)
    if "text" not in df.columns:
        raise ValueError(f"{path}: missing required column 'text'")
    docs = []
    for i, r in df.iterrows():
        text = clean_text(str(r["text"]), strip_personal=source_type == "public")
        if not text:
            continue
        docs.append(SourceDocument(
            source_id=f"S-imp-{content_hash(path.name + str(i) + text[:100])[:10]}", source_type=r.get("source_type") or source_type,
            url=r.get("url") or None, title=r.get("title") or None, author_or_org=r.get("author_or_org") or None,
            publication_date=r.get("publication_date") or None, retrieved_at=datetime.now(timezone.utc),
            collector=f"manual_import:{path.name}", independence=r.get("independence") or "unknown", text=text,
            content_hash=content_hash(text), data_provenance="manual_import"))
    return docs


def collect_public(cfg: dict, client: PoliteClient, models: list[ModelRecord], limit: int | None = None,
                   dry_run: bool = False) -> tuple[list[SourceDocument], list[dict]]:
    p = cfg["sources"]["public"]
    docs, rows = [], []
    token = None
    if p["reddit"]["enabled"] and not dry_run:
        try:
            token = _reddit_token(client)
        except FetchError as e:
            rows.append({"collector": "reddit", "status": f"auth failed: {e}"})
        if token is None:
            rows.append({"collector": "reddit", "status": "skipped: REDDIT_CLIENT_ID/SECRET not configured"})
    hf = p.get("huggingface") or {}
    if hf.get("enabled"):
        for model_id, repo in (hf.get("repos") or {}).items():
            if model_id not in {m.model_id for m in models}:
                continue
            if dry_run:
                rows.append({"collector": "huggingface_discussions", "repo": repo, "status": "planned"})
                continue
            try:
                got = huggingface_discussions(client, cfg, repo, model_id, int(hf.get("max_discussions_per_repo", 40)))
                docs += got
                rows.append({"collector": "huggingface_discussions", "repo": repo, "status": "ok", "n": len(got)})
            except (FetchError, ValueError) as e:
                rows.append({"collector": "huggingface_discussions", "repo": repo, "status": f"unavailable: {e}"})
    for _mid, q in public_queries(models, per_model=p["github"].get("terms_per_model", 3))[:limit]:
        if p["github"]["enabled"]:
            if dry_run:
                rows.append({"collector": "github", "query": q, "status": "planned"})
            else:
                try:
                    got = github_search(client, cfg, q)
                    docs += got
                    rows.append({"collector": "github", "query": q, "status": "ok", "n": len(got)})
                except FetchError as e:
                    rows.append({"collector": "github", "query": q, "status": f"unavailable: {e}"})
        if token:
            try:
                got = reddit_search(client, cfg, q, token)
                docs += got
                rows.append({"collector": "reddit", "query": q, "status": "ok", "n": len(got)})
            except FetchError as e:
                rows.append({"collector": "reddit", "query": q, "status": f"unavailable: {e}"})
    return docs, rows
