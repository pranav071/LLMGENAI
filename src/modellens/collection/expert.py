"""Independent expert evidence via public scholarly APIs (arXiv, Semantic Scholar, Crossref).

Only metadata and abstracts returned by the official APIs are stored (arXiv metadata is CC0;
Semantic Scholar abstracts are provided for research use under its API terms). Full texts are
not downloaded. Papers authored by a provider organisation are marked non-independent.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from modellens.collection.http import FetchError, PoliteClient
from modellens.config import secret
from modellens.preprocessing.cleaning import clean_text
from modellens.schemas import Claim, ModelRecord, SourceDocument
from modellens.utils.logging import get_logger
from modellens.utils.text import content_hash

log = get_logger(__name__)
ATOM = {"a": "http://www.w3.org/2005/Atom"}
CATEGORY_TERMS = {
    "coding": "code generation", "math_reasoning": "mathematical reasoning", "general_reasoning": "reasoning",
    "research": "scientific literature", "instruction_following": "instruction following", "agentic": "agent",
    "tool_calling": "function calling", "long_context": "long context", "multimodal": "multimodal",
    "latency": "inference latency", "cost_efficiency": "cost", "reliability": "hallucination",
}


def expert_queries(models: list[ModelRecord], claims: list[Claim], max_per_model: int = 4) -> list[tuple[str, str]]:
    """(model_id, query) pairs: model + capability (+ benchmark / comparison target)."""
    names = {m.model_id: m.model_name for m in models}
    out: dict[tuple[str, str], None] = {}
    for c in claims:
        n = names.get(c.model_id)
        if not n:
            continue
        out[(c.model_id, f'"{n}" {CATEGORY_TERMS.get(c.category, c.category)}')] = None
        if c.benchmark:
            out[(c.model_id, f'"{n}" {c.benchmark}')] = None
    for m in models:  # coverage even without claims
        out[(m.model_id, f'"{m.model_name}" evaluation')] = None
    per: dict[str, int] = {}
    res = []
    for mid, q in out:
        if per.get(mid, 0) < max_per_model:
            res.append((mid, q))
            per[mid] = per.get(mid, 0) + 1
    return res


def _independence(affiliations: str, provider_orgs: list[str]) -> str:
    """'provider' if an affiliation names a provider organisation; otherwise 'unknown' (to be verified
    manually) — absence of an affiliation is not evidence of independence."""
    text = (affiliations or "").lower()
    if not text.strip():
        return "unknown"
    return "provider" if any(o.lower() in text for o in provider_orgs) else "independent"


def arxiv_search(client: PoliteClient, cfg: dict, query: str) -> list[SourceDocument]:
    a = cfg["sources"]["expert"]["arxiv"]
    r = client.get(a["endpoint"], params={"search_query": f"all:{query}", "start": 0,
                                         "max_results": a["max_results_per_query"]}, delay=a["min_delay_s"],
                   check_robots=False)  # official API endpoint (export.arxiv.org API terms)
    root = ET.fromstring(r["text"])
    docs = []
    for e in root.findall("a:entry", ATOM):
        url = (e.findtext("a:id", default="", namespaces=ATOM) or "").strip()
        title = clean_text(e.findtext("a:title", default="", namespaces=ATOM))
        abstract = clean_text(e.findtext("a:summary", default="", namespaces=ATOM))
        published = (e.findtext("a:published", default="", namespaces=ATOM) or "")[:10] or None
        authors = ", ".join(a.findtext("a:name", default="", namespaces=ATOM) for a in e.findall("a:author", ATOM))
        affil = " ".join(x.text or "" for x in e.iter() if x.tag.endswith("affiliation"))
        docs.append(SourceDocument(
            source_id=f"S-arx-{content_hash(url)[:10]}", source_type="expert", url=url, title=title,
            author_or_org=authors[:300], publication_date=published, retrieved_at=datetime.now(timezone.utc),
            collector="arxiv", independence=_independence(affil, cfg["sources"]["expert"]["provider_organisations"]),
            text=f"{title}. {abstract}", content_hash=content_hash(abstract), license_note="arXiv metadata (CC0)",
            extra={"query": query}))
    return docs


def semantic_scholar_search(client: PoliteClient, cfg: dict, query: str) -> list[SourceDocument]:
    s = cfg["sources"]["expert"]["semantic_scholar"]
    headers = {"x-api-key": secret("SEMANTIC_SCHOLAR_API_KEY")} if secret("SEMANTIC_SCHOLAR_API_KEY") else None
    r = client.get(s["endpoint"], params={"query": query.replace('"', ""), "limit": s["max_results_per_query"],
                                         "fields": "title,abstract,url,year,publicationDate,authors,venue,externalIds"},
                   headers=headers, delay=s["min_delay_s"], check_robots=False)
    import json

    data = json.loads(r["text"])
    docs = []
    for p in data.get("data", []) or []:
        if not p.get("abstract"):
            continue
        authors = ", ".join(a.get("name", "") for a in p.get("authors", []))
        docs.append(SourceDocument(
            source_id=f"S-s2-{content_hash(p.get('url') or p['title'])[:10]}", source_type="expert", url=p.get("url"),
            title=p.get("title"), author_or_org=authors[:300], publication_date=p.get("publicationDate"),
            retrieved_at=datetime.now(timezone.utc), collector="semantic_scholar",
            independence="unknown",  # affiliations not returned by this endpoint -> verify manually
            text=f"{p['title']}. {clean_text(p['abstract'])}", content_hash=content_hash(p["abstract"]),
            license_note="Semantic Scholar API (research use)", extra={"query": query, "venue": p.get("venue")}))
    return docs


def crossref_search(client: PoliteClient, cfg: dict, query: str) -> list[SourceDocument]:
    c = cfg["sources"]["expert"]["crossref"]
    params = {"query": query.replace('"', ""), "rows": c["max_results_per_query"], "filter": "has-abstract:true"}
    if secret("CONTACT_EMAIL"):
        params["mailto"] = secret("CONTACT_EMAIL")
    r = client.get(c["endpoint"], params=params, check_robots=False)
    import json

    items = json.loads(r["text"]).get("message", {}).get("items", [])
    docs = []
    for it in items:
        abstract = clean_text(re.sub(r"<[^>]+>", " ", it.get("abstract", "")))
        title = (it.get("title") or [""])[0]
        parts = (it.get("issued", {}).get("date-parts") or [[None]])[0]
        pub = "-".join(f"{x:02d}" if i else str(x) for i, x in enumerate(parts)) if parts and parts[0] else None
        docs.append(SourceDocument(
            source_id=f"S-cr-{content_hash(it.get('DOI', title))[:10]}", source_type="expert",
            url=f"https://doi.org/{it['DOI']}" if it.get("DOI") else None, title=title,
            publication_date=pub if pub and len(pub) == 10 else None, retrieved_at=datetime.now(timezone.utc),
            collector="crossref", independence="unknown", text=f"{title}. {abstract}", content_hash=content_hash(abstract),
            license_note="Crossref metadata", extra={"query": query}))
    return docs


def collect_expert(cfg: dict, client: PoliteClient, models: list[ModelRecord], claims: list[Claim],
                   limit: int | None = None, dry_run: bool = False) -> tuple[list[SourceDocument], list[dict]]:
    e = cfg["sources"]["expert"]
    queries = expert_queries(models, claims, max_per_model=e.get("max_queries_per_model", 4))[:limit]
    docs, rows = [], []
    failures: dict[str, int] = {}
    breaker = int(e.get("circuit_breaker_failures", 3))
    for _mid, q in queries:
        for name, fn, enabled in (("arxiv", arxiv_search, e["arxiv"]["enabled"]),
                                  ("semantic_scholar", semantic_scholar_search, e["semantic_scholar"]["enabled"]),
                                  ("crossref", crossref_search, e["crossref"]["enabled"])):
            if not enabled:
                continue
            if failures.get(name, 0) >= breaker:  # repeated 429/outages: stop hammering this service
                rows.append({"collector": name, "query": q, "status": "skipped: circuit breaker open"})
                continue
            if dry_run:
                rows.append({"collector": name, "query": q, "status": "planned"})
                continue
            try:
                got = fn(client, cfg, q)
                docs += got
                failures[name] = 0
                rows.append({"collector": name, "query": q, "status": "ok", "n": len(got)})
            except (FetchError, ET.ParseError, ValueError, KeyError) as ex:
                failures[name] = failures.get(name, 0) + 1
                rows.append({"collector": name, "query": q, "status": f"unavailable: {str(ex)[:160]}"})
    return docs, rows
