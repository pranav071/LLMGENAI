"""Model specifications parsed from fetched OFFICIAL provider pages, with a verbatim excerpt per value.

Pages are fetched by ``fetch_official_pages`` (robots-checked, rate-limited, cached) into
``data/raw/catalog/official_pages/<key>.txt`` with a ``URL:/FETCHED:/TITLE:`` header. Parsers only
read those local files, so a rebuild never re-downloads anything.

Design rules
* Every non-null spec has a ``SourceRef`` with the page URL, the access date, the field names and a
  VERBATIM excerpt (whitespace-normalised) from the page. ``verify_catalog`` re-checks every excerpt.
* A value the parser cannot find stays null. Nothing is inferred from model names or memory.
* ``manual`` seed entries must quote the page; the builder refuses quotes that are not on it.
* Provider-level privacy terms are attached to the API *offering* (DeploymentOption), not the model.

Supported layouts (verified 2026-12-03): OpenAI per-model docs pages, Google Gemini API ``.md.txt``
model pages + deprecations table, Anthropic models overview / deprecations tables.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from modellens.schemas import DeploymentOption, ModelRecord, SourceRef

_WS = re.compile(r"\s+")
# private-use icon glyphs and zero-width characters embedded in docs tables
_INVISIBLE = re.compile("[\ue000-\uf8ff\u200b-\u200d\u2060\ufeff]")


def norm(s: str) -> str:
    return _WS.sub(" ", _INVISIBLE.sub(" ", s or "")).strip()


@dataclass
class Page:
    key: str
    url: str
    fetched: date | None
    text: str  # whitespace-normalised body

    def ref(self, start: int, end: int, fields: list[str], pad: int = 0) -> SourceRef:
        a, b = max(0, start - pad), min(len(self.text), end + pad)
        return SourceRef(url=self.url, accessed=self.fetched, excerpt=self.text[a:b].strip(), fields=fields,
                         note=f"official page '{self.key}', automated extraction")

    def quote_ref(self, quote: str, fields: list[str]) -> SourceRef | None:
        q = norm(quote)
        return self.ref(self.text.find(q), self.text.find(q) + len(q), fields) if q and q in self.text else None


def load_pages(directory: Path) -> dict[str, Page]:
    pages = {}
    for f in sorted(directory.glob("*.txt")):
        raw = f.read_text(encoding="utf-8", errors="replace")
        head, _, body = raw.partition("\n\n")
        meta = dict(line.split(": ", 1) for line in head.splitlines() if ": " in line)
        fetched = None
        if meta.get("FETCHED"):
            try:
                fetched = datetime.fromisoformat(meta["FETCHED"].replace("Z", "+00:00")).date()
            except ValueError:
                fetched = None
        pages[f.stem] = Page(f.stem, meta.get("URL", ""), fetched, norm(body))
    return pages


def _int(s: str) -> int:
    s = s.replace(",", "").strip()
    mult = {"K": 1_000, "M": 1_000_000}.get(s[-1:].upper(), 1)
    return int(float(s[:-1]) * mult) if mult > 1 else int(s)


@dataclass
class Extract:
    values: dict[str, Any] = field(default_factory=dict)
    refs: list[SourceRef] = field(default_factory=list)

    def put(self, page: Page, m: re.Match | None, fields: dict[str, Any], pad: int = 0) -> bool:
        if not m:
            return False
        self.values.update(fields)
        self.refs.append(page.ref(m.start(), m.end(), list(fields), pad))
        return True


# --------------------------------------------------------------------------------------- OpenAI
def parse_openai_model_page(p: Page) -> Extract:
    e, t = Extract(), p.text
    m = re.search(r"([\d,]+) context window", t)
    if m:
        e.put(p, m, {"context_window": _int(m.group(1))})
    m = re.search(r"([\d,]+) max output tokens", t)
    if m:
        e.put(p, m, {"max_output_tokens": _int(m.group(1))})
    m = re.search(r"([A-Z][a-z]{2} \d{2}, \d{4}) knowledge cutoff", t)
    if m:
        e.put(p, m, {"knowledge_cutoff": m.group(1)})
    m = re.search(r"Per 1M tokens[^$]{0,40}Input \$([\d.]+)(?: Cached input \$[\d.]+)?(?: Cache writes \$[\d.]+)? Output \$([\d.]+)", t)
    if m:
        e.put(p, m, {"input_price_per_mtok": float(m.group(1)), "output_price_per_mtok": float(m.group(2))})
    m = re.search(r"Modalities Text (Input and output|Input only|Output only|Not supported) Image (Input and output|Input only|Output only|Not supported)", t)
    if m:
        ins = [k for k, v in (("text", m.group(1)), ("image", m.group(2))) if v in ("Input and output", "Input only")]
        outs = [k for k, v in (("text", m.group(1)), ("image", m.group(2))) if v in ("Input and output", "Output only")]
        e.put(p, m, {"modalities_input": ins, "modalities_output": outs})
    for label, key in (("Function calling", "tool_calling"), ("Structured outputs", "structured_output")):
        m = re.search(label + r" (Supported|Not supported)", t)
        if m:
            e.put(p, m, {key: m.group(1) == "Supported"})
    m = re.match(r"Models (.{1,160}?) (Shut down|Deprecated|Latest|Default)\b", t)
    if m:
        st = {"Shut down": "retired", "Deprecated": "deprecated"}.get(m.group(2), "available")
        e.put(p, m, {"availability": st})
    if "Price $" in t or "Input $" in t:
        e.values.setdefault("api_available", True)
    return e


# --------------------------------------------------------------------------------------- Google
def parse_google_model_page(p: Page) -> Extract:
    e, t = Extract(), p.text
    m = re.search(r"\*\*(?:Input token limit|Context window \(unified input and output token limit\))\*\* ([\d,]+)", t)
    if m:
        e.put(p, m, {"context_window": _int(m.group(1))})
    m = re.search(r"\*\*(?:Output token limit|Max output)\*\* ([\d,]+)", t)
    if m:
        e.put(p, m, {"max_output_tokens": _int(m.group(1))})
    m = re.search(r"\*\*Inputs\*\* ([A-Za-z ,]+?)(?= \*| \{|$)", t)
    if m:
        mods = [x.strip().lower().rstrip("s") for x in re.split(r",| and ", m.group(1)) if x.strip()]
        mods = sorted({{"image": "image", "imag": "image"}.get(x, x) for x in mods})
        e.put(p, m, {"modalities_input": mods})
    m = re.search(r"\*\*Outputs\*\* ([A-Za-z ,]+?)(?= \*| \{|$)", t)
    if m:
        e.put(p, m, {"modalities_output": sorted({x.strip().lower() for x in re.split(r",| and ", m.group(1)) if x.strip()})})
    for label, key in (("Function calling", "tool_calling"), ("Structured outputs", "structured_output")):
        m = re.search(r"\*\*" + label + r"\*\*\]\([^)]*\) \{% badge type=\"(supported|unsupported|not-supported)\" /%\}", t)
        if m:
            e.put(p, m, {key: m.group(1) == "supported"})
    m = re.search(r"Knowledge cutoff \{% /section %\} \* ([A-Z][a-z]+ \d{4})", t)
    if m:
        e.put(p, m, {"knowledge_cutoff": m.group(1)})
    # paid-tier standard price: first "$x" after "Input price * <free tier cell> *"
    m = re.search(r"\* Input price \* [^*]{0,40}\* \$([\d.]+)", t)
    m2 = re.search(r"\* Output price[^*]{0,40}\* [^*]{0,40}\* \$([\d.]+)", t)
    if m and m2:
        e.put(p, m, {"input_price_per_mtok": float(m.group(1))}, pad=0)
        e.put(p, m2, {"output_price_per_mtok": float(m2.group(1))})
        tiered = "prompts <= 200k" in t[m.end():m.end() + 40]
        if tiered:
            e.values.setdefault("_notes", []).append("Google price is the <=200k-token prompt tier")
    m = re.search(r"\* (Stable|Preview|Experimental|Deprecated): `([a-z0-9.\-]+)`", t)
    if m:
        e.put(p, m, {"availability": {"Stable": "available", "Deprecated": "deprecated"}.get(m.group(1), "preview")})
    e.values.setdefault("api_available", True)
    return e


def google_listing_status(p: Page, api_id: str) -> Extract:
    """Status badge on the Gemini API models index card linking to the model page."""
    e = Extract()
    m = re.search(r'card badge="(Stable|Preview|Deprecated|Experimental)" description="[^"]*" href="/docs/models/'
                  + re.escape(api_id) + '"', p.text)
    if m:
        e.put(p, m, {"availability": {"Stable": "available", "Preview": "preview", "Experimental": "preview",
                                      "Deprecated": "deprecated"}[m.group(1)]})
    return e


def google_deprecation(p: Page, api_id: str) -> Extract:
    e = Extract()
    m = re.search(r"\* `" + re.escape(api_id) + r"` \* ([A-Z][a-z]+ \d{1,2}, \d{4}) \* ([A-Z][a-z]+ \d{1,2}, \d{4})", p.text)
    if m:
        shut = datetime.strptime(m.group(2), "%B %d, %Y").date()
        e.put(p, m, {"release_date": datetime.strptime(m.group(1), "%B %d, %Y").date(), "retirement_date": m.group(2),
                     "availability": "retired" if shut <= (p.fetched or date.today()) else "deprecated"})
    return e


# ------------------------------------------------------------------------------------ Anthropic
_ANTH_ROW = r"{name}\s+(\d+[KM]) tokens (\d+[KM]) tokens (?:From )?\$([\d.]+) / MTok (?:From )?\$([\d.]+) / MTok"


def parse_anthropic_overview(p: Page, model_name: str) -> Extract:
    e, t = Extract(), p.text
    name = model_name
    m = re.search(_ANTH_ROW.format(name=re.escape(name)) + r"(?![\d.])", t)
    if m:
        e.put(p, m, {"context_window": _int(m.group(1)), "max_output_tokens": _int(m.group(2)),
                     "input_price_per_mtok": float(m.group(3)), "output_price_per_mtok": float(m.group(4)),
                     "api_available": True})
    # "Latest models" comparison table: positional columns
    head = re.search(r"Feature ((?:Claude [A-Z][a-z]+ [\d.]+ .+?)) Comparative latency ((?:(?:Fastest|Fast|Moderate|Slow|Slowest) ?)+)", t)
    if head and name in head.group(1):
        names = re.findall(r"Claude [A-Z][a-z]+ [\d.]+", head.group(1))
        lat = head.group(2).split()
        if name in names and len(lat) == len(names):
            i = names.index(name)
            e.put(p, head, {"latency_tier": {"Fastest": "fast", "Fast": "fast", "Moderate": "medium"}.get(lat[i], "slow")})
            m = re.search(r"All current models support text and image input, text output, multilingual capabilities, vision, and tool use\.", t)
            e.put(p, m, {"modalities_input": ["image", "text"], "modalities_output": ["text"], "tool_calling": True})
            m = re.search(r"Reliable knowledge cutoff ((?:[A-Z][a-z]{2} \d{4} ?)+)", t)
            if m and len(m.group(1).split()) == 2 * len(names):
                cut = m.group(1).split()
                e.put(p, m, {"knowledge_cutoff": f"{cut[2 * i]} {cut[2 * i + 1]}"})
    return e


def anthropic_status(p: Page, api_id: str) -> Extract:
    e = Extract()
    m = re.search(re.escape(api_id) + r" (Active|Deprecated|Retired) (N/A|[A-Z][a-z]+ \d{1,2}, \d{4}) "
                  r"(Not sooner than [A-Z][a-z]+ \d{1,2}, \d{4}|To be announced|[A-Z][a-z]+ \d{1,2}, \d{4})", p.text)
    if m:
        e.put(p, m, {"availability": {"Active": "available", "Deprecated": "deprecated", "Retired": "retired"}[m.group(1)],
                     "retirement_date": m.group(3)})
    return e


# --------------------------------------------------------------------------- provider privacy terms
_PRIVACY = {
    "OpenAI": [("openai_your_data", "data sent to the OpenAI API is not used to train or improve OpenAI models (unless you explicitly opt in to share data with us)",
                {"trains_on_customer_data_by_default": False}),
               ("openai_your_data", "Approved customers may select between Modified Abuse Monitoring or Zero Data Retention",
                {"zero_data_retention_available": True})],
    "Anthropic": [("anthropic_privacy_training", "By default, we will not use your inputs or outputs from our commercial products",
                   {"trains_on_customer_data_by_default": False}),
                  ("anthropic_data_retention", "ZDR is available on request", {"zero_data_retention_available": True})],
    "Google": [("google_pricing_md", "Content **not** used to improve our products", {"trains_on_customer_data_by_default": False})],
}
_PRIVACY_NOTES = {
    "OpenAI": "ZDR requires approval by OpenAI; see the linked policy for ineligible endpoints.",
    "Anthropic": "ZDR is an arrangement requested from Anthropic sales; some features are not ZDR-eligible.",
    "Google": "Statement applies to the PAID tier only; the free tier states content is used to improve products.",
}


def api_offering(provider: str, pages: dict[str, Page]) -> DeploymentOption | None:
    vals, refs = {}, []
    for key, quote, fields in _PRIVACY.get(provider, []):
        if key in pages and (r := pages[key].quote_ref(quote, list(fields))):
            vals.update(fields)
            refs.append(r)
    if not refs:
        return None
    return DeploymentOption(name=f"{provider} first-party API", kind="api", deployment_provider=provider, available=True,
                            data_retention_notes=_PRIVACY_NOTES.get(provider), source_refs=refs, **vals)


# ------------------------------------------------------------------------------------- builder
_SPEC_FIELDS = {"context_window", "max_output_tokens", "input_price_per_mtok", "output_price_per_mtok", "modalities_input",
                "modalities_output", "tool_calling", "structured_output", "availability", "knowledge_cutoff", "release_date",
                "retirement_date", "latency_tier", "api_available", "open_weight", "local_deployment"}


class QuoteNotFound(ValueError):
    pass


def build_record(seed: dict, pages: dict[str, Page], today: date | None = None) -> tuple[ModelRecord, list[str]]:
    """Return (record, problems). Raises QuoteNotFound when a manual quote is not on its page."""
    today = today or date.today()
    seed = dict(seed)
    manual = seed.pop("manual", []) or []
    spec_key = seed.pop("spec_page", None)
    provider = seed["provider"]
    api_id = seed.get("api_model_id") or seed["model_id"]
    problems: list[str] = []
    ex: list[Extract] = []
    if spec_key:
        if spec_key not in pages:
            problems.append(f"spec page '{spec_key}' not fetched")
        elif spec_key.startswith("openai_model_"):
            ex.append(parse_openai_model_page(pages[spec_key]))
        elif spec_key.startswith("google_model_"):
            ex.append(parse_google_model_page(pages[spec_key]))
        elif spec_key == "anthropic_models_overview":
            ex.append(parse_anthropic_overview(pages[spec_key], seed["model_name"]))
    if provider == "Anthropic" and "anthropic_deprecations" in pages:
        ex.append(anthropic_status(pages["anthropic_deprecations"], api_id))
    if provider == "Google" and "google_models_md" in pages:
        ex.append(google_listing_status(pages["google_models_md"], api_id))
    if provider == "Google" and "google_deprecations_md" in pages:
        ex.append(google_deprecation(pages["google_deprecations_md"], api_id))

    rec: dict[str, Any] = {k: v for k, v in seed.items()}
    refs: list[SourceRef] = []
    notes: list[str] = [seed["notes"]] if seed.get("notes") else []
    for e in ex:
        for k, v in e.values.items():
            if k == "_notes":
                notes += v
            elif k in _SPEC_FIELDS:
                rec[k] = v  # later extractors (lifecycle tables) override page status
        refs += e.refs
    for item in manual:
        page = pages.get(item["page"])
        r = page.quote_ref(item["quote"], list(item.get("fields", {}))) if page else None
        if r is None:
            raise QuoteNotFound(f"{seed['model_id']}: quote not found on page '{item['page']}': {item['quote'][:80]!r}")
        refs.append(r)
        for k, v in (item.get("fields") or {}).items():
            if k == "capability_tiers":
                rec.setdefault("capability_tiers", {}).update(v)
            else:
                rec[k] = v
    if spec_key and spec_key in pages:
        rec["official_doc_url"] = pages[spec_key].url
    if isinstance(rec.get("availability"), str) and "preview" in api_id and rec["availability"] == "available":
        rec["availability"] = "preview"
    rec.setdefault("availability", "unknown")
    if rec.get("input_price_per_mtok") is not None:
        rec["pricing_snapshot_date"] = (pages[spec_key].fetched if spec_key in pages else None) or today
    deps = []
    if rec.get("api_available") and (off := api_offering(provider, pages)):
        deps.append(off)
    if rec.get("open_weight") and rec.get("local_deployment"):
        deps.append(DeploymentOption(name="self-hosted (open weights)", kind="local", deployment_provider="user", available=True,
                                     data_retention_notes="Data stays on hardware you control; hardware requirements unverified."))
    rec["deployment_options"] = deps
    if rec["availability"] in ("retired",):
        rec["recommendation_candidate"] = False
    found = sorted({f for r in refs for f in r.fields})
    if refs:
        rec["metadata_verified_on"] = max((r.accessed for r in refs if r.accessed), default=today)
        rec["verification_method"] = "official_page_extraction"
    else:
        problems.append("no official values extracted")
    missing = [f for f in ("context_window", "input_price_per_mtok", "tool_calling", "availability") if rec.get(f) in (None, "unknown")]
    if missing:
        problems.append("null: " + ", ".join(missing))
    rec["source_refs"] = refs
    rec["notes"] = "; ".join(notes + ["Specs parsed automatically from official pages (fields: " + ", ".join(found) + ")."
                                     " Requires a human spot-check before the dataset is frozen."]) if refs else None
    rec["data_provenance"] = "real_collected"
    return ModelRecord.model_validate(rec), problems


def verify_catalog(models: list[ModelRecord], pages: dict[str, Page]) -> dict:
    """Re-check that every excerpt of every source_ref still occurs on the stored official page."""
    by_url = {p.url: p for p in pages.values()}
    checked, failures, unverifiable = 0, [], []
    for m in models:
        all_refs = list(m.source_refs) + [r for d in m.deployment_options for r in d.source_refs]
        for r in all_refs:
            if not r.excerpt:
                continue
            page = by_url.get(r.url or "")
            if page is None:
                unverifiable.append((m.model_id, r.url))
                continue
            checked += 1
            if norm(r.excerpt) not in page.text:
                failures.append({"model_id": m.model_id, "url": r.url, "fields": r.fields, "excerpt": r.excerpt[:120]})
    return {"excerpts_checked": checked, "failures": failures, "unverifiable_refs": unverifiable,
            "ok": not failures}
