"""Atomic claim extraction from official provider documents (Module C).

Two paths:
* LLM extraction (configurable model, prompts/claim_extraction.txt) -> validated JSON.
* Rule-based fallback: one candidate per sentence that mentions a model and a capability.
  It does NOT split compound sentences; that limitation is why extracted claims always go
  through human review (status "pending") before use.
"""

from __future__ import annotations

import re

from pydantic import ValidationError

from modellens.preprocessing.categories import tag_category
from modellens.preprocessing.model_mentions import ModelMatcher
from modellens.providers import LLMClient, extract_json
from modellens.providers.factory import load_prompt
from modellens.schemas import CLAIM_CATEGORIES, Claim, ModelRecord, SourceDocument
from modellens.utils.logging import get_logger
from modellens.utils.text import content_hash, split_sentences

log = get_logger(__name__)

VAGUE = re.compile(
    r"(?i)\b(magical|magic|delightful|amazing|incredible|revolutionary|best[- ]ever|most (capable|magical|"
    r"advanced|intelligent) (model )?(yet|ever)|game[- ]chang|unparalleled|next[- ]level|groundbreaking|"
    r"world[- ]class|love)\b"
)
SPECIFIC = re.compile(
    r"(?i)(\d|%|percent|benchmark|bench|outperform|better than|faster than|compared|versus|vs\.?|than |"
    r"supports?|accepts?|context window|tokens?|latency|per second|resolv|scores?|achiev|follows?|produces?|"
    r"retriev|runs? (at|on)|handles?|costs?|completes?|writes?)"
)


PAGE_CHROME = re.compile(r"(?i)(related stories|copy link|x\.com facebook|linkedin mail|subscribe|read more|"
                        r"learn more|sign up|share this|cookie|all rights reserved)")
TESTIMONIAL = re.compile(r"[“”\"]|(?i:\b(ceo|cto|co-?founder|founder|head of|vp of|director of)\b)")
METHOD_NOTE = re.compile(r"(?i)(scores? (were )?reported from|methodology|footnote|\bwe (ran|used|tested) |"
                         r"^\s*\[?\d+\]|see (the )?(appendix|system card)|results? (are|were) averaged)")
PRONOUN_START = re.compile(r"(?i)^(it|they|this|these|that|those|the model|this model|our model)\b")


def validate_claim_text(text: str) -> str | None:
    """Return a rejection reason, or None if the claim is specific enough to evaluate."""
    t = (text or "").strip()
    if len(t.split()) < 5:
        return "too_short"
    if len(t.split()) > 70:
        return "run_on_text"
    if PAGE_CHROME.search(t):
        return "page_chrome"
    if VAGUE.search(t) and not re.search(r"\d|benchmark|than ", t, re.I):
        return "vague_marketing"
    if not SPECIFIC.search(t):
        return "not_evaluable"
    return None


def _claim_type(text: str) -> str:
    t = text.lower()
    if re.search(r"than|outperform|compared|versus|up from|matches", t):
        return "comparative"
    if re.search(r"\d+(\.\d+)?\s?%", t) and re.search(r"bench|score|eval", t):
        return "benchmark_score"
    if re.search(r"latency|per second|first token|cost|price|cheap|efficien", t):
        return "efficiency"
    if re.search(r"\d", t):
        return "absolute"
    return "capability"


def rule_rejection(sent: str) -> str | None:
    """Extra filters for the rule-based path (an LLM can rewrite these; rules cannot)."""
    if TESTIMONIAL.search(sent):
        return "testimonial_or_quote"
    if METHOD_NOTE.search(sent):
        return "methodology_note"
    return validate_claim_text(sent)


def specificity_score(c: Claim) -> float:
    """Heuristic priority for human review (NOT a quality label): concrete, checkable claims first."""
    t = c.claim_text
    sc = 0.0
    sc += 3 if c.benchmark else 0
    sc += 2 if re.search(r"\d+(\.\d+)?\s?%", t) else (1 if re.search(r"\d", t) else 0)
    sc += 2 if c.claim_type == "comparative" else 0
    sc += 1 if c.category != "general_reasoning" else 0
    sc -= 1 if len(t.split()) > 45 else 0
    sc -= 2 if PRONOUN_START.search(t) else 0
    return sc


def shortlist(claims: list[Claim], target: int = 180, seed_order: list[str] | None = None) -> list[Claim]:
    """Balanced review shortlist: round-robin over models, best-scored first, preferring categories a model
    has not covered yet. Deterministic."""
    by_model: dict[str, list[Claim]] = {}
    for c in sorted(claims, key=lambda c: (-specificity_score(c), c.claim_id)):
        by_model.setdefault(c.model_id, []).append(c)
    order = [m for m in (seed_order or sorted(by_model)) if m in by_model]
    picked: list[Claim] = []
    cats: dict[str, set] = {m: set() for m in order}
    while len(picked) < target and any(by_model[m] for m in order):
        for m in order:
            if not by_model[m] or len(picked) >= target:
                continue
            pool = by_model[m]
            i = next((k for k, c in enumerate(pool) if c.category not in cats[m]), 0)
            c = pool.pop(i)
            cats[m].add(c.category)
            picked.append(c)
    return picked


def rule_based_extract(doc: SourceDocument, matcher: ModelMatcher, start_index: int) -> list[Claim]:
    """One candidate per sentence that EXPLICITLY names a model the document is about.

    Attribution rule: if the document declares the models it announces (``model_mentions``), the subject is
    the first announced model named in the sentence; sentences about other models only (e.g. a competitor
    in a comparison table) are skipped. Pronoun-only sentences ("It costs ...") are skipped because the
    referent cannot be verified without reading the context.
    """
    out: list[Claim] = []
    announced = list(doc.model_mentions or [])
    for sent in split_sentences(doc.text):
        mids = matcher.find(sent)
        if not mids:
            continue
        if announced:
            subj = [m for m in mids if m in announced]
            if not subj:
                continue
            others = [m for m in mids if m != subj[0]]
            mids = [subj[0]] + others
        if rule_rejection(sent):
            continue
        cat = tag_category(sent)
        bench = re.search(r"\b([A-Z][\w\-]*(?:Bench|Eval|QA|Math|Reason)[\w\-]*(?: Verified| Live| Hard)?)", sent)
        if cat is None and not bench:
            continue  # no identifiable capability: not evaluable against evidence
        cat = cat or "general_reasoning"
        bench = re.search(r"\b([A-Z][\w\-]*(?:Bench|Eval|QA|Math|Reason)[\w\-]*(?: Verified| Live| Hard)?)", sent)
        out.append(Claim(
            claim_id=f"C{start_index + len(out):04d}", model_id=mids[0], provider=matcher.provider[mids[0]],
            claim_text=sent, original_excerpt=sent, category=cat, benchmark=bench.group(1) if bench else None,
            comparison_target=mids[1] if len(mids) > 1 else None, claim_type=_claim_type(sent),
            numeric_values=re.findall(r"\d+(?:\.\d+)?\s?(?:%|GB|K|M|s\b|tokens)?", sent),
            source_id=doc.source_id, source_url=doc.url, publication_date=doc.publication_date,
            verification_status="pending", extraction_method="rule_based", data_provenance=doc.data_provenance,
        ))
    return out


def llm_extract(doc: SourceDocument, llm: LLMClient, cfg: dict, matcher: ModelMatcher, model_name: str,
                start_index: int, max_retries: int = 2) -> list[Claim]:
    template = load_prompt(cfg, cfg["llm"]["claim_extraction"]["prompt"])
    prompt = fill(template, model_name=model_name, provider=doc.author_or_org or "", document=doc.text[:12000])
    for attempt in range(max_retries + 1):
        resp = llm.generate(prompt, sample_index=attempt)
        data = extract_json(resp.text)
        if not data or not isinstance(data.get("claims"), list):
            continue
        out = []
        for c in data["claims"]:
            try:
                text = c["claim_text"]
                if validate_claim_text(text):
                    continue
                excerpt = c.get("original_excerpt") or ""
                if excerpt and excerpt[:40].lower() not in doc.text.lower():
                    log.debug("excerpt not found verbatim in source; keeping but flagging")
                mids = matcher.find(text) or matcher.find(model_name)
                if not mids:
                    continue
                cat = c.get("category") if c.get("category") in CLAIM_CATEGORIES else (tag_category(text) or "general_reasoning")
                out.append(Claim(
                    claim_id=f"C{start_index + len(out):04d}", model_id=mids[0], provider=matcher.provider[mids[0]],
                    claim_text=text, original_excerpt=excerpt or None, category=cat, benchmark=c.get("benchmark"),
                    comparison_target=c.get("comparison_target"), conditions=list(c.get("conditions") or []),
                    numeric_values=[str(x) for x in c.get("numeric_values") or []],
                    claim_type=c.get("claim_type") if c.get("claim_type") in
                    ("comparative", "absolute", "benchmark_score", "capability", "efficiency") else _claim_type(text),
                    source_id=doc.source_id, source_url=doc.url, publication_date=doc.publication_date,
                    verification_status="pending", extraction_method=f"llm:{llm.name}",
                    data_provenance=doc.data_provenance))
            except (KeyError, TypeError, ValidationError) as e:
                log.debug("skipping malformed claim: %s", e)
        return out
    log.warning("LLM claim extraction failed for %s; falling back to rules", doc.source_id)
    return rule_based_extract(doc, matcher, start_index)


def extract_claims(docs: list[SourceDocument], models: list[ModelRecord], cfg: dict,
                   llm: LLMClient | None = None) -> list[Claim]:
    matcher = ModelMatcher(models)
    names = {m.model_id: m.model_name for m in models}
    claims: list[Claim] = []
    for doc in docs:
        if doc.source_type != "provider_official":
            continue
        start = len(claims) + 1
        if llm is None:
            claims.extend(rule_based_extract(doc, matcher, start))
        else:
            mids = matcher.find((doc.title or "") + " " + doc.text[:2000])
            claims.extend(llm_extract(doc, llm, cfg, matcher, names.get(mids[0], "") if mids else "", start))
    # de-duplicate identical claim texts per model
    seen, uniq = set(), []
    for c in claims:
        k = (c.model_id, c.claim_text.lower())
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    for c in uniq:  # stable ids: re-extraction keeps review decisions and annotations aligned
        c.claim_id = "C" + content_hash(f"{c.source_id}|{c.model_id}|{c.claim_text.lower()}")[:8]
    return uniq


def fill(template: str, **kw) -> str:
    """Placeholder substitution that leaves literal JSON braces in prompts untouched."""
    out = "\n".join(line for line in template.splitlines() if not line.startswith("# prompt_version"))
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def prompt_version(template: str) -> str:
    m = re.search(r"# prompt_version:\s*(\S+)", template)
    return m.group(1) if m else "unversioned"
