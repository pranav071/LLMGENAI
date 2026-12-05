"""Structured requirement extraction (Module L).

``rule_based_requirements`` is a deterministic, transparent fallback that only records what the
text states; anything it has to assume is written to ``assumptions``. ``extract_requirements``
uses a configured instruction model (validated with Pydantic) and falls back to rules.
"""

from __future__ import annotations

import re

from pydantic import ValidationError

from modellens.preprocessing.claim_extraction import fill
from modellens.providers import extract_json, get_llm
from modellens.providers.factory import load_prompt
from modellens.schemas import UserRequirements
from modellens.utils.logging import get_logger

log = get_logger(__name__)

# ordered: earlier patterns win the primary task_type
TASK_PATTERNS: list[tuple[str, str]] = [
    ("customer_support", r"customer support|support (requests|tickets|emails|bot|chat)|help ?desk|support agent"),
    ("agent_development", r"\bagents?\b|agentic|autonomous|multi-step|automation|workflow"),
    ("rag", r"\brag\b|retrieval[- ]augmented|knowledge base|vector (db|database|store)"),
    ("debugging", r"debug|fix (bugs|errors)|stack trace"),
    ("coding", r"\bcod(e|ing)\b|program|software|repositor|autocomplete|refactor|developer|python|javascript"),
    ("research", r"research|papers?\b|literature|academic|scientific|lit review"),
    ("document_analysis", r"documents?|contracts?|pdfs?|reports|500-page|pages"),
    ("math_reasoning", r"\bmath|proofs?|equations?|calculus|olympiad"),
    ("information_extraction", r"extract(ion)?|parse|structured data|entities|invoices"),
    ("tool_calling", r"tool[- ]calling|function[- ]calling|api calls"),
]
_HIGH = r"(very important|critical|crucial|essential|top priority|most important|matters most|is key|really important|paramount|high priority)"
_MED = r"(moderately important|somewhat important|matters somewhat|medium priority|nice to have|reasonably)"
_LOW = r"(not important|doesn'?t matter|don'?t care|low priority|not a priority|not critical)"


def _priority(text: str, subject: str) -> str | None:
    for level, pat in (("low", _LOW), ("medium", _MED), ("high", _HIGH)):
        if re.search(rf"{subject}[^.;,]{{0,40}}{pat}", text) or re.search(rf"{pat}[^.;,]{{0,25}}{subject}", text):
            return level
    return None


def _number(s: str) -> float:
    return float(s.replace(",", ""))


_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "mm": 1e6, "b": 1e9, "billion": 1e9}


def rule_based_requirements(query: str) -> UserRequirements:
    t = " ".join(query.lower().split())
    req: dict = {"task_description": query.strip()[:300], "extraction_method": "rule_based"}
    assumptions: list[str] = []
    unknown: list[str] = []
    mandatory: list[str] = []
    preferred: list[str] = []

    # ---- task types
    tasks = [name for name, pat in TASK_PATTERNS if re.search(pat, t)]
    req["task_type"] = tasks[0] if tasks else "general"
    req["secondary_tasks"] = tasks[1:4]
    if not tasks:
        unknown.append("task type not identified; using 'general'")

    # ---- budget
    m = re.search(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s*(k)?\b(?:[^.;]{0,30}?(per|a|/|each)\s*(month|mo|day|year|yr))?", t)
    m2 = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(usd|dollars)(?:[^.;]{0,30}?(per|a|/)\s*(month|day|year))?", t)
    mm = m or m2
    if mm:
        amount = _number(mm.group(1)) * (1000 if m and m.group(2) else 1)
        period = mm.group(4)
        if period is None and re.search(r"monthly|per month|a month|/month", t):
            period = "month"
        if period in ("day",):
            amount *= 30
            assumptions.append("daily budget converted to monthly (x30)")
        elif period in ("year", "yr"):
            amount /= 12
            assumptions.append("yearly budget converted to monthly (/12)")
        elif period is None:
            assumptions.append("budget period not stated; interpreted as monthly")
        req["monthly_budget_usd"] = round(amount, 2)
        soft = re.search(r"(ideally|preferably|roughly|around|flexible|if possible)[^.;]{0,25}\$", t)
        req["budget_is_hard"] = not soft
        (preferred if soft else mandatory).append(f"monthly cost <= ${amount:,.2f}")
    cheap = re.search(r"\b(cheap|cheapest|inexpensive|low[- ]cost|affordable|budget-friendly|tight budget)\b", t)
    if cheap:
        req["cost_priority"] = "high"
        preferred.append("low cost")
        if req.get("monthly_budget_usd") is None:
            unknown.append("no numeric budget given")

    # ---- volumes
    tok = re.search(r"(\d[\d,.]*)\s*(k|m|mm|b|thousand|million|billion)?\s*tokens?(?:[^.;]{0,20}(per|a|/)\s*(month|day))?", t)
    if tok and not re.search(r"(\d[\d,.]*)\s*(k|m)?[- ]tokens? (context|window)", t):
        n = _number(tok.group(1)) * _SCALE.get(tok.group(2) or "", 1)
        if tok.group(4) == "day":
            n *= 30
        if n >= 10_000:
            req["estimated_input_tokens_monthly"] = int(n * 0.8)
            req["estimated_output_tokens_monthly"] = int(n * 0.2)
            assumptions.append("stated token volume split 80% input / 20% output")
    rq = re.search(r"(\d[\d,]*)\s*(k|thousand)?\s*(requests|tickets|emails|messages|queries|calls|conversations)\s*(per|a|every|each|/)\s*day", t)
    if rq:
        req["requests_per_day"] = int(_number(rq.group(1)) * (1000 if rq.group(2) else 1))
    elif re.search(r"(thousands|tens of thousands|hundreds of thousands|millions) of [a-z ]{0,30}(per|a|every|each) day|high[- ]volume|large volume", t):
        req["workload_hint"] = "heavy"
        assumptions.append("'thousands per day' / high volume mapped to the 'heavy' workload scenario")
    elif re.search(r"\b(student|personal|hobby|occasional|side project|homework)\b", t):
        req["workload_hint"] = "light"
        assumptions.append("individual/occasional use mapped to the 'light' workload scenario")

    # ---- priorities
    acc = _priority(t, r"(accuracy|accurate|correctness|quality|precision)")
    if acc is None and re.search(r"must be accurate|citations must be accurate|accuracy matters", t):
        acc = "high"
    req["accuracy_priority"] = acc
    lat = _priority(t, r"(latency|speed|response time|fast)")
    if lat is None and re.search(r"real[- ]time|low[- ]latency|latency is the top|instant|autocomplete", t):
        lat = "high"
    req["latency_priority"] = lat
    cost = _priority(t, r"(cost|price|budget)")
    if cost and not (cheap and cost != "high"):
        req["cost_priority"] = cost

    # ---- privacy / deployment
    offline = re.search(r"offline|air[- ]?gapped|no internet|never leave|must not leave|cannot leave|can'?t leave|on[- ]prem|"
                        r"fully local|local only|our own (servers|hardware)|own hardware|on my (laptop|machine)", t)
    confidential = re.search(r"confidential|sensitive|proprietary|private data|pii|hipaa|gdpr|privacy|secret", t)
    if offline:
        req["privacy_requirement"] = "strict_offline"
        req["local_deployment_required"] = True
        mandatory.append("data must stay on user-controlled hardware (local deployment)")
    elif confidential:
        req["privacy_requirement"] = "confidential"
        mandatory.append("confidential data: provider must not retain or train on it (or run locally)")
    elif re.search(r"\b(run|host|deploy)[^.;]{0,20}(locally|on[- ]device|self[- ]host)", t):
        req["local_deployment_required"] = True
        mandatory.append("local deployment")
    vram = re.search(r"(\d+(?:\.\d+)?)\s*gb\s*(gpu|vram|card|of (memory|ram|vram)|ram|memory|unified memory)", t)
    if vram:
        req["available_vram_gb"] = float(vram.group(1))

    # ---- modalities & capabilities
    mods = ["text"]
    if re.search(r"\bimages?\b|screenshots?|photos?|diagrams?|vision", t):
        mods.append("image")
    if re.search(r"\baudio\b|speech|voice|podcast", t):
        mods.append("audio")
    if re.search(r"\bvideos?\b", t):
        mods.append("video")
    req["required_modalities"] = mods
    caps = []
    tool_mand = re.search(r"(requires?|must (have|support)|needs?|with|mandatory)[^.;]{0,25}(tool[- ]calling|function[- ]calling|tools)", t)
    if re.search(r"tool[- ]calling|function[- ]calling|\btools?\b|api calls", t) or req["task_type"] == "agent_development":
        caps.append("tool_calling")
        if tool_mand:
            mandatory.append("tool calling")
        else:
            preferred.append("tool calling")
    if re.search(r"structured output|json|schema", t):
        caps.append("structured_output")
        preferred.append("structured output")
    if re.search(r"long[- ]context|long documents|\d{3,}[- ]page|large (documents|codebase|repositor)|whole (codebase|repo)", t):
        caps.append("long_context")
        pages = re.search(r"(\d{3,})[- ]page", t)
        if pages:
            req["min_context_tokens"] = int(pages.group(1)) * 600
            assumptions.append("pages converted to tokens at ~600 tokens/page")
            mandatory.append(f"context window >= {req['min_context_tokens']:,} tokens")
    if req["task_type"] in ("research", "math_reasoning") or "reason" in t:
        caps.append("reasoning")
    req["required_capabilities"] = sorted(set(caps))
    if req.get("monthly_budget_usd") is None and req.get("cost_priority") is None:
        unknown.append("budget not stated")
    if req.get("estimated_input_tokens_monthly") is None and req.get("requests_per_day") is None and not req.get("workload_hint"):
        unknown.append("workload volume not stated; default 'medium' scenario used for cost estimates")
    req.update(mandatory_constraints=mandatory, preferred_constraints=preferred, unknown_requirements=unknown,
               assumptions=assumptions)
    return UserRequirements(**req)


def extract_requirements(query: str, cfg: dict, overrides: dict | None = None) -> UserRequirements:
    """LLM extraction when configured (validated), else rule-based. UI overrides are applied last."""
    req = None
    llm = get_llm(cfg, "requirement_extraction")
    if llm is not None:
        prompt = fill(load_prompt(cfg, cfg["llm"]["requirement_extraction"]["prompt"]), query=query)
        for attempt in range(3):
            data = extract_json(llm.generate(prompt, sample_index=attempt).text)
            if not data:
                continue
            data = {k: v for k, v in data.items() if k in UserRequirements.model_fields and v is not None}
            try:
                req = UserRequirements(**data, extraction_method=f"llm:{llm.name}")
                break
            except ValidationError as e:
                log.debug("invalid LLM requirements: %s", e)
        if req is None:
            log.warning("LLM requirement extraction failed validation; using rule-based fallback")
    if req is None:
        req = rule_based_requirements(query)
    if overrides:
        clean = {k: v for k, v in overrides.items() if k in UserRequirements.model_fields and v is not None}
        req = req.model_copy(update=clean)
        req = UserRequirements.model_validate(req.model_dump())
    return req
