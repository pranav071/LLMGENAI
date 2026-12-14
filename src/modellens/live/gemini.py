"""Google Gemini via the official ``google-genai`` SDK: requirement extraction and grounded explanations.

* Structured JSON output is constrained by Pydantic response schemas and validated again locally.
* Extracted numbers (budget, VRAM, context, volume) must be traceable to the user's text; anything
  Gemini proposes that the text does not state is dropped and reported (never silently kept).
* Explanations are checked by ``grounding``: unknown citations are removed and ANY number not present
  in the evidence pack rejects the explanation (the deterministic template is shown instead).
* Responses are cached on disk (identical prompt -> no new call), a hard timeout is applied, and a
  per-session call cap bounds cost. The API key is passed only to the SDK client and never logged.
"""

from __future__ import annotations

import re
import time
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from modellens.live.cache import JsonCache
from modellens.live.grounding import _supported, check_numbers, filter_citations, pack_json
from modellens.schemas import Priority, TaskType, UserRequirements
from modellens.utils.logging import get_logger, redact

log = get_logger(__name__)


class GeminiUnavailable(RuntimeError):
    """Gemini could not be used (no key, call cap, API error, invalid output). Message is sanitised."""


# ------------------------------------------------------------------ response schemas
class GeminiRequirements(BaseModel):
    task_type: TaskType
    secondary_tasks: list[TaskType] = Field(default_factory=list)
    monthly_budget_usd: float | None = None
    budget_is_hard: bool | None = None
    requests_per_day: int | None = None
    estimated_monthly_tokens: int | None = None
    accuracy_priority: Priority | None = None
    latency_priority: Priority | None = None
    cost_priority: Priority | None = None
    privacy_requirement: Literal["none", "confidential", "strict_offline"] | None = None
    local_deployment_required: bool | None = None
    available_vram_gb: float | None = None
    min_context_tokens: int | None = None
    tool_calling_required: bool | None = None
    structured_output_required: bool | None = None
    required_modalities: list[Literal["text", "image", "audio", "video"]] = Field(default_factory=list)
    workload_hint: Literal["light", "medium", "heavy"] | None = None
    assumptions: list[str] = Field(default_factory=list)
    unknown_requirements: list[str] = Field(default_factory=list)
    evidence_quotes: list[str] = Field(default_factory=list)


class ModelExplanation(BaseModel):
    model_id: str
    headline: str
    why_recommended: str
    trade_offs: list[str] = Field(default_factory=list)
    best_for: str = ""


class GeminiExplanation(BaseModel):
    summary: str
    models: list[ModelExplanation] = Field(default_factory=list)
    overall_trade_offs: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------ grounding of extracted requirements
_Q_NUM = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(k|m|thousand|million|b|billion)?", re.IGNORECASE)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9}


def query_numbers(query: str) -> set[float]:
    """Numbers stated in the request plus the unit conversions the prompt allows."""
    out: set[float] = set()
    for m in _Q_NUM.finditer(query):
        n = float(m.group(1).replace(",", ""))
        n *= _SCALE.get((m.group(2) or "").lower(), 1)
        out |= {n, n * 30, n / 12, n * 600, n * 1000, n * 1024, n * 30 * 1000}
    return out


def to_user_requirements(g: GeminiRequirements, query: str, model: str) -> UserRequirements:
    nums = query_numbers(query)
    assumptions = list(g.assumptions)
    unknown = list(g.unknown_requirements)

    def grounded(name: str, value):
        if value is None:
            return None
        if _supported(float(value), nums) and not (float(value).is_integer() and 0 <= value <= 10 and value not in nums):
            return value
        unknown.append(f"Gemini proposed {name}={value}, which the request does not state; ignored")
        return None

    budget = grounded("monthly_budget_usd", g.monthly_budget_usd)
    rpd = grounded("requests_per_day", g.requests_per_day)
    toks = grounded("estimated_monthly_tokens", g.estimated_monthly_tokens)
    vram = grounded("available_vram_gb", g.available_vram_gb)
    ctx = grounded("min_context_tokens", g.min_context_tokens)

    mandatory, preferred, caps = [], [], []
    hard = g.budget_is_hard if g.budget_is_hard is not None else True
    if budget is not None:
        (mandatory if hard else preferred).append(f"monthly cost <= ${budget:,.2f}")
    if g.privacy_requirement == "strict_offline" or g.local_deployment_required:
        mandatory.append("data must stay on user-controlled hardware (local deployment)")
    elif g.privacy_requirement == "confidential":
        mandatory.append("confidential data: provider must not retain or train on it (or run locally)")
    if g.tool_calling_required:
        caps.append("tool_calling")
        mandatory.append("tool calling")
    elif g.task_type in ("agent_development", "tool_calling"):
        caps.append("tool_calling")
        preferred.append("tool calling")
    if g.structured_output_required:
        caps.append("structured_output")
        mandatory.append("structured output")
    if ctx:
        caps.append("long_context")
        mandatory.append(f"context window >= {int(ctx):,} tokens")
    mods = sorted(set(["text", *g.required_modalities]))
    if budget is None and g.cost_priority is None:
        unknown.append("budget not stated")
    return UserRequirements(
        task_type=g.task_type, secondary_tasks=[t for t in g.secondary_tasks if t != g.task_type][:3],
        task_description=query.strip()[:300], monthly_budget_usd=budget, budget_is_hard=hard,
        estimated_input_tokens_monthly=int(toks * 0.8) if toks else None,
        estimated_output_tokens_monthly=int(toks * 0.2) if toks else None,
        requests_per_day=int(rpd) if rpd else None, accuracy_priority=g.accuracy_priority,
        latency_priority=g.latency_priority, cost_priority=g.cost_priority,
        privacy_requirement=g.privacy_requirement,
        local_deployment_required=True if (g.local_deployment_required or g.privacy_requirement == "strict_offline") else g.local_deployment_required,
        required_modalities=mods, required_capabilities=sorted(set(caps)), min_context_tokens=int(ctx) if ctx else None,
        available_vram_gb=vram, workload_hint=g.workload_hint, mandatory_constraints=mandatory,
        preferred_constraints=preferred, unknown_requirements=list(dict.fromkeys(unknown)),
        assumptions=assumptions + (["token volume split 80% input / 20% output"] if toks else []),
        extraction_method=f"gemini:{model}",
    )


# ------------------------------------------------------------------ service
class GeminiService:
    def __init__(self, api_key: str | None, cfg: dict, cache: JsonCache, prompts_dir, client=None):
        self.api_key = api_key
        self.cfg = cfg
        self.model = cfg.get("model", "gemini-3.5-flash-lite")
        self.cache = cache
        self.prompts_dir = prompts_dir
        self._client = client
        self.calls = 0
        self.usage: list[dict] = []  # token usage per live call (no content)

    @property
    def available(self) -> bool:
        return bool(self.api_key) or self._client is not None

    def _sdk(self):
        if self._client is None:
            if not self.api_key:
                raise GeminiUnavailable("GEMINI_API_KEY is not configured")
            from google import genai
            from google.genai import types

            self._client = genai.Client(api_key=self.api_key,
                                        http_options=types.HttpOptions(timeout=int(self.cfg.get("timeout_s", 45) * 1000)))
        return self._client

    def _generate(self, role: str, prompt: str, schema: type[BaseModel]) -> tuple[BaseModel, bool]:
        """(validated object, from_cache)."""
        key = JsonCache.key(self.model, role, prompt, schema.__name__)
        hit = self.cache.get("gemini", key, float(self.cfg.get("cache_ttl_hours", 168)))
        if hit:
            try:
                return schema.model_validate(hit[0]), True
            except ValidationError:
                pass
        if self.calls >= int(self.cfg.get("max_calls_per_session", 30)):
            raise GeminiUnavailable("per-session Gemini call limit reached (config/live.yaml)")
        from google.genai import types

        self.calls += 1
        t0 = time.perf_counter()
        try:
            resp = self._sdk().models.generate_content(
                model=self.model, contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json", response_schema=schema,
                    temperature=float(self.cfg.get("temperature", 0.0)),
                    max_output_tokens=int((self.cfg.get("max_output_tokens") or {}).get(role, 1500))))
        except Exception as e:  # noqa: BLE001 - SDK raises APIError subclasses / httpx errors
            code = getattr(e, "code", None) or getattr(e, "status_code", None)
            msg = {400: "request rejected", 401: "invalid API key", 403: "permission denied / key not authorised",
                   404: "model not found", 429: "rate limit or quota exceeded"}.get(code, type(e).__name__)
            log.warning("Gemini %s failed: %s", role, redact(f"HTTP {code}: {msg}" if code else msg))
            raise GeminiUnavailable(f"Gemini {role} failed ({msg})") from None
        u = getattr(resp, "usage_metadata", None)
        self.usage.append({"role": role, "model": self.model, "seconds": round(time.perf_counter() - t0, 2),
                           "input_tokens": getattr(u, "prompt_token_count", None),
                           "output_tokens": getattr(u, "candidates_token_count", None)})
        obj = getattr(resp, "parsed", None)
        if not isinstance(obj, schema):
            try:
                obj = schema.model_validate_json(resp.text or "")
            except (ValidationError, ValueError) as e:
                raise GeminiUnavailable(f"Gemini {role}: output did not match the schema") from e
        self.cache.set("gemini", key, obj.model_dump(mode="json"))
        return obj, False

    def _prompt(self, name: str, **kw) -> str:
        text = (self.prompts_dir / name).read_text(encoding="utf-8")
        for k, v in kw.items():
            text = text.replace("{" + k + "}", v)
        return text

    def extract_requirements(self, query: str) -> tuple[UserRequirements, GeminiRequirements, bool]:
        g, cached = self._generate("requirements", self._prompt("live_requirements.txt", query=query), GeminiRequirements)
        return to_user_requirements(g, query, self.model), g, cached

    def explain(self, query: str, pack: dict, valid_citations: set[str], model_names: list[str]) -> dict:
        """Grounded explanation dict, or raises GeminiUnavailable with the grounding failure reason."""
        prompt = self._prompt("live_explanation.txt", query=query, pack=pack_json(pack))
        ex, cached = self._generate("explanation", prompt, GeminiExplanation)
        top_ids = [m["model_id"] for m in pack.get("top_models", [])]
        ex.models = [m for m in ex.models if m.model_id in top_ids]  # never let it add/remove models
        removed_all: list[str] = []
        used_all: list[str] = []

        def clean(t: str) -> str:
            out, used, removed = filter_citations(t, valid_citations)
            used_all.extend(c for c in used if c not in used_all)
            removed_all.extend(removed)
            return out

        ex.summary = clean(ex.summary)
        ex.overall_trade_offs = [clean(t) for t in ex.overall_trade_offs]
        ex.caveats = [clean(t) for t in ex.caveats]
        for m in ex.models:
            m.headline, m.why_recommended, m.best_for = clean(m.headline), clean(m.why_recommended), clean(m.best_for)
            m.trade_offs = [clean(t) for t in m.trade_offs]
        text = " ".join([ex.summary, *ex.overall_trade_offs, *ex.caveats] +
                        [" ".join([m.headline, m.why_recommended, m.best_for, *m.trade_offs]) for m in ex.models])
        bad = check_numbers(text, {"pack": pack, "query": query}, model_names)
        if bad:
            raise GeminiUnavailable(f"explanation rejected: numbers not in the evidence pack: {', '.join(bad[:6])}")
        return {"explanation": ex.model_dump(), "citations_used": used_all, "citations_removed": removed_all,
                "cached": cached, "model": self.model}
