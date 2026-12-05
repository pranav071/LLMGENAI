"""Transparent, deterministic, uncertainty-aware ranking (Module N).

Score(m, u) = sum_i w_i(u) * s_i(m, u), with weights normalised over ACTIVE factors.
Missing evidence receives a neutral prior AND is flagged (reported separately from low
support); it is never scored 0 or treated as strong support. Provider-stated capability tiers
and independent evidence are separate factors and are never merged, so the same benchmark is
not double counted.
"""

from __future__ import annotations

import math

from modellens.schemas import FactorScore, ModelRecord, UserRequirements

TIER_SCORE = {"high": 1.0, "medium": 0.6, "low": 0.3}
TASK_CAPABILITY_KEYS = {
    "coding": ["coding"], "debugging": ["coding", "general_reasoning"], "research": ["research", "general_reasoning"],
    "document_analysis": ["long_context", "research"], "math_reasoning": ["math_reasoning"],
    "rag": ["research", "long_context"], "tool_calling": ["tool_calling"],
    "agent_development": ["agentic", "tool_calling"], "customer_support": ["customer_support", "general_reasoning"],
    "information_extraction": ["general_reasoning"], "general": ["general_reasoning"],
}


def compute_weights(req: UserRequirements, ranking_cfg: dict, user_weights: dict[str, float] | None = None,
                    disabled: set[str] | None = None) -> dict[str, float]:
    w = dict(user_weights or ranking_cfg["default_weights"])
    if not user_weights:
        mult = ranking_cfg["priority_multipliers"]
        for prio_field, factors in ranking_cfg["priority_to_factor"].items():
            level = getattr(req, prio_field, None)
            if level:
                for f in factors:
                    if f in w:
                        w[f] *= mult[level]
    if not req.privacy_requirement or req.privacy_requirement == "none":
        w["privacy"] = 0.0  # inactive factor
    for f in disabled or ():
        w[f] = 0.0
    total = sum(v for v in w.values() if v > 0)
    if total <= 0:
        raise ValueError("all ranking weights are zero")
    return {k: (v / total if v > 0 else 0.0) for k, v in w.items()}


def task_capability(m: ModelRecord, req: UserRequirements, prior: float = 0.5) -> tuple[float | None, str]:
    """Mean tier score over task-relevant keys; keys without a stated tier contribute the neutral prior
    (so a model is not rewarded for documenting fewer capabilities). None if no key is known."""
    keys = list(TASK_CAPABILITY_KEYS.get(req.task_type, ["general_reasoning"]))
    for t in req.secondary_tasks[:2]:
        keys += [k for k in TASK_CAPABILITY_KEYS.get(t, []) if k not in keys]
    vals = {k: m.capability_tiers.get(k) for k in keys}
    if not any(v in TIER_SCORE for v in vals.values()):
        return None, f"no provider-stated tier for {keys}"
    score = sum(TIER_SCORE.get(v, prior) for v in vals.values()) / len(vals)
    return score, "provider-stated tiers: " + ", ".join(f"{k}={v or 'unstated'}" for k, v in vals.items())


def affordability_scores(costs: dict[str, float | None]) -> dict[str, float | None]:
    """Log-scaled relative affordability among candidates (cheapest = 1, most expensive = 0)."""
    known = {k: v for k, v in costs.items() if v is not None}
    if not known:
        return {k: None for k in costs}
    logs = {k: math.log10(max(v, 1e-4)) for k, v in known.items()}
    lo, hi = min(logs.values()), max(logs.values())
    out: dict[str, float | None] = {}
    for k, v in costs.items():
        if v is None:
            out[k] = None
        elif hi - lo < 1e-9:
            out[k] = 1.0
        else:
            out[k] = 1.0 - (logs[k] - lo) / (hi - lo)
    return out


def latency_score(m: ModelRecord, ranking_cfg: dict) -> float | None:
    return ranking_cfg["latency_tier_scores"].get(m.latency_tier) if m.latency_tier else None


def privacy_score(m: ModelRecord, req: UserRequirements, deployment: str) -> float | None:
    if deployment == "local":
        return 1.0
    apis = [d for d in m.deployment_options if d.kind != "local"]
    if any(d.zero_data_retention_available for d in apis):
        return 0.8
    if any(d.trains_on_customer_data_by_default for d in apis):
        return 0.1
    return None


def factor(name: str, weight: float, value: float | None, prior: float, explanation: str) -> FactorScore:
    missing = value is None
    s = prior if missing else max(0.0, min(1.0, value))
    return FactorScore(factor=name, weight=round(weight, 4), score=round(s, 4), contribution=round(weight * s, 4),
                       missing=missing, explanation=("MISSING -> neutral prior; " if missing else "") + explanation)
