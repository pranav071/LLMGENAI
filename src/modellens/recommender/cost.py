"""Monthly cost estimation from dated token prices and explicit workload assumptions."""

from __future__ import annotations

from modellens.schemas import CostEstimate, ModelRecord, UserRequirements


def workload_tokens(req: UserRequirements, ranking_cfg: dict) -> tuple[int, int, str]:
    """(input_tokens_monthly, output_tokens_monthly, assumption text)."""
    if req.estimated_input_tokens_monthly is not None:
        out = req.estimated_output_tokens_monthly or 0
        return req.estimated_input_tokens_monthly, out, "user-stated monthly token volume"
    tpr = ranking_cfg["tokens_per_request"]
    if req.requests_per_day:
        n = req.requests_per_day * 30
        return (n * tpr["input"], n * tpr["output"],
                f"{req.requests_per_day:,} requests/day x 30 days x ({tpr['input']} in + {tpr['output']} out) tokens/request (assumed)")
    name = req.workload_hint or ranking_cfg["default_workload"]
    sc = ranking_cfg["workload_scenarios"][name]
    return (sc["input_tokens_monthly"], sc["output_tokens_monthly"],
            f"'{name}' workload scenario: {sc['input_tokens_monthly']:,} input + {sc['output_tokens_monthly']:,} output tokens/month (assumed)")


def api_cost(model: ModelRecord, tin: int, tout: int) -> float | None:
    if model.input_price_per_mtok is None or model.output_price_per_mtok is None:
        return None
    return round(tin / 1e6 * model.input_price_per_mtok + tout / 1e6 * model.output_price_per_mtok, 4)


def estimate_cost(model: ModelRecord, req: UserRequirements, ranking_cfg: dict, deployment: str = "api") -> CostEstimate:
    tin, tout, assumption = workload_tokens(req, ranking_cfg)
    if deployment == "local":
        # We never assume local inference is free: hardware, power and ops costs are not estimated.
        return CostEstimate(monthly_cost_usd=None, input_tokens_monthly=tin, output_tokens_monthly=tout,
                            assumption=assumption + "; local deployment: API cost $0, hardware/operations cost NOT estimated",
                            pricing_snapshot_date=model.pricing_snapshot_date)
    return CostEstimate(monthly_cost_usd=api_cost(model, tin, tout), input_tokens_monthly=tin,
                        output_tokens_monthly=tout, assumption=assumption + " at first-party API list prices",
                        pricing_snapshot_date=model.pricing_snapshot_date)
