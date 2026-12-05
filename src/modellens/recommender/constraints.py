"""Mandatory constraint filtering (Module M). Every check returns pass / fail / unknown.

Unknown is never treated as pass: a model with any unknown mandatory check is "unverified"
and is shown separately from fully eligible models.
"""

from __future__ import annotations

from modellens.recommender.cost import estimate_cost
from modellens.schemas import ConstraintCheck, CostEstimate, DeploymentOption, ModelRecord, UserRequirements


def _tri(value: bool | None) -> str:
    return "unknown" if value is None else ("pass" if value else "fail")


def _local_options(m: ModelRecord) -> list[DeploymentOption]:
    return [d for d in m.deployment_options if d.kind == "local" and d.available is not False]


def _api_options(m: ModelRecord) -> list[DeploymentOption]:
    return [d for d in m.deployment_options if d.kind in ("api", "cloud_platform") and d.available is not False]


def choose_deployment(m: ModelRecord, req: UserRequirements) -> str:
    """Local when required; also local when confidentiality can only be guaranteed by self-hosting."""
    if req.local_deployment_required or req.privacy_requirement == "strict_offline":
        return "local"
    has_api = bool(_api_options(m) or m.api_available)
    if req.privacy_requirement == "confidential" and _local_options(m):
        if not any(d.zero_data_retention_available for d in _api_options(m)):
            return "local"
    return "api" if has_api else ("local" if _local_options(m) else "api")


def check_model(m: ModelRecord, req: UserRequirements, ranking_cfg: dict) -> tuple[list[ConstraintCheck], CostEstimate, str]:
    checks: list[ConstraintCheck] = []
    deployment = choose_deployment(m, req)

    # availability
    if not m.recommendation_candidate:
        checks.append(ConstraintCheck(constraint="availability", status="fail",
                                      detail="historical release, not a current recommendation candidate"))
    else:
        st = {"available": "pass", "preview": "pass", "deprecated": "fail", "retired": "fail"}.get(m.availability, "unknown")
        checks.append(ConstraintCheck(constraint="availability", status=st, detail=f"availability: {m.availability}"))

    # local deployment / offline
    if deployment == "local":
        locs = _local_options(m)
        if locs:
            checks.append(ConstraintCheck(constraint="local_deployment", status="pass", detail="open weights, self-hostable"))
        else:
            status = "unknown" if m.local_deployment is None else "fail"
            checks.append(ConstraintCheck(constraint="local_deployment", status=status,
                                          detail="no verified local deployment option" if status == "fail"
                                          else "local deployment support not documented"))
        if req.available_vram_gb is not None:
            need = [d.min_vram_gb for d in locs if d.min_vram_gb is not None]
            if not locs:
                pass
            elif not need:
                checks.append(ConstraintCheck(constraint="hardware", status="unknown", detail="memory requirement not documented"))
            else:
                ok = min(need) <= req.available_vram_gb
                checks.append(ConstraintCheck(constraint="hardware", status="pass" if ok else "fail",
                                              detail=f"needs ~{min(need):g} GB, user has {req.available_vram_gb:g} GB"))
        elif locs:
            checks.append(ConstraintCheck(constraint="hardware", status="unknown",
                                          detail="user hardware not stated; cannot verify the model fits"))

    # modalities
    if req.required_modalities and set(req.required_modalities) != {"text"}:
        if m.modalities_input is None:
            checks.append(ConstraintCheck(constraint="modalities", status="unknown", detail="input modalities unknown"))
        else:
            missing = set(req.required_modalities) - set(m.modalities_input)
            checks.append(ConstraintCheck(constraint="modalities", status="fail" if missing else "pass",
                                          detail=f"missing: {sorted(missing)}" if missing else "all required modalities supported"))

    # mandatory capabilities
    mand = " ".join(req.mandatory_constraints).lower()
    if "tool_calling" in req.required_capabilities and "tool calling" in mand:
        checks.append(ConstraintCheck(constraint="tool_calling", status=_tri(m.tool_calling),
                                      detail={None: "tool-calling support not documented", True: "supported",
                                              False: "not supported"}[m.tool_calling]))
    if "structured_output" in req.required_capabilities and "structured output" in mand:
        checks.append(ConstraintCheck(constraint="structured_output", status=_tri(m.structured_output),
                                      detail=f"structured output: {m.structured_output}"))
    if req.min_context_tokens:
        if m.context_window is None:
            checks.append(ConstraintCheck(constraint="context_window", status="unknown", detail="context window unknown"))
        else:
            ok = m.context_window >= req.min_context_tokens
            checks.append(ConstraintCheck(constraint="context_window", status="pass" if ok else "fail",
                                          detail=f"{m.context_window:,} vs required {req.min_context_tokens:,} tokens"))

    # privacy
    if req.privacy_requirement == "confidential" and deployment == "local":
        checks.append(ConstraintCheck(constraint="privacy", status="pass",
                                      detail="self-hosted open weights: data stays on user hardware"))
    elif req.privacy_requirement == "confidential":
        apis = _api_options(m)
        if any(d.zero_data_retention_available for d in apis):
            st, det = "pass", "zero-data-retention option documented"
        elif apis and all(d.trains_on_customer_data_by_default and d.zero_data_retention_available is False for d in apis):
            st, det = "fail", "offering trains on customer data by default and has no zero-retention option"
        else:
            st, det = "unknown", "data-retention terms not verified"
        checks.append(ConstraintCheck(constraint="privacy", status=st, detail=det))

    # budget (hard)
    cost = estimate_cost(m, req, ranking_cfg, deployment)
    if req.monthly_budget_usd is not None and req.budget_is_hard:
        if deployment == "local":
            checks.append(ConstraintCheck(constraint="budget", status="unknown" if req.available_vram_gb is None else "pass",
                                          detail="no API spend; hardware cost not estimated"
                                          + ("" if req.available_vram_gb is None else " (user states they own suitable hardware)")))
        elif cost.monthly_cost_usd is None:
            checks.append(ConstraintCheck(constraint="budget", status="unknown", detail="pricing unknown"))
        else:
            ok = cost.monthly_cost_usd <= req.monthly_budget_usd
            checks.append(ConstraintCheck(constraint="budget", status="pass" if ok else "fail",
                                          detail=f"est. ${cost.monthly_cost_usd:,.2f}/month vs budget ${req.monthly_budget_usd:,.2f}"))
    return checks, cost, deployment


def eligibility(checks: list[ConstraintCheck]) -> str:
    if any(c.status == "fail" for c in checks):
        return "excluded"
    if any(c.status == "unknown" for c in checks):
        return "unverified"
    return "eligible"
