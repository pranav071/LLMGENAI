from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api.state import state
from modellens.aggregation.three_way import model_task_alignment
from modellens.recommender.requirements import extract_requirements
from modellens.schemas import (
    AlignmentPrediction,
    ClaimEvidencePair,
    Recommendation,
    RetrievalResult,
    UserRequirements,
)
from modellens.utils.io import read_json
from modellens.utils.runs import list_runs

router = APIRouter()


class QueryIn(BaseModel):
    query: str = Field(min_length=3, max_length=4000)
    overrides: dict | None = None


class RecommendIn(QueryIn):
    system: str = "full"
    weights: dict[str, float] | None = None
    top_k: int = Field(3, ge=1, le=10)


class RetrieveIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    method: Literal["bm25", "dense", "hybrid"] = "hybrid"
    k: int = Field(10, ge=1, le=100)
    source_type: Literal["expert", "public"] | None = None
    model_ids: list[str] | None = None


class AlignIn(BaseModel):
    claim: str = Field(min_length=3)
    evidence: str = Field(min_length=3)
    method: Literal["nli", "embedding", "llm_judge"] = "nli"
    model_id: str = "unknown"


class CompareIn(BaseModel):
    model_ids: list[str] = Field(min_length=2, max_length=4)
    task_type: str = "general"


@router.post("/requirements/extract", response_model=UserRequirements, tags=["recommendation"])
def requirements(body: QueryIn) -> UserRequirements:
    return extract_requirements(body.query, state.cfg, body.overrides)


@router.post("/recommend", response_model=Recommendation, tags=["recommendation"])
def recommend(body: RecommendIn) -> Recommendation:
    try:
        rec = state.recommender(body.system)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if not state.store.models:
        raise HTTPException(503, "dataset not built: run `python -m modellens.cli demo` or the research pipeline")
    try:
        return rec.recommend(body.query, overrides=body.overrides, user_weights=body.weights, top_k=body.top_k)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@router.post("/retrieve", response_model=list[RetrievalResult], tags=["retrieval"])
def retrieve(body: RetrieveIn) -> list[RetrievalResult]:
    r = state.retriever(body.method)
    return r.search(body.query, k=body.k, source_type=body.source_type,
                    model_ids=set(body.model_ids) if body.model_ids else None)


@router.post("/alignment/predict", response_model=AlignmentPrediction, tags=["alignment"])
def align(body: AlignIn) -> AlignmentPrediction:
    from modellens.alignment.runner import MethodUnavailable, build_method

    try:
        method = build_method(state.cfg, body.method, state.store)
    except MethodUnavailable as e:
        raise HTTPException(503, str(e)) from e
    pair = ClaimEvidencePair(pair_id="adhoc", claim_id="adhoc", evidence_id="adhoc", model_id=body.model_id,
                             claim_text=body.claim, evidence_text=body.evidence, source_type="expert")
    return method.predict([pair])[0]


@router.get("/alignment/{claim_id}", tags=["alignment"])
def alignment_for_claim(claim_id: str) -> dict:
    if claim_id not in state.store.claim_index:
        raise HTTPException(404, f"claim {claim_id!r} not found")
    rows = [a for a in state.store.aggregated() if a["claim_id"] == claim_id]
    preds = {}
    for m in state.store.available_prediction_methods():
        preds[m] = [p.model_dump(mode="json") for p in state.store.predictions(m) if p.claim_id == claim_id]
    return {"claim": state.store.claim_index[claim_id].model_dump(mode="json"), "aggregated": rows, "predictions": preds}


@router.post("/compare", tags=["recommendation"])
def compare(body: CompareIn) -> dict:
    from modellens.schemas import AggregatedAlignment

    agg = [AggregatedAlignment.model_validate(a) for a in state.store.aggregated()]
    cats = state.cfg["aggregation"]["task_categories"].get(body.task_type)
    out = []
    for mid in body.model_ids:
        m = state.store.model_index.get(mid)
        if m is None:
            raise HTTPException(404, f"model {mid!r} not found")
        out.append({"model": m.model_dump(mode="json"),
                    **{v: model_task_alignment(agg, mid, cats, v) for v in ("claim_expert", "claim_public", "expert_public")},
                    "n_claims": sum(1 for c in state.store.claims if c.model_id == mid),
                    "n_evidence": sum(1 for e in state.store.evidence if mid in e.model_ids)})
    return {"task_type": body.task_type, "models": out, "synthetic": state.store.is_synthetic}


@router.get("/experiments", tags=["experiments"])
def experiments(experiment: str | None = None, all_modes: bool = False) -> list[dict]:
    """Saved runs for the CURRENT data mode (demo runs are synthetic smoke tests and are not listed in
    research mode unless ``all_modes=true``; each run carries ``data_mode`` and ``synthetic``)."""
    root = state.store.paths.results
    if not root.exists():
        return []
    runs = list_runs(root, experiment)
    if not all_modes:
        runs = [m for m in runs if m.get("data_mode") == state.store.mode]
    return [{k: v for k, v in m.items() if k not in ("hardware",)} for m in runs]


@router.get("/experiments/{experiment_id}", tags=["experiments"])
def experiment(experiment_id: str) -> dict:
    for m in list_runs(state.store.paths.results):
        if m["experiment_id"] == experiment_id:
            from pathlib import Path

            return {"manifest": m, "metrics": read_json(Path(m["_dir"]) / "metrics.json")}
    raise HTTPException(404, f"experiment {experiment_id!r} not found")
