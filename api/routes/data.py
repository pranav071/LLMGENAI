from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from api.state import state
from modellens.config import credential_status
from modellens.schemas import Claim, Evidence, ModelRecord

router = APIRouter()


@router.get("/health", tags=["meta"])
def health() -> dict:
    s = state.store
    return {"status": "ok", "app": state.cfg["app"]["name"], "version": state.cfg["app"]["version"],
            "data_mode": s.mode, "synthetic": s.is_synthetic, "dataset_present": s.exists(),
            "credentials_configured": credential_status()}  # booleans only, never values


@router.get("/models", response_model=list[ModelRecord], tags=["catalog"])
def models(provider: str | None = None, candidates_only: bool = False) -> list[ModelRecord]:
    ms = state.store.candidates() if candidates_only else state.store.models
    return [m for m in ms if provider is None or m.provider == provider]


@router.get("/models/{model_id}", response_model=ModelRecord, tags=["catalog"])
def model(model_id: str) -> ModelRecord:
    m = state.store.model_index.get(model_id)
    if m is None:
        raise HTTPException(404, f"model {model_id!r} not found")
    return m


@router.get("/claims", response_model=list[Claim], tags=["evidence"])
def claims(model_id: str | None = None, category: str | None = None, provider: str | None = None) -> list[Claim]:
    return [c for c in state.store.claims if (model_id is None or c.model_id == model_id)
            and (category is None or c.category == category) and (provider is None or c.provider == provider)]


@router.get("/claims/{claim_id}", response_model=Claim, tags=["evidence"])
def claim(claim_id: str) -> Claim:
    c = state.store.claim_index.get(claim_id)
    if c is None:
        raise HTTPException(404, f"claim {claim_id!r} not found")
    return c


@router.get("/evidence", response_model=list[Evidence], tags=["evidence"])
def evidence(model_id: str | None = None, source_type: str | None = None, category: str | None = None,
             limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)) -> list[Evidence]:
    ev = [e for e in state.store.evidence if (model_id is None or model_id in e.model_ids)
          and (source_type is None or e.source_type == source_type) and (category is None or e.category == category)]
    return ev[offset : offset + limit]


@router.get("/evidence/{evidence_id}", response_model=Evidence, tags=["evidence"])
def evidence_item(evidence_id: str) -> Evidence:
    e = state.store.evidence_index.get(evidence_id)
    if e is None:
        raise HTTPException(404, f"evidence {evidence_id!r} not found")
    return e


@router.get("/dataset/statistics", tags=["dataset"])
def dataset_statistics() -> dict:
    return state.store.statistics()
