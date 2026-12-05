"""Candidate claim-evidence pair construction (Module F).

For each claim, several queries are issued (claim text; model + category; model + benchmark;
model + comparison target). Candidates are POOLED from every configured retriever (BM25, dense,
hybrid) so that the later retrieval evaluation is not biased toward a single method, and pooled
SEPARATELY for expert and public evidence. Only evidence that mentions the claim's model or a
same-family model is eligible (version mismatches remain observable). Sampling is natural
(retrieval-ranked); no evidence is fabricated to balance classes.
"""

from __future__ import annotations

from modellens.preprocessing.model_mentions import ModelMatcher
from modellens.retrieval.base import Retriever
from modellens.schemas import Claim, ClaimEvidencePair, Evidence, ModelRecord
from modellens.utils.text import content_hash


def stable_pair_id(claim_id: str, evidence_id: str) -> str:
    return "P" + content_hash(f"{claim_id}|{evidence_id}")[:10]


def claim_queries(claim: Claim, model_name: str) -> list[str]:
    qs = [claim.claim_text, f"{model_name} {claim.category.replace('_', ' ')}"]
    if claim.benchmark:
        qs.append(f"{model_name} {claim.benchmark}")
    if claim.comparison_target:
        qs.append(f"{model_name} versus {claim.comparison_target}")
    return qs


def build_pairs(claims: list[Claim], evidence: list[Evidence], models: list[ModelRecord],
                retrievers: list[Retriever] | Retriever, per_source_k: int = 4) -> list[ClaimEvidencePair]:
    if isinstance(retrievers, Retriever):
        retrievers = [retrievers]
    matcher = ModelMatcher(models)
    names = {m.model_id: m.model_name for m in models}
    ev_index = {e.evidence_id: e for e in evidence}
    method = "pool(" + ",".join(r.name for r in retrievers) + f")@{per_source_k}"
    pairs: list[ClaimEvidencePair] = []
    for claim in claims:
        allowed = matcher.related(claim.model_id)
        for stype in ("expert", "public"):
            best_rank: dict[str, int] = {}
            for ret in retrievers:
                for q in claim_queries(claim, names.get(claim.model_id, claim.model_id)):
                    for r in ret.search(q, k=per_source_k, source_type=stype, model_ids=allowed):
                        best_rank[r.evidence_id] = min(best_rank.get(r.evidence_id, 10**6), r.rank)
            for eid, rank in sorted(best_rank.items(), key=lambda kv: (kv[1], kv[0])):
                e = ev_index[eid]
                pairs.append(ClaimEvidencePair(
                    # stable id: re-running prepare-dataset (e.g. after claim review) keeps annotations aligned
                    pair_id=stable_pair_id(claim.claim_id, eid), claim_id=claim.claim_id, evidence_id=eid,
                    model_id=claim.model_id, provider=claim.provider, claim_text=claim.claim_text,
                    evidence_text=e.evidence_text, source_type=e.source_type, source_url=e.source_url,
                    category=claim.category, candidate_method=method, candidate_rank=rank,
                    source_quality_score=e.quality_score, data_provenance=e.data_provenance,
                ))
    return pairs
