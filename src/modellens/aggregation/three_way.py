"""Three-way alignment: Claim-Expert, Claim-Public, Expert-Public (Module K).

Signed agreement s_i in [-1, 1] per usable passage (insufficient passages are excluded, not
counted as contradiction). Each passage receives a transparent weight

    w_i = rank_discount * quality * version_factor * qualification_factor / |duplicate cluster|

so that a cluster of near-identical public comments counts as ONE passage. View score is the
weighted mean of s_i; if total weight < ``min_effective_weight`` the view is MISSING (score=None).

Expert-Public agreement is computed at the stance level for the same claim:
    EP = 1 - |CE - CP|   in [-1, 1]
(both views take the same stance -> 1; opposite strong stances -> -1). An optional
passage-level variant compares expert and public passages directly with an alignment method
(``direct_expert_public``). Neither is cosine similarity between summaries.

Alignment is agreement between statements, not proof that either statement is true.
"""

from __future__ import annotations

import math
from collections import defaultdict

from modellens.alignment.base import signed_score
from modellens.preprocessing.categories import category_scores
from modellens.schemas import AggregatedAlignment, AlignmentPrediction, Claim, ClaimEvidencePair, Evidence


def load_prediction_map(store, method: str, fallbacks: list[str] | None = None,
                        opts: dict | None = None) -> tuple[dict[str, AlignmentPrediction], str | None]:
    """pair_id -> prediction for the first available method. With ``opts`` the topic gate is applied."""
    for m in [method, *(fallbacks or [])]:
        preds = store.predictions(m)
        if preds:
            pm = {p.pair_id: p for p in preds}
            if opts and opts.get("topic_gate", True):
                pm = topic_gate(pm, store.pairs, {c.claim_id: c for c in store.claims}, store.evidence_index)
            return pm, m
    return {}, None


def on_topic(claim: Claim, ev: Evidence | None, evidence_text: str) -> bool:
    """A passage may support/contradict a claim only if it addresses the claim's capability.
    Heuristic: the passage matches the claim's category lexicon, or names the claim's benchmark."""
    if claim.benchmark and claim.benchmark.lower() in evidence_text.lower():
        return True
    if ev is not None and ev.category == claim.category:
        return True
    return category_scores(evidence_text).get(claim.category, 0) > 0


def topic_gate(preds: dict[str, AlignmentPrediction], pairs: list[ClaimEvidencePair], claims: dict[str, Claim],
               evidence: dict[str, Evidence]) -> dict[str, AlignmentPrediction]:
    """Re-label off-topic support/contradiction predictions as 'insufficient' (aggregation only).

    NLI models label a passage that merely *mentions* the model (e.g. "this work used Model X") as
    contradiction of an unrelated capability claim. Such passages are not evidence about the claim;
    counting them would turn missing evidence into contradiction. Raw predictions on disk are unchanged
    and alignment evaluation uses them; this gate is an ablatable design choice (aggregation.topic_gate)."""
    out = dict(preds)
    for p in pairs:
        pr = preds.get(p.pair_id)
        c = claims.get(p.claim_id)
        if pr is None or c is None or pr.label == "insufficient":
            continue
        if not on_topic(c, evidence.get(p.evidence_id), p.evidence_text or ""):
            out[p.pair_id] = pr.model_copy(update={
                "label": "insufficient", "alignment_score": None,
                "rationale": f"topic gate: passage does not address '{c.category}' (raw {pr.method} label: {pr.label})"})
    return out


def _weight(pair: ClaimEvidencePair, pred: AlignmentPrediction, ev: Evidence | None, claim: Claim,
            opts: dict) -> float:
    w = 1.0
    if opts.get("rank_discount", True) and pair.candidate_rank:
        w *= 1.0 / math.sqrt(pair.candidate_rank)
    if opts.get("use_source_quality", True) and ev is not None and ev.quality_score is not None:
        w *= max(0.05, ev.quality_score)
    if ev is not None and claim.model_id not in ev.model_ids:
        w *= opts.get("related_model_weight", 0.3)
    if pred.version_mismatch:
        w *= opts.get("version_mismatch_weight", 0.3)
    if pred.qualification_mismatch:
        w *= opts.get("qualification_mismatch_weight", 0.6)
    return w


def aggregate_claim(claim: Claim, pairs: list[ClaimEvidencePair], preds: dict[str, AlignmentPrediction],
                    evidence: dict[str, Evidence], view: str, opts: dict) -> AggregatedAlignment:
    stype = {"claim_expert": "expert", "claim_public": "public"}[view]
    rel = [p for p in pairs if p.claim_id == claim.claim_id and p.source_type == stype and p.pair_id in preds]
    items = []
    counts = {"support": 0, "contradiction": 0, "insufficient": 0}
    for p in rel:
        pr = preds[p.pair_id]
        counts[pr.label] += 1
        if pr.label == "insufficient" or pr.alignment_score is None:
            continue
        ev = evidence.get(p.evidence_id)
        cluster = (ev.duplicate_of or ev.evidence_id) if ev else p.evidence_id
        items.append((p, pr, ev, cluster, _weight(p, pr, ev, claim, opts), signed_score(pr.label, pr.alignment_score)))
    # duplicate clusters share one unit of weight
    cluster_size: dict[str, int] = defaultdict(int)
    for it in items:
        cluster_size[it[3]] += 1
    weights = [it[4] / cluster_size[it[3]] for it in items]
    total = sum(weights)
    base = dict(claim_id=claim.claim_id, model_id=claim.model_id, category=claim.category, view=view,
                n_support=counts["support"], n_contradiction=counts["contradiction"],
                n_insufficient=counts["insufficient"], coverage=(len(items) / len(rel)) if rel else 0.0,
                evidence_ids=[it[0].evidence_id for it in items])
    if total < opts.get("min_effective_weight", 0.05):
        return AggregatedAlignment(**base, score=None, n_effective=round(total, 4), missing=True,
                                   source_diversity=len({it[2].source_id for it in items if it[2]}))
    score = sum(w * it[5] for w, it in zip(weights, items)) / total
    var = sum(w * (it[5] - score) ** 2 for w, it in zip(weights, items)) / total
    # Kish effective sample size over duplicate CLUSTERS (duplicates must not inflate confidence)
    cw: dict[str, float] = defaultdict(float)
    for w, it in zip(weights, items):
        cw[it[3]] += w
    n_eff = (total**2) / sum(v * v for v in cw.values())
    confidence = (1 - math.exp(-n_eff / 2.0)) * (1 - min(1.0, var))
    return AggregatedAlignment(**base, score=round(score, 4), n_effective=round(n_eff, 3), missing=False,
                               source_diversity=len({it[2].source_id for it in items if it[2]}),
                               disagreement=round(var, 4), confidence=round(confidence, 4))


def expert_public_agreement(ce: AggregatedAlignment, cp: AggregatedAlignment) -> AggregatedAlignment:
    base = dict(claim_id=ce.claim_id, model_id=ce.model_id, category=ce.category, view="expert_public",
                evidence_ids=ce.evidence_ids + cp.evidence_ids)
    if ce.missing or cp.missing or ce.score is None or cp.score is None:
        return AggregatedAlignment(**base, score=None, missing=True)
    ep = 1.0 - abs(ce.score - cp.score)
    conf = min(ce.confidence or 0.0, cp.confidence or 0.0)
    return AggregatedAlignment(**base, score=round(ep, 4), missing=False, n_effective=min(ce.n_effective, cp.n_effective),
                               confidence=round(conf, 4), source_diversity=ce.source_diversity + cp.source_diversity,
                               disagreement=round(abs(ce.score - cp.score) / 2, 4))


def aggregate_all(claims: list[Claim], pairs: list[ClaimEvidencePair], preds: dict[str, AlignmentPrediction],
                  evidence: dict[str, Evidence], opts: dict) -> list[AggregatedAlignment]:
    out = []
    for c in claims:
        ce = aggregate_claim(c, pairs, preds, evidence, "claim_expert", opts)
        cp = aggregate_claim(c, pairs, preds, evidence, "claim_public", opts)
        out += [ce, cp, expert_public_agreement(ce, cp)]
    return out


def model_task_alignment(aggregated: list[AggregatedAlignment], model_id: str, categories: list[str] | None,
                         view: str) -> dict:
    """Combine claim-level views for one model over task-relevant categories (weighted by n_effective)."""
    rows = [a for a in aggregated if a.model_id == model_id and a.view == view
            and (categories is None or a.category in categories)]
    usable = [a for a in rows if not a.missing and a.score is not None]
    if not usable:
        return {"score": None, "missing": True, "n_claims": len(rows), "n_claims_with_evidence": 0,
                "confidence": None, "evidence_ids": []}
    w = [max(a.n_effective, 1e-6) for a in usable]
    score = sum(wi * a.score for wi, a in zip(w, usable)) / sum(w)
    conf = sum(wi * (a.confidence or 0) for wi, a in zip(w, usable)) / sum(w)
    return {"score": round(score, 4), "missing": False, "n_claims": len(rows), "n_claims_with_evidence": len(usable),
            "confidence": round(conf, 4), "evidence_ids": [e for a in usable for e in a.evidence_ids],
            "claim_ids": [a.claim_id for a in usable]}


def direct_expert_public(claims: list[Claim], pairs: list[ClaimEvidencePair], preds: dict[str, AlignmentPrediction],
                         aligner, max_per_side: int = 3) -> list[AlignmentPrediction]:
    """Passage-level Expert-Public comparison: for each claim, compare usable expert passages (as the
    'claim') with usable public passages (as the 'evidence') using an alignment method."""
    synthetic: list[ClaimEvidencePair] = []
    for c in claims:
        ex = [p for p in pairs if p.claim_id == c.claim_id and p.source_type == "expert"
              and p.pair_id in preds and preds[p.pair_id].label != "insufficient"][:max_per_side]
        pu = [p for p in pairs if p.claim_id == c.claim_id and p.source_type == "public"
              and p.pair_id in preds and preds[p.pair_id].label != "insufficient"][:max_per_side]
        for e in ex:
            for q in pu:
                synthetic.append(ClaimEvidencePair(
                    pair_id=f"EP-{e.evidence_id}-{q.evidence_id}", claim_id=c.claim_id, evidence_id=q.evidence_id,
                    model_id=c.model_id, claim_text=e.evidence_text, evidence_text=q.evidence_text,
                    source_type="public", category=c.category))
    return aligner.predict(synthetic) if synthetic else []
