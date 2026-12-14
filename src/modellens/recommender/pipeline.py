"""Online recommendation pipeline (Pipeline B).

query -> requirements -> constraint filtering -> task-aware retrieval -> cached alignment
-> three-way aggregation -> transparent ranking -> grounded synthesis -> citation validation.

The same class implements the evaluation systems / ablations through ``system``:
full, capability_only (Baseline B), expert_only, public_only, no_alignment, no_hybrid,
no_source_quality. Baseline A (direct LLM) is ``direct_llm_recommend``.
"""

from __future__ import annotations

import time
from collections import Counter

from modellens.aggregation.three_way import aggregate_all, load_prediction_map, model_task_alignment
from modellens.preprocessing.claim_extraction import fill
from modellens.preprocessing.model_mentions import ModelMatcher
from modellens.providers import LLMUnavailable, extract_json, get_llm
from modellens.providers.factory import load_prompt
from modellens.recommender.constraints import check_model, eligibility
from modellens.recommender.ranking import (
    affordability_scores,
    compute_weights,
    factor,
    latency_score,
    privacy_score,
    task_capability,
)
from modellens.recommender.requirements import extract_requirements
from modellens.recommender.strategies import suggest_strategies
from modellens.recommender.synthesis import llm_synthesis, template_synthesis
from modellens.retrieval import build_retriever
from modellens.schemas import (
    AlignmentPrediction,
    CandidateScore,
    EvidenceSnippet,
    Recommendation,
    UserRequirements,
)
from modellens.storage import DataStore
from modellens.utils.logging import get_logger

log = get_logger(__name__)

SYSTEMS: dict[str, dict] = {
    "full": {},
    "capability_only": {"expert": False, "public": False},
    "expert_only": {"public": False},
    "public_only": {"expert": False},
    "no_alignment": {"alignment": False},
    "no_hybrid": {"retrieval": "bm25"},
    "no_source_quality": {"quality": False},
}
TASK_QUERY_TERMS = {
    "coding": "coding code generation software", "debugging": "debugging bugs code", "research": "research papers literature",
    "document_analysis": "long documents context", "math_reasoning": "math reasoning", "rag": "retrieval long context",
    "tool_calling": "tool calling function calling", "agent_development": "agent tool calls multi-step",
    "customer_support": "support classification high volume", "information_extraction": "extraction formatting json",
    "general": "general reasoning",
}


class Recommender:
    def __init__(self, cfg: dict, store: DataStore | None = None, system: str = "full"):
        if system not in SYSTEMS:
            raise ValueError(f"unknown system {system!r}; choose from {sorted(SYSTEMS)}")
        self.cfg = cfg
        self.store = store or DataStore(cfg)
        self.system = system
        o = {"expert": True, "public": True, "alignment": True, "retrieval": "hybrid", "quality": True}
        o.update(SYSTEMS[system])
        self.opts = o
        agg = cfg["aggregation"]
        self.preds, self.pred_method = load_prediction_map(self.store, agg["method"], agg.get("fallback_methods"), agg)
        self.matcher = ModelMatcher(self.store.models)
        self._retriever = None

    # ------------------------------------------------------------------ helpers
    @property
    def retriever(self):
        if self._retriever is None:
            self._retriever = build_retriever(self.cfg, self.store.evidence, self.opts["retrieval"])
        return self._retriever

    def _task_query(self, req: UserRequirements, model_name: str) -> str:
        terms = [TASK_QUERY_TERMS.get(t, "") for t in [req.task_type, *req.secondary_tasks]]
        return f"{model_name} {' '.join(terms)} {' '.join(req.required_capabilities)} {req.task_description[:200]}"

    def _evidence_for_model(self, req: UserRequirements, model_id: str, categories: list[str]):
        m = self.store.model_index[model_id]
        depth = self.cfg["retrieval"].get("online_depth", 20)
        allowed = self.matcher.related(model_id)
        retrieved: set[str] = set()
        has_claims = any(c.model_id == model_id and c.category in categories for c in self.store.claims)
        for stype in (("expert", "public") if has_claims and self.store.evidence else ()):
            for r in self.retriever.search(self._task_query(req, m.model_name), k=depth, source_type=stype,
                                           model_ids=allowed):
                retrieved.add(r.evidence_id)
        claims = [c for c in self.store.claims if c.model_id == model_id and c.category in categories]
        cids = {c.claim_id for c in claims}
        pairs = [p for p in self.store.pairs if p.claim_id in cids and p.evidence_id in retrieved]
        if not self.opts["expert"]:
            pairs = [p for p in pairs if p.source_type != "expert"]
        if not self.opts["public"]:
            pairs = [p for p in pairs if p.source_type != "public"]
        preds = self.preds
        if not self.opts["alignment"]:  # ablation: every retrieved passage naively counted as support
            preds = {p.pair_id: AlignmentPrediction(pair_id=p.pair_id, claim_id=p.claim_id, evidence_id=p.evidence_id,
                                                    method="none(retrieval-as-support)", label="support",
                                                    alignment_score=8.0) for p in pairs}
        opts = {**self.cfg["aggregation"], "use_source_quality": self.opts["quality"] and self.cfg["aggregation"]["use_source_quality"]}
        agg = aggregate_all(claims, pairs, preds, self.store.evidence_index, opts)
        return claims, pairs, preds, agg

    def _snippets(self, pairs, preds, claims) -> tuple[list[EvidenceSnippet], list[EvidenceSnippet]]:
        cidx = {c.claim_id: c for c in claims}
        sup, con = [], []
        for p in sorted(pairs, key=lambda p: (p.candidate_rank or 99, p.pair_id)):
            pr = preds.get(p.pair_id)
            if pr is None or pr.label == "insufficient":
                continue
            ev = self.store.evidence_index.get(p.evidence_id)
            sn = EvidenceSnippet(evidence_id=p.evidence_id, claim_id=p.claim_id,
                                 claim_text=cidx[p.claim_id].claim_text if p.claim_id in cidx else p.claim_text,
                                 evidence_text=p.evidence_text, source_type=p.source_type, source_url=p.source_url,
                                 title=ev.title if ev else None, label=pr.label, alignment_score=pr.alignment_score,
                                 confidence=pr.confidence, method=pr.method,
                                 quality_score=ev.quality_score if ev else None,
                                 synthetic=p.data_provenance == "synthetic_fixture")
            (sup if pr.label == "support" else con).append(sn)
        # keep one passage per duplicate cluster in the display
        def dedup(lst):
            seen, out = set(), []
            for s in lst:
                ev = self.store.evidence_index.get(s.evidence_id)
                key = (ev.duplicate_of or ev.evidence_id) if ev else s.evidence_id
                if key not in seen:
                    seen.add(key)
                    out.append(s)
            return out
        return dedup(sup), dedup(con)

    def _summaries(self, m, pairs, preds, categories):
        """Separate expert / public summaries from this candidate's aligned, de-duplicated evidence."""
        from modellens.recommender.summaries import extractive_summary, llm_summary

        items: dict[str, list[dict]] = {"expert": [], "public": []}
        # One entry per duplicate cluster. A passage can be paired with several claims; keep its most
        # decisive pairing (support/contradiction over insufficient, then higher confidence) so the
        # summary counts agree with the supporting/contradicting lists.
        best: dict[str, tuple] = {}
        for p in sorted(pairs, key=lambda p: (p.candidate_rank or 99, p.pair_id)):
            pr = preds.get(p.pair_id)
            ev = self.store.evidence_index.get(p.evidence_id)
            cluster = (ev.duplicate_of or ev.evidence_id) if ev else p.evidence_id
            if pr is None or p.source_type not in items:
                continue
            rank = (pr.label != "insufficient", pr.confidence or 0.0)
            if cluster not in best or rank > best[cluster][0]:
                best[cluster] = (rank, p, pr)
        for _, p, pr in sorted(best.values(), key=lambda t: ((t[1].candidate_rank or 99), t[1].pair_id)):
            items[p.source_type].append({"evidence_id": p.evidence_id, "text": p.evidence_text, "label": pr.label,
                                         "confidence": pr.confidence, "source_url": p.source_url})
        spec = self.cfg["llm"].get("evidence_summary") or {}
        llm = get_llm(self.cfg, "evidence_summary") if spec.get("provider") not in (None, "rule_based", "template") else None
        out = []
        for st in ("expert", "public"):
            if llm is not None:
                out.append(llm_summary(st, items[st], llm, load_prompt(self.cfg, spec.get("prompt", "evidence_summary.txt")),
                                       m.model_name, ", ".join(categories) or "general"))
            else:
                out.append(extractive_summary(st, items[st]))
        return out[0], out[1]

    # ------------------------------------------------------------------ main entry
    def recommend(self, query: str, overrides: dict | None = None, user_weights: dict[str, float] | None = None,
                  top_k: int | None = None, requirements: UserRequirements | None = None,
                  synthesize: bool = True, live=None) -> Recommendation:
        """``live`` (a ``modellens.live.scoring.LiveScoring``) is used only by the Live Advisor: it fills catalog
        gaps from Artificial Analysis / Hugging Face and adds the ``benchmark_evidence`` factor. With
        ``live=None`` (every research experiment) behaviour is unchanged."""
        t0 = time.perf_counter()
        rcfg = self.cfg["ranking"] if live is None else live.ranking_cfg(self.cfg["ranking"])
        models = self.store.models if live is None else live.models
        model_index = {m.model_id: m for m in models}
        top_k = top_k or rcfg["top_k"]
        req = requirements or extract_requirements(query, self.cfg, overrides)
        disabled = set()
        if not self.opts["expert"]:
            disabled.add("expert_evidence")
        if not self.opts["public"]:
            disabled.add("public_evidence")
        weights = compute_weights(req, rcfg, user_weights, disabled)
        categories = self.cfg["aggregation"]["task_categories"].get(req.task_type, [])
        categories = list(dict.fromkeys(categories + [c for t in req.secondary_tasks[:2]
                                                     for c in self.cfg["aggregation"]["task_categories"].get(t, [])]))
        prior = rcfg["missing_evidence"]["prior"]

        cands: list[CandidateScore] = []
        for m in models:
            checks, cost, deployment = check_model(m, req, rcfg)
            status = eligibility(checks)
            cands.append(CandidateScore(model_id=m.model_id, model_name=m.model_name, provider=m.provider,
                                        eligible=status == "eligible", eligibility=status, deployment=deployment,
                                        constraint_checks=checks, cost=cost))
        scored = [c for c in cands if c.eligibility != "excluded"]
        afford = affordability_scores({c.model_id: (0.0 if c.deployment == "local" else c.cost.monthly_cost_usd)
                                       for c in scored})
        for c in scored:
            m = model_index[c.model_id]
            claims, pairs, preds, agg = self._evidence_for_model(req, m.model_id, categories)
            ce = model_task_alignment(agg, m.model_id, categories, "claim_expert")
            cp = model_task_alignment(agg, m.model_id, categories, "claim_public")
            ep = model_task_alignment(agg, m.model_id, categories, "expert_public")
            cap, cap_expl = task_capability(m, req, prior)
            to01 = lambda s: None if s is None else (s + 1) / 2  # noqa: E731
            factors = [
                factor("task_capability", weights.get("task_capability", 0), cap, prior, cap_expl),
                factor("expert_evidence", weights.get("expert_evidence", 0), to01(ce["score"]), prior,
                       f"claim-expert alignment {ce['score']} over {ce['n_claims_with_evidence']}/{ce['n_claims']} task-relevant claims"),
                factor("public_evidence", weights.get("public_evidence", 0), to01(cp["score"]), prior,
                       f"claim-public alignment {cp['score']} over {cp['n_claims_with_evidence']}/{cp['n_claims']} task-relevant claims"),
                factor("affordability", weights.get("affordability", 0), afford.get(c.model_id), prior,
                       f"est. monthly cost {c.cost.monthly_cost_usd if c.cost else None} (log-relative to other candidates)"
                       if c.deployment != "local" else "local deployment: no API spend (hardware not costed)"),
                factor("latency", weights.get("latency", 0), latency_score(m, rcfg), prior,
                       (live.latency_explanation.get(m.model_id) if live else None) or f"latency tier: {m.latency_tier}"),
                factor("privacy", weights.get("privacy", 0), privacy_score(m, req, c.deployment), prior,
                       f"deployment={c.deployment}"),
            ]
            if live is not None:
                factors.append(factor(live.factor_name, weights.get(live.factor_name, 0), live.benchmark.get(m.model_id),
                                      prior, live.benchmark_explanation.get(m.model_id, "")))
            c.factors = factors
            c.total_score = round(sum(f.contribution for f in factors), 4)
            c.missing_evidence_factors = [f.factor for f in factors if f.missing and f.weight > 0]
            c.alignment = {"claim_expert": ce["score"], "claim_public": cp["score"], "expert_public": ep["score"]}
            confs = [x["confidence"] for x in (ce, cp) if x["confidence"] is not None]
            penalty = rcfg["missing_evidence"]["confidence_penalty"] * sum(
                1 for f in ("expert_evidence", "public_evidence") if f in c.missing_evidence_factors)
            c.evidence_confidence = round(max(0.0, (sum(confs) / len(confs) if confs else 0.0) - penalty), 4) \
                if (self.opts["expert"] or self.opts["public"]) else None
            c.supporting_evidence, c.contradicting_evidence = self._snippets(pairs, preds, claims)
            c.expert_summary, c.public_summary = self._summaries(m, pairs, preds, categories)

        key = lambda c: (-(c.total_score or 0), c.model_id)  # noqa: E731  deterministic
        ranked = sorted([c for c in scored if c.eligibility == "eligible"], key=key)
        unverified = sorted([c for c in scored if c.eligibility == "unverified"], key=key)
        excluded = [c for c in cands if c.eligibility == "excluded"]

        rec = Recommendation(query=query, requirements=req, ranked=ranked, unverified=unverified, excluded=excluded,
                             top_k=top_k, data_mode=self.store.mode, system=self.system)
        if not ranked:
            fails = Counter(x.constraint for c in excluded for x in c.constraint_checks if x.status == "fail")
            rec.no_eligible_reason = ("No model satisfies every mandatory constraint. Most frequent failures: "
                                      + ", ".join(f"{k} ({v} models)" for k, v in fails.most_common(3))
                                      + (". Some models could not be verified (unknown metadata)." if unverified else "."))
        rec.implementation_strategies = suggest_strategies(req, ranked[0] if ranked else None)
        rec.limitations = self._limitations(rec)
        if synthesize:
            self._synthesize(rec)
        rec.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return rec

    def _limitations(self, rec: Recommendation) -> list[str]:
        lim = []
        if self.store.is_synthetic:
            lim.append("DEMO MODE: models, evidence and labels are synthetic fixtures — not real recommendations.")
        lim.append("Ranking weights are configurable design choices, not empirically validated optima.")
        lim.append(f"Alignment predictions ({self.pred_method or 'none available'}) measure agreement between texts, "
                   "not the truth of either statement.")
        if rec.ranked:
            top = rec.ranked[0]
            if top.missing_evidence_factors:
                lim.append(f"Missing evidence for {top.model_name}: {', '.join(top.missing_evidence_factors)} "
                           "(neutral prior used; this is NOT evidence of poor performance).")
            lim.append("Capability tiers are provider-stated positioning, separate from independent evidence.")
        if rec.unverified:
            lim.append(f"{len(rec.unverified)} model(s) were not ranked because a mandatory constraint could not be "
                       "verified from the catalog (unknown is not treated as pass).")
        if rec.requirements.assumptions:
            lim.append("Assumptions: " + "; ".join(rec.requirements.assumptions))
        if rec.requirements.unknown_requirements:
            lim.append("Unstated requirements: " + "; ".join(rec.requirements.unknown_requirements))
        if not self.preds:
            lim.append("No alignment predictions found: run `modellens run-alignment` (evidence factors are missing).")
        return lim

    def _synthesize(self, rec: Recommendation) -> None:
        provider = self.cfg["llm"]["synthesis"]["provider"]
        if provider not in ("template", "rule_based") and rec.ranked:
            llm = get_llm(self.cfg, "synthesis")
            if llm is not None:
                try:
                    text, used, removed = llm_synthesis(rec, llm, load_prompt(self.cfg, self.cfg["llm"]["synthesis"]["prompt"]))
                    rec.narrative, rec.synthesis_method, rec.removed_citations = text, f"llm:{llm.name}", removed
                    rec.citations = {e: self.store.evidence_index[e].source_url for e in used if e in self.store.evidence_index}
                    return
                except LLMUnavailable as e:
                    log.warning("LLM synthesis rejected/unavailable (%s); using template", e)
        text, cited = template_synthesis(rec)
        rec.narrative, rec.synthesis_method = text, "template"
        rec.citations = {e: self.store.evidence_index[e].source_url for e in cited if e in self.store.evidence_index}


def direct_llm_recommend(cfg: dict, store: DataStore, query: str) -> list[str]:
    """Baseline A: an LLM sees only the query and the candidate catalog ids (no evidence pipeline)."""
    llm = get_llm(cfg, "direct_baseline", strict=False)
    if llm is None:
        raise LLMUnavailable("direct_baseline LLM not configured")
    catalog = "\n".join(f"- {m.model_id}: {m.model_name} ({m.provider})" for m in store.candidates())
    prompt = fill(load_prompt(cfg, "direct_recommendation.txt"), catalog=catalog, query=query)
    valid = {m.model_id for m in store.candidates()}
    for attempt in range(3):
        data = extract_json(llm.generate(prompt, sample_index=attempt).text) or {}
        ids = [i for i in data.get("ranked_model_ids", []) if i in valid]
        if ids:
            return ids
    raise LLMUnavailable("direct baseline returned no valid model ids")
