"""Live Advisor orchestration.

prompt -> Gemini requirement extraction (validated; rule-based fallback) -> curated catalog + dataset evidence
+ Artificial Analysis + Hugging Face -> normalise & validate -> EXISTING Recommender scoring (with the live
factor) -> Gemini explanation of the top models (grounding-checked; template fallback) -> UI.

Every stage degrades gracefully: a failing service is reported in ``LiveResult.errors`` and the
recommendation is still produced from the remaining evidence.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from modellens.config import get_paths
from modellens.live.artificial_analysis import ArtificialAnalysisClient, LiveSourceError
from modellens.live.cache import JsonCache
from modellens.live.credentials import get_credential
from modellens.live.evidence import Citation, LiveEvidenceBundle, ModelLiveEvidence
from modellens.live.gemini import GeminiService, GeminiUnavailable
from modellens.live.huggingface import HuggingFaceClient
from modellens.live.matching import hf_repo, match_aa
from modellens.live.scoring import LiveScoring, build_live_scoring
from modellens.recommender.requirements import rule_based_requirements
from modellens.schemas import ModelRecord, Recommendation, UserRequirements
from modellens.utils.logging import get_logger, redact

log = get_logger(__name__)


@dataclass
class LiveResult:
    query: str
    requirements: UserRequirements
    requirements_source: str  # "gemini:<model>" | "rule_based"
    rec: Recommendation
    bundle: LiveEvidenceBundle
    scoring: LiveScoring
    pack: dict
    citations: dict[str, Citation]
    explanation: dict | None = None  # GeminiExplanation dump
    explanation_source: str = "template"
    explanation_note: str | None = None
    template_explanation: str = ""
    citations_removed: list[str] = field(default_factory=list)
    gemini_extraction: dict | None = None
    errors: dict[str, str] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    gemini_usage: list[dict] = field(default_factory=list)


def _r(x, nd=4):
    return None if x is None else round(float(x), nd)


class LiveAdvisor:
    def __init__(self, cfg: dict, recommender, cache: JsonCache | None = None, gemini: GeminiService | None = None,
                 aa: ArtificialAnalysisClient | None = None, hf: HuggingFaceClient | None = None):
        self.cfg = cfg
        self.live_cfg = cfg.get("live", {})
        self.recommender = recommender
        paths = get_paths(cfg)
        self.cache = cache or JsonCache(paths.cache / "live", enabled=cfg.get("cache", {}).get("enabled", True))
        gcfg = dict(self.live_cfg.get("gemini", {}))
        import os

        if os.environ.get("GEMINI_MODEL"):
            gcfg["model"] = os.environ["GEMINI_MODEL"]
        self.gemini = gemini or GeminiService(get_credential("GEMINI_API_KEY"), gcfg, self.cache, Path(paths.prompts))
        self.aa = aa or ArtificialAnalysisClient(get_credential("ARTIFICIAL_ANALYSIS_API_KEY"),
                                                 self.live_cfg.get("artificial_analysis", {}), self.cache)
        self.hf = hf or HuggingFaceClient(get_credential("HF_TOKEN"), self.live_cfg.get("huggingface", {}), self.cache)

    # ------------------------------------------------------------------ evidence
    def gather_evidence(self, models: list[ModelRecord], force_refresh: bool = False) -> LiveEvidenceBundle:
        b = LiveEvidenceBundle(models={m.model_id: ModelLiveEvidence(model_id=m.model_id) for m in models})
        try:
            res = self.aa.models(force_refresh)
            aa_models = res["models"]
            matches = match_aa(models, {s: a.creator for s, a in aa_models.items()},
                               self.live_cfg.get("artificial_analysis", {}).get("slug_overrides"))
            for mid, (slug, how) in matches.items():
                b.models[mid].aa, b.models[mid].aa_match = aa_models[slug], how
            b.aa_fetched_at, b.aa_from_cache, b.aa_stale = res["fetched_at"], res["from_cache"], res["stale"]
            b.aa_index_max, b.aa_index_version, b.aa_n_models = res["index_max"], res["index_version"], len(aa_models)
            b.aa_rate_limit = res["rate_limit"]
            if res["stale"]:
                b.errors["Artificial Analysis"] = "live request failed or no key; showing cached data (see freshness)"
        except LiveSourceError as e:
            b.errors["Artificial Analysis"] = redact(str(e))
        repos = {m.model_id: hf_repo(m, self.live_cfg.get("huggingface", {}).get("repos"))
                 for m in models if m.recommendation_candidate}
        repos = {k: v for k, v in repos.items() if v}
        if repos:
            def one(item):
                mid, repo = item
                try:
                    return mid, self.hf.metadata(repo, force_refresh), None
                except LiveSourceError as e:
                    return mid, None, str(e)

            with ThreadPoolExecutor(max_workers=4) as ex:
                for mid, md, err in ex.map(one, repos.items()):
                    if md is not None:
                        b.models[mid].hf = md
                    elif err:
                        b.errors.setdefault("Hugging Face", redact(err))
        return b

    # ------------------------------------------------------------------ requirements
    def requirements(self, query: str, overrides: dict | None, use_gemini: bool) -> tuple[UserRequirements, str, dict | None, str | None]:
        req, source, raw, err = None, "rule_based", None, None
        if use_gemini and self.gemini.available:
            try:
                req, g, cached = self.gemini.extract_requirements(query)
                source, raw = req.extraction_method + (" (cached)" if cached else ""), g.model_dump()
            except GeminiUnavailable as e:
                err = str(e)
        elif use_gemini:
            err = "GEMINI_API_KEY not configured"
        if req is None:
            req = rule_based_requirements(query)
        if overrides:
            clean = {k: v for k, v in overrides.items() if k in UserRequirements.model_fields and v is not None}
            req = UserRequirements.model_validate(req.model_copy(update=clean).model_dump())
        return req, source, raw, err

    # ------------------------------------------------------------------ evidence pack for the explanation
    def build_pack(self, rec: Recommendation, bundle: LiveEvidenceBundle, scoring: LiveScoring,
                   models: dict[str, ModelRecord]) -> tuple[dict, dict[str, Citation]]:
        cites = bundle.citations()
        top = []
        for rank, c in enumerate(rec.ranked[: rec.top_k], 1):
            m = models[c.model_id]
            ev = bundle.models.get(c.model_id)
            aa, hf = (ev.aa, ev.hf) if ev else (None, None)
            url = m.official_doc_url or next((r.url for r in m.source_refs if r.url), None)
            cites[f"CAT:{m.model_id}"] = Citation(cid=f"CAT:{m.model_id}", kind="catalog",
                                                 title=f"ModelLens curated catalog — {m.model_name} (official provider documentation)",
                                                 url=url, note=f"verified {m.metadata_verified_on}" if m.metadata_verified_on else "unverified")
            cites[f"SCORE:{m.model_id}"] = Citation(cid=f"SCORE:{m.model_id}", kind="dataset",
                                                   title=f"ModelLens transparent score breakdown — {m.model_name}")
            top.append({
                "rank": rank, "model_id": m.model_id, "model_name": m.model_name, "provider": m.provider,
                "deployment": c.deployment, "total_score": _r(c.total_score, 3),
                "score_citation": f"SCORE:{m.model_id}",
                "factors": [{"factor": f.factor, "weight": _r(f.weight, 3), "score": _r(f.score, 3),
                             "contribution": _r(f.contribution, 3), "missing_evidence": f.missing} for f in c.factors],
                "estimated_monthly_cost_usd": _r(c.cost.monthly_cost_usd, 2) if c.cost else None,
                "cost_assumption": c.cost.assumption if c.cost else None,
                "catalog": {"citation": f"CAT:{m.model_id}", "context_window": m.context_window,
                            "input_price_per_mtok": m.input_price_per_mtok, "output_price_per_mtok": m.output_price_per_mtok,
                            "open_weight": m.open_weight, "tool_calling": m.tool_calling, "latency_tier": m.latency_tier},
                "gap_filled_from_live_sources": scoring.provenance.get(m.model_id, []),
                "artificial_analysis": None if not aa else {
                    "citation": f"AA:{aa.slug}", "variant_measured": aa.aa_name,
                    "intelligence_index": aa.intelligence_index, "domain_indexes": aa.domain_indexes,
                    "price_input_per_mtok": aa.price_input_per_mtok, "price_output_per_mtok": aa.price_output_per_mtok,
                    "output_tokens_per_second": aa.output_tokens_per_second,
                    "time_to_first_token_s": aa.time_to_first_token_s},
                "hugging_face": None if not hf else {
                    "citation": f"HF:{hf.repo_id}", "license": hf.license, "architectures": hf.architectures,
                    "context_length": hf.context_length, "parameters_total": hf.parameters_total,
                    "documented_capabilities": sorted(hf.card_capabilities)},
                "constraints": [{"constraint": x.constraint, "status": x.status, "detail": x.detail} for x in c.constraint_checks],
                "missing_evidence_factors": c.missing_evidence_factors,
            })
        r = rec.requirements
        pack = {"requirements": {"task_type": r.task_type, "secondary_tasks": r.secondary_tasks,
                                 "monthly_budget_usd": r.monthly_budget_usd, "accuracy_priority": r.accuracy_priority,
                                 "latency_priority": r.latency_priority, "cost_priority": r.cost_priority,
                                 "privacy_requirement": r.privacy_requirement,
                                 "required_capabilities": r.required_capabilities,
                                 "min_context_tokens": r.min_context_tokens},
                "top_models": top,
                "n_eligible": len(rec.ranked), "n_unverified": len(rec.unverified), "n_excluded": len(rec.excluded),
                "intelligence_index_dataset_max": bundle.aa_index_max}
        for eid, url in rec.citations.items():
            cites[f"EV:{eid}"] = Citation(cid=f"EV:{eid}", kind="dataset", title=f"Research evidence passage {eid}", url=url)
        return pack, cites

    @staticmethod
    def template_explanation(pack: dict) -> str:
        """Deterministic, fully grounded fallback (also shown next to the Gemini text for comparison)."""
        lines = []
        for t in pack["top_models"]:
            fs = sorted([f for f in t["factors"] if f["weight"]], key=lambda f: -f["contribution"])
            best = ", ".join(f"{f['factor'].replace('_', ' ')} ({f['contribution']:.3f})" for f in fs[:2])
            missing = [f["factor"].replace("_", " ") for f in fs if f["missing_evidence"]]
            aa = t["artificial_analysis"]
            bits = [f"**#{t['rank']} {t['model_name']}** ({t['provider']}, {t['deployment']}) — score {t['total_score']:.3f} "
                    f"[{t['score_citation']}]. Largest contributions: {best}."]
            if aa and aa["intelligence_index"] is not None:
                bits.append(f"AA Intelligence Index {aa['intelligence_index']:g}" +
                            (f", {aa['output_tokens_per_second']:g} output tok/s" if aa["output_tokens_per_second"] else "")
                            + f" [{aa['citation']}].")
            if t["estimated_monthly_cost_usd"] is not None:
                bits.append(f"Estimated cost ${t['estimated_monthly_cost_usd']:,.2f}/month [{t['catalog']['citation']}].")
            if t["hugging_face"]:
                hf = t["hugging_face"]
                bits.append(f"Open weights, licence {hf['license'] or 'not stated'} [{hf['citation']}].")
            if missing:
                bits.append(f"Missing evidence (neutral prior): {', '.join(missing)}.")
            lines.append(" ".join(bits))
        return "\n\n".join(lines)

    # ------------------------------------------------------------------ main entry
    def run(self, query: str, overrides: dict | None = None, user_weights: dict | None = None, use_gemini: bool = True,
            force_refresh: bool = False, explain: bool = True) -> LiveResult:
        if not query or not query.strip():
            raise ValueError("Please describe your task.")
        t = {}
        t0 = time.perf_counter()
        errors: dict[str, str] = {}
        req, source, raw, err = self.requirements(query, overrides, use_gemini)
        if err:
            errors["Gemini (requirements)"] = err + " — used the rule-based extractor"
        t["requirements_s"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        base_models = self.recommender.store.models
        bundle = self.gather_evidence(base_models, force_refresh)
        errors.update(bundle.errors)
        scoring = build_live_scoring(base_models, bundle, self.live_cfg)
        t["evidence_s"] = time.perf_counter() - t1

        t2 = time.perf_counter()
        rec = self.recommender.recommend(query, requirements=req, user_weights=user_weights, live=scoring)
        t["scoring_s"] = time.perf_counter() - t2
        models = {m.model_id: m for m in scoring.models}
        pack, cites = self.build_pack(rec, bundle, scoring, models)
        res = LiveResult(query=query, requirements=req, requirements_source=source, rec=rec, bundle=bundle,
                         scoring=scoring, pack=pack, citations=cites, gemini_extraction=raw, errors=errors,
                         template_explanation=self.template_explanation(pack) if rec.ranked else "")
        t3 = time.perf_counter()
        if explain and rec.ranked and use_gemini and self.gemini.available:
            names = [m.model_name for m in scoring.models] + [m.provider for m in scoring.models] + \
                    [e.aa.aa_name for e in bundle.models.values() if e.aa] + list(models)
            try:
                out = self.gemini.explain(query, pack, set(cites), names)
                res.explanation, res.citations_removed = out["explanation"], out["citations_removed"]
                res.explanation_source = f"gemini:{out['model']}" + (" (cached)" if out["cached"] else "")
            except GeminiUnavailable as e:
                res.explanation_note = str(e)
                errors["Gemini (explanation)"] = str(e) + " — showing the deterministic explanation"
        t["explanation_s"] = time.perf_counter() - t3
        t["total_s"] = time.perf_counter() - t0
        res.timings = {k: round(v, 2) for k, v in t.items()}
        res.gemini_usage = list(self.gemini.usage)
        return res
