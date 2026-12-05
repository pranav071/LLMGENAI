"""Evidence-grounded recommendation text (Module O): deterministic template, or a configured LLM
whose output is citation-validated and which can never alter the computed ranking."""

from __future__ import annotations

import json

from modellens.preprocessing.claim_extraction import fill
from modellens.providers import LLMClient, LLMUnavailable
from modellens.recommender.citations import CITE, sanitize_evidence, validate_citations
from modellens.schemas import EvidenceSnippet, Recommendation


def _fmt_money(x: float | None) -> str:
    return "unknown" if x is None else f"${x:,.2f}"


def _snip(e: EvidenceSnippet, n: int = 220) -> str:
    text, injected = sanitize_evidence(e.evidence_text, n)
    tag = f"[{e.evidence_id}]"
    kind = "expert evaluation" if e.source_type == "expert" else "public/developer report"
    score = "" if e.alignment_score is None else f", alignment {e.alignment_score:.1f}/10"
    return f'- {kind} {tag} ({e.label}{score}, {e.method}): "{text}"' + (" (withheld)" if injected else "")


def template_synthesis(rec: Recommendation) -> tuple[str, list[str]]:
    lines: list[str] = []
    cited: list[str] = []
    if not rec.ranked:
        lines.append("## No eligible model")
        lines.append(rec.no_eligible_reason or "No candidate satisfies every mandatory constraint.")
        if rec.unverified:
            lines.append("\n**Possibly eligible, but a mandatory constraint could not be verified:** " +
                         ", ".join(f"{c.model_name} ({'; '.join(x.detail for x in c.constraint_checks if x.status == 'unknown')})"
                                   for c in rec.unverified[:3]))
        return "\n".join(lines), cited
    top = rec.ranked[0]
    req = rec.requirements
    lines.append(f"## 1. Recommended model: **{top.model_name}** ({top.provider})")
    lines.append(f"Suitability score {top.total_score:.3f} (weighted sum of normalised factors; see breakdown).")
    lines.append("\n## 2. Why it fits the task")
    best = sorted([f for f in top.factors if f.weight > 0], key=lambda f: -f.contribution)[:3]
    for f in best:
        lines.append(f"- **{f.factor.replace('_', ' ')}**: {f.score:.2f} (weight {f.weight:.2f}) — {f.explanation}")
    lines.append("\n## 3. Supporting evidence")
    exp_sup = [e for e in top.supporting_evidence if e.source_type == "expert"]
    lines += [_snip(e) for e in exp_sup[:3]] or ["- No independent expert evidence supporting the task-relevant claims was found."]
    cited += [e.evidence_id for e in exp_sup[:3]]
    lines.append("\n## 4. Contradicting or qualifying evidence")
    con = top.contradicting_evidence[:3]
    lines += [_snip(e) for e in con] or ["- No contradicting evidence was found among the retrieved passages (absence of evidence is not proof)."]
    cited += [e.evidence_id for e in con]
    for summ in (top.expert_summary, top.public_summary):
        if summ is not None and summ.n_passages:
            lines.append(f"\n_{'Expert opinions' if summ.source_type == 'expert' else 'Public perceptions'} "
                         f"({summ.method})_: {summ.text}")
            cited += [e for e in summ.evidence_ids if e not in cited]
    lines.append("\n## 5. Public developer experiences")
    pub = [e for e in top.supporting_evidence + top.contradicting_evidence if e.source_type == "public"][:3]
    lines += [_snip(e) for e in pub] or ["- No relevant public reports were found."]
    lines.append("_Public comments are reported experiences, not verified facts._")
    cited += [e.evidence_id for e in pub]
    lines.append("\n## 6. Budget and deployment")
    c = top.cost
    lines.append(f"- Deployment: {top.deployment}. Estimated monthly cost: {_fmt_money(c.monthly_cost_usd if c else None)}"
                 + (f" (budget {_fmt_money(req.monthly_budget_usd)})" if req.monthly_budget_usd is not None else ""))
    if c:
        lines.append(f"- Assumption: {c.assumption}. Prices as of {c.pricing_snapshot_date or 'unknown date'}.")
    lines.append("\n## 7. Alternatives")
    for alt in rec.ranked[1 : rec.top_k]:
        lines.append(f"- **{alt.model_name}** — score {alt.total_score:.3f}, est. {_fmt_money(alt.cost.monthly_cost_usd if alt.cost else None)}/month")
    if len(rec.ranked) == 1:
        lines.append("- No other model passed every mandatory constraint.")
    for u in rec.unverified[:2]:
        lines.append(f"- {u.model_name} might qualify, but could not be verified: "
                     + "; ".join(x.detail for x in u.constraint_checks if x.status == "unknown"))
    lines.append("\n## 8. Implementation strategy")
    lines += [f"- {s}" for s in rec.implementation_strategies]
    lines.append("\n## 9. Limitations and uncertainty")
    lines += [f"- {x}" for x in rec.limitations]
    seen, uniq = set(), []
    for e in cited:
        if e not in seen:
            seen.add(e)
            uniq.append(e)
    return "\n".join(lines), uniq


def llm_synthesis(rec: Recommendation, llm: LLMClient, template: str) -> tuple[str, list[str], list[str]]:
    """Returns (text, used citations, removed citations). Raises LLMUnavailable on failure."""
    allowed: dict[str, str | None] = {}
    ev_lines = []
    for cand in rec.ranked[: rec.top_k]:
        for e in cand.supporting_evidence[:4] + cand.contradicting_evidence[:4]:
            safe, _ = sanitize_evidence(e.evidence_text)
            allowed[e.evidence_id] = e.source_url
            ev_lines.append(f'<passage id="{e.evidence_id}" model="{cand.model_id}" source_type="{e.source_type}" '
                            f'alignment="{e.label}">{safe}</passage>')
    ranking = [{"rank": i + 1, "model": c.model_name, "model_id": c.model_id, "score": c.total_score,
                "monthly_cost_usd": c.cost.monthly_cost_usd if c.cost else None,
                "factors": {f.factor: {"score": f.score, "missing": f.missing} for f in c.factors}}
               for i, c in enumerate(rec.ranked[: rec.top_k])]
    excluded = [{"model": c.model_name, "failed": [x.detail for x in c.constraint_checks if x.status == "fail"]}
                for c in rec.excluded]
    prompt = fill(template, query=rec.query.replace("<", "‹"),
                  requirements=rec.requirements.model_dump_json(exclude={"task_description"}),
                  ranking=json.dumps(ranking), excluded=json.dumps(excluded),
                  strategies=json.dumps(rec.implementation_strategies), evidence="\n".join(ev_lines))
    text = llm.generate(prompt, max_new_tokens=1200).text
    if not text.strip():
        raise LLMUnavailable("empty synthesis")
    cleaned, used, removed = validate_citations(text, allowed)
    # the narrative must name the computed top model
    if rec.ranked and rec.ranked[0].model_name.lower() not in cleaned.lower():
        raise LLMUnavailable("synthesis did not recommend the computed top-ranked model")
    if not CITE.search(cleaned) and allowed:
        raise LLMUnavailable("synthesis contains no valid evidence citations")
    return cleaned, used, removed
