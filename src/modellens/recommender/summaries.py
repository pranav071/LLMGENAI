"""Separate "Expert opinions" and "Public perceptions" summaries per candidate model (proposal §3).

Default: a deterministic EXTRACTIVE summary built only from the candidate's aligned evidence: label
counts, the strongest supporting and contradicting passages with their [evidence_id], and an explicit
note when the two directions disagree. Optional LLM summary (``llm.evidence_summary``) uses
prompts/evidence_summary.txt; its citations are validated against the passages it was shown and
it falls back to the extractive summary on any failure. Evidence text is treated as untrusted.
"""

from __future__ import annotations

from collections import Counter

from modellens.providers import LLMClient, LLMUnavailable
from modellens.recommender.citations import sanitize_evidence, validate_citations
from modellens.schemas import EvidenceSummary
from modellens.utils.text import split_sentences

LEAD = {"expert": "Independent expert evidence", "public": "Public / developer reports"}


def _first_sentence(text: str, n: int = 200) -> str:
    sents = split_sentences(text or "")
    s = (sents[0] if sents else (text or "")).strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def extractive_summary(source_type: str, items: list[dict], max_points: int = 3) -> EvidenceSummary:
    """``items``: dicts with evidence_id, text, label ('support'|'contradiction'|'insufficient'),
    confidence (may be None), source_url."""
    counts = Counter(i["label"] for i in items)
    if not items:
        return EvidenceSummary(source_type=source_type, text=f"{LEAD[source_type]}: none retrieved for this task "
                               "(missing evidence is not evidence of poor performance).", method="extractive")
    key = lambda i: (-(i.get("confidence") or 0), i["evidence_id"])  # noqa: E731
    sup = sorted([i for i in items if i["label"] == "support"], key=key)[:max_points]
    con = sorted([i for i in items if i["label"] == "contradiction"], key=key)[:max_points]
    parts = [f"{LEAD[source_type]}: {counts.get('support', 0)} supporting, {counts.get('contradiction', 0)} "
             f"contradicting and {counts.get('insufficient', 0)} inconclusive passage(s) for the task-relevant claims."]
    if sup:
        parts.append("Supporting: " + " ".join(f"“{_first_sentence(i['text'])}” [{i['evidence_id']}]" for i in sup))
    if con:
        parts.append("Contradicting or qualifying: " + " ".join(
            f"“{_first_sentence(i['text'])}” [{i['evidence_id']}]" for i in con))
    if sup and con:
        parts.append("The evidence disagrees; read the passages and their conditions before relying on either side.")
    if source_type == "public":
        parts.append("These are reported experiences, not verified measurements.")
    ids = [i["evidence_id"] for i in sup + con]
    return EvidenceSummary(source_type=source_type, text=" ".join(parts), evidence_ids=ids, n_passages=len(items),
                           n_support=counts.get("support", 0), n_contradiction=counts.get("contradiction", 0),
                           n_insufficient=counts.get("insufficient", 0), method="extractive")


def llm_summary(source_type: str, items: list[dict], llm: LLMClient, template: str, model_name: str,
                category: str) -> EvidenceSummary:
    base = extractive_summary(source_type, items)
    if not items:
        return base
    shown, block = {}, []
    for i in items[:12]:
        safe, injected = sanitize_evidence(i["text"], 600)
        if injected:
            continue
        shown[i["evidence_id"]] = i.get("source_url")
        block.append(f"<evidence id=\"{i['evidence_id']}\" type=\"{source_type}\" label=\"{i['label']}\">{safe}</evidence>")
    prompt = (template.replace("{model_name}", model_name).replace("{category}", category)
              .replace("{evidence_block}", "\n".join(block)))
    try:
        resp = llm.generate(prompt, max_new_tokens=350)
    except LLMUnavailable:
        return base
    text, used, removed = validate_citations(resp.text.strip(), shown)
    if not used or not text:
        return base  # an uncited summary is not grounded: keep the extractive one
    return base.model_copy(update={"text": text, "evidence_ids": used, "method": f"llm:{llm.name}",
                                   "removed_citations": removed})
