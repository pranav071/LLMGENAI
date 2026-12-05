"""Implementation-strategy suggestions: transparent rules over requirements + evidence signals."""

from __future__ import annotations

from modellens.schemas import CandidateScore, UserRequirements


def suggest_strategies(req: UserRequirements, top: CandidateScore | None) -> list[str]:
    s: list[str] = []
    t = req.task_type
    tasks = {t, *req.secondary_tasks}
    if req.privacy_requirement == "strict_offline" or req.local_deployment_required:
        s.append("Local deployment: serve the open-weight model on your own hardware (quantise to fit memory; "
                 "validate quality after quantisation).")
    if tasks & {"coding", "debugging"}:
        s.append("Tool calling + test loop: let the model run tests/linters and iterate, rather than one-shot generation.")
        s.append("Structured output for edits (unified diffs or JSON patches) so changes can be validated automatically.")
    if tasks & {"research", "document_analysis", "rag"}:
        s.append("RAG: retrieve relevant passages and require citations to retrieved chunks instead of relying on "
                 "the model's memory.")
        s.append("Human-in-the-loop citation checking before results are reused.")
    if tasks & {"agent_development", "tool_calling"}:
        s.append("Agent workflow with explicit tool schemas, step limits, and re-stating key constraints at each step.")
        s.append("Structured outputs (JSON schema) for every tool call; validate before execution.")
    if t == "customer_support" or req.workload_hint == "heavy" or (req.requests_per_day or 0) >= 1000:
        s.append("Zero-/few-shot prompting with a small, fast model; route low-confidence cases to a larger model "
                 "or a human (cascade).")
        s.append("Batch non-urgent requests and cache repeated prompts to control cost.")
    if t == "information_extraction":
        s.append("Few-shot prompting with structured output (JSON schema) and validation.")
    if req.accuracy_priority == "high" and (tasks & {"agent_development", "research"}):
        s.append("Human review for high-stakes outputs (e.g. security findings, medical/legal claims).")
    if top is not None:
        txt =" ".join((e.claim_text or "") + " " + e.evidence_text for e in top.contradicting_evidence).lower()
        if "context" in txt or "haystack" in txt:
            s.append("Evidence questions very-long-context recall for this model: chunk documents and retrieve instead "
                     "of filling the whole context window.")
        if "citation" in txt:
            s.append("Evidence reports citation errors for this model: verify every citation programmatically.")
        if "quantiz" in txt:
            s.append("Evidence reports quality loss under aggressive quantisation: prefer 8-bit over 3-/4-bit if memory allows.")
    s.append("Fine-tuning only if prompting + retrieval fall short AND you have labelled in-domain data; "
             "it is not needed to start.")
    # de-duplicate, keep order
    seen, out = set(), []
    for x in s:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
