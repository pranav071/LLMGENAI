"""Citation validation and untrusted-evidence handling (Module O).

* Evidence is cited with internal ids like [E101-0]; each id must be one of the passages that was
  actually shown to the synthesiser. Unknown ids are removed and reported.
* Raw URLs in generated text that do not belong to an allowed passage are removed.
* Evidence text is untrusted: passages that look like prompt injections are withheld from the
  LLM prompt, and all passages are wrapped/escaped so they cannot close the evidence block.
"""

from __future__ import annotations

import re

from modellens.preprocessing.filters import looks_like_prompt_injection

CITE = re.compile(r"\[(E[A-Za-z0-9_\-]+)\]")
URL = re.compile(r"https?://[^\s)\]>\"']+")


def sanitize_evidence(text: str, max_chars: int = 800) -> tuple[str, bool]:
    """Return (safe text, was_injection). Angle brackets are neutralised."""
    injected = looks_like_prompt_injection(text)
    if injected:
        return "[passage withheld from the model: it contains instruction-like text]", True
    safe = text.replace("<", "‹").replace(">", "›")
    return safe[:max_chars], False


def validate_citations(text: str, allowed: dict[str, str | None]) -> tuple[str, list[str], list[str]]:
    """Return (cleaned text, valid ids used, removed ids). ``allowed`` maps evidence_id -> url."""
    used, removed = [], []

    def _sub(m: re.Match) -> str:
        eid = m.group(1)
        if eid in allowed:
            if eid not in used:
                used.append(eid)
            return m.group(0)
        removed.append(eid)
        return ""

    cleaned = CITE.sub(_sub, text)
    allowed_urls = {u for u in allowed.values() if u}
    for u in URL.findall(cleaned):
        if u.rstrip(".,;") not in allowed_urls:
            removed.append(u)
            cleaned = cleaned.replace(u, "[link removed]")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned, used, removed
