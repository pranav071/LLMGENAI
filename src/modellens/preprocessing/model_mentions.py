"""Version-aware model mention detection.

Longest surface form wins and consumes its span, so "Demo-A Pro Legacy" is not also counted as
"Demo-A Pro", and "GPT-4o mini" is not also counted as "GPT-4o".
"""

from __future__ import annotations

import re

from modellens.schemas import ModelRecord

# Unicode hyphens/dashes and no-break spaces used in provider pages (e.g. "GPT‑4o" with U+2011).
# Each maps to ONE character so match offsets stay aligned with the original text.
_NORMALISE = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2212"} | {"\u00a0": " ", "\u202f": " "})


def normalise(text: str) -> str:
    return (text or "").translate(_NORMALISE).lower()


def _surface_forms(m: ModelRecord) -> set[str]:
    forms = {m.model_name, m.model_id, *m.aliases}
    if m.api_model_id:
        forms.add(m.api_model_id)
    if m.provider == "Anthropic" and m.model_name.startswith("Claude "):
        forms.add(m.model_name[len("Claude "):])  # Anthropic pages often write "Opus 4.5"
    return {f for f in forms if f}


def _variants(name: str) -> set[str]:
    base = name.strip()
    v = {base, base.replace("-", " "), base.replace(" ", "-"), base.replace(" ", "")}
    return {x.lower() for x in v if len(x) >= 3}


class ModelMatcher:
    def __init__(self, models: list[ModelRecord]):
        forms: list[tuple[str, str]] = []
        for m in models:
            for s in _surface_forms(m):
                for v in _variants(s):
                    forms.append((v, m.model_id))
        # longest first so more specific versions win
        forms.sort(key=lambda x: -len(x[0]))
        self._forms = forms
        self._patterns = [
            (re.compile(r"(?<![a-z0-9])" + re.escape(f) + r"(?![a-z0-9]|[.\-][a-z0-9])"), mid) for f, mid in forms
        ]
        self.family = {m.model_id: m.model_family for m in models}
        self.provider = {m.model_id: m.provider for m in models}

    def find(self, text: str) -> list[str]:
        t = normalise(text)
        hits: list[tuple[int, str]] = []
        taken = [False] * len(t)
        for pat, mid in self._patterns:  # longest aliases first, so "X Pro Legacy" is not read as "X Pro"
            for mt in pat.finditer(t):
                s, e = mt.span()
                if any(taken[s:e]):
                    continue
                for i in range(s, e):
                    taken[i] = True
                hits.append((s, mid))
        found: list[str] = []
        for _, mid in sorted(hits):  # report in order of first mention (subject first)
            if mid not in found:
                found.append(mid)
        return found

    def related(self, model_id: str) -> set[str]:
        """Same family (used to include predecessor/sibling evidence as candidates)."""
        fam = self.family.get(model_id)
        return {m for m, f in self.family.items() if f and f == fam} | {model_id}
