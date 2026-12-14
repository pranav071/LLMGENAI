"""Grounding checks for generated explanations.

* Citations: only ids present in the evidence pack (``[AA:...]``, ``[HF:...]``, ``[CAT:...]``,
  ``[SCORE:...]``, ``[EV:...]``) are kept; anything else is removed and reported.
* Numbers: every number in the generated text must match a number in the evidence pack (within
  rounding, or as a percentage of a 0-1 value). Numbers inside model names (``GPT-6.2``) and small
  ordinals (1-10, e.g. "top 3") are exempt. Any unsupported number rejects the explanation, and the
  deterministic template is shown instead: Gemini can never introduce a benchmark score or price.
"""

from __future__ import annotations

import json
import re
from typing import Any

# one bracket may hold several ids: "[CAT:a, AA:b]"
CITE_RE = re.compile(r"\[((?:AA|HF|CAT|SCORE|EV):[^\]]+)\]")
_ID_RE = re.compile(r"^(?:AA|HF|CAT|SCORE|EV):\S+$")
NUM_RE = re.compile(r"(?<![\w.])\$?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:\s?(%|k|K|M)\b)?")


def _numbers_in(obj: Any) -> list[float]:
    out: list[float] = []
    if isinstance(obj, bool) or obj is None:
        return out
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, str):
        return [float(m.group(1).replace(",", "")) for m in NUM_RE.finditer(obj)]
    if isinstance(obj, dict):
        for v in obj.values():
            out += _numbers_in(v)
        return out
    if isinstance(obj, (list, tuple)):
        for v in obj:
            out += _numbers_in(v)
    return out


def allowed_numbers(pack: Any) -> set[float]:
    return set(_numbers_in(pack))


def _supported(x: float, allowed: set[float]) -> bool:
    if x.is_integer() and 0 <= x <= 10:
        return True
    for v in allowed:
        for cand in (v, v * 100, v / 1e6, v / 1e3):
            tol = max(abs(cand) * 0.011, 0.006)  # rounding to 2 significant decimals / 1 %
            if abs(x - cand) <= tol:
                return True
    return False


def strip_names(text: str, names: list[str]) -> str:
    for n in sorted(set(names), key=len, reverse=True):
        if n:
            text = re.sub(re.escape(n), " ", text, flags=re.IGNORECASE)
    return text


def check_numbers(text: str, pack: Any, names: list[str]) -> list[str]:
    """Numbers in ``text`` that are not supported by ``pack`` (empty list = grounded)."""
    allowed = allowed_numbers(pack)
    body = CITE_RE.sub(" ", strip_names(text, names))
    bad = []
    for m in NUM_RE.finditer(body):
        raw = m.group(1)
        x = float(raw.replace(",", ""))
        unit = m.group(2)
        if unit in ("k", "K"):
            x *= 1e3
        elif unit == "M":
            x *= 1e6
        if not _supported(x, allowed):
            bad.append(m.group(0).strip())
    return bad


def filter_citations(text: str, valid: set[str]) -> tuple[str, list[str], list[str]]:
    """(text without invalid citation tokens, used valid ids, removed ids)."""
    used, removed = [], []

    def sub(m: re.Match) -> str:
        kept = []
        for cid in (p.strip() for p in m.group(1).split(",")):
            if cid in valid and _ID_RE.match(cid):
                kept.append(f"[{cid}]")
                if cid not in used:
                    used.append(cid)
            elif cid:
                removed.append(cid)
        return "".join(kept)

    return CITE_RE.sub(sub, text), used, removed


def pack_json(pack: Any) -> str:
    return json.dumps(pack, indent=1, default=str, ensure_ascii=False)
