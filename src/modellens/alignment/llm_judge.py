"""Approach 2 — LLM-as-a-Judge with validated JSON, retries, caching and optional repeats.

Confidence is the judge's SELF-REPORTED value unless separately calibrated.
"""

from __future__ import annotations

from collections import Counter

from modellens.alignment.base import AlignmentMethod
from modellens.preprocessing.claim_extraction import fill, prompt_version
from modellens.providers import LLMClient, LLMUnavailable, extract_json
from modellens.schemas import AlignmentPrediction, ClaimEvidencePair
from modellens.utils.logging import get_logger

log = get_logger(__name__)
VALID = {"support", "contradiction", "insufficient"}


def parse_judgement(text: str) -> dict | None:
    d = extract_json(text)
    if not d:
        return None
    label = str(d.get("label", "")).strip().lower()
    if label not in VALID:
        return None
    score = d.get("alignment_score")
    if label == "insufficient":
        score = None
    elif score is not None:
        try:
            score = float(score)
        except (TypeError, ValueError):
            return None
        if not 0 <= score <= 10:
            return None
    conf = d.get("confidence")
    try:
        conf = None if conf is None else max(0.0, min(1.0, float(conf)))
    except (TypeError, ValueError):
        conf = None
    return {"label": label, "alignment_score": score, "confidence": conf,
            "rationale": str(d.get("rationale", ""))[:500],
            "qualification_mismatch": bool(d.get("qualification_mismatch", False)),
            "version_mismatch": bool(d.get("version_mismatch", False))}


class LLMJudgeAligner(AlignmentMethod):
    name = "llm_judge"

    def __init__(self, llm: LLMClient, template: str, model_names: dict[str, str], max_retries: int = 2,
                 repeats: int = 1):
        self.llm = llm
        self.template = template
        self.model_names = model_names
        self.max_retries = max_retries
        self.repeats = max(1, repeats)
        self.version = f"{llm.name}|prompt:{prompt_version(template)}"

    def _judge_once(self, p: ClaimEvidencePair, sample: int) -> dict | None:
        prompt = fill(self.template, claim=p.claim_text, evidence=p.evidence_text, source_type=p.source_type,
                      model_name=self.model_names.get(p.model_id, p.model_id))
        for attempt in range(self.max_retries + 1):
            resp = self.llm.generate(prompt, sample_index=sample * 10 + attempt)
            parsed = parse_judgement(resp.text)
            if parsed:
                return parsed
            log.debug("malformed judge output for %s (attempt %d)", p.pair_id, attempt)
        return None

    def predict(self, pairs: list[ClaimEvidencePair]) -> list[AlignmentPrediction]:
        out = []
        for p in pairs:
            runs = []
            for s in range(self.repeats):
                try:
                    j = self._judge_once(p, s)
                except LLMUnavailable as e:
                    raise LLMUnavailable(f"judge failed on {p.pair_id}: {e}") from e
                if j:
                    runs.append(j)
            if not runs:
                out.append(self._pred(p, label="insufficient", rationale="judge output invalid after retries",
                                      confidence=None))
                continue
            label = Counter(r["label"] for r in runs).most_common(1)[0][0]
            agree = [r for r in runs if r["label"] == label]
            scores = [r["alignment_score"] for r in agree if r["alignment_score"] is not None]
            confs = [r["confidence"] for r in agree if r["confidence"] is not None]
            out.append(self._pred(
                p, label=label, alignment_score=(sum(scores) / len(scores)) if scores and label != "insufficient" else None,
                confidence=(sum(confs) / len(confs)) if confs else None, rationale=agree[0]["rationale"],
                qualification_mismatch=any(r["qualification_mismatch"] for r in agree),
                version_mismatch=any(r["version_mismatch"] for r in agree),
                probabilities={k: sum(r["label"] == k for r in runs) / len(runs) for k in VALID} if self.repeats > 1 else None,
            ))
        return out
