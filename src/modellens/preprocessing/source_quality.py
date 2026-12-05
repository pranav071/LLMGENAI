"""Interpretable source-quality features (Module 28).

Credibility is computed WITHOUT reference to whether the evidence agrees with the provider:
a highly credible source can contradict a claim and a weak one can agree with it.
The weights are a configurable, unvalidated initial design; ablate them with
``evaluate --experiment recommendation`` (no_source_quality ablation).
"""

from __future__ import annotations

import re

from modellens.schemas import Evidence, SourceQualityFeatures

DEFAULT_WEIGHTS = {
    "independent": 0.25,
    "methodology_described": 0.15,
    "reproducible": 0.15,
    "correct_model_version": 0.15,
    "conditions_specified": 0.10,
    "measurable_observations": 0.15,
    "not_duplicated": 0.05,
}
BASE_BY_SOURCE_TYPE = {"expert": 0.15, "public": 0.0, "provider_official": 0.0}

_METHOD = re.compile(
    r"(?i)(we (evaluate|measured|ran|test|benchmark|re-ran|replicat)|our (harness|benchmark|study|evaluation|"
    r"replication|re-run)|\b\d[\d,]* (tasks|cases|requests|episodes|prompts|problems|issues|tickets|questions)\b|"
    r"pass@\d|blinded|methodology|protocol)"
)
_REPRO = re.compile(r"(?i)(harness|logs are public|code (is )?(available|released)|open[- ]source|github\.com|"
                    r"official prompts|same (harness|scaffold|settings)|identical)")
_CONDITIONS = re.compile(
    r"(?i)(temperature|greedy|pass@|\d+-bit|quantiz|gpu|\bgb\b|region|scaffold|few-shot|zero-shot|single attempt|"
    r"input tokens|output tokens|context of|\d+k tokens|prompt)"
)
_MEASURE = re.compile(r"(\d+(\.\d+)?\s?(%|percent|ms|s\b|tok|tokens|points|x\b))|(\d+(\.\d+)? ?(of|out of) \d+)")


def extract_features(ev: Evidence, claim_model_id: str | None = None) -> SourceQualityFeatures:
    text = ev.evidence_text
    independent = {"independent": True, "provider": False, "provider_funded": False}.get(ev.independence)
    method = bool(_METHOD.search(text))
    return SourceQualityFeatures(
        independent=independent,
        methodology_described=method,
        reproducible=bool(_REPRO.search(text)) and method,
        correct_model_version=(claim_model_id in ev.model_ids) if claim_model_id else (len(ev.model_ids) > 0),
        conditions_specified=bool(_CONDITIONS.search(text)),
        measurable_observations=bool(_MEASURE.search(text)),
        duplicated_elsewhere=ev.duplicate_of is not None,
    )


def quality_score(f: SourceQualityFeatures, source_type: str, weights: dict[str, float] | None = None) -> float:
    """Weighted sum in [0, 1]. Unknown (None) features contribute half their weight."""
    w = weights or DEFAULT_WEIGHTS
    vals = {
        "independent": f.independent,
        "methodology_described": f.methodology_described,
        "reproducible": f.reproducible,
        "correct_model_version": f.correct_model_version,
        "conditions_specified": f.conditions_specified,
        "measurable_observations": f.measurable_observations,
        "not_duplicated": None if f.duplicated_elsewhere is None else not f.duplicated_elsewhere,
    }
    total = sum(w.values())
    s = sum(w[k] * (0.5 if v is None else float(v)) for k, v in vals.items() if k in w)
    base = BASE_BY_SOURCE_TYPE.get(source_type, 0.0)
    return round(min(1.0, base + (1 - base) * s / total), 4)
