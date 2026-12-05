"""Annotation CSV export / import. Exported sheets NEVER contain model predictions."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from modellens.schemas import Annotation, ClaimEvidencePair

SHEET_COLUMNS = [
    "pair_id", "claim_id", "model_id", "category", "source_type", "claim_text", "evidence_text", "source_url",
    # annotator fills these:
    "relevance", "alignment_label", "alignment_score", "mixed_evidence", "confidence", "source_quality",
    "qualification_mismatch", "version_mismatch", "rationale",
]
ANNOTATION_FIELDS = SHEET_COLUMNS[8:]
FORBIDDEN_COLUMNS = {"predicted_label", "prediction", "probabilities", "alignment_prediction"}


def export_sheet(pairs: list[ClaimEvidencePair], path: Path) -> Path:
    rows = []
    for p in pairs:
        rows.append({"pair_id": p.pair_id, "claim_id": p.claim_id, "model_id": p.model_id, "category": p.category,
                     "source_type": p.source_type, "claim_text": p.claim_text, "evidence_text": p.evidence_text,
                     "source_url": p.source_url, **{f: "" for f in ANNOTATION_FIELDS}})
    df = pd.DataFrame(rows, columns=SHEET_COLUMNS)
    assert not (set(df.columns) & FORBIDDEN_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in {"1", "true", "yes", "y", "x"}


def _num(v):
    if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == "":
        return None
    return float(v)


def import_sheet(path: Path, annotator_id: str) -> tuple[list[Annotation], list[str]]:
    """Return (valid annotations, error messages). Blank rows (not yet annotated) are skipped."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(SHEET_COLUMNS) - set(df.columns)
    if missing:
        return [], [f"{path.name}: missing columns {sorted(missing)}"]
    out, errors = [], []
    for i, r in df.iterrows():
        if str(r["relevance"]).strip() == "":
            continue
        try:
            label = r["alignment_label"].strip().lower() or None
            score = _num(r["alignment_score"])
            rel = int(float(r["relevance"]))
            if rel == 0 and label is None:
                label = "insufficient"
            out.append(Annotation(
                pair_id=r["pair_id"], annotator_id=annotator_id, relevance=rel, alignment_label=label,
                alignment_score=score, mixed_evidence=_bool(r["mixed_evidence"]),
                confidence=int(_num(r["confidence"])) if _num(r["confidence"]) is not None else None,
                source_quality=int(_num(r["source_quality"])) if _num(r["source_quality"]) is not None else None,
                qualification_mismatch=_bool(r["qualification_mismatch"]), version_mismatch=_bool(r["version_mismatch"]),
                rationale=r["rationale"] or None, annotated_at=datetime.now(timezone.utc)))
        except (ValidationError, ValueError) as e:
            errors.append(f"{path.name} row {i + 2} ({r['pair_id']}): {str(e).splitlines()[0]}")
    return out, errors
