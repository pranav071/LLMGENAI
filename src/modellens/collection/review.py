"""Human review of automatically extracted claims (accept / edit / reject) via CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from modellens.config import get_paths
from modellens.preprocessing.claim_extraction import validate_claim_text
from modellens.schemas import Claim
from modellens.utils.io import read_models, write_models

COLS = ["claim_id", "model_id", "category", "claim_type", "claim_text", "original_excerpt", "benchmark",
        "comparison_target", "source_url", "decision", "edited_claim_text", "edited_category", "reviewer", "note"]


REVIEW_COLS = COLS[9:]


def export_claim_review(claims: list[Claim], path: Path) -> Path:
    """Write the review sheet. Decisions already entered in an existing sheet (any sheet in the same folder
    named claims_review*.csv) are carried over by claim_id, so re-running extraction never erases review work."""
    prior: dict[str, dict] = {}
    for f in sorted(path.parent.glob("claims_review*.csv")):
        try:
            old = pd.read_csv(f, dtype=str, keep_default_na=False)
        except (OSError, ValueError):
            continue
        for _, r in old.iterrows():
            if any(str(r.get(c, "")).strip() for c in REVIEW_COLS):
                prior[r["claim_id"]] = {c: r.get(c, "") for c in REVIEW_COLS}
    rows = [{**{k: getattr(c, k) for k in COLS[:9]},
             **prior.get(c.claim_id, {c2: "" for c2 in REVIEW_COLS})} for c in claims]
    pd.DataFrame(rows, columns=COLS).to_csv(path, index=False)
    return path


def import_claim_review(cfg: dict) -> dict:
    paths = get_paths(cfg)
    extracted = {c.claim_id: c for c in read_models(paths.data_dir / "claims_extracted.jsonl", Claim)}
    sheet = paths.data_dir / "claims_review.csv"
    if not sheet.exists():
        raise FileNotFoundError(f"{sheet} not found; run extract-claims first")
    frames = [pd.read_csv(sheet, dtype=str, keep_default_na=False)]
    backlog = paths.data_dir / "claims_review_backlog.csv"
    if backlog.exists():  # reviewers may accept extra claims from the backlog sheet
        b = pd.read_csv(backlog, dtype=str, keep_default_na=False)
        frames.append(b[b["decision"].str.strip() != ""])
    df = pd.concat(frames, ignore_index=True).drop_duplicates("claim_id", keep="first")
    out, counts, problems = [], {"accepted": 0, "edited": 0, "rejected": 0, "pending": 0}, []
    for _, r in df.iterrows():
        c = extracted.get(r["claim_id"])
        if c is None:
            continue
        d = r["decision"].strip().lower()
        if d in ("accept", "accepted", "a"):
            c = c.model_copy(update={"verification_status": "accepted"})
        elif d in ("edit", "edited", "e"):
            text = r["edited_claim_text"].strip() or c.claim_text
            reason = validate_claim_text(text)
            if reason:
                problems.append(f"{c.claim_id}: edited text rejected by validator ({reason})")
            upd = {"verification_status": "edited", "claim_text": text}
            if r["edited_category"].strip():
                upd["category"] = r["edited_category"].strip()
            c = Claim.model_validate({**c.model_dump(), **upd})
        elif d in ("reject", "rejected", "r"):
            c = c.model_copy(update={"verification_status": "rejected"})
        counts[c.verification_status] += 1
        out.append(c)
    write_models(paths.claims, out)
    return {"written": str(paths.claims), **counts, "problems": problems}
