"""Disagreement detection, adjudication sheets and gold-label construction.

Rules (also in docs/annotation_guidelines.md):
* Gold label = the shared label when both annotators agree on label AND relevance (+-1 allowed for
  relevance; gold relevance = min). Otherwise the item needs adjudication.
* Gold graded score = mean of annotator scores when the label is shared and both gave a score;
  null for "insufficient".
* Mixed evidence keeps the annotated class (the aspect that most directly addresses the claim)
  and sets ``mixed_evidence=True``; it is never silently merged.
* Original independent annotations are never modified.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd

from modellens.schemas import Annotation, ClaimEvidencePair


def group(annotations: list[Annotation]) -> dict[str, list[Annotation]]:
    g: dict[str, list[Annotation]] = defaultdict(list)
    for a in annotations:
        g[a.pair_id].append(a)
    return g


def disagreements(annotations: list[Annotation]) -> list[str]:
    out = []
    for pid, anns in group(annotations).items():
        if len(anns) < 2:
            continue
        labels = {a.alignment_label for a in anns}
        rels = [a.relevance for a in anns]
        if len(labels) > 1 or max(rels) - min(rels) > 1:
            out.append(pid)
    return sorted(out)


def export_adjudication_sheet(annotations: list[Annotation], pairs: dict[str, ClaimEvidencePair], path: Path) -> int:
    rows = []
    g = group(annotations)
    for pid in disagreements(annotations):
        p = pairs.get(pid)
        row = {"pair_id": pid, "claim_text": p.claim_text if p else "", "evidence_text": p.evidence_text if p else ""}
        for i, a in enumerate(sorted(g[pid], key=lambda a: a.annotator_id), 1):
            row.update({f"a{i}_id": a.annotator_id, f"a{i}_relevance": a.relevance, f"a{i}_label": a.alignment_label,
                        f"a{i}_score": a.alignment_score, f"a{i}_rationale": a.rationale})
        row.update({"final_relevance": "", "final_label": "", "final_score": "", "final_mixed": "", "adjudicator": "",
                    "adjudication_note": ""})
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return len(rows)


def load_adjudications(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = {}
    for _, r in df.iterrows():
        if r.get("final_label", "").strip() or r.get("final_relevance", "").strip():
            label = r["final_label"].strip().lower() or "insufficient"
            out[r["pair_id"]] = {
                "relevance": int(float(r["final_relevance"])) if r["final_relevance"].strip() else None,
                "label": label,
                "score": None if label == "insufficient" or not r["final_score"].strip() else float(r["final_score"]),
                "mixed": r.get("final_mixed", "").strip().lower() in {"1", "true", "yes"},
            }
    return out


def build_gold(pairs: list[ClaimEvidencePair], annotations: list[Annotation],
               adjudicated: dict[str, dict]) -> tuple[list[ClaimEvidencePair], dict]:
    g = group(annotations)
    gold, pending = [], []
    for p in pairs:
        anns = g.get(p.pair_id, [])
        if not anns:
            continue
        prov = anns[0].label_provenance
        if p.pair_id in adjudicated:
            a = adjudicated[p.pair_id]
            gold.append(p.model_copy(update={"relevance_label": a["relevance"], "alignment_label": a["label"],
                                             "alignment_score": a["score"], "mixed_evidence": a["mixed"],
                                             "annotation_status": "adjudicated", "label_provenance": prov}))
            continue
        if len(anns) < 2:
            continue  # single annotations are not gold
        labels = {a.alignment_label for a in anns}
        rels = [a.relevance for a in anns]
        if len(labels) == 1 and max(rels) - min(rels) <= 1:
            label = labels.pop()
            scores = [a.alignment_score for a in anns if a.alignment_score is not None]
            score = None if label == "insufficient" or len(scores) < len(anns) else sum(scores) / len(scores)
            gold.append(p.model_copy(update={
                "relevance_label": min(rels), "alignment_label": label, "alignment_score": score,
                "mixed_evidence": any(a.mixed_evidence for a in anns), "annotation_status": "double",
                "label_provenance": prov}))
        else:
            pending.append(p.pair_id)
    return gold, {"n_gold": len(gold), "n_pending_adjudication": len(pending), "pending": pending}


def progress(assignments: dict[str, list[str]], annotations: list[Annotation]) -> dict:
    done: dict[str, set[str]] = defaultdict(set)
    for a in annotations:
        done[a.annotator_id].add(a.pair_id)
    return {ann: {"assigned": len(ids), "completed": len(done[ann] & set(ids)),
                  "pct": round(100 * len(done[ann] & set(ids)) / len(ids), 1) if ids else 0.0}
            for ann, ids in assignments.items()}
