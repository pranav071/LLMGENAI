"""Source documents -> cleaned, filtered, chunked, de-duplicated evidence passages."""

from __future__ import annotations

from collections import Counter

from modellens.preprocessing.categories import tag_category
from modellens.preprocessing.chunking import chunk_text
from modellens.preprocessing.cleaning import clean_text
from modellens.preprocessing.dedup import find_duplicates
from modellens.preprocessing.filters import public_filter_reason
from modellens.preprocessing.model_mentions import ModelMatcher
from modellens.preprocessing.source_quality import extract_features, quality_score
from modellens.schemas import Evidence, ModelRecord, SourceDocument
from modellens.utils.text import content_hash


def build_evidence(sources: list[SourceDocument], models: list[ModelRecord], cfg: dict,
                   cutoff: str | None = None) -> tuple[list[Evidence], dict]:
    """Returns (evidence, report). Provider-official documents are NOT evidence (they are claim sources)."""
    pp = cfg["preprocessing"]
    matcher = ModelMatcher(models)
    report: Counter = Counter()
    dropped: list[dict] = []
    seen: set[str] = set()
    candidates: list[Evidence] = []
    for src in sources:
        if src.source_type == "provider_official":
            continue
        report[f"sources_{src.source_type}"] += 1
        if cutoff and src.publication_date and str(src.publication_date) > cutoff:
            report["dropped_after_cutoff"] += 1
            continue
        text = clean_text(src.text, strip_personal=src.source_type == "public")
        chunks = [text] if len(text.split()) <= pp["chunk_max_words"] else chunk_text(
            text, pp["chunk_max_words"], pp["chunk_overlap_words"])
        for ci, chunk in enumerate(chunks):
            mids = matcher.find(chunk) or (matcher.find(src.title or "") if src.title else [])
            if not mids and (src.extra or {}).get("attribution") and src.model_mentions:
                mids = list(src.model_mentions)  # e.g. a discussion posted on the model's own HF repository
            h = content_hash(chunk)
            if src.source_type == "expert" and not mids and pp.get("require_model_mention_expert", True):
                # keyword search (esp. Crossref) returns many papers that never name a catalog model
                report["dropped_expert_no_model_mention"] += 1
                dropped.append({"source_id": src.source_id, "chunk": ci, "reason": "expert_no_model_mention"})
                continue
            if src.source_type == "public":
                reason = public_filter_reason(chunk, mids, pp["min_public_words"])
                if reason:
                    report[f"dropped_{reason}"] += 1
                    dropped.append({"source_id": src.source_id, "chunk": ci, "reason": reason})
                    continue
            if h in seen and src.source_type == "expert":
                report["dropped_exact_duplicate"] += 1
                continue
            seen.add(h)
            candidates.append(Evidence(
                evidence_id=f"E{src.source_id[1:] if src.source_id.startswith('S') else src.source_id}-{ci}",
                source_id=src.source_id, source_type=src.source_type, evidence_text=chunk, model_ids=mids,
                category=tag_category(chunk), source_url=src.url, title=src.title,
                publication_date=src.publication_date, author_or_org=src.author_or_org,
                independence=src.independence, retrieved_at=src.retrieved_at, content_hash=h, chunk_index=ci,
                data_provenance=src.data_provenance,
            ))
    # near-duplicates are KEPT but linked (so they can be down-weighted, not double counted)
    canon = find_duplicates([(e.evidence_id, e.evidence_text) for e in candidates],
                            threshold=pp["near_duplicate_jaccard"], shingle_size=pp["shingle_size"])
    for e in candidates:
        if canon[e.evidence_id] != e.evidence_id:
            e.duplicate_of = canon[e.evidence_id]
            report["near_or_exact_duplicates_linked"] += 1
        e.quality = extract_features(e)
        e.quality_score = quality_score(e.quality, e.source_type)
    report["evidence_passages"] = len(candidates)
    return candidates, {"counts": dict(report), "dropped": dropped}
