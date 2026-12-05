"""Offline pipeline steps (Pipeline A) shared by the CLI, scripts and notebooks."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from modellens.annotation.adjudication import (
    build_gold,
    disagreements,
    export_adjudication_sheet,
    load_adjudications,
    progress,
)
from modellens.annotation.agreement import agreement_report
from modellens.annotation.io import export_sheet, import_sheet
from modellens.annotation.sampling import assign, stratified_sample
from modellens.config import get_paths
from modellens.preprocessing.evidence_builder import build_evidence
from modellens.preprocessing.pairs import build_pairs
from modellens.preprocessing.splitting import check_leakage, split_pairs
from modellens.schemas import Annotation, Claim, ClaimEvidencePair, ModelRecord, SourceDocument
from modellens.storage import DataStore
from modellens.utils.io import read_json, read_models, to_parquet, write_json, write_jsonl, write_models
from modellens.utils.logging import get_logger
from modellens.utils.text import word_count

log = get_logger(__name__)


# ----------------------------------------------------------------------------- demo fixture
def build_demo_fixture(cfg: dict) -> dict:
    from modellens import demo_fixture as fx

    if cfg["data_mode"] != "demo":
        raise RuntimeError("build_demo_fixture writes to data/demo only; run with DEMO_MODE=true")
    paths = get_paths(cfg).ensure()
    n = {
        "catalog": write_models(paths.catalog, fx.catalog()),
        "sources": write_models(paths.sources, fx.sources()),
        "claims": write_models(paths.claims, fx.claims()),
        "scenarios": write_models(paths.scenarios, fx.scenarios()),
        "scenario_gold": write_models(paths.scenario_gold, fx.scenario_gold()),
    }
    (paths.data_dir / "README.md").write_text(
        "# Demo fixture\n\n" + fx.BANNER + "\n\nRegenerate with `python -m modellens.cli demo --rebuild`.\n")
    return n


# ----------------------------------------------------------------------------- dataset
def pending_shortlist_claims(paths) -> list[Claim]:
    """Shortlisted, NOT yet human-reviewed claims (claims_review.csv ids, read from claims_extracted.jsonl)."""
    import pandas as pd

    sheet, extracted = paths.data_dir / "claims_review.csv", paths.data_dir / "claims_extracted.jsonl"
    if not sheet.exists() or not extracted.exists():
        return []
    ids = set(pd.read_csv(sheet, dtype=str)["claim_id"])
    return [c for c in read_models(extracted, Claim) if c.claim_id in ids]


def prepare_dataset(cfg: dict, per_source_k: int = 4, methods: tuple[str, ...] = ("bm25", "dense", "hybrid"),
                    include_pending: bool = False) -> dict:
    """sources + catalog + claims -> evidence passages -> pooled candidate pairs (+ stats).

    ``include_pending`` (research mode only): when no reviewed claims exist yet, use the shortlisted
    UNREVIEWED candidates (status ``pending``) so the evidence/pair/annotation pipeline can be prepared in
    parallel with claim review. The manifest records ``claims_reviewed: false``; after
    `import-claim-review`, re-run prepare-dataset (pairs of rejected claims disappear)."""
    paths = get_paths(cfg).ensure()
    models = read_models(paths.catalog, ModelRecord)
    sources = read_models(paths.sources, SourceDocument)
    claims = [c for c in read_models(paths.claims, Claim) if c.verification_status in ("accepted", "edited")] \
        if paths.claims.exists() else []
    reviewed = bool(claims)
    if not models or not sources:
        raise FileNotFoundError(f"catalog/sources missing in {paths.data_dir}. Run `collect` (research) or `demo` first.")
    if not claims and include_pending:
        claims = pending_shortlist_claims(paths)
        if claims:
            write_models(paths.claims, claims)  # replaced by import-claim-review
    if not claims:
        raise FileNotFoundError("no accepted claims. Run `extract-claims` and review them (verification_status=accepted), "
                                "or pass --include-pending to prepare pairs from the unreviewed shortlist.")
    cutoff = cfg.get("research_cutoff_date") if cfg["data_mode"] == "research" else None
    evidence, report = build_evidence(sources, models, cfg, cutoff=cutoff)
    write_models(paths.evidence, evidence)
    from modellens.retrieval.factory import build_retriever

    retrievers = []
    for m in methods:
        r = build_retriever(cfg, evidence, m)
        if r.name not in [x.name for x in retrievers]:
            retrievers.append(r)
    pairs = build_pairs(claims, evidence, models, retrievers, per_source_k=per_source_k)
    write_models(paths.pairs, pairs)
    to_parquet(pairs, paths.data_dir / "pairs.parquet")
    to_parquet(evidence, paths.data_dir / "evidence.parquet")
    stats = dataset_statistics(cfg)
    stats["preprocessing_report"] = report["counts"]
    write_json(paths.data_dir / "dataset_statistics.json", stats)
    write_json(paths.manifests / f"dataset_{cfg['data_mode']}.json", {
        "data_mode": cfg["data_mode"], "n_sources": len(sources), "n_evidence": len(evidence), "n_claims": len(claims),
        "n_pairs": len(pairs), "pair_method": pairs[0].candidate_method if pairs else None,
        "claims_reviewed": reviewed, "claim_statuses": dict(Counter(c.verification_status for c in claims)),
        "dropped": report["dropped"], "research_cutoff_date": cutoff})
    return {"evidence": len(evidence), "pairs": len(pairs), "claims": len(claims), "claims_reviewed": reviewed,
            **report["counts"]}


def dataset_statistics(cfg: dict) -> dict:
    store = DataStore(cfg)
    s = store.statistics()
    ev = store.evidence
    s["evidence_length_words"] = _describe([word_count(e.evidence_text) for e in ev])
    s["claim_length_words"] = _describe([word_count(c.claim_text) for c in store.claims])
    s["duplicate_rate"] = round(sum(1 for e in ev if e.duplicate_of) / len(ev), 4) if ev else None
    covered = {p.claim_id for p in store.pairs}
    s["claims_with_any_evidence"] = len(covered)
    s["claims_with_expert_evidence"] = len({p.claim_id for p in store.pairs if p.source_type == "expert"})
    s["claims_with_public_evidence"] = len({p.claim_id for p in store.pairs if p.source_type == "public"})
    s["evidence_coverage_by_model"] = dict(Counter(m for e in ev for m in e.model_ids))
    s["independence"] = dict(Counter(e.independence for e in ev))
    gold = store.adjudicated_pairs()
    s["gold_label_distribution"] = dict(Counter(p.alignment_label for p in gold))
    s["gold_split_distribution"] = dict(Counter(p.split for p in gold))
    s["provenance"] = dict(Counter(e.data_provenance for e in ev))
    return s


def _describe(xs: list[int]) -> dict:
    if not xs:
        return {}
    xs = sorted(xs)
    return {"n": len(xs), "min": xs[0], "median": xs[len(xs) // 2], "mean": round(sum(xs) / len(xs), 1), "max": xs[-1]}


# ----------------------------------------------------------------------------- annotation
def annotation_dir(cfg: dict) -> Path:
    return get_paths(cfg).annotations_dir


def export_annotations(cfg: dict, n: int | None = None, force: bool = False) -> dict:
    store = DataStore(cfg)
    d0 = annotation_dir(cfg)
    started = any((d0 / "completed_csv").glob("*.csv")) or any((d0 / "completed").glob("*.jsonl"))
    if started and (d0 / "assignments.json").exists() and not force:
        raise FileExistsError("annotation has already started (completed sheets exist); refusing to replace the "
                              "assignments. Use --force only if the team agreed to restart the sample.")
    ev = cfg["evaluation"]["annotation"]
    n = n or ev["target_pairs"]
    sample = stratified_sample(store.pairs, n, ev["stratify_by"], cfg["seed"])
    assignments = assign([p.pair_id for p in sample], ev["annotators"], ev["annotators_per_item"], cfg["seed"])
    d = annotation_dir(cfg)
    pidx = {p.pair_id: p for p in store.pairs}
    for ann, ids in assignments.items():
        export_sheet([pidx[i] for i in ids], d / "assignments" / f"{ann}.csv")
    write_json(d / "assignments.json", {"seed": cfg["seed"], "n_pairs": len(sample), "assignments": assignments})
    return {"n_pairs": len(sample), "per_annotator": {a: len(v) for a, v in assignments.items()},
            "dir": str(d / "assignments")}


def import_annotations(cfg: dict) -> dict:
    """Read completed sheets from <annotations>/completed_csv/<ANNOTATOR>.csv, validate, store JSONL,
    compute agreement, write the adjudication sheet, build gold and the leakage-safe split."""
    d = annotation_dir(cfg)
    errors = []
    for f in sorted((d / "completed_csv").glob("*.csv")):
        anns, errs = import_sheet(f, f.stem)
        errors += errs
        write_jsonl(d / "completed" / f"{f.stem}.jsonl", anns)
    return finalize_annotations(cfg, errors)


def finalize_annotations(cfg: dict, errors: list[str] | None = None) -> dict:
    store = DataStore(cfg)
    d = annotation_dir(cfg)
    anns = store.annotations()
    if not anns:
        raise FileNotFoundError(f"no completed annotations in {d / 'completed'}")
    rep = agreement_report(anns)
    write_json(d / "agreement.json", rep)
    pidx = {p.pair_id: p for p in store.pairs}
    n_dis = export_adjudication_sheet(anns, pidx, d / "adjudication_todo.csv")
    adjudicated = load_adjudications(d / "adjudication.csv")
    gold, info = build_gold(store.pairs, anns, adjudicated)
    s = cfg["evaluation"]["splits"]
    gold, manifest = split_pairs(gold, store.claim_index, store.evidence_index, s["dev_fraction"], cfg["seed"],
                                 s["near_duplicate_claim_jaccard"], s.get("model_heldout"), s.get("train_fraction") or 0.0,
                                 s.get("evidence_policy", "drop_from_dev"))
    leaks = check_leakage(gold, store.evidence_index)
    manifest["leakage_problems"] = leaks
    write_models(d / "gold_pairs.jsonl", gold)
    write_json(d / "split_manifest.json", manifest)
    write_json(get_paths(cfg).manifests / f"split_{cfg['data_mode']}.json", manifest)
    assignments = read_json(d / "assignments.json", {}).get("assignments", {})
    return {"annotations": len(anns), "agreement": {k: v for k, v in rep.items() if k != "annotators"},
            "disagreements": n_dis, "gold": info["n_gold"], "pending_adjudication": info["n_pending_adjudication"],
            "split_counts": manifest["pair_counts"], "leakage_problems": leaks, "errors": errors or [],
            "progress": progress(assignments, anns) if assignments else {}}


def simulate_demo_annotations(cfg: dict, n: int | None = None) -> dict:
    """Demo only: synthetic double annotations + adjudication of disagreements using fixture truth."""
    from modellens.annotation.synthetic import simulate
    from modellens.demo_fixture import FIXTURE_TRUTH

    store = DataStore(cfg)
    exp = export_annotations(cfg, n or len(store.pairs), force=True)  # demo only: regenerated every rebuild
    d = annotation_dir(cfg)
    assignments = read_json(d / "assignments.json")["assignments"]
    anns = simulate(store.pairs, store.evidence_index, assignments, cfg["data_mode"], cfg["seed"])
    by_ann: dict[str, list[Annotation]] = {}
    for a in anns:
        by_ann.setdefault(a.annotator_id, []).append(a)
    for a, items in by_ann.items():
        write_jsonl(d / "completed" / f"{a}.jsonl", items)
    # synthetic "adjudicator" resolves disagreements with the fixture's intended label
    import pandas as pd

    rows = []
    for pid in disagreements(anns):
        p = next(x for x in store.pairs if x.pair_id == pid)
        src = store.evidence_index[p.evidence_id].source_id
        rel, label, score, mixed, _, _ = FIXTURE_TRUTH.get((p.claim_id, src), (0, "insufficient", None, False, False, False))
        rows.append({"pair_id": pid, "final_relevance": rel, "final_label": label,
                     "final_score": "" if score is None else score, "final_mixed": mixed, "adjudicator": "SYNTHETIC",
                     "adjudication_note": "synthetic fixture adjudication"})
    pd.DataFrame(rows, columns=["pair_id", "final_relevance", "final_label", "final_score", "final_mixed",
                                "adjudicator", "adjudication_note"]).to_csv(d / "adjudication.csv", index=False)
    out = finalize_annotations(cfg)
    out["exported"] = exp
    return out


# ----------------------------------------------------------------------------- indexes / alignment
def build_indexes(cfg: dict) -> dict:
    from modellens.retrieval.factory import build_retriever

    store = DataStore(cfg)
    if not store.evidence:
        raise FileNotFoundError("no evidence; run prepare-dataset first")
    out = {}
    for m in ("bm25", "dense", "hybrid"):
        r = build_retriever(cfg, store.evidence, m)
        out[m] = r.name
    return {"n_evidence": len(store.evidence), "built": out, "dir": str(get_paths(cfg).indexes)}


def run_alignment_and_aggregate(cfg: dict, methods: list[str] | None = None) -> dict:
    from modellens.aggregation.three_way import aggregate_all, load_prediction_map
    from modellens.alignment.runner import run_alignment

    store = DataStore(cfg)
    if not store.pairs:
        raise FileNotFoundError("no candidate pairs; run prepare-dataset first")
    methods = methods or cfg["alignment"]["methods"]
    res = run_alignment(cfg, store, methods)
    store = DataStore(cfg)  # reload predictions
    preds, used = load_prediction_map(store, cfg["aggregation"]["method"], cfg["aggregation"].get("fallback_methods"),
                                      cfg["aggregation"])
    agg = aggregate_all(store.claims, store.pairs, preds, store.evidence_index, cfg["aggregation"]) if preds else []
    write_jsonl(store.paths.predictions / "aggregated_alignment.jsonl", agg)
    write_json(store.paths.predictions / "aggregation_meta.json", {"method": used, "options": cfg["aggregation"]})
    return {"methods_run": {m: len(p) for m, p in res.items()}, "aggregation_method": used, "aggregated_rows": len(agg)}


def run_demo_pipeline(cfg: dict, methods: list[str] | None = None) -> dict:
    """Complete offline pipeline on the synthetic fixture (used by `modellens demo`)."""
    out = {"fixture": build_demo_fixture(cfg)}
    out["dataset"] = prepare_dataset(cfg)
    out["annotations"] = simulate_demo_annotations(cfg)
    out["alignment"] = run_alignment_and_aggregate(cfg, methods)
    log.info("demo pipeline complete: %s", json.dumps(out["dataset"]))
    return out


def save_pairs(path: Path, pairs: list[ClaimEvidencePair]) -> None:
    write_models(path, pairs)
