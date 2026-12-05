"""Command-line interface:  python -m modellens.cli <command>  (or the `modellens` entry point)."""

from __future__ import annotations

import argparse
import json
import sys

from modellens.config import credential_status, get_paths, load_config
from modellens.utils.logging import get_logger
from modellens.utils.seed import set_seed

log = get_logger("modellens.cli")
EXAMPLE_QUERY = ("I want to build an AI agent that analyzes cybersecurity vulnerabilities. I have a monthly budget of "
                 "$50. Accuracy is very important, latency is moderately important, and my data is confidential.")


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def cmd_validate_config(cfg, args) -> int:
    paths = get_paths(cfg)
    _print({"status": "ok", "app": cfg["app"]["name"], "data_mode": cfg["data_mode"], "data_dir": str(paths.data_dir),
            "dataset_present": paths.catalog.exists(), "llm_roles": {k: v.get("provider") for k, v in cfg["llm"].items()
                                                                      if isinstance(v, dict) and "provider" in v},
            "paid_api_allowed": cfg["api_limits"]["allow_paid_api"], "credentials_configured": credential_status()})
    return 0


def cmd_demo(cfg, args) -> int:
    from modellens import workflows as wf
    from modellens.recommender import Recommender

    if cfg["data_mode"] != "demo":
        print("demo requires DEMO_MODE=true (synthetic fixture)", file=sys.stderr)
        return 2
    paths = get_paths(cfg)
    if args.rebuild or not paths.pairs.exists() or not (paths.predictions / "aggregated_alignment.jsonl").exists():
        _print(wf.run_demo_pipeline(cfg, args.methods))
    rec = Recommender(cfg).recommend(args.query or EXAMPLE_QUERY)
    print("\n" + "=" * 80 + "\nSYNTHETIC DEMO — fictional models and evidence\n" + "=" * 80)
    print(f"Query: {rec.query}\n")
    print(rec.narrative)
    return 0


def cmd_recommend(cfg, args) -> int:
    from modellens.recommender import Recommender

    rec = Recommender(cfg, system=args.system).recommend(args.query)
    if args.json:
        print(rec.model_dump_json(indent=2))
    else:
        print(rec.narrative)
    return 0


def cmd_collect(cfg, args) -> int:
    from modellens.collection import run_collection

    _print(run_collection(cfg, args.source, limit=args.limit, dry_run=args.dry_run, refresh=args.refresh))
    return 0


def cmd_verify_catalog(cfg, args) -> int:
    from modellens.collection.catalog import verify

    res = verify(cfg)
    _print(res)
    return 0 if res["ok"] else 2


def cmd_extract_claims(cfg, args) -> int:
    from modellens.collection.review import export_claim_review
    from modellens.preprocessing.claim_extraction import extract_claims
    from modellens.providers import get_llm
    from modellens.schemas import ModelRecord, SourceDocument
    from modellens.utils.io import read_models, write_models

    paths = get_paths(cfg)
    models = read_models(paths.catalog, ModelRecord)
    docs = [d for d in read_models(paths.sources, SourceDocument) if d.source_type == "provider_official"]
    if not docs:
        print(f"No provider documents in {paths.sources}. Run `collect --source providers` first.", file=sys.stderr)
        return 2
    from modellens.preprocessing.claim_extraction import shortlist

    llm = get_llm(cfg, "claim_extraction")
    claims = extract_claims(docs, models, cfg, llm)
    out = paths.data_dir / "claims_extracted.jsonl"
    write_models(out, claims)
    short = shortlist(claims, target=args.shortlist, seed_order=[m.model_id for m in models])
    ids = {c.claim_id for c in short}
    sheet = export_claim_review(sorted(short, key=lambda c: (c.model_id, c.claim_id)), paths.data_dir / "claims_review.csv")
    backlog = export_claim_review([c for c in claims if c.claim_id not in ids], paths.data_dir / "claims_review_backlog.csv")
    _print({"extracted_candidates": len(claims), "shortlisted_for_review": len(short),
            "models_covered": len({c.model_id for c in short}), "method": llm.name if llm else "rule_based",
            "file": str(out), "review_sheet": str(sheet), "backlog_sheet": str(backlog),
            "next": "review claims_review.csv (accept/edit/reject; pull more from the backlog sheet if needed), "
                    "then `modellens import-claim-review`"})
    return 0


def cmd_import_claim_review(cfg, args) -> int:
    from modellens.collection.review import import_claim_review

    _print(import_claim_review(cfg))
    return 0


def cmd_prepare(cfg, args) -> int:
    from modellens import workflows as wf

    _print(wf.prepare_dataset(cfg, per_source_k=args.k, include_pending=args.include_pending))
    return 0


def cmd_export_ann(cfg, args) -> int:
    from modellens import workflows as wf

    _print(wf.export_annotations(cfg, args.n, force=args.force))
    return 0


def cmd_import_ann(cfg, args) -> int:
    from modellens import workflows as wf

    _print(wf.import_annotations(cfg))
    return 0


def cmd_build_indexes(cfg, args) -> int:
    from modellens import workflows as wf

    _print(wf.build_indexes(cfg))
    return 0


def cmd_run_alignment(cfg, args) -> int:
    from modellens import workflows as wf

    _print(wf.run_alignment_and_aggregate(cfg, args.methods))
    return 0


def cmd_evaluate(cfg, args) -> int:
    from modellens.evaluation import MissingGoldData

    exps = ["retrieval", "alignment", "recommendation", "ablations"] if args.experiment == "all" else [args.experiment]
    status = 0
    for exp in exps:
        try:
            if exp == "retrieval":
                from modellens.evaluation import retrieval_eval

                res = retrieval_eval.run(cfg, split=args.split)
            elif exp == "alignment":
                from modellens.evaluation import alignment_eval

                res = alignment_eval.run(cfg, args.methods)
            elif exp == "recommendation":
                from modellens.evaluation import recommendation_eval

                res = recommendation_eval.run(cfg)
            elif exp == "ablations":
                from modellens.evaluation import recommendation_eval

                res = recommendation_eval.run(cfg, ["full", *cfg["evaluation"]["recommendation"]["ablations"]],
                                              experiment="ablations")
            else:
                print(f"unknown experiment {exp}", file=sys.stderr)
                return 2
            if cfg["data_mode"] == "demo":
                print(f"[{exp}] NOTE: demo mode — synthetic fixture, smoke-test numbers only.")
            _print({exp: res})
        except MissingGoldData as e:
            print(f"[{exp}] NOT EVALUATED: {e}", file=sys.stderr)
            status = 3
    return status


def cmd_make_scenarios(cfg, args) -> int:
    from modellens.evaluation.scenarios import write_scenarios

    _print(write_scenarios(cfg))
    return 0


def cmd_import_scenario_gold(cfg, args) -> int:
    from modellens.config import get_paths
    from modellens.evaluation.scenarios import import_gold_sheets
    from modellens.schemas import Scenario
    from modellens.storage import DataStore
    from modellens.utils.io import read_models

    paths = get_paths(cfg)
    files = args.files or sorted((paths.evaluation / "gold_sheets").glob("*.csv"))
    if not files:
        print(f"no gold sheets given and none in {paths.evaluation / 'gold_sheets'}", file=sys.stderr)
        return 2
    scen = {s.scenario_id for s in read_models(paths.scenarios, Scenario)}
    _print(import_gold_sheets(files, paths.scenario_gold, set(DataStore(cfg).model_index), scen))
    return 0


def cmd_stats(cfg, args) -> int:
    from modellens import workflows as wf

    _print(wf.dataset_statistics(cfg))
    return 0


def cmd_finetune(cfg, args) -> int:
    from modellens.alignment.finetune import train
    from modellens.storage import DataStore

    store = DataStore(cfg)
    gold = store.adjudicated_pairs()
    meta = train([p for p in gold if p.split == "train"], [p for p in gold if p.split == "dev"], cfg,
                 store.paths.checkpoints / "finetuned_deberta", seed=cfg["seed"])
    _print(meta)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="modellens", description="ModelLens AI research pipeline")
    p.add_argument("--config", help="extra YAML config merged over config/*.yaml")
    p.add_argument("--mode", choices=["demo", "research"], help="override data mode")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("validate-config").set_defaults(fn=cmd_validate_config)
    d = sub.add_parser("demo", help="run the full pipeline on the SYNTHETIC fixture and show a recommendation")
    d.add_argument("--rebuild", action="store_true")
    d.add_argument("--query")
    d.add_argument("--methods", nargs="+", help="alignment methods (default: config alignment.methods)")
    d.set_defaults(fn=cmd_demo)
    r = sub.add_parser("recommend")
    r.add_argument("query")
    r.add_argument("--system", default="full")
    r.add_argument("--json", action="store_true")
    r.set_defaults(fn=cmd_recommend)
    c = sub.add_parser("collect")
    c.add_argument("--source", required=True, choices=["catalog", "providers", "expert", "public", "manual"])
    c.add_argument("--limit", type=int, default=None)
    c.add_argument("--dry-run", action="store_true", help="plan requests without sending them")
    c.add_argument("--refresh", action="store_true", help="refetch pages already stored (default: reuse)")
    c.set_defaults(fn=cmd_collect)
    sub.add_parser("verify-catalog", help="re-check every catalog excerpt against the stored official pages"
                   ).set_defaults(fn=cmd_verify_catalog)
    ec = sub.add_parser("extract-claims")
    ec.add_argument("--shortlist", type=int, default=180,
                    help="size of the balanced review sheet (target ~150 accepted claims)")
    ec.set_defaults(fn=cmd_extract_claims)
    sub.add_parser("import-claim-review").set_defaults(fn=cmd_import_claim_review)
    pr = sub.add_parser("prepare-dataset")
    pr.add_argument("--k", type=int, default=4, help="candidates per source type per retriever")
    pr.add_argument("--include-pending", action="store_true",
                    help="use the unreviewed claim shortlist when no reviewed claims exist (flagged in the manifest)")
    pr.set_defaults(fn=cmd_prepare)
    ea = sub.add_parser("export-annotations")
    ea.add_argument("--n", type=int, default=None)
    ea.add_argument("--force", action="store_true", help="replace assignments even if annotation has started")
    ea.set_defaults(fn=cmd_export_ann)
    sub.add_parser("import-annotations").set_defaults(fn=cmd_import_ann)
    sub.add_parser("build-indexes").set_defaults(fn=cmd_build_indexes)
    ra = sub.add_parser("run-alignment")
    ra.add_argument("--methods", nargs="+")
    ra.set_defaults(fn=cmd_run_alignment)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--experiment", required=True, choices=["retrieval", "alignment", "recommendation", "ablations", "all"])
    ev.add_argument("--split", default="test")
    ev.add_argument("--methods", nargs="+")
    ev.set_defaults(fn=cmd_evaluate)
    sub.add_parser("make-scenarios", help="write the 60 evaluation scenarios + blank gold sheet").set_defaults(
        fn=cmd_make_scenarios)
    ig = sub.add_parser("import-scenario-gold", help="import completed scenario gold sheets (CSV, one per annotator)")
    ig.add_argument("files", nargs="*", help="default: data/evaluation/gold_sheets/*.csv")
    ig.set_defaults(fn=cmd_import_scenario_gold)
    sub.add_parser("stats").set_defaults(fn=cmd_stats)
    sub.add_parser("finetune").set_defaults(fn=cmd_finetune)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = {"data_mode": args.mode} if args.mode else None
    try:
        cfg = load_config(args.config, overrides)
    except (ValueError, FileNotFoundError) as e:
        print(f"invalid configuration: {e}", file=sys.stderr)
        return 2
    if args.mode:
        cfg["data_mode"] = args.mode
    set_seed(cfg["seed"])
    try:
        return args.fn(cfg, args)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
