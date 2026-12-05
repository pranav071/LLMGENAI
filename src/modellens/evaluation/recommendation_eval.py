"""Experiment 3 — end-to-end recommendation evaluation (+ ablations).

Systems: direct_llm (Baseline A; only if an LLM is configured), capability_only (Baseline B),
full (proposed), and optional ablations. All systems see the same scenarios and catalog.

Automatic metrics: top-1 agreement with the human preferred model, top-3 inclusion of an
acceptable model, constraint-violation rate, citation validity, latency. Human-rated metrics
(faithfulness, usefulness, citation correctness, qualification/disagreement preservation) are
collected via an exported rating sheet and reported only if ratings were imported.
"""

from __future__ import annotations

import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from modellens.evaluation import MissingGoldData
from modellens.evaluation.metrics import bootstrap_ci, mcnemar_exact
from modellens.providers import LLMUnavailable
from modellens.recommender.citations import CITE
from modellens.recommender.constraints import check_model
from modellens.recommender.pipeline import SYSTEMS, Recommender, direct_llm_recommend
from modellens.recommender.requirements import rule_based_requirements
from modellens.schemas import Scenario, ScenarioGold, UserRequirements
from modellens.storage import DataStore
from modellens.utils.io import read_models, write_json, write_jsonl
from modellens.utils.logging import get_logger
from modellens.utils.runs import RunTimer, base_manifest, new_run_dir, write_manifest

log = get_logger(__name__)
RATING_DIMENSIONS = ["faithfulness", "usefulness", "citation_correctness", "qualifications_preserved",
                     "disagreements_preserved"]


def load_gold(paths) -> dict[str, dict]:
    golds = read_models(paths.scenario_gold, ScenarioGold)
    by: dict[str, list[ScenarioGold]] = defaultdict(list)
    for g in golds:
        by[g.scenario_id].append(g)
    out = {}
    for sid, gs in by.items():
        prefs = Counter(g.preferred_model for g in gs if g.preferred_model)
        out[sid] = {"acceptable": set().union(*[set(g.acceptable_models) for g in gs]),
                    "preferred": prefs.most_common(1)[0][0] if prefs else None,
                    "mandatory_overrides": {k: v for g in gs for k, v in g.mandatory_overrides.items()},
                    "n_annotators": len(gs), "provenance": sorted({g.label_provenance for g in gs})}
    return out


def reference_requirements(sc: Scenario, gold: dict) -> UserRequirements:
    """Requirements used to audit constraint violations, independent of the system under test."""
    req = rule_based_requirements(sc.query)
    upd = {**sc.overrides, **gold.get("mandatory_overrides", {})}
    return UserRequirements.model_validate({**req.model_dump(), **upd}) if upd else req


def run(cfg: dict, systems: list[str] | None = None, experiment: str = "recommendations") -> dict:
    store = DataStore(cfg)
    scenarios = read_models(store.paths.scenarios, Scenario)
    if not scenarios:
        raise MissingGoldData(f"No scenarios at {store.paths.scenarios}. Run `modellens make-scenarios`.")
    gold = load_gold(store.paths)
    scenarios = [s for s in scenarios if s.scenario_id in gold]
    if not scenarios:
        raise MissingGoldData(f"No human gold for scenarios ({store.paths.scenario_gold}). Annotators must label "
                              "acceptable/preferred models BEFORE viewing system outputs (see docs/evaluation_protocol.md).")
    systems = systems or cfg["evaluation"]["recommendation"]["systems"]
    if cfg["llm"]["direct_baseline"]["provider"] not in ("rule_based", "template") and "direct_llm" not in systems:
        systems = ["direct_llm", *systems]
    run_id, run_dir = new_run_dir(store.paths.results, experiment, store.mode)
    outputs, per_system, skipped = [], {}, {}
    rcfg = cfg["ranking"]
    with RunTimer() as timer:
        for system in systems:
            rows = []
            if system == "direct_llm":
                try:
                    for sc in scenarios:
                        ids = direct_llm_recommend(cfg, store, sc.query)
                        rows.append({"scenario_id": sc.scenario_id, "ranked": ids[:3], "citations": [], "removed": [],
                                     "latency_ms": None, "narrative": ""})
                except LLMUnavailable as e:
                    skipped[system] = str(e)
                    continue
            else:
                if system not in SYSTEMS:
                    skipped[system] = "unknown system"
                    continue
                rec_engine = Recommender(cfg, store, system=system)
                for sc in scenarios:
                    rec = rec_engine.recommend(sc.query, overrides=sc.overrides or None)
                    rows.append({"scenario_id": sc.scenario_id, "ranked": [c.model_id for c in rec.ranked[:3]],
                                 "unverified": [c.model_id for c in rec.unverified[:3]],
                                 "citations": CITE.findall(rec.narrative), "removed": rec.removed_citations,
                                 "latency_ms": rec.latency_ms, "narrative": rec.narrative,
                                 "requirements": rec.requirements.model_dump(mode="json"),
                                 "evidence_ids": sorted({e.evidence_id for c in rec.ranked[:3]
                                                         for e in c.supporting_evidence + c.contradicting_evidence})})
            # ---- scoring
            for r in rows:
                g = gold[r["scenario_id"]]
                sc = next(s for s in scenarios if s.scenario_id == r["scenario_id"])
                ref = reference_requirements(sc, g)
                if not g["acceptable"]:  # gold says nothing should be recommended
                    r["top1_correct"] = len(r["ranked"]) == 0
                    r["top3_hit"] = len(r["ranked"]) == 0
                else:
                    r["top1_correct"] = bool(r["ranked"]) and g["preferred"] is not None and r["ranked"][0] == g["preferred"]
                    r["top3_hit"] = bool(set(r["ranked"][:3]) & g["acceptable"])
                viol, unk = [], []
                for mid in r["ranked"][:3]:
                    m = store.model_index.get(mid)
                    if m is None:
                        viol.append(f"{mid}: not in catalog")
                        continue
                    checks, _, _ = check_model(m, ref, rcfg)
                    viol += [f"{mid}: {c.constraint}" for c in checks if c.status == "fail"]
                    unk += [f"{mid}: {c.constraint}" for c in checks if c.status == "unknown"]
                r["violations"], r["unverified_constraints"] = viol, unk
                r["citation_valid"] = [c in store.evidence_index and c in set(r.get("evidence_ids", [])) for c in r["citations"]]
                r["system"] = system
            outputs += rows
            boot = cfg["evaluation"]["recommendation"]["bootstrap_samples"]
            t1 = [r["top1_correct"] for r in rows if gold[r["scenario_id"]]["preferred"] or not gold[r["scenario_id"]]["acceptable"]]
            t3 = [r["top3_hit"] for r in rows]
            vr = [bool(r["violations"]) for r in rows]
            cites = [v for r in rows for v in r["citation_valid"]]
            per_system[system] = {
                "n_scenarios": len(rows),
                "top1_agreement": float(np.mean(t1)) if t1 else None,
                "top1_ci95": bootstrap_ci(t1, np.mean, boot, seed=cfg["seed"]),
                "top3_inclusion": float(np.mean(t3)) if t3 else None,
                "top3_ci95": bootstrap_ci(t3, np.mean, boot, seed=cfg["seed"]),
                "constraint_violation_rate": float(np.mean(vr)) if vr else None,
                "recommendations_with_unverified_constraints": float(np.mean([bool(r["unverified_constraints"]) for r in rows])) if rows else None,
                "citation_validity": float(np.mean(cites)) if cites else None,
                "n_citations": len(cites),
                "removed_citations": sum(len(r["removed"]) for r in rows),
                "grounded_rate": float(np.mean([len(r["citations"]) > 0 for r in rows if r["ranked"]])) if any(r["ranked"] for r in rows) else None,
                "mean_latency_ms": float(np.mean([r["latency_ms"] for r in rows if r["latency_ms"] is not None]))
                if any(r["latency_ms"] is not None for r in rows) else None,
                "by_group_top3": {g: float(np.mean([r["top3_hit"] for r in rows if _group(scenarios, r) == g]))
                                  for g in sorted({s.group for s in scenarios})},
            }
    # paired comparisons vs full
    paired = {}
    if "full" in per_system:
        full = {r["scenario_id"]: r for r in outputs if r["system"] == "full"}
        for s in per_system:
            if s == "full":
                continue
            other = {r["scenario_id"]: r for r in outputs if r["system"] == s}
            ids = sorted(set(full) & set(other))
            paired[f"full_vs_{s}"] = {"top3": mcnemar_exact([full[i]["top3_hit"] for i in ids], [other[i]["top3_hit"] for i in ids]),
                                     "top1": mcnemar_exact([full[i]["top1_correct"] for i in ids], [other[i]["top1_correct"] for i in ids])}
    human = _human_ratings(store.paths, run_dir, outputs)
    summary = {"systems": per_system, "paired_tests": paired, "skipped_systems": skipped, "human_rated": human,
               "gold_provenance": sorted({p for g in gold.values() for p in g["provenance"]}),
               "n_scenarios": len(scenarios)}
    write_jsonl(run_dir / "outputs.jsonl", outputs)
    write_json(run_dir / "metrics.json", summary)
    pd.DataFrame([{"system": s, **{k: v for k, v in d.items() if not isinstance(v, (dict, tuple, list))}}
                  for s, d in per_system.items()]).to_csv(run_dir / "metrics.csv", index=False)
    man = base_manifest(experiment, run_id, cfg, store.paths.root, split="scenarios",
                        ranking_weights=rcfg["default_weights"], execution_time_s=timer.elapsed,
                        hyperparameters={"systems": systems, "aggregation": cfg["aggregation"]["method"],
                                         "synthesis": cfg["llm"]["synthesis"]["provider"]},
                        models={"requirement_extraction": cfg["llm"]["requirement_extraction"],
                                "synthesis": cfg["llm"]["synthesis"]},
                        metrics_file="metrics.json", predictions_file="outputs.jsonl",
                        sample_counts={"scenarios": len(scenarios)},
                        known_limitations=["Human-rated metrics require the exported rating sheet to be completed.",
                                           "Constraint violations are audited with reference requirements (rule-based + gold overrides)."]
                        + (["SYNTHETIC demo gold: numbers are smoke-test outputs, not findings."] if store.is_synthetic else []))
    write_manifest(run_dir, man)
    return {"run_id": run_id, "dir": str(run_dir), "systems": {s: {k: d[k] for k in ("top1_agreement", "top3_inclusion",
                                                                                 "constraint_violation_rate", "citation_validity")}
                                                              for s, d in per_system.items()}, "skipped": skipped}


def _group(scenarios, r) -> str:
    return next(s.group for s in scenarios if s.scenario_id == r["scenario_id"])


def _human_ratings(paths, run_dir: Path, outputs: list[dict]) -> dict:
    """Export a blinded rating sheet; summarise ratings if a completed sheet exists."""
    import random

    sheet = []
    rng = random.Random(0)
    for r in outputs:
        if r["narrative"]:
            sheet.append({"item_id": f"{r['scenario_id']}::{zlib.crc32(r['system'].encode()) % 10**6}", "scenario_id": r["scenario_id"],
                          "narrative": r["narrative"], **{d: "" for d in RATING_DIMENSIONS}, "rater_id": "", "notes": ""})
    rng.shuffle(sheet)  # system identity hidden (blinded); mapping kept separately
    pd.DataFrame(sheet).to_csv(run_dir / "human_rating_sheet.csv", index=False)
    write_json(run_dir / "human_rating_key.json", {f"{r['scenario_id']}::{zlib.crc32(r['system'].encode()) % 10**6}": r["system"]
                                                    for r in outputs if r["narrative"]})
    done = paths.evaluation / "recommendation_ratings.csv"
    if not done.exists():
        return {"status": "not evaluated", "how": f"complete {run_dir / 'human_rating_sheet.csv'} and save as {done}"}
    df = pd.read_csv(done)
    return {"status": "evaluated", "n_ratings": len(df),
            "means": {d: float(pd.to_numeric(df[d], errors="coerce").mean()) for d in RATING_DIMENSIONS if d in df}}
