"""Evaluation scenario generation for Experiment 3 (20 coding, 20 research, 20 agent-development).

Scenarios are INPUTS (user requests) built from templates with systematically varied budget,
priorities, privacy, workload, local-deployment and tool requirements. They contain no model
names and no answers. Gold acceptable/preferred models must be produced by human annotators
from the frozen catalog BEFORE viewing system outputs (see docs/evaluation_protocol.md);
``export_gold_sheet`` creates that blank sheet.
"""

from __future__ import annotations

import itertools
import random

import pandas as pd

from modellens.config import get_paths
from modellens.schemas import Scenario
from modellens.utils.io import write_models

TASKS = {
    "coding": [
        "a coding assistant that edits a large Python repository",
        "code review comments on pull requests for a TypeScript monorepo",
        "generating unit tests for legacy Java services",
        "an editor autocomplete feature",
        "debugging failing data-pipeline jobs from stack traces",
    ],
    "research": [
        "summarising and comparing machine-learning research papers",
        "a literature-review assistant for biomedical papers with accurate citations",
        "answering questions over 400-page technical reports",
        "a RAG application over our lab's paper archive",
        "extracting experimental results tables from scientific PDFs",
    ],
    "agent_development": [
        "an AI agent that triages cybersecurity vulnerability reports",
        "a customer-support agent that calls our order-management API",
        "a web-automation agent that fills in procurement forms",
        "a data-analysis agent that writes and runs SQL queries",
        "an internal IT helpdesk agent with tool calling",
    ],
}
BUDGETS = [None, 10, 50, 300, 2000]
ACCURACY = ["Accuracy is very important.", "Accuracy matters but is not critical.", ""]
LATENCY = ["Latency is the top priority.", "Latency is moderately important.", ""]
PRIVACY = ["", "Our data is confidential.", "Data must never leave our own servers; we have one 24 GB GPU."]
WORKLOAD = ["", "We expect thousands of requests every day.", "It is for occasional personal use."]


def _budget_text(b):
    return "" if b is None else f"Our budget is ${b} per month."


def generate(seed: int = 13, per_group: int = 20) -> list[Scenario]:
    rng = random.Random(seed)
    out: list[Scenario] = []
    for group, tasks in TASKS.items():
        combos = list(itertools.product(range(len(tasks)), BUDGETS, ACCURACY, LATENCY, PRIVACY, WORKLOAD))
        rng.shuffle(combos)
        chosen, seen_tasks = [], {}
        # ensure every task template and every privacy level appear
        for c in combos:
            if len(chosen) >= per_group:
                break
            key = (c[0], c[4])
            if seen_tasks.get(key, 0) >= 2:
                continue
            seen_tasks[key] = seen_tasks.get(key, 0) + 1
            chosen.append(c)
        for i, (ti, b, acc, lat, priv, wl) in enumerate(chosen, 1):
            tool = " It must support tool calling." if group == "agent_development" and rng.random() < 0.5 else ""
            q = " ".join(x for x in [f"I need a model for {tasks[ti]}.", _budget_text(b), acc, lat, priv, wl, tool] if x).strip()
            out.append(Scenario(scenario_id=f"{group[:3].upper()}{i:02d}", group=group, query=q,
                                template_id=f"{group}:{ti}", notes="generated input; gold must be human-annotated"))
    return out


def write_scenarios(cfg: dict) -> dict:
    paths = get_paths(cfg)
    target = paths.evaluation / "scenarios.jsonl"
    sc = generate(cfg["seed"])
    write_models(target, sc)
    sheet = export_gold_sheet(sc, paths.evaluation / "scenario_gold_sheet.csv")
    return {"scenarios": len(sc), "file": str(target), "gold_sheet": str(sheet),
            "next": "each annotator fills acceptable_models (';'-separated model_ids) / preferred_model from the frozen "
                    "catalog BEFORE seeing system outputs, saves data/evaluation/gold_sheets/<ANNOTATOR>.csv, then run "
                    "`python -m modellens.cli --mode research import-scenario-gold` (see docs/evaluation_protocol.md)"}


def export_gold_sheet(scenarios: list[Scenario], path) -> str:
    df = pd.DataFrame([{"scenario_id": s.scenario_id, "group": s.group, "query": s.query, "annotator_id": "",
                        "acceptable_models": "", "preferred_model": "", "rationale": ""} for s in scenarios])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return str(path)


def import_gold_sheets(paths: list, out_path, known_models: set[str], known_scenarios: set[str]) -> dict:
    """Merge completed gold sheets (one per annotator; rows with an annotator_id) into scenario_gold.jsonl.
    Unknown model or scenario IDs are reported and the row is skipped; nothing is guessed."""
    from modellens.schemas import ScenarioGold

    rows, problems = [], []
    for path in paths:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        for _, r in df.iterrows():
            if not r.get("annotator_id", "").strip():
                continue
            acc = [x.strip() for x in r["acceptable_models"].split(";") if x.strip()]
            pref = r["preferred_model"].strip() or None
            bad = [m for m in acc + ([pref] if pref else []) if m not in known_models]
            if r["scenario_id"] not in known_scenarios or bad:
                problems.append(f"{path}:{r['scenario_id']}: unknown scenario or model ids {bad}")
                continue
            if pref and pref not in acc:
                acc.append(pref)
            rows.append(ScenarioGold(scenario_id=r["scenario_id"], annotator_id=r["annotator_id"].strip(),
                                     acceptable_models=acc, preferred_model=pref, rationale=r.get("rationale") or None))
    write_models(out_path, rows)
    return {"gold_rows": len(rows), "scenarios_with_gold": len({g.scenario_id for g in rows}),
            "annotators": sorted({g.annotator_id for g in rows}), "problems": problems, "file": str(out_path)}
