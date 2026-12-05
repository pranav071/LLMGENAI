#!/usr/bin/env python
"""(Re)generate the six research notebooks from this single source, so they stay in sync with the package.

    python scripts/make_notebooks.py            # writes notebooks/*.ipynb (outputs cleared)
    python scripts/make_notebooks.py --execute  # also executes them in place (demo mode, CPU)

Notebooks import the shared implementation from ``modellens``; they never duplicate modules.
By default they READ saved experiment runs; set RUN_EVAL = True in a notebook to re-run an experiment
(which writes a new timestamped folder under results/).
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP_MD = """**Setup.** Locally: run from the repository after `pip install -e ".[ml,dev]"`.
**Colab / Kaggle:** set `REPO_URL` to your team's GitHub repository (and `MODE`), then run the cell — it clones
the repo, installs it, and builds the synthetic demo if no data is present. For research mode, upload or
mount `data/processed/` and `data/annotated/` (they are not committed). GPU is optional for every notebook;
NLI/embedding inference is faster on a T4."""

SETUP = '''import os, subprocess, sys
from pathlib import Path

REPO_URL = os.environ.get("MODELLENS_REPO_URL", "")   # e.g. https://github.com/<team>/modellens-ai.git
MODE = os.environ.get("MODELLENS_DATA_MODE", "demo")   # "demo" (synthetic) or "research"
RUN_EVAL = False                                       # True = re-run the experiment (new results folder)

IN_COLAB = "google.colab" in sys.modules or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
if IN_COLAB and REPO_URL and not Path("modellens-ai").exists():
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "modellens-ai"], check=True)
    os.chdir("modellens-ai")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[ml]"], check=True)
root = Path.cwd()
while not (root / "pyproject.toml").exists() and root != root.parent:
    root = root.parent
os.chdir(root)
sys.path.insert(0, str(root / "src"))

import pandas as pd
import matplotlib.pyplot as plt
from modellens.config import load_config
from modellens.storage import DataStore
from modellens.utils.io import read_json

cfg = load_config(overrides={"data_mode": MODE})
store = DataStore(cfg)
if MODE == "demo" and not store.exists():
    from modellens.workflows import run_demo_pipeline
    run_demo_pipeline(cfg)
    store = DataStore(cfg)
print("mode:", store.mode, "| synthetic:", store.is_synthetic, "| dataset present:", store.exists())
if store.is_synthetic:
    print("NOTE: demo mode uses a SYNTHETIC fixture - numbers below are smoke tests, not research findings.")'''

LATEST = '''from modellens.utils.runs import latest_run
from modellens.utils.io import read_json

def latest_metrics(experiment):
    m = latest_run(store.paths.results, experiment, store.mode) if store.paths.results.exists() else None
    if m is None:
        print(f"Not evaluated: no completed '{experiment}' run for mode={store.mode}.")
        return None, None
    print("run:", m["experiment_id"], "| timestamp:", m.get("timestamp"), "| seed:", m.get("seed"))
    return m, read_json(Path(m["_dir"]) / "metrics.json")'''


def nb(title: str, intro: str, cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n{intro}"), nbf.v4.new_markdown_cell(SETUP_MD),
               nbf.v4.new_code_cell(SETUP)]
    for kind, src in cells:
        n.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    return n


NOTEBOOKS = {
    "01_dataset_analysis.ipynb": nb(
        "01 · Dataset analysis",
        "Loading, validation and exploratory analysis of the catalog, claims, evidence, pairs and annotations.",
        [
            ("md", "## Load and validate\nAll records are validated by the Pydantic schemas on load."),
            ("code", '''stats = store.statistics()
{k: v for k, v in stats.items() if not isinstance(v, dict)}'''),
            ("code", '''from modellens.preprocessing.splitting import check_leakage
gold = store.adjudicated_pairs()
print("gold pairs:", len(gold), "| leakage problems:", check_leakage([p for p in gold if p.split], store.evidence_index))
print("catalog entries without verification date:", sum(m.metadata_verified_on is None for m in store.models))'''),
            ("md", "## Distributions"),
            ("code", '''fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
pd.Series(stats["claims_per_provider"]).plot.bar(ax=ax[0], title="Claims per provider")
pd.Series(stats["claims_per_category"]).sort_values().plot.barh(ax=ax[1], title="Claims per category")
pd.Series(stats["evidence_per_source_type"]).plot.bar(ax=ax[2], title="Evidence per source type")
plt.tight_layout()'''),
            ("code", '''ev = pd.DataFrame([{"source_type": e.source_type, "words": len(e.evidence_text.split()), "quality": e.quality_score,
                    "independence": e.independence, "duplicate": e.duplicate_of is not None, "n_models": len(e.model_ids)}
                   for e in store.evidence])
print("duplicate rate:", round(ev["duplicate"].mean(), 3))
ev.groupby("source_type")[["words", "quality"]].describe().round(2)'''),
            ("md", "## Evidence coverage per model"),
            ("code", '''cov = pd.DataFrame([{"model": m.model_id, "claims": sum(c.model_id == m.model_id for c in store.claims),
                     "expert": sum(m.model_id in e.model_ids and e.source_type == "expert" for e in store.evidence),
                     "public": sum(m.model_id in e.model_ids and e.source_type == "public" for e in store.evidence)}
                    for m in store.models])
cov'''),
            ("md", "## Annotation statistics"),
            ("code", '''from modellens.utils.io import read_json
agr = read_json(store.paths.annotations_dir / "agreement.json")
print("SYNTHETIC simulated annotators" if store.is_synthetic else "human annotators")
agr'''),
            ("code", '''if gold:
    g = pd.DataFrame([p.model_dump(include={"split", "alignment_label", "source_type"}) for p in gold])
    display(pd.crosstab(g["split"].fillna("dropped (evidence overlap)"), g["alignment_label"].fillna("-")))'''),
        ]),
    "02_retrieval_experiments.ipynb": nb(
        "02 · Retrieval experiments (Experiment 1)",
        "BM25 vs dense (MiniLM + FAISS) vs hybrid (RRF). Relevance = pooled human judgements; Recall@k is relative "
        "to the judged pool.",
        [
            ("code", '''from modellens.retrieval import build_retriever
q = store.claims[0].claim_text
print("query:", q)
for method in ("bm25", "dense", "hybrid"):
    r = build_retriever(cfg, store.evidence, method)
    print(f"\\n{method} (resolved: {r.name})")
    for x in r.search(q, k=3):
        print(f"  {x.rank}. {x.evidence_id} [{x.source_type}] {x.score:.3f}  {x.evidence_text[:90]}")'''),
            ("md", "## Evaluation"),
            ("code", LATEST),
            ("code", '''if RUN_EVAL:
    from modellens.evaluation import retrieval_eval
    retrieval_eval.run(cfg)
m, met = latest_metrics("retrieval")
if met:
    for subset, block in met.items():
        rows = [{"method": k, **{mm: v["mean"] for mm, v in d["overall"].items()}} for k, d in block["methods"].items()]
        print(f"subset={subset}  queries={block['n_queries']}  judged pairs={block['n_judged_pairs']}")
        display(pd.DataFrame(rows).round(3))'''),
            ("code", '''if met:
    block = met.get("test") or next(iter(met.values()))
    ci = pd.DataFrame({k: {mm: f"{v['mean']:.3f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]" for mm, v in d["overall"].items()
                           if v.get("ci95")} for k, d in block["methods"].items()})
    display(ci)'''),
            ("md", "## Failure cases"),
            ("code", '''if m:
    fc = read_json(Path(m["_dir"]) / "failure_cases.json", [])
    display(pd.DataFrame(fc).head(10))'''),
        ]),
    "03_alignment_experiments.ipynb": nb(
        "03 · Alignment experiments (Experiment 2)",
        "Embedding similarity vs LLM-as-a-judge vs pretrained DeBERTa NLI (optionally fine-tuned). Calibration on dev "
        "only; metrics on the held-out test split.",
        [
            ("md", "## A single pair through each available method"),
            ("code", '''from modellens.alignment.runner import MethodUnavailable, build_method
pair = next(p for p in store.pairs if p.source_type == "expert")
print("CLAIM:   ", pair.claim_text, "\\nEVIDENCE:", pair.evidence_text[:300])
for name in ("embedding", "nli", "llm_judge"):
    try:
        pred = build_method(cfg, name, store).predict([pair])[0]
        print(f"{name:10s} -> {pred.label:13s} score={pred.alignment_score} probs={pred.probabilities}")
    except MethodUnavailable as e:
        print(f"{name:10s} -> unavailable: {e}")'''),
            ("code", LATEST),
            ("code", '''if RUN_EVAL:
    from modellens.evaluation import alignment_eval
    alignment_eval.run(cfg)
m, met = latest_metrics("alignment")
if met:
    print("split sizes:", met["split_sizes"], "| test labels:", met["test_label_distribution"])
    print("not run:", met.get("skipped_methods"))
    rows = [{"method": k, **{kk: v["classification"].get(kk) for kk in ("accuracy", "macro_f1", "weighted_f1")},
             "macro_f1_ci95": v["classification"].get("macro_f1_ci95"), **{f"graded_{kk}": v["graded"].get(kk)
             for kk in ("mae", "spearman", "coverage")}} for k, v in met["methods"].items()]
    display(pd.DataFrame(rows).round(3))'''),
            ("code", '''if m and (Path(m["_dir"]) / "confusion_matrices.png").exists():
    from IPython.display import Image
    display(Image(filename=str(Path(m["_dir"]) / "confusion_matrices.png")))'''),
            ("md", "## Representative errors\nTags are heuristic (negation, numbers, versions, high-similarity contradiction, ...)."),
            ("code", '''if met:
    for k, v in met["methods"].items():
        print(k, v["error_tag_counts"])
    display(pd.DataFrame(met["methods"]["nli"]["error_examples"][:8]) if "nli" in met["methods"] else None)'''),
            ("md", "## Optional: fine-tuning (GPU recommended)\nDisabled by default. Requires a legitimate training "
                   "split (weak labels or a train partition disjoint from dev/test by claim and evidence):\n"
                   "`python -m modellens.cli --mode research finetune`"),
        ]),
    "04_alignment_analysis.ipynb": nb(
        "04 · Three-way alignment analysis (RQ1)",
        "Claim–Expert, Claim–Public and Expert–Public alignment by provider, model and category. Missing evidence stays "
        "missing; alignment is agreement, not truth.",
        [
            ("code", '''agg = pd.DataFrame(store.aggregated())
agg["provider"] = agg["model_id"].map(lambda x: store.model_index[x].provider)
print(read_json(store.paths.predictions / "aggregation_meta.json"))
agg.groupby("view").agg(n=("score", "size"), with_evidence=("missing", lambda s: int((~s).sum())), mean=("score", "mean")).round(3)'''),
            ("code", '''use = agg[~agg["missing"]]
for view in ("claim_expert", "claim_public", "expert_public"):
    pv = use[use.view == view].pivot_table(index="provider", columns="category", values="score")
    print(view); display(pv.round(2))'''),
            ("md", "## Expert vs public per claim"),
            ("code", '''w = agg.pivot_table(index=["claim_id", "model_id", "category"], columns="view", values="score").reset_index()
both = w.dropna(subset=["claim_expert", "claim_public"])
ax = both.plot.scatter("claim_expert", "claim_public", figsize=(5, 5), xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
ax.plot([-1, 1], [-1, 1], ":", color="grey"); ax.set_title("Claim–Expert vs Claim–Public")
both.assign(gap=(both.claim_expert - both.claim_public).abs()).sort_values("gap", ascending=False).head(8)'''),
            ("md", "## Passage-level Expert–Public comparison (NLI)\nCompares expert passages against public passages "
                   "for the same claim directly, instead of differencing summary scores."),
            ("code", '''from modellens.aggregation.three_way import direct_expert_public, load_prediction_map
from modellens.alignment.runner import MethodUnavailable, build_method
try:
    preds, used = load_prediction_map(store, cfg["aggregation"]["method"], cfg["aggregation"].get("fallback_methods"))
    dep = direct_expert_public(store.claims, store.pairs, preds, build_method(cfg, "nli", store))
    print(f"usable passages selected with '{used}' predictions; {len(dep)} expert-vs-public passage comparisons")
    if dep:
        d = pd.DataFrame([p.model_dump(include={"claim_id", "label", "alignment_score"}) for p in dep])
        display(d.groupby("label").size().rename("passage pairs"))
        display(d.groupby("claim_id")["label"].agg(lambda s: s.value_counts().to_dict()))
except (MethodUnavailable, FileNotFoundError, KeyError) as e:
    print("not available:", e)'''),
            ("md", "## Coverage and contradiction frequency"),
            ("code", '''cov = agg[agg.view != "expert_public"].groupby(["model_id", "view"])["missing"].apply(lambda s: (~s).mean()).unstack()
cov.plot.bar(figsize=(10, 3.5), title="Share of claims with usable evidence"); plt.show()
agg[agg.view != "expert_public"].groupby("category")[["n_support", "n_contradiction", "n_insufficient"]].sum()'''),
        ]),
    "05_recommendation_evaluation.ipynb": nb(
        "05 · Recommendation evaluation (Experiment 3, RQ3)",
        "Baseline A (direct LLM, when configured), Baseline B (capability-only) and the full evidence-grounded system on "
        "the same scenarios. Gold acceptable/preferred models come from annotators, written before seeing outputs.",
        [
            ("code", '''from modellens.evaluation.recommendation_eval import load_gold
from modellens.schemas import Scenario
from modellens.utils.io import read_models
scen = read_models(store.paths.scenarios, Scenario)
gold = load_gold(store.paths)
print(len(scen), "scenarios |", len(gold), "with gold | gold provenance:", sorted({p for g in gold.values() for p in g["provenance"]}))
pd.DataFrame([s.model_dump(include={"scenario_id", "group", "query"}) for s in scen]).head()'''),
            ("code", '''from modellens.recommender import Recommender
r = Recommender(cfg, store).recommend(scen[0].query, overrides=scen[0].overrides)
print(r.narrative[:2500])'''),
            ("code", LATEST),
            ("code", '''if RUN_EVAL:
    from modellens.evaluation import recommendation_eval
    recommendation_eval.run(cfg)
m, met = latest_metrics("recommendations")
if met:
    display(pd.DataFrame(met["systems"]).T.drop(columns=[c for c in ("top1_ci95", "top3_ci95") if c in pd.DataFrame(met["systems"]).T], errors="ignore"))
    print("paired tests:", met.get("paired_tests"))
    print("human-rated metrics:", met.get("human_rated", {}).get("status"))'''),
            ("md", "## Constraint violations and citations"),
            ("code", '''if m:
    from modellens.utils.io import read_jsonl
    out = pd.DataFrame(read_jsonl(Path(m["_dir"]) / "outputs.jsonl"))
    out["top1"] = out["ranked"].map(lambda r: r[0] if r else None)
    cols = [c for c in ("scenario_id", "system", "top1", "top1_correct", "top3_hit", "violations", "citation_valid", "removed") if c in out]
    display(out[cols].head(20))'''),
        ]),
    "06_ablation_and_error_analysis.ipynb": nb(
        "06 · Ablations and error analysis",
        "Expert-only, public-only, no alignment, no hybrid retrieval, no source-quality weighting — all on the same "
        "scenarios as notebook 05.",
        [
            ("code", LATEST),
            ("code", '''if RUN_EVAL:
    from modellens.evaluation import recommendation_eval
    recommendation_eval.run(cfg, cfg["evaluation"]["recommendation"]["ablations"], experiment="ablations")
m, met = latest_metrics("ablations")
if met:
    df = pd.DataFrame(met["systems"]).T
    display(df[[c for c in ("top1_agreement", "top3_inclusion", "constraint_violation_rate", "citation_validity") if c in df]])'''),
            ("md", "## Where do systems disagree?"),
            ("code", '''if m:
    from modellens.utils.io import read_jsonl
    out = pd.DataFrame(read_jsonl(Path(m["_dir"]) / "outputs.jsonl"))
    out["top1"] = out["ranked"].map(lambda r: r[0] if r else "(none)")
    if {"scenario_id", "system", "top1"} <= set(out.columns):
        piv = out.pivot_table(index="scenario_id", columns="system", values="top1", aggfunc="first")
        display(piv[piv.nunique(axis=1) > 1])'''),
            ("md", "## Research limitations\nSee `docs/limitations.md`. In demo mode every number here is produced by a "
                   "synthetic fixture and says nothing about real models."),
        ]),
}


GPU_SETUP_MD = """**GPU notebook (Colab T4 / Kaggle T4 or P100).** Runtime -> Change runtime type -> GPU.

1. Set `REPO_URL` to your team's repository.
2. Add your Hugging Face token as a **notebook secret** named `HF_TOKEN` (Colab: key icon in the left bar;
   Kaggle: Add-ons -> Secrets). It is read into this process only. Nothing is written to a global HF login,
   and the token is never printed.
3. Upload `modellens_research_data.zip`, made locally with `make research-bundle`. It contains `data/processed/`,
   `data/annotated/` and `data/manifests/`, which are not in git.

When the notebook finishes it writes `modellens_gpu_outputs.zip`. Download it and unzip it at the repository
root on your laptop. The CPU pipeline then reads the cached predictions."""

GPU_SETUP = '''import os, subprocess, sys, zipfile
from pathlib import Path

REPO_URL = os.environ.get("MODELLENS_REPO_URL", "")   # e.g. https://github.com/<team>/modellens-ai.git
DATA_ZIP = "modellens_research_data.zip"               # uploaded bundle (make research-bundle)

def _secret(name):
    try:
        from google.colab import userdata  # Colab
        return userdata.get(name)
    except Exception:
        pass
    try:
        from kaggle_secrets import UserSecretsClient  # Kaggle
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ.get(name)

if REPO_URL and not Path("modellens-ai").exists() and not Path("pyproject.toml").exists():
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "modellens-ai"], check=True)
if Path("modellens-ai").exists():
    os.chdir("modellens-ai")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[ml]", "bitsandbytes>=0.43", "accelerate>=0.30"], check=True)
for cand in (Path("..") / DATA_ZIP, Path(DATA_ZIP), Path("/kaggle/input") / "modellens-research-data" / DATA_ZIP):
    if cand.exists():
        zipfile.ZipFile(cand).extractall(".")
        print("extracted", cand)
        break
tok = _secret("HF_TOKEN")
if tok:
    os.environ["HF_TOKEN"] = tok          # this process only; no global login
os.environ["DEMO_MODE"] = "false"
sys.path.insert(0, str(Path.cwd() / "src"))

import torch
from modellens.config import load_config
from modellens.storage import DataStore
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("HF token configured:", bool(tok))'''


def gpu_nb(title: str, intro: str, cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.metadata["accelerator"] = "GPU"
    n.cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n{intro}"), nbf.v4.new_markdown_cell(GPU_SETUP_MD),
               nbf.v4.new_code_cell(GPU_SETUP)]
    for kind, src in cells:
        n.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    return n


GPU_NOTEBOOKS = {
    "07_gpu_llm_inference.ipynb": gpu_nb(
        "07 — Llama 3.1 8B Instruct on GPU: LLM judge, requirement extraction, Baseline A",
        "Runs the heavy local-LLM parts of the pipeline with the **same code** as the CPU pipeline, using `hf_local`\n"
        "and 4-bit loading. Outputs are model predictions, **not** human labels. Prompts and thresholds must be\n"
        "tuned on **dev only**; this notebook never reads test labels.",
        [("code", '''MODEL = "meta-llama/Llama-3.1-8B-Instruct"   # gated: accept the licence on its HF page first
cfg = load_config(overrides={"data_mode": "research", "llm": {
    "alignment_judge": {"provider": "hf_local", "model": MODEL},
    "requirement_extraction": {"provider": "hf_local", "model": MODEL, "prompt": "requirement_extraction.txt"},
    "direct_baseline": {"provider": "hf_local", "model": MODEL},
    "generation": {"max_new_tokens": 400, "temperature": 0.0, "load_in_4bit": True}}})
store = DataStore(cfg)
print("pairs:", len(store.pairs), "| claims:", len(store.claims))'''),
         ("md", "### 1. LLM-as-a-Judge over all candidate pairs\nThe results are cached in SQLite, so an interrupted run "
                "resumes where it stopped. Repeats follow `alignment.llm_judge.repeats` in the config."),
         ("code", '''from modellens import workflows as wf
res = wf.run_alignment_and_aggregate(cfg, ["llm_judge"])
res'''),
         ("md", "### 2. Requirement extraction on the 60 evaluation scenarios (cached for Experiment 3)"),
         ("code", '''from modellens.recommender.requirements import extract_requirements
from modellens.utils.io import read_models
from modellens.schemas import Scenario
scen = read_models(store.paths.evaluation / "scenarios.jsonl", Scenario)
for s in scen:
    extract_requirements(s.query, cfg, s.overrides or None)   # fills the LLM cache used by `evaluate`
print("extracted", len(scen))'''),
         ("md", "### 3. Bundle outputs for the CPU pipeline"),
         ("code", '''import zipfile
out = Path("modellens_gpu_outputs.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in list((Path("artifacts/predictions/research")).glob("*")) + list(Path("artifacts/cache/research").glob("llm_cache.sqlite")):
        z.write(p)
print(out.resolve(), out.stat().st_size // 1024, "KB  -> download and unzip at the repository root")''')]),
    "08_gpu_deberta_finetuning.ipynb": gpu_nb(
        "08 — Optional DeBERTa-v3 fine-tuning (claim–evidence alignment)",
        "**Disabled by default in the methodology.** Run it only when a legitimate TRAIN partition exists: human\n"
        "labels from claims that are disjoint from dev and test, or clearly tagged weak labels. The held-out test\n"
        "split is never used here. Compare against the pretrained NLI checkpoint on the same test set with\n"
        "`evaluate --experiment alignment`.",
        [("code", '''cfg = load_config(overrides={"data_mode": "research"})
store = DataStore(cfg)
gold = store.adjudicated_pairs()
train = [p for p in gold if p.split == "train"]
dev = [p for p in gold if p.split == "dev"]
print("train:", len(train), "| dev:", len(dev), "| test (not used here):", sum(p.split == "test" for p in gold))
if len(train) < 100:
    print("Too little training data for a meaningful fine-tune. Stop here and report the pretrained checkpoint only.")'''),
         ("code", '''from modellens.alignment.finetune import train as finetune
if len(train) >= 100:
    meta = finetune(train, dev, cfg, store.paths.checkpoints / "finetuned_deberta", seed=cfg["seed"])
    print(meta)'''),
         ("code", '''import shutil
ck = store.paths.checkpoints / "finetuned_deberta"
if ck.exists():
    shutil.make_archive("modellens_finetuned_deberta", "zip", ck)
    print("download modellens_finetuned_deberta.zip and unzip into", ck)''')]),
}


def main() -> None:
    NB.mkdir(exist_ok=True)
    for name, n in {**NOTEBOOKS, **GPU_NOTEBOOKS}.items():
        nbf.write(n, NB / name)
    print(f"wrote {len(NOTEBOOKS) + len(GPU_NOTEBOOKS)} notebooks to {NB} (GPU notebooks are not auto-executed)")
    if "--execute" in sys.argv:
        from nbclient import NotebookClient

        for name in NOTEBOOKS:
            n = nbf.read(NB / name, as_version=4)
            NotebookClient(n, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
            nbf.write(n, NB / name)
            print("executed", name)


if __name__ == "__main__":
    main()
