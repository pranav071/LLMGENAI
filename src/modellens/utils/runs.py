"""Experiment run directories and manifests (reproducibility)."""

from __future__ import annotations

import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from modellens.schemas import RunManifest
from modellens.utils.device import hardware_info
from modellens.utils.io import read_json, write_json


def git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def new_run_dir(results_root: Path, experiment: str, data_mode: str) -> tuple[str, Path]:
    """Create results/<experiment>/<mode>_<timestamp>/ ; never overwrites an existing run."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{data_mode}_{ts}"
    run_dir = results_root / experiment / base
    i = 1
    while run_dir.exists():
        run_dir = results_root / experiment / f"{base}_{i}"
        i += 1
    run_dir.mkdir(parents=True)
    return run_dir.name, run_dir


class RunTimer:
    def __enter__(self) -> RunTimer:
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self.t0


def write_manifest(run_dir: Path, manifest: RunManifest) -> Path:
    path = run_dir / "manifest.json"
    write_json(path, manifest.model_dump(mode="json"))
    return path


def base_manifest(experiment: str, run_id: str, cfg: dict, root: Path, **kw) -> RunManifest:
    return RunManifest(
        experiment_id=run_id,
        experiment=experiment,
        timestamp=datetime.now(timezone.utc),
        git_commit=git_commit(root),
        data_mode=cfg["data_mode"],
        seed=cfg["seed"],
        hardware=hardware_info(),
        synthetic=cfg["data_mode"] == "demo",
        **kw,
    )


def list_runs(results_root: Path, experiment: str | None = None) -> list[dict]:
    """All saved runs (newest first) with their manifests — used by API, app and notebooks."""
    runs = []
    exps = [experiment] if experiment else [p.name for p in results_root.iterdir() if p.is_dir()]
    for exp in exps:
        d = results_root / exp
        if not d.exists():
            continue
        for run in d.iterdir():
            m = read_json(run / "manifest.json")
            if m:
                m["_dir"] = str(run)
                runs.append(m)
    runs.sort(key=lambda m: m.get("timestamp", ""), reverse=True)
    return runs


def latest_run(results_root: Path, experiment: str, data_mode: str | None = None) -> dict | None:
    for m in list_runs(results_root, experiment):
        if m.get("status") == "completed" and (data_mode is None or m.get("data_mode") == data_mode):
            return m
    return None
