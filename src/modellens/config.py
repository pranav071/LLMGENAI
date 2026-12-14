"""Configuration loading.

Merges ``config/*.yaml`` into one dictionary, applies environment overrides, and exposes resolved
paths for the active data mode. Secrets are read from the environment only and never stored in
the config object that is logged or returned by the API.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

try:  # optional
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Load .env at import time so variables such as HF_HUB_DISABLE_IMPLICIT_TOKEN are set before
# huggingface_hub / transformers are imported anywhere in the process.
if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
CONFIG_DIR = PROJECT_ROOT / "config"
CONFIG_FILES = ("default", "models", "sources", "ranking", "evaluation", "live")
SECRET_ENV_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "HF_TOKEN",
    "SEMANTIC_SCHOLAR_API_KEY",
    "GITHUB_TOKEN",
    "REDDIT_CLIENT_ID",
    "REDDIT_CLIENT_SECRET",
    "ARTIFICIAL_ANALYSIS_API_KEY",
)


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _env_bool(name: str) -> bool | None:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return None
    return v.strip().lower() in {"1", "true", "yes", "on"}


def load_config(user_config: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    """Load and merge configuration. Raises FileNotFoundError / yaml errors on invalid config.

    data_mode precedence: explicit ``overrides["data_mode"]`` > MODELLENS_DATA_MODE > DEMO_MODE > YAML."""
    if load_dotenv is not None:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
    cfg: dict[str, Any] = {}
    for name in CONFIG_FILES:
        path = CONFIG_DIR / f"{name}.yaml"
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        cfg[name if name != "default" else "_default"] = data
    merged = cfg.pop("_default")
    merged.update(cfg)  # models/sources/ranking/evaluation live under their own keys
    if user_config:
        with open(user_config, encoding="utf-8") as fh:
            merged = _deep_merge(merged, yaml.safe_load(fh) or {})
    if overrides:
        merged = _deep_merge(merged, overrides)

    # ---- environment overrides (non-secret)
    demo = _env_bool("DEMO_MODE")
    if demo is not None:
        merged["data_mode"] = "demo" if demo else "research"
    if os.environ.get("MODELLENS_DATA_MODE"):
        merged["data_mode"] = os.environ["MODELLENS_DATA_MODE"]
    if os.environ.get("DEVICE"):
        merged["device"] = os.environ["DEVICE"]
    if os.environ.get("MODELLENS_LOG_LEVEL"):
        merged.setdefault("logging", {})["level"] = os.environ["MODELLENS_LOG_LEVEL"]
    paid = _env_bool("ALLOW_PAID_API")
    if paid is not None:
        merged["api_limits"]["allow_paid_api"] = paid
    if os.environ.get("MAX_API_BUDGET_USD"):
        try:
            merged["api_limits"]["max_budget_usd"] = float(os.environ["MAX_API_BUDGET_USD"])
        except ValueError:
            pass
    provider = os.environ.get("LLM_PROVIDER")
    model = os.environ.get("LLM_MODEL")
    if provider and provider != "rule_based":
        for role in ("requirement_extraction", "claim_extraction", "alignment_judge", "synthesis", "direct_baseline",
                     "evidence_summary"):
            merged["llm"][role]["provider"] = provider
            if model:
                merged["llm"][role]["model"] = model
    # An explicit data_mode argument (CLI --mode, the Streamlit sidebar, tests) wins over the environment.
    # Without this, DEMO_MODE=true in .env silently replaced a requested research mode with the demo fixture.
    if overrides and overrides.get("data_mode"):
        merged["data_mode"] = overrides["data_mode"]
    validate_config(merged)
    return merged


def validate_config(cfg: dict[str, Any]) -> None:
    """Fail fast on structurally invalid configuration."""
    if cfg.get("data_mode") not in {"demo", "research"}:
        raise ValueError(f"data_mode must be 'demo' or 'research', got {cfg.get('data_mode')!r}")
    weights = cfg["ranking"]["default_weights"]
    if any(w < 0 for w in weights.values()):
        raise ValueError("ranking weights must be non-negative")
    if sum(weights.values()) <= 0:
        raise ValueError("ranking weights must not all be zero")
    s = cfg["evaluation"]["splits"]
    if abs(s["dev_fraction"] + s["test_fraction"] - 1.0) > 1e-6 and s.get("train_fraction") is None:
        raise ValueError("dev_fraction + test_fraction must equal 1 (or set train_fraction)")
    if cfg["retrieval"]["hybrid"]["rrf_k"] <= 0:
        raise ValueError("rrf_k must be positive")
    valid_providers = {"rule_based", "template", "hf_local", "openai_compatible", "anthropic", "gemini"}
    for role, spec in cfg["llm"].items():
        if isinstance(spec, dict) and "provider" in spec and spec["provider"] not in valid_providers:
            raise ValueError(f"llm.{role}.provider={spec['provider']!r} not in {sorted(valid_providers)}")


@dataclass(frozen=True)
class Paths:
    root: Path
    mode: str
    data_dir: Path  # active dataset directory (demo or processed)
    raw: Path
    annotated: Path
    evaluation: Path
    manifests: Path
    artifacts: Path
    indexes: Path
    predictions: Path
    checkpoints: Path
    cache: Path
    results: Path
    prompts: Path

    # canonical dataset files inside data_dir
    @property
    def catalog(self) -> Path:
        return self.data_dir / "catalog.jsonl"

    @property
    def sources(self) -> Path:
        return self.data_dir / "sources.jsonl"

    @property
    def claims(self) -> Path:
        return self.data_dir / "claims.jsonl"

    @property
    def evidence(self) -> Path:
        return self.data_dir / "evidence.jsonl"

    @property
    def pairs(self) -> Path:
        return self.data_dir / "pairs.jsonl"

    @property
    def annotations_dir(self) -> Path:
        return self.data_dir / "annotations" if self.mode == "demo" else self.annotated

    @property
    def scenarios(self) -> Path:
        return (self.data_dir if self.mode == "demo" else self.evaluation) / "scenarios.jsonl"

    @property
    def scenario_gold(self) -> Path:
        return (self.data_dir if self.mode == "demo" else self.evaluation) / "scenario_gold.jsonl"

    def ensure(self) -> Paths:
        for p in (self.data_dir, self.annotated, self.evaluation, self.manifests, self.indexes,
                  self.predictions, self.checkpoints, self.cache, self.results):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(cfg: dict[str, Any]) -> Paths:
    p = cfg["paths"]
    root = PROJECT_ROOT
    mode = cfg["data_mode"]
    data_dir = root / (p["demo"] if mode == "demo" else p["processed"])
    artifacts = root / p["artifacts"]
    return Paths(
        root=root,
        mode=mode,
        data_dir=data_dir,
        raw=root / p["raw"],
        annotated=root / p["annotated"],
        evaluation=root / p["evaluation"],
        manifests=root / p["manifests"],
        artifacts=artifacts,
        indexes=artifacts / "indexes" / mode,
        predictions=artifacts / "predictions" / mode,
        checkpoints=artifacts / "checkpoints",
        cache=artifacts / "cache",
        results=root / p["results"],
        prompts=root / p["prompts"],
    )


def secret(name: str) -> str | None:
    """Read a credential from the environment. Never log the returned value."""
    v = os.environ.get(name)
    return v if v else None


def credential_status() -> dict[str, bool]:
    """Which credentials are configured (booleans only — safe to display)."""
    return {name: bool(os.environ.get(name)) for name in SECRET_ENV_VARS}


@lru_cache(maxsize=1)
def get_config() -> dict[str, Any]:
    """Process-wide cached config (used by the API and app)."""
    return load_config()
