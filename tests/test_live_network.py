"""Opt-in LIVE smoke tests for the three services (minimal requests, low cost).

Deselected by default (pytest marker ``network``). Run with:
    MODELLENS_NETWORK_TESTS=1 pytest -m network tests/test_live_network.py
Each test skips when its credential is missing. Costs: 1 Artificial Analysis request (of 100/day),
1-2 Hugging Face metadata requests, 1 tiny Gemini call (< 600 tokens)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from modellens.config import load_config
from modellens.live.cache import JsonCache
from modellens.live.credentials import get_credential

pytestmark = [pytest.mark.network,
              pytest.mark.skipif(os.environ.get("MODELLENS_NETWORK_TESTS") != "1", reason="set MODELLENS_NETWORK_TESTS=1")]
ROOT = Path(__file__).resolve().parents[1]


def _need(name):
    v = get_credential(name)
    if not v:
        pytest.skip(f"{name} not configured")
    return v


def test_artificial_analysis_live_schema(tmp_path):
    import httpx

    from modellens.live.artificial_analysis import parse_model, validate_envelope

    key = _need("ARTIFICIAL_ANALYSIS_API_KEY")
    cfg = load_config()["live"]["artificial_analysis"]
    r = httpx.get(cfg["base_url"] + cfg["endpoint"], params={"page": 1}, headers={"x-api-key": key}, timeout=30)
    assert r.status_code == 200, f"HTTP {r.status_code}"
    d = r.json()
    validate_envelope(d)
    assert {"tier", "pagination", "data"} <= set(d) and d["data"]
    from modellens.live.cache import utcnow

    parsed = [parse_model(x, utcnow(), cfg["model_page_url"]) for x in d["data"]]
    assert all(p is not None for p in parsed)
    assert any(p.intelligence_index is not None for p in parsed)
    assert any(p.price_input_per_mtok is not None for p in parsed)


def test_hugging_face_live_metadata(tmp_path):
    from modellens.live.huggingface import HuggingFaceClient

    token = _need("HF_TOKEN")
    md = HuggingFaceClient(token, {}, JsonCache(tmp_path)).metadata("openai/gpt-oss-20b")
    assert md.license == "apache-2.0" and md.context_length and md.architectures


def test_gemini_live_requirement_extraction(tmp_path):
    from modellens.live.gemini import GeminiService

    key = _need("GEMINI_API_KEY")
    gcfg = {**load_config()["live"]["gemini"], "max_calls_per_session": 1}
    svc = GeminiService(key, gcfg, JsonCache(tmp_path), ROOT / "prompts")
    req, raw, cached = svc.extract_requirements("Cheap coding assistant, budget $25 per month, data is confidential.")
    assert not cached and req.task_type == "coding" and req.monthly_budget_usd == 25
    assert req.privacy_requirement == "confidential"
    assert svc.usage and svc.usage[0]["input_tokens"] < 2000
