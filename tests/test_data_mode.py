"""Regression tests: an explicitly requested research mode must load real data, never the synthetic fixture."""

from pathlib import Path

import pytest

from modellens.config import load_config
from modellens.storage import DataStore, SyntheticDataInResearchMode

ROOT = Path(__file__).resolve().parents[1]
HAS_RESEARCH = (ROOT / "data" / "processed" / "pairs.jsonl").exists()


def test_explicit_mode_beats_demo_mode_env(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")          # as in a local .env
    monkeypatch.delenv("MODELLENS_DATA_MODE", raising=False)
    assert load_config(overrides={"data_mode": "research"})["data_mode"] == "research"
    assert load_config(overrides={"data_mode": "demo"})["data_mode"] == "demo"
    assert load_config()["data_mode"] == "demo"     # env still applies when nothing explicit is asked


def test_env_precedence_without_explicit_mode(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("MODELLENS_DATA_MODE", "research")
    assert load_config()["data_mode"] == "research"


def test_research_store_refuses_synthetic_records(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    cfg = load_config(overrides={"data_mode": "research"})
    cfg["paths"] = {**cfg["paths"], "processed": str(tmp_path)}
    (tmp_path / "catalog.jsonl").write_text(
        '{"model_id": "demo-a", "model_name": "Demo A", "provider": "Demo Provider A", "data_provenance": "synthetic_fixture"}\n')
    with pytest.raises(SyntheticDataInResearchMode):
        _ = DataStore(cfg).models


def test_research_mode_pointing_at_demo_dir_is_refused(monkeypatch):
    cfg = load_config(overrides={"data_mode": "research"})
    cfg["paths"] = {**cfg["paths"], "processed": cfg["paths"]["demo"]}
    with pytest.raises(SyntheticDataInResearchMode):
        DataStore(cfg)


@pytest.mark.skipif(not HAS_RESEARCH, reason="research data bundle not present")
def test_research_store_loads_real_collected_data(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    s = DataStore(load_config(overrides={"data_mode": "research"}))
    assert s.mode == "research" and not s.is_synthetic
    assert s.paths.data_dir.name == "processed"
    n_pairs = sum(1 for _ in open(ROOT / "data" / "processed" / "pairs.jsonl"))
    assert len(s.pairs) == n_pairs and n_pairs > 218
    assert len(s.models) >= 20 and not any(m.is_synthetic for m in s.models)
    assert not any(m.provider.startswith("Demo Provider") for m in s.models)
    assert all(e.data_provenance != "synthetic_fixture" for e in s.evidence)
    assert s.predictions("nli"), "real NLI predictions should be present"


@pytest.mark.skipif(not HAS_RESEARCH, reason="research data bundle not present")
def test_recommender_in_research_mode_uses_real_catalog(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    from modellens.recommender import Recommender

    cfg = load_config(overrides={"data_mode": "research"})
    rec = Recommender(cfg, DataStore(cfg)).recommend("cheap model for customer support tickets")
    real = {m.model_id for m in DataStore(cfg).models}
    assert rec.ranked and all(c.model_id in real for c in rec.ranked)
    assert not any(c.model_id.startswith("demo") for c in rec.ranked)


@pytest.mark.skipif(not HAS_RESEARCH, reason="research data bundle not present")
def test_api_research_mode_serves_real_data(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("MODELLENS_DATA_MODE", "research")
    from fastapi.testclient import TestClient

    from api.main import app
    from api.state import state

    prev = (state._cfg, state._store)
    state.override(load_config())                    # what `uvicorn api.main:app` builds from the environment
    try:
        c = TestClient(app)
        h = c.get("/health").json()
        assert h["data_mode"] == "research" and h["synthetic"] is False
        stats = c.get("/dataset/statistics").json()
        assert stats["n_pairs"] == sum(1 for _ in open(ROOT / "data" / "processed" / "pairs.jsonl"))
    finally:
        state.override(prev[0]) if prev[0] else state.override(load_config(overrides={"data_mode": "demo"}))
