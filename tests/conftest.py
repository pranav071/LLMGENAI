"""Shared fixtures. The demo pipeline is built ONCE per session into a temp dir with BM25-only
pairing and fixture-truth "predictions", so most tests need no neural checkpoints."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("DEMO_MODE", "true")
os.environ.setdefault("LLM_PROVIDER", "rule_based")
os.environ["ALLOW_PAID_API"] = "false"


def make_cfg(tmp):
    from modellens.config import load_config

    return load_config(overrides={
        "data_mode": "demo",
        "paths": {"demo": str(tmp / "demo"), "annotated": str(tmp / "annotated"), "evaluation": str(tmp / "evaluation"),
                  "manifests": str(tmp / "manifests"), "artifacts": str(tmp / "artifacts"), "results": str(tmp / "results"),
                  "raw": str(tmp / "raw")},
        "aggregation": {"method": "fixture", "fallback_methods": []},
        "cache": {"enabled": False},
    })


def write_fixture_predictions(cfg):
    """'Predictions' equal to the fixture's intended labels — lets aggregation/ranking tests run
    deterministically without a neural model. Clearly a test double, not a method."""
    from modellens.demo_fixture import FIXTURE_TRUTH
    from modellens.schemas import AlignmentPrediction
    from modellens.storage import DataStore
    from modellens.utils.io import write_jsonl

    store = DataStore(cfg)
    preds = []
    for p in store.pairs:
        src = store.evidence_index[p.evidence_id].source_id
        rel, label, score, *_ = FIXTURE_TRUTH.get((p.claim_id, src), (0, "insufficient", None))
        preds.append(AlignmentPrediction(pair_id=p.pair_id, claim_id=p.claim_id, evidence_id=p.evidence_id,
                                         method="fixture", label=label, alignment_score=score, confidence=1.0))
    write_jsonl(store.paths.predictions / "alignment_fixture.jsonl", preds)


@pytest.fixture(scope="session")
def demo_cfg(tmp_path_factory):
    from modellens import workflows as wf

    tmp = tmp_path_factory.mktemp("ml")
    cfg = make_cfg(tmp)
    wf.build_demo_fixture(cfg)
    wf.prepare_dataset(cfg, methods=("bm25",))
    wf.simulate_demo_annotations(cfg)
    write_fixture_predictions(cfg)
    return cfg


@pytest.fixture(scope="session")
def store(demo_cfg):
    from modellens.storage import DataStore

    return DataStore(demo_cfg)
