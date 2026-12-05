import pytest


@pytest.fixture(scope="module")
def client(demo_cfg):
    from fastapi.testclient import TestClient

    from api import main

    main.state.override(demo_cfg)
    return TestClient(main.app)


def test_health_and_models(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["data_mode"] == "demo" and h["synthetic"] is True
    assert "OPENAI_API_KEY" not in str(h).replace("credentials", "")  or all(isinstance(v, bool) for v in h["credentials_configured"].values())
    models = client.get("/models").json()
    assert len(models) == 8
    assert client.get("/models/demo-a-pro").json()["model_name"] == "Demo-A Pro"
    assert client.get("/models/nope").status_code == 404


def test_claims_evidence_endpoints(client):
    claims = client.get("/claims", params={"model_id": "demo-a-pro"}).json()
    assert claims and all(c["model_id"] == "demo-a-pro" for c in claims)
    assert client.get("/claims/C001").status_code == 200
    ev = client.get("/evidence", params={"source_type": "expert", "limit": 5}).json()
    assert len(ev) <= 5 and all(e["source_type"] == "expert" for e in ev)
    assert client.get("/evidence/E999").status_code == 404


def test_recommend_and_extract(client):
    r = client.post("/requirements/extract", json={"query": "coding help, budget $20 per month"}).json()
    assert r["monthly_budget_usd"] == 20
    rec = client.post("/recommend", json={"query": "I need a local coding model on one 24 GB GPU, data must never leave our servers."})
    assert rec.status_code == 200
    body = rec.json()
    assert body["ranked"][0]["model_id"] == "demo-c-open-27b"
    assert client.post("/recommend", json={"query": ""}).status_code == 422


def test_retrieve_and_compare(client):
    res = client.post("/retrieve", json={"query": "long context retrieval", "method": "bm25", "k": 3}).json()
    assert len(res) == 3 and res[0]["rank"] == 1
    cmp = client.post("/compare", json={"model_ids": ["demo-a-pro", "demo-b-ultra"]}).json()
    assert len(cmp["models"]) == 2
    assert client.post("/compare", json={"model_ids": ["demo-a-pro"]}).status_code == 422


def test_dataset_stats_and_experiments(client):
    s = client.get("/dataset/statistics").json()
    assert s["n_models"] == 8 and s["synthetic"] is True
    assert isinstance(client.get("/experiments").json(), list)


def test_evaluation_fails_clearly_without_gold(tmp_path):
    from modellens.config import load_config
    from modellens.evaluation import MissingGoldData, alignment_eval, recommendation_eval, retrieval_eval

    cfg = load_config(overrides={"data_mode": "research", "paths": {
        "processed": str(tmp_path / "p"), "annotated": str(tmp_path / "a"), "evaluation": str(tmp_path / "e"),
        "results": str(tmp_path / "r"), "artifacts": str(tmp_path / "art")}})
    cfg["data_mode"] = "research"
    for mod in (retrieval_eval, alignment_eval):
        with pytest.raises(MissingGoldData):
            mod.run(cfg)
    with pytest.raises(MissingGoldData):
        recommendation_eval.run(cfg)


def test_recommendation_eval_runs_on_demo(demo_cfg):
    from modellens.evaluation import recommendation_eval

    out = recommendation_eval.run(demo_cfg, ["capability_only", "full"])
    for s in ("capability_only", "full"):
        assert 0 <= out["systems"][s]["top3_inclusion"] <= 1
        assert out["systems"][s]["constraint_violation_rate"] == 0.0


def test_retrieval_eval_runs_on_demo(demo_cfg):
    from modellens.evaluation import retrieval_eval

    out = retrieval_eval.run(demo_cfg, split="all")
    assert "bm25" in out["summary"]["all"]["methods"]


def test_metrics():
    from modellens.evaluation.metrics import classification_metrics, ndcg_at_k, precision_at_k, recall_at_k

    assert precision_at_k(["a", "b", "c"], {"a", "c"}, 2) == 0.5
    assert recall_at_k(["a", "b"], {"a", "c"}, 2) == 0.5
    assert ndcg_at_k(["a", "b"], {"a": 2, "b": 0}, 2) == pytest.approx(1.0)
    m = classification_metrics(["support", "contradiction"], ["support", "support"])
    assert m["accuracy"] == 0.5 and m["per_class"]["contradiction"]["recall"] == 0
