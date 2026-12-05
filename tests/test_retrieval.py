import numpy as np
import pytest

from modellens.retrieval.bm25 import BM25Retriever
from modellens.retrieval.hybrid import HybridRetriever, rrf_fuse
from modellens.schemas import Evidence


def _ev():
    texts = [("E1", "expert", ["a"], "Model A scored 88% on the math benchmark"),
             ("E2", "public", ["a"], "Model A is fast for autocomplete"),
             ("E3", "expert", ["b"], "Model B long context retrieval accuracy fell at 900K tokens"),
             ("E4", "public", ["b"], "Model B math answers were wrong")]
    return [Evidence(evidence_id=i, source_id="S" + i, source_type=t, model_ids=m, evidence_text=x) for i, t, m, x in texts]


def test_bm25_ranks_lexical_match_first():
    r = BM25Retriever(_ev())
    res = r.search("long context retrieval", k=2)
    assert res[0].evidence_id == "E3" and res[0].rank == 1 and res[0].method == "bm25"


def test_bm25_metadata_filters():
    r = BM25Retriever(_ev())
    assert all(x.source_type == "public" for x in r.search("math", source_type="public"))
    assert {x.evidence_id for x in r.search("math", model_ids={"b"})} <= {"E3", "E4"}
    assert r.search("math", model_ids=set()) == []


def test_bm25_parameters_change_scores():
    a = BM25Retriever(_ev(), k1=1.2, b=0.0).scores("math")
    b = BM25Retriever(_ev(), k1=1.2, b=1.0).scores("math")
    assert not np.allclose(a, b)


def test_rrf_formula_and_determinism():
    fused = rrf_fuse([["x", "y", "z"], ["y", "x", "w"]], k=60)
    scores = dict(fused)
    assert scores["x"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert [d for d, _ in fused][:2] == ["x", "y"]  # tie broken by id
    assert scores["w"] == pytest.approx(1 / 63) and scores["z"] == pytest.approx(1 / 63)


def test_hybrid_common_result_schema():
    ev = _ev()
    h = HybridRetriever(ev, [BM25Retriever(ev), BM25Retriever(ev, k1=0.9, b=0.3)], rrf_k=60)
    res = h.search("math benchmark", k=3)
    assert res and all(r.method == "hybrid" for r in res)
    assert [r.rank for r in res] == list(range(1, len(res) + 1))


@pytest.mark.slow
def test_dense_retrieval_interface(demo_cfg):
    from modellens.retrieval.factory import build_retriever
    from modellens.storage import DataStore

    store = DataStore(demo_cfg)
    r = build_retriever(demo_cfg, store.evidence, "dense")
    if r.name != "dense":
        pytest.skip("embedding model unavailable")
    res = r.search("needle in a haystack long context", k=3)
    assert res[0].evidence_id == "E116-0"
    assert all(-1.01 <= x.score <= 1.01 for x in res)
