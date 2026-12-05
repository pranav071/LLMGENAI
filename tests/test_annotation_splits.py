import pandas as pd

from modellens.annotation.adjudication import build_gold, disagreements
from modellens.annotation.agreement import agreement_report
from modellens.annotation.io import FORBIDDEN_COLUMNS, export_sheet, import_sheet
from modellens.annotation.sampling import assign, stratified_sample
from modellens.preprocessing.splitting import check_leakage
from modellens.schemas import Annotation, ClaimEvidencePair


def _pair(i, claim="C1", ev=None):
    return ClaimEvidencePair(pair_id=f"P{i}", claim_id=claim, evidence_id=ev or f"E{i}", model_id="m", provider="p",
                             claim_text="c", evidence_text="e", source_type="expert" if i % 2 else "public",
                             category="coding")


def test_export_hides_predictions_and_roundtrip(tmp_path):
    pairs = [_pair(1), _pair(2)]
    path = export_sheet(pairs, tmp_path / "A1.csv")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert not (set(df.columns) & FORBIDDEN_COLUMNS)
    df.loc[0, ["relevance", "alignment_label", "alignment_score", "confidence"]] = ["2", "support", "8", "4"]
    df.loc[1, ["relevance", "alignment_label", "alignment_score"]] = ["2", "insufficient", "5"]  # invalid: score w/ insufficient
    df.to_csv(path, index=False)
    anns, errors = import_sheet(path, "A1")
    assert len(anns) == 1 and anns[0].alignment_label == "support" and anns[0].label_provenance == "human_annotated"
    assert len(errors) == 1


def test_stratified_sampling_and_assignment():
    pairs = [_pair(i) for i in range(40)]
    s = stratified_sample(pairs, 10, ["source_type"], seed=1)
    assert len(s) == 10 and sum(p.source_type == "expert" for p in s) == 5
    a = assign([p.pair_id for p in s], ["A1", "A2", "A3", "A4"], 2, seed=1)
    assert sum(len(v) for v in a.values()) == 20
    assert stratified_sample(pairs, 10, ["source_type"], seed=1) == s  # reproducible


def _ann(pid, a, label, score=None, rel=2):
    return Annotation(pair_id=pid, annotator_id=a, relevance=rel, alignment_label=label, alignment_score=score)


def test_agreement_and_gold():
    anns = []
    for i in range(10):
        anns += [_ann(f"P{i}", "A1", "support", 8), _ann(f"P{i}", "A2", "support" if i < 8 else "contradiction", 7 if i < 8 else 2)]
    rep = agreement_report(anns)
    assert rep["n_double_annotated"] == 10 and rep["raw_label_agreement"] == 0.8
    assert "A1-A2" in rep["pairwise_cohen_kappa"]
    assert rep["krippendorff_alpha_label_nominal"] is not None
    assert disagreements(anns) == ["P8", "P9"]
    gold, info = build_gold([_pair(i) for i in range(10)], anns, {})
    assert info["n_gold"] == 8 and info["n_pending_adjudication"] == 2
    assert gold[0].alignment_score == 7.5 and gold[0].annotation_status == "double"
    gold2, _ = build_gold([_pair(i) for i in range(10)], anns, {"P8": {"relevance": 2, "label": "contradiction", "score": 3, "mixed": False}})
    assert len(gold2) == 9


def test_leakage_check_detects_shared_claims_and_evidence():
    a = _pair(1, claim="C1", ev="E1").model_copy(update={"split": "dev"})
    b = _pair(2, claim="C1", ev="E2").model_copy(update={"split": "test"})
    c = _pair(3, claim="C2", ev="E1").model_copy(update={"split": "test"})
    probs = check_leakage([a, b, c])
    assert any("claim C1" in p for p in probs) and any("evidence E1" in p for p in probs)


def test_demo_split_is_leakage_free(store):
    gold = store.adjudicated_pairs()
    assert gold and {p.split for p in gold} >= {"test"}
    assert check_leakage([p for p in gold if p.split], store.evidence_index) == []
    assert all(p.label_provenance == "synthetic_fixture" for p in gold)


def test_synthetic_annotations_refused_outside_demo():
    import pytest

    from modellens.annotation.synthetic import simulate

    with pytest.raises(RuntimeError):
        simulate([], {}, {}, data_mode="research")


def test_scenario_generation_and_gold_import(tmp_path):
    import pandas as pd

    from modellens.evaluation.scenarios import generate, import_gold_sheets

    sc = generate(seed=13, per_group=20)
    assert len(sc) == 60 and {s.group for s in sc} == {"coding", "research", "agent_development"}
    assert generate(seed=13, per_group=20) == sc  # reproducible
    sheet = tmp_path / "A1.csv"
    pd.DataFrame([{"scenario_id": sc[0].scenario_id, "annotator_id": "A1", "acceptable_models": "m1; m2",
                   "preferred_model": "m3", "rationale": ""},
                  {"scenario_id": sc[1].scenario_id, "annotator_id": "A1", "acceptable_models": "ghost-model",
                   "preferred_model": "", "rationale": ""}]).to_csv(sheet, index=False)
    out = import_gold_sheets([sheet], tmp_path / "gold.jsonl", {"m1", "m2", "m3"}, {s.scenario_id for s in sc})
    assert out["gold_rows"] == 1 and len(out["problems"]) == 1  # unknown model id is reported, not guessed
