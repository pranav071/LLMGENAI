import pytest

from modellens.aggregation.three_way import aggregate_claim, expert_public_agreement, model_task_alignment
from modellens.alignment.base import map_nli_label, signed_score
from modellens.alignment.calibration import TestDataLeak, assert_no_test, fit_threshold
from modellens.alignment.llm_judge import parse_judgement
from modellens.providers import extract_json
from modellens.schemas import AlignmentPrediction, Claim, ClaimEvidencePair, Evidence

OPTS = {"rank_discount": False, "use_source_quality": False, "min_effective_weight": 0.05,
        "related_model_weight": 0.3, "version_mismatch_weight": 0.3, "qualification_mismatch_weight": 0.6}


def test_nli_label_mapping_is_explicit():
    assert map_nli_label("ENTAILMENT") == "support"
    assert map_nli_label("contradiction") == "contradiction"
    assert map_nli_label("neutral") == "insufficient"
    with pytest.raises(ValueError):
        map_nli_label("LABEL_0")  # never guess checkpoint label order


def test_signed_score():
    assert signed_score("support", 10) == 1.0
    assert signed_score("contradiction", 0) == -1.0
    assert signed_score("insufficient", None) == 0.0


def _setup(labels, dup_of=None, stype="expert", model_ids=("m",)):
    claim = Claim(claim_id="C1", model_id="m", provider="p", claim_text="m is good at x", category="coding")
    pairs, preds, ev = [], {}, {}
    for i, (lab, score) in enumerate(labels):
        eid = f"E{i}"
        ev[eid] = Evidence(evidence_id=eid, source_id=f"S{i}", source_type=stype, evidence_text="t",
                           model_ids=list(model_ids), duplicate_of=(dup_of if i > 0 else None))
        pairs.append(ClaimEvidencePair(pair_id=f"P{i}", claim_id="C1", evidence_id=eid, model_id="m", claim_text="c",
                                       evidence_text="t", source_type=stype, candidate_rank=1))
        preds[f"P{i}"] = AlignmentPrediction(pair_id=f"P{i}", claim_id="C1", evidence_id=eid, method="x", label=lab,
                                             alignment_score=score)
    return claim, pairs, preds, ev


def test_missing_evidence_is_missing_not_contradiction():
    claim, pairs, preds, ev = _setup([("insufficient", None), ("insufficient", None)])
    a = aggregate_claim(claim, pairs, preds, ev, "claim_expert", OPTS)
    assert a.missing and a.score is None and a.n_insufficient == 2
    none = aggregate_claim(claim, [], {}, {}, "claim_public", OPTS)
    assert none.missing and none.score is None


def test_relevant_contradiction_yields_negative_alignment():
    claim, pairs, preds, ev = _setup([("contradiction", 1)])
    a = aggregate_claim(claim, pairs, preds, ev, "claim_expert", OPTS)
    assert a.score < -0.5 and a.n_contradiction == 1


def test_duplicates_do_not_inflate_confidence():
    claim, p1, pr1, ev1 = _setup([("support", 9)], stype="public")
    single = aggregate_claim(claim, p1, pr1, ev1, "claim_public", OPTS)
    claim, p3, pr3, ev3 = _setup([("support", 9)] * 3, dup_of="E0", stype="public")
    tripled = aggregate_claim(claim, p3, pr3, ev3, "claim_public", OPTS)
    assert single.score is not None
    assert tripled.score == pytest.approx(single.score)
    assert tripled.n_effective == pytest.approx(single.n_effective)
    assert tripled.confidence == pytest.approx(single.confidence)
    # 3 duplicate supports + 1 independent contradiction == 1 support vs 1 contradiction
    claim, p4, pr4, ev4 = _setup([("support", 9)] * 3 + [("contradiction", 1)], dup_of="E0", stype="public")
    ev4["E3"] = ev4["E3"].model_copy(update={"duplicate_of": None})
    mixed = aggregate_claim(claim, p4, pr4, ev4, "claim_public", OPTS)
    assert mixed.score == pytest.approx(0.0, abs=1e-9)
    assert mixed.n_effective == pytest.approx(2.0)


def test_wrong_model_version_downweighted():
    claim, pairs, preds, ev = _setup([("support", 10)], model_ids=("m-legacy",))
    claim2, pairs2, preds2, ev2 = _setup([("contradiction", 0)])
    pairs.append(pairs2[0].model_copy(update={"pair_id": "PB", "evidence_id": "EB"}))
    preds["PB"] = preds2["P0"].model_copy(update={"pair_id": "PB", "evidence_id": "EB"})
    ev["EB"] = ev2["E0"].model_copy(update={"evidence_id": "EB", "source_id": "SB"})
    a = aggregate_claim(claim, pairs, preds, ev, "claim_expert", OPTS)
    assert a.score < 0  # correct-version contradiction outweighs wrong-version support


def test_expert_public_agreement():
    claim, pairs, preds, ev = _setup([("support", 10)])
    ce = aggregate_claim(claim, pairs, preds, ev, "claim_expert", OPTS)
    claim, pairs, preds, ev = _setup([("contradiction", 0)], stype="public")
    cp = aggregate_claim(claim, pairs, preds, ev, "claim_public", OPTS)
    ep = expert_public_agreement(ce, cp)
    assert ep.score == pytest.approx(-1.0)
    missing = expert_public_agreement(ce, aggregate_claim(claim, [], {}, {}, "claim_public", OPTS))
    assert missing.missing and missing.score is None


def test_model_task_alignment_missing():
    out = model_task_alignment([], "m", ["coding"], "claim_expert")
    assert out["missing"] and out["score"] is None


def test_calibration_refuses_test_data():
    p = ClaimEvidencePair(pair_id="P", claim_id="C", evidence_id="E", model_id="m", claim_text="c", evidence_text="e",
                          source_type="expert", split="test")
    with pytest.raises(TestDataLeak):
        assert_no_test([p])


def test_threshold_fit():
    t = fit_threshold([0.1, 0.2, 0.8, 0.9], [False, False, True, True])
    assert 0.2 < t <= 0.8


def test_judge_output_validation():
    assert parse_judgement('```json\n{"label": "support", "alignment_score": 8, "confidence": 0.9}\n```')["label"] == "support"
    assert parse_judgement('{"label": "insufficient", "alignment_score": 5}')["alignment_score"] is None
    assert parse_judgement('{"label": "maybe"}') is None
    assert parse_judgement('{"label": "support", "alignment_score": 42}') is None
    assert parse_judgement("no json here") is None
    assert extract_json('Sure! {"a": {"b": 1}} trailing') == {"a": {"b": 1}}


@pytest.mark.slow
def test_nli_checkpoint_label_mapping_and_direction():
    from modellens.alignment.nli import NLIAligner, NLIUnavailable

    try:
        nli = NLIAligner("cross-encoder/nli-deberta-v3-xsmall", device="cpu")
    except NLIUnavailable:
        pytest.skip("NLI checkpoint not available offline")
    assert sorted(nli.idx_to_class.values()) == ["contradiction", "insufficient", "support"]
    pairs = [ClaimEvidencePair(pair_id="P1", claim_id="C", evidence_id="E", model_id="m",
                               claim_text="The model is fast.", evidence_text="The model is extremely slow and never fast.",
                               source_type="expert")]
    pred = nli.predict(pairs)[0]
    assert set(pred.probabilities) == {"support", "contradiction", "insufficient"}
    assert pred.probabilities["contradiction"] > pred.probabilities["support"]
