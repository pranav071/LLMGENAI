

def test_topic_gate_turns_offtopic_contradiction_into_insufficient():
    from modellens.aggregation.three_way import topic_gate
    from modellens.schemas import AlignmentPrediction, Claim, ClaimEvidencePair

    c = Claim(claim_id="C1", model_id="m", provider="P", claim_text="Model M improves coding on SWE-bench.",
              category="coding", source_id="S", benchmark="SWE-bench")
    off = ClaimEvidencePair(pair_id="P1", claim_id="C1", evidence_id="E1", model_id="m", claim_text=c.claim_text,
                            evidence_text="This seismic study was carried out with the assistance of Model M.",
                            source_type="expert")
    on = off.model_copy(update={"pair_id": "P2", "evidence_id": "E2",
                                "evidence_text": "On SWE-bench Verified, Model M resolves fewer issues than reported."})
    preds = {p.pair_id: AlignmentPrediction(pair_id=p.pair_id, claim_id="C1", evidence_id=p.evidence_id, method="nli",
                                            label="contradiction", alignment_score=2.0) for p in (off, on)}
    g = topic_gate(preds, [off, on], {"C1": c}, {})
    assert g["P1"].label == "insufficient" and g["P1"].alignment_score is None
    assert g["P2"].label == "contradiction"          # a relevant contradiction is never suppressed
    assert preds["P1"].label == "contradiction"      # raw predictions untouched
