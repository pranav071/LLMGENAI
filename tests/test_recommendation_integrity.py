"""Audit item: every recommendation must carry traceable evidence, valid citations, hard-constraint checks
and uncertainty indicators. Runs all 60 evaluation scenarios through the full system (demo fixture)."""

import re

import pytest

from modellens.evaluation.scenarios import generate
from modellens.recommender import Recommender

CITE = re.compile(r"\[(E[A-Za-z0-9_\-]+)\]")


@pytest.fixture(scope="module")
def recs(demo_cfg, store):
    r = Recommender(demo_cfg, store, system="full")
    return [(s, r.recommend(s.query, overrides=s.overrides or None)) for s in generate()]


def test_sixty_scenarios(recs):
    assert len(recs) == 60


def test_citations_resolve_to_retrieved_passages(recs, store):
    for _, rec in recs:
        cited = set(CITE.findall(rec.narrative))
        assert cited <= set(rec.citations), "narrative cites an id not in the validated citation map"
        for eid, url in rec.citations.items():
            assert eid in store.evidence_index, f"citation {eid} is not a stored passage"
            assert url == store.evidence_index[eid].source_url
        shown = {e.evidence_id for c in rec.ranked for e in c.supporting_evidence + c.contradicting_evidence}
        shown |= {e for c in rec.ranked for s in (c.expert_summary, c.public_summary) if s for e in s.evidence_ids}
        assert set(rec.citations) <= shown, "a citation points at evidence that was not retrieved for a candidate"


def test_hard_constraints_are_checked_and_respected(recs):
    for _, rec in recs:
        for c in rec.ranked + rec.unverified + rec.excluded:
            assert c.constraint_checks, f"{c.model_id} has no constraint checks"
        for c in rec.ranked:
            assert all(ch.status == "pass" for ch in c.constraint_checks), f"ranked {c.model_id} has a non-pass check"
        for c in rec.unverified:
            assert any(ch.status == "unknown" for ch in c.constraint_checks)
            assert not any(ch.status == "fail" for ch in c.constraint_checks)
        assert not {c.model_id for c in rec.excluded} & {c.model_id for c in rec.ranked}
        if not rec.ranked:
            assert rec.no_eligible_reason


def test_uncertainty_indicators_present(recs):
    for _, rec in recs:
        assert rec.limitations, "limitations must always be reported"
        assert any("not empirically validated" in x or "design choices" in x for x in rec.limitations)
        for c in rec.ranked:
            assert c.factors and abs(sum(f.weight for f in c.factors) - 1) < 1e-3  # weights are rounded to 4 dp
            assert c.evidence_confidence is None or 0 <= c.evidence_confidence <= 1
            missing = {f.factor for f in c.factors if f.missing and f.weight > 0}
            assert missing == set(c.missing_evidence_factors)
            assert c.expert_summary is not None and c.public_summary is not None
            if rec.ranked.index(c) == 0 and missing:
                assert any("Missing evidence" in x for x in rec.limitations)


def test_synthetic_results_are_labelled(recs):
    for _, rec in recs:
        assert rec.data_mode == "demo"
        assert any("DEMO MODE" in x for x in rec.limitations)


def test_summary_counts_agree_with_evidence_lists(recs):
    """Every passage listed as supporting/contradicting is counted with that label in its summary."""
    for s_, rec in recs:
        for c in rec.ranked:
            for st, s in (("expert", c.expert_summary), ("public", c.public_summary)):
                if s is None:
                    continue
                n_con = len({e.evidence_id for e in c.contradicting_evidence if e.source_type == st})
                n_sup = len({e.evidence_id for e in c.supporting_evidence if e.source_type == st})
                assert s.n_contradiction >= n_con and s.n_support >= n_sup, (s_.scenario_id, c.model_id, st)
