import pytest

from modellens.aggregation.three_way import model_task_alignment
from modellens.schemas import AggregatedAlignment


def test_task_alignment_weights_only_requested_category():
    common = dict(model_id="m", view="claim_expert", missing=False)
    rows = [
        AggregatedAlignment(
            **common, claim_id="C1", category="coding", score=0.8, n_effective=3
        ),
        AggregatedAlignment(
            **common, claim_id="C2", category="coding", score=-0.8, n_effective=1
        ),
        AggregatedAlignment(
            **common, claim_id="C3", category="latency", score=1.0, n_effective=10
        ),
    ]

    result = model_task_alignment(rows, "m", ["coding"], "claim_expert")

    assert result["score"] == pytest.approx(0.4)
    assert result["n_claims_with_evidence"] == 2
