import pytest
from pydantic import ValidationError

from modellens.config import load_config, validate_config
from modellens.schemas import Annotation, Claim, ModelRecord, UserRequirements


def test_config_loads_and_validates():
    cfg = load_config()
    assert cfg["app"]["name"]
    assert cfg["data_mode"] in ("demo", "research")
    assert abs(sum(cfg["ranking"]["default_weights"].values()) - 1.0) < 1e-9


def test_invalid_config_rejected():
    cfg = load_config()
    cfg["ranking"]["default_weights"] = {"task_capability": -1}
    with pytest.raises(ValueError):
        validate_config(cfg)
    cfg = load_config()
    cfg["llm"]["synthesis"]["provider"] = "magic"
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_paid_api_disabled_by_default(monkeypatch):
    monkeypatch.delenv("ALLOW_PAID_API", raising=False)
    assert load_config()["api_limits"]["allow_paid_api"] is False


def test_schema_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        ModelRecord(model_id="x", model_name="X", provider="P", made_up_field=1)


def test_unknown_specs_default_to_null():
    m = ModelRecord(model_id="x", model_name="X", provider="P")
    assert m.input_price_per_mtok is None and m.context_window is None and m.tool_calling is None


def test_claim_category_validated():
    with pytest.raises(ValidationError):
        Claim(claim_id="C1", model_id="m", provider="p", claim_text="t", category="vibes")


def test_annotation_insufficient_has_null_score():
    with pytest.raises(ValidationError):
        Annotation(pair_id="P1", annotator_id="A1", relevance=2, alignment_label="insufficient", alignment_score=5)
    a = Annotation(pair_id="P1", annotator_id="A1", relevance=2, alignment_label="insufficient")
    assert a.alignment_score is None


def test_annotation_irrelevant_cannot_support():
    with pytest.raises(ValidationError):
        Annotation(pair_id="P1", annotator_id="A1", relevance=0, alignment_label="support", alignment_score=9)


def test_requirements_budget_non_negative():
    with pytest.raises(ValidationError):
        UserRequirements(monthly_budget_usd=-5)


def test_cli_parser_routes_every_subcommand():
    from modellens.cli import build_parser

    p = build_parser()
    assert p.parse_args(["demo", "--rebuild"]).rebuild is True
    assert p.parse_args(["--mode", "research", "evaluate", "--experiment", "all"]).experiment == "all"
    assert p.parse_args(["import-scenario-gold", "a.csv"]).files == ["a.csv"]
    assert p.parse_args(["collect", "--source", "expert", "--dry-run"]).dry_run is True
