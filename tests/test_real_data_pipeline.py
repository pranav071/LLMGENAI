"""Real-data pipeline pieces that run offline: official-page spec parsing + provenance verification,
attribution rules for claim extraction, public collectors' privacy handling, and the hard separation
between the synthetic demo fixture and real research data."""

from datetime import date
from pathlib import Path

import pytest

from modellens.collection.official_specs import (
    Page,
    QuoteNotFound,
    build_record,
    google_deprecation,
    parse_anthropic_overview,
    parse_google_model_page,
    parse_openai_model_page,
    verify_catalog,
)
from modellens.collection.providers import provider_urls, publication_date
from modellens.collection.public import _hf_discussion_doc
from modellens.preprocessing.claim_extraction import rule_based_extract, rule_rejection, shortlist
from modellens.preprocessing.model_mentions import ModelMatcher
from modellens.schemas import Claim, ModelRecord, SourceDocument

D = date(2026, 12, 3)
OPENAI = ("Models Model X Deprecated Default Fast model Price $2.5 • $10 Input • Output 128,000 context window "
          "16,384 max output tokens Oct 01, 2023 knowledge cutoff Text tokens Per 1M tokens ∙ Batch API price "
          "Input $2.50 Cached input $1.25 Output $10.00 Modalities Text Input and output Image Input only "
          "Features Streaming Supported Function calling Supported Structured outputs Not supported")
GOOGLE = ('**Input token limit** 1,048,576 **Output token limit** 65,536 **Inputs** Text, images, video * '
          '[**Function calling**](/docs/function-calling) {% badge type="supported" /%} '
          '[**Structured outputs**](/docs/structured-output) {% badge type="unsupported" /%} '
          '* Stable: `gemini-x` * Input price * Not available * $3.00 --- * Output price (including thinking tokens) '
          '* Not available * $15.00')
ANTH = ("Model Capabilities Base tokens Name Context window Max output Input Output Claude Opus 9 1M tokens "
        "128K tokens $4 / MTok $20 / MTok Claude Opus 9.1 200K tokens 64K tokens $5 / MTok $25 / MTok")


def page(key, text, url="https://example.org/p"):
    return Page(key, url, D, text)


def test_openai_parser_values_and_excerpts():
    p = page("openai_model_x", OPENAI)
    e = parse_openai_model_page(p)
    v = e.values
    assert v["context_window"] == 128000 and v["max_output_tokens"] == 16384
    assert v["input_price_per_mtok"] == 2.5 and v["output_price_per_mtok"] == 10.0
    assert v["tool_calling"] is True and v["structured_output"] is False
    assert v["availability"] == "deprecated" and v["modalities_input"] == ["text", "image"]
    assert all(r.excerpt in p.text for r in e.refs)  # every value is backed by a verbatim excerpt


def test_google_parser():
    e = parse_google_model_page(page("google_model_x", GOOGLE))
    v = e.values
    assert v["context_window"] == 1048576 and v["max_output_tokens"] == 65536
    assert v["tool_calling"] is True and v["structured_output"] is False
    assert v["input_price_per_mtok"] == 3.0 and v["output_price_per_mtok"] == 15.0
    assert v["availability"] == "available" and "video" in v["modalities_input"]


def test_google_deprecation_table_marks_retired_after_shutdown():
    p = page("dep", "* `gemini-old` * February 5, 2025 * June 1, 2026 * `gemini-new`")
    v = google_deprecation(p, "gemini-old").values
    assert v["availability"] == "retired" and v["release_date"] == date(2025, 2, 5)


def test_anthropic_row_is_version_exact():
    p = page("anthropic_models_overview", ANTH)
    assert parse_anthropic_overview(p, "Claude Opus 9").values["context_window"] == 1_000_000
    assert parse_anthropic_overview(p, "Claude Opus 9.1").values["context_window"] == 200_000


def test_missing_values_stay_null_and_manual_quotes_are_enforced():
    pages = {"openai_model_x": page("openai_model_x", "Models Model X nothing useful here")}
    rec, problems = build_record({"model_id": "x", "model_name": "Model X", "provider": "OpenAI",
                                  "spec_page": "openai_model_x"}, pages)
    assert rec.context_window is None and rec.input_price_per_mtok is None
    assert any("null" in p for p in problems)
    with pytest.raises(QuoteNotFound):
        build_record({"model_id": "x", "model_name": "Model X", "provider": "OpenAI", "spec_page": None,
                      "manual": [{"page": "openai_model_x", "quote": "invented sentence", "fields": {"tool_calling": True}}]},
                     pages)


def test_verify_catalog_detects_tampered_excerpt():
    p = page("openai_model_x", OPENAI, url="https://example.org/x")
    rec, _ = build_record({"model_id": "x", "model_name": "Model X", "provider": "OpenAI", "spec_page": "openai_model_x"},
                          {"openai_model_x": p})
    assert verify_catalog([rec], {"openai_model_x": p})["ok"]
    bad = rec.model_copy(deep=True)
    bad.source_refs[0].excerpt = "999,999 context window"
    res = verify_catalog([bad], {"openai_model_x": p})
    assert not res["ok"] and res["failures"]


# ----------------------------------------------------------------------------------- attribution
MODELS = [ModelRecord(model_id="a-1", model_name="Alpha 1", provider="P", model_family="Alpha"),
          ModelRecord(model_id="b-2", model_name="Beta 2", provider="Q", model_family="Beta"),
          ModelRecord(model_id="gx", model_name="GPT-4o", provider="OpenAI", model_family="G")]


def test_unicode_hyphen_mentions():
    assert ModelMatcher(MODELS).find("We launched GPT‑4o today") == ["gx"]


def test_rule_extraction_attributes_to_announced_model_only():
    doc = SourceDocument(source_id="S1", source_type="provider_official", model_mentions=["a-1"], text=(
        "Alpha 1 scores 71% on SWE-bench Verified, outperforming Beta 2 on coding tasks. "
        "Beta 2 achieves 60% on SWE-bench Verified in our coding tests. "
        "It costs $3 per million input tokens for coding. "
        "“Alpha 1 cut our coding errors by 50%,” said the CEO of Example Corp."))
    claims = rule_based_extract(doc, ModelMatcher(MODELS), 1)
    assert len(claims) == 1
    c = claims[0]
    assert c.model_id == "a-1" and c.comparison_target == "b-2" and c.verification_status == "pending"


def test_rule_rejections():
    assert rule_rejection("“Alpha 1 is great for coding,” said our CTO in the launch video today.") == "testimonial_or_quote"
    assert rule_rejection("All scores reported from the public leaderboard for Alpha 1 coding.") == "methodology_note"
    assert rule_rejection("Related stories Alpha 1 coding Copy link and more news today") == "page_chrome"


def test_shortlist_is_balanced_and_deterministic():
    cl = [Claim(claim_id=f"C{i}", model_id="a-1" if i < 20 else "b-2", provider="P", claim_text=f"Alpha 1 claim {i} coding",
                category="coding", source_id="S") for i in range(25)]
    s1, s2 = shortlist(cl, target=10), shortlist(cl, target=10)
    assert [c.claim_id for c in s1] == [c.claim_id for c in s2]
    assert sum(c.model_id == "b-2" for c in s1) == 5  # round-robin, not dominated by the larger model


def test_provider_urls_from_catalog_and_dates():
    cfg = {"sources": {"providers": {"urls": ["https://x.org/a"]}}}
    m = ModelRecord(model_id="a-1", model_name="Alpha 1", provider="P", announcement_urls=["https://x.org/a", "https://x.org/b"])
    assert dict(provider_urls(cfg, [m])) == {"https://x.org/a": ["a-1"], "https://x.org/b": ["a-1"]}
    assert publication_date('<meta property="article:published_time" content="2025-05-22T10:00:00Z">') == date(2025, 5, 22)
    assert publication_date("<p>Released in 2025</p>") is None  # never guessed from body text


def test_hf_discussion_drops_author_and_prs():
    d = {"num": 7, "title": "Tool calls break", "createdAt": "2026-11-01T00:00:00Z", "isPullRequest": False,
         "author": {"name": "someone", "fullname": "Some One"},
         "events": [{"type": "comment", "author": {"name": "someone"},
                     "data": {"hidden": False, "latest": {"raw": "Contact me at someone@example.com @someone. It fails."}}}]}
    doc = _hf_discussion_doc("org/model", "a-1", d, {})
    assert doc is not None and "someone" not in doc.text.lower() and "someone" not in str(doc.extra).lower()
    assert doc.model_mentions == ["a-1"] and doc.url.endswith("/discussions/7")
    assert _hf_discussion_doc("org/model", "a-1", {**d, "isPullRequest": True}, {}) is None


# ------------------------------------------------------------------------------ data separation
def test_collection_refused_in_demo_mode(demo_cfg):
    from modellens.collection import run_collection

    for src in ("catalog", "providers", "expert", "public"):
        with pytest.raises(RuntimeError):
            run_collection(demo_cfg, src)


def test_demo_fixture_is_entirely_synthetic(store):
    assert store.models and all(m.is_synthetic for m in store.models)
    assert all(c.data_provenance == "synthetic_fixture" for c in store.claims)


def test_demo_and_research_paths_never_overlap(demo_cfg):
    from modellens.config import get_paths

    demo = get_paths(demo_cfg)
    research = get_paths({**demo_cfg, "data_mode": "research"})
    assert demo.data_dir != research.data_dir and demo.catalog != research.catalog
    assert demo.predictions != research.predictions


def test_repository_research_catalog_has_no_synthetic_records():
    path = Path(__file__).resolve().parents[1] / "data" / "processed" / "catalog.jsonl"
    if not path.exists():
        pytest.skip("research catalog not built")
    from modellens.utils.io import read_models

    models = read_models(path, ModelRecord)
    assert models and not any(m.is_synthetic for m in models)
    # every non-null price must be backed by an excerpt naming that field
    for m in models:
        if m.input_price_per_mtok is not None:
            assert any("input_price_per_mtok" in r.fields and r.excerpt for r in m.source_refs), m.model_id


def test_evidence_builder_drops_offtopic_expert_and_keeps_repo_attributed_posts(demo_cfg):
    from modellens.preprocessing.evidence_builder import build_evidence

    models = [ModelRecord(model_id="a-1", model_name="Alpha 1", provider="P", model_family="Alpha")]
    srcs = [
        SourceDocument(source_id="S-x1", source_type="expert", text="A survey of transformer pruning methods for vision."),
        SourceDocument(source_id="S-x2", source_type="expert", text="We evaluate Alpha 1 on coding benchmarks and find gains."),
        SourceDocument(source_id="S-h1", source_type="public", model_mentions=["a-1"],
                       extra={"attribution": "posted on the model's own repository"},
                       text="Tool calls break when two calls are sent in one turn; the second call is dropped every time."),
    ]
    ev, rep = build_evidence(srcs, models, demo_cfg)
    ids = {e.source_id for e in ev}
    assert "S-x1" not in ids and "S-x2" in ids and "S-h1" in ids
    assert rep["counts"]["dropped_expert_no_model_mention"] == 1
    assert next(e for e in ev if e.source_id == "S-h1").model_ids == ["a-1"]
