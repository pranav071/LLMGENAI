"""Live integrations (Gemini, Artificial Analysis, Hugging Face) with MOCKED API responses: no network.

Covers schema validation, normalisation, caching/stale fallback, rate limits & errors, matching precision,
gap filling + the benchmark factor in the existing ranking, Gemini grounding (requirements & explanations),
credential handling and redaction, and an orchestrated run on the demo fixture."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from modellens.live.artificial_analysis import (
    ArtificialAnalysisClient,
    LiveSourceError,
    SchemaError,
    parse_model,
)
from modellens.live.cache import JsonCache
from modellens.live.evidence import (
    AAMetrics,
    LiveEvidenceBundle,
    ModelLiveEvidence,
    date_freshness,
    freshness,
)
from modellens.live.gemini import (
    GeminiExplanation,
    GeminiRequirements,
    GeminiService,
    GeminiUnavailable,
    ModelExplanation,
    to_user_requirements,
)
from modellens.live.grounding import check_numbers, filter_citations
from modellens.live.huggingface import HuggingFaceClient, card_capabilities, context_from_config
from modellens.live.matching import match_aa, normalise_id
from modellens.live.scoring import build_live_scoring, latency_tier_from_speed
from modellens.schemas import ModelRecord

ROOT = Path(__file__).resolve().parents[1]
AA_CFG = {"base_url": "https://aa.test", "endpoint": "/api/v2/language/models/free", "timeout_s": 5, "max_pages": 5,
          "cache_ttl_hours": 12, "model_page_url": "https://aa.test/models/{slug}"}
FAKE_KEY = "aa_FAKEKEY1234567890"
NOW = datetime(2026, 12, 6, tzinfo=timezone.utc)


def aa_record(slug, creator="Demo Provider A", index=50, tps=100.0, pin=1.0, pout=4.0, v3=True, name=None):
    perf_v3 = {"mean_output_tokens_per_second": tps, "mean_time_to_first_token_seconds": 0.8,
               "mean_time_to_first_answer_token_seconds": 1.1} if v3 else None
    return {"id": f"id-{slug}", "name": name or slug.title(), "slug": slug, "release_date": "2026-01-01",
            "model_creator": {"id": "c", "name": creator, "color": "#000"},
            "evaluations": {"artificial_analysis_intelligence_index": index, "artificial_analysis_coding_index": None,
                            "artificial_analysis_legal_index": 40},
            "artificial_analysis_intelligence_index_cost": {"total_cost": 100.0, "cost_per_task": {"total_cost": 0.5}},
            "pricing": {"price_1m_input_tokens": pin, "price_1m_output_tokens": pout, "price_1m_cache_hit_tokens": 0.1,
                        "price_1m_cache_write_tokens": None},
            "performance": {"median_output_tokens_per_second": 999, "median_time_to_first_token_seconds": 9,
                            "median_time_to_first_answer_token_seconds": 9, "median_end_to_end_response_time_seconds": 9},
            "performance_v3": perf_v3}


def page(data, page_no, has_more):
    return {"tier": "free", "intelligence_index_version": 5,
            "pagination": {"page": page_no, "page_size": 2, "total_pages": 2, "has_more": has_more}, "data": data}


def mock_http(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# ================================================================== Artificial Analysis
def test_parse_model_prefers_performance_v3_and_validates_ranges():
    m = parse_model(aa_record("demo-a-pro"), NOW, AA_CFG["model_page_url"], 5)
    assert m.intelligence_index == 50 and m.output_tokens_per_second == 100.0  # v3, not the deprecated 999
    assert m.performance_source == "performance_v3"
    assert m.domain_indexes == {"legal": 40} and m.url == "https://aa.test/models/demo-a-pro"
    bad = aa_record("x", index=250, pin=-3)
    bad["pricing"]["price_1m_output_tokens"] = "free"
    m2 = parse_model(bad, NOW, AA_CFG["model_page_url"])
    assert m2.intelligence_index is None and m2.price_input_per_mtok is None and m2.price_output_per_mtok is None
    assert len(m2.validation_notes) == 3  # dropped, never coerced
    assert parse_model({"name": "no slug"}, NOW, AA_CFG["model_page_url"]) is None


def test_parse_model_falls_back_to_deprecated_performance_block():
    m = parse_model(aa_record("y", v3=False), NOW, AA_CFG["model_page_url"])
    assert m.output_tokens_per_second == 999 and m.performance_source == "performance(deprecated)"


def test_parse_model_all_null_metrics_stay_missing():
    r = aa_record("z")
    r["evaluations"] = {k: None for k in r["evaluations"]}
    r["pricing"] = {k: None for k in r["pricing"]}
    r["performance_v3"], r["performance"] = None, {k: None for k in r["performance"]}
    m = parse_model(r, NOW, AA_CFG["model_page_url"])
    assert m.intelligence_index is None and m.output_tokens_per_second is None and m.performance_source is None


def test_aa_client_paginates_sends_key_header_and_caches(tmp_path):
    seen = []

    def handler(req: httpx.Request):
        seen.append(req)
        p = int(req.url.params.get("page", 1))
        data = [aa_record("demo-a-pro")] if p == 1 else [aa_record("demo-b-ultra", creator="Demo Provider B", index=65)]
        return httpx.Response(200, json=page(data, p, p == 1), headers={"x-ratelimit-remaining": "97", "x-ratelimit-limit": "100"})

    c = ArtificialAnalysisClient(FAKE_KEY, AA_CFG, JsonCache(tmp_path), http=mock_http(handler), sleep=lambda s: None)
    res = c.models()
    assert set(res["models"]) == {"demo-a-pro", "demo-b-ultra"} and res["index_max"] == 65 and not res["from_cache"]
    assert seen[0].headers["x-api-key"] == FAKE_KEY and seen[0].url.path == "/api/v2/language/models/free"
    assert res["rate_limit"]["x-ratelimit-remaining"] == "97"
    n = len(seen)
    again = c.models()
    assert again["from_cache"] and len(seen) == n  # second call served from the on-disk cache


def test_aa_client_rate_limit_serves_stale_cache(tmp_path):
    cache = JsonCache(tmp_path)
    key = JsonCache.key(AA_CFG["base_url"], AA_CFG["endpoint"])
    cache.set("artificial_analysis", key, {"data": [aa_record("demo-a-pro")], "meta": {"intelligence_index_version": 5}},
              fetched_at=NOW - timedelta(days=3))
    c = ArtificialAnalysisClient(FAKE_KEY, AA_CFG, cache, http=mock_http(lambda r: httpx.Response(429, headers={"retry-after": "3600"})),
                                 sleep=lambda s: None)
    res = c.models()
    assert res["stale"] and res["from_cache"] and "demo-a-pro" in res["models"]


@pytest.mark.parametrize("status,hint", [(401, "invalid or missing API key"), (410, "endpoint retired"), (403, "tier")])
def test_aa_client_errors_are_sanitised(tmp_path, status, hint):
    def handler(req):
        return httpx.Response(status, json={"error": f"bad key {FAKE_KEY}"})

    c = ArtificialAnalysisClient(FAKE_KEY, AA_CFG, JsonCache(tmp_path), http=mock_http(handler), sleep=lambda s: None)
    with pytest.raises(LiveSourceError) as e:
        c.models()
    assert hint in str(e.value) and FAKE_KEY not in str(e.value)


def test_aa_client_retries_5xx_then_fails(tmp_path):
    calls = []
    c = ArtificialAnalysisClient(FAKE_KEY, AA_CFG, JsonCache(tmp_path),
                                 http=mock_http(lambda r: calls.append(1) or httpx.Response(503)), sleep=lambda s: None)
    with pytest.raises(LiveSourceError, match="after 3 attempts"):
        c.models()
    assert len(calls) == 3


def test_aa_schema_violation_detected(tmp_path):
    c = ArtificialAnalysisClient(FAKE_KEY, AA_CFG, JsonCache(tmp_path),
                                 http=mock_http(lambda r: httpx.Response(200, json={"models": []})), sleep=lambda s: None)
    with pytest.raises(SchemaError):
        c.models()


def test_aa_without_key_and_without_cache(tmp_path):
    with pytest.raises(LiveSourceError, match="not configured"):
        ArtificialAnalysisClient(None, AA_CFG, JsonCache(tmp_path)).models()


# ================================================================== matching
def _m(mid, provider="OpenAI", **kw):
    return ModelRecord(model_id=mid, model_name=mid, provider=provider, **kw)


def test_match_is_exact_or_override_only():
    slugs = {"gpt-4-1": "OpenAI", "claude-sonnet-4-6": "Anthropic", "gemini-3-1-pro-preview": "Google", "o3": "OpenAI"}
    models = [_m("gpt-4.1"), _m("claude-sonnet-4", "Anthropic"), _m("gemini-3.1-pro", "Google"), _m("o3", "Google")]
    got = match_aa(models, slugs, {"gemini-3.1-pro": "gemini-3-1-pro-preview"})
    assert got["gpt-4.1"] == ("gpt-4-1", "exact")
    assert got["gemini-3.1-pro"] == ("gemini-3-1-pro-preview", "override")
    assert "claude-sonnet-4" not in got  # no prefix matching onto a different release
    assert "o3" not in got  # creator mismatch blocks the match
    assert normalise_id("GPT-6.2 Sol") == "gpt-6-2-sol"


# ================================================================== Hugging Face (mocked hub)
class FakeCard:
    def __init__(self, d):
        self.d = d

    def to_dict(self):
        return self.d


def fake_hub(tmp_path, gated=False):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4",
                                    "text_config": {"max_position_embeddings": 262144}}))
    info = SimpleNamespace(card_data=FakeCard({"license": "apache-2.0", "base_model": "org/base"}), config={},
                           pipeline_tag="image-text-to-text", library_name="transformers", gated=gated,
                           downloads=10, likes=2, last_modified="2026-07-20", tags=["arxiv:1", "license:apache-2.0"],
                           safetensors=SimpleNamespace(total=31_000_000_000))
    api = SimpleNamespace(model_info=lambda repo, expand=None: info)

    class GatedRepoError(Exception):
        pass

    def download(repo, filename, token=None):
        if gated:
            raise GatedRepoError("403")
        return str(cfg_path)

    card = lambda repo, token=None: SimpleNamespace(text="Supports native function calling and a context window of 256K tokens.")  # noqa: E731
    return api, download, card


def test_hf_metadata_extraction(tmp_path):
    api, dl, card = fake_hub(tmp_path)
    c = HuggingFaceClient("hf_FAKE", {"cache_ttl_hours": 24}, JsonCache(tmp_path / "c"), api=api, download=dl, load_card=card)
    md = c.metadata("google/gemma-4-31b-it")
    assert md.license == "apache-2.0" and md.context_length == 262144 and md.parameters_total == 31_000_000_000
    assert md.architectures == ["Gemma4ForConditionalGeneration"] and md.base_model == ["org/base"]
    assert {"tool_calling", "long_context"} <= set(md.card_capabilities)
    assert "arxiv:1" not in md.tags and md.url == "https://huggingface.co/google/gemma-4-31b-it"


def test_hf_gated_repo_is_a_note_not_an_error(tmp_path):
    api, dl, card = fake_hub(tmp_path, gated=True)
    md = HuggingFaceClient(None, {}, JsonCache(tmp_path / "c"), api=api, download=dl, load_card=card).metadata("google/x")
    assert md.context_length is None and any("gated" in n for n in md.notes)


def test_hf_failure_raises_sanitised_error(tmp_path):
    class RepositoryNotFoundError(Exception):
        pass

    def boom(repo, expand=None):
        raise RepositoryNotFoundError("404 hf_SECRETTOKEN123")

    c = HuggingFaceClient("hf_SECRETTOKEN123", {}, JsonCache(tmp_path), api=SimpleNamespace(model_info=boom),
                          download=lambda *a, **k: None, load_card=lambda *a, **k: None)
    with pytest.raises(LiveSourceError) as e:
        c.metadata("nope/nope")
    assert "repository not found" in str(e.value) and "hf_SECRET" not in str(e.value)


def test_hf_helpers():
    assert context_from_config({"max_position_embeddings": 131072}) == 131072
    assert context_from_config({"text_config": {"max_position_embeddings": 8192}}) == 8192
    assert context_from_config({"max_position_embeddings": 7}) is None
    assert "tool_calling" in card_capabilities("The model supports tool use via JSON.")


def test_hf_client_is_read_only():
    """The integration must never upload or modify repositories."""
    src = (ROOT / "src" / "modellens" / "live" / "huggingface.py").read_text()
    for forbidden in ("upload_", "create_repo", "delete_", "create_commit", "update_repo", "push_to_hub", "create_branch"):
        assert forbidden not in src, forbidden


# ================================================================== scoring integration
def bundle_for(models, records, index_max=70.0):
    b = LiveEvidenceBundle(aa_index_max=index_max, aa_fetched_at=NOW)
    for m in models:
        b.models[m.model_id] = ModelLiveEvidence(model_id=m.model_id)
    for mid, rec in records.items():
        b.models[mid].aa = parse_model(rec, NOW, AA_CFG["model_page_url"])
    return b


LIVE_CFG = {"scoring": {"benchmark_weight": 0.2, "fill_missing_prices": True, "fill_missing_latency_tier": True,
                        "fill_missing_context_window": True, "latency_tiers": {"fast_min_tps": 150, "medium_min_tps": 60}}}


def test_gap_filling_never_overrides_catalog_values():
    curated = _m("a", input_price_per_mtok=2.0, output_price_per_mtok=8.0, latency_tier="slow")
    blank = _m("b")
    b = bundle_for([curated, blank], {"a": aa_record("a", creator="OpenAI", pin=9, pout=9, tps=500),
                                      "b": aa_record("b", creator="OpenAI", pin=0.5, pout=2, tps=200, index=35)})
    s = build_live_scoring([curated, blank], b, LIVE_CFG)
    a2, b2 = s.models
    assert (a2.input_price_per_mtok, a2.output_price_per_mtok, a2.latency_tier) == (2.0, 8.0, "slow")
    assert (b2.input_price_per_mtok, b2.output_price_per_mtok, b2.latency_tier) == (0.5, 2.0, "fast")
    assert any("Artificial Analysis" in n for n in s.provenance["b"]) and "a" not in s.provenance
    assert s.benchmark == {"a": 50 / 70, "b": 0.5}
    assert latency_tier_from_speed(80, LIVE_CFG["scoring"]["latency_tiers"]) == "medium"
    assert latency_tier_from_speed(None, {}) is None


def test_missing_aa_match_scores_none_for_neutral_prior():
    s = build_live_scoring([_m("x")], bundle_for([_m("x")], {}), LIVE_CFG)
    assert s.benchmark["x"] is None and "no Artificial Analysis match" in s.benchmark_explanation["x"]


def test_ranking_cfg_adds_factor_and_accuracy_boost(demo_cfg):
    s = build_live_scoring([], LiveEvidenceBundle(), LIVE_CFG)
    rc = s.ranking_cfg(demo_cfg["ranking"])
    assert rc["default_weights"]["benchmark_evidence"] == 0.2
    assert "benchmark_evidence" in rc["priority_to_factor"]["accuracy_priority"]
    assert "benchmark_evidence" not in demo_cfg["ranking"]["default_weights"]  # original config untouched


def test_recommender_unchanged_without_live_and_extended_with_live(demo_cfg, store):
    from modellens.recommender import Recommender

    q = "I need a coding assistant. My budget is $40 per month and accuracy is very important."
    r = Recommender(demo_cfg, store)
    base = r.recommend(q)
    assert all("benchmark_evidence" not in [f.factor for f in c.factors] for c in base.ranked)
    recs = {m.model_id: aa_record(m.model_id, creator=m.provider, index=30 + 5 * i) for i, m in enumerate(store.models)}
    live = build_live_scoring(store.models, bundle_for(store.models, recs), LIVE_CFG)
    lv = r.recommend(q, live=live)
    for c in lv.ranked:
        names = [f.factor for f in c.factors]
        assert "benchmark_evidence" in names
        assert abs(sum(f.weight for f in c.factors) - 1.0) < 1e-3
        assert abs(sum(f.contribution for f in c.factors) - c.total_score) < 1e-3
    again = r.recommend(q)  # the live run must not leak into later research runs
    assert [(c.model_id, c.total_score) for c in again.ranked] == [(c.model_id, c.total_score) for c in base.ranked]


# ================================================================== Gemini: requirements
def test_requirements_are_grounded_in_the_prompt():
    q = "Coding agent with tool calling. Budget $600 a year. Accuracy is critical."
    g = GeminiRequirements(task_type="agent_development", monthly_budget_usd=50, accuracy_priority="high",
                           tool_calling_required=True, available_vram_gb=48, min_context_tokens=None)
    req = to_user_requirements(g, q, "gemini-x")
    assert req.monthly_budget_usd == 50  # 600 / 12 is a permitted conversion
    assert req.available_vram_gb is None  # invented: not in the prompt
    assert any("available_vram_gb=48" in u for u in req.unknown_requirements)
    assert "tool calling" in req.mandatory_constraints and "tool_calling" in req.required_capabilities
    assert req.extraction_method == "gemini:gemini-x"


def test_requirements_privacy_and_context_mapping():
    q = "Contracts are 400-page documents and must never leave our servers."
    g = GeminiRequirements(task_type="document_analysis", privacy_requirement="strict_offline", min_context_tokens=240000)
    req = to_user_requirements(g, q, "m")
    assert req.local_deployment_required is True and req.min_context_tokens == 240000
    assert any("context window" in c for c in req.mandatory_constraints)
    assert "budget not stated" in req.unknown_requirements


class FakeModels:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(parsed=out, text=out.model_dump_json(),
                               usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5))


def gem(tmp_path, outputs, **cfg):
    client = SimpleNamespace(models=FakeModels(outputs))
    svc = GeminiService("AQ.FAKEKEYFAKEKEYFAKEKEY123", {"model": "gemini-test", **cfg}, JsonCache(tmp_path), ROOT / "prompts", client=client)
    return svc, client.models


def test_gemini_extraction_uses_schema_and_cache(tmp_path):
    out = GeminiRequirements(task_type="coding", monthly_budget_usd=20, cost_priority="high")
    svc, fake = gem(tmp_path, [out])
    req, raw, cached = svc.extract_requirements("Cheap coding help, $20 per month")
    assert req.task_type == "coding" and req.monthly_budget_usd == 20 and not cached
    assert fake.calls[0][2].response_schema is GeminiRequirements and fake.calls[0][2].response_mime_type == "application/json"
    req2, _, cached2 = svc.extract_requirements("Cheap coding help, $20 per month")
    assert cached2 and len(fake.calls) == 1  # identical prompt -> cache, no second API call


def test_gemini_call_cap_and_sanitised_errors(tmp_path):
    class APIError(Exception):
        code = 429

    svc, _ = gem(tmp_path, [APIError("quota for key AQ.FAKEKEYFAKEKEYFAKEKEY123")], max_calls_per_session=5)
    with pytest.raises(GeminiUnavailable) as e:
        svc.extract_requirements("anything")
    assert "rate limit" in str(e.value) and "FAKEKEY" not in str(e.value)
    capped, _ = gem(tmp_path / "2", [], max_calls_per_session=0)
    with pytest.raises(GeminiUnavailable, match="limit"):
        capped.extract_requirements("other")


def test_advisor_falls_back_to_rules_when_gemini_fails(demo_cfg, store, tmp_path):
    from modellens.live.advisor import LiveAdvisor
    from modellens.recommender import Recommender

    svc, _ = gem(tmp_path, [RuntimeError("boom")])
    adv = LiveAdvisor(demo_cfg, Recommender(demo_cfg, store), cache=JsonCache(tmp_path / "c"), gemini=svc,
                      aa=ArtificialAnalysisClient(None, AA_CFG, JsonCache(tmp_path / "aa")),
                      hf=HuggingFaceClient(None, {}, JsonCache(tmp_path / "hf")))
    req, source, raw, err = adv.requirements("coding assistant, budget $30 per month", {"latency_priority": "high"}, True)
    assert source == "rule_based" and err and req.latency_priority == "high"


# ================================================================== Gemini: grounded explanations
PACK = {"top_models": [{"model_id": "a", "model_name": "Alpha 2.5", "total_score": 0.61, "estimated_monthly_cost_usd": 12.5,
                        "artificial_analysis": {"intelligence_index": 57, "output_tokens_per_second": 143}},
                       {"model_id": "b", "model_name": "Beta", "total_score": 0.55, "factors": [{"weight": 0.35}]}]}
VALID = {"AA:alpha", "SCORE:a", "CAT:a", "SCORE:b"}


def test_grounding_numbers():
    assert check_numbers("Alpha 2.5 scores 57 [AA:alpha] at $12.50/month and 143 tok/s; top 3.", PACK, ["Alpha 2.5"]) == []
    assert check_numbers("weighted 35% on capability", PACK, []) == []
    assert check_numbers("It scores 88 on GPQA", PACK, []) == ["88"]
    assert check_numbers("costs $9.99", PACK, []) == ["$9.99"]


def test_citation_filter_handles_groups_and_unknown_ids():
    text, used, removed = filter_citations("x [CAT:a, AA:fake] y [SCORE:b] z [EV:nope]", VALID)
    assert text == "x [CAT:a] y [SCORE:b] z " and used == ["CAT:a", "SCORE:b"] and removed == ["AA:fake", "EV:nope"]


def _expl(why):
    return GeminiExplanation(summary="Alpha 2.5 ranks first [SCORE:a].",
                             models=[ModelExplanation(model_id="a", headline="Best", why_recommended=why),
                                     ModelExplanation(model_id="zzz", headline="invented model", why_recommended="")])


def test_explanation_accepted_when_grounded(tmp_path):
    svc, _ = gem(tmp_path, [_expl("Index 57 [AA:alpha], $12.5/month [CAT:a, AA:bogus].")])
    out = svc.explain("q", PACK, VALID, ["Alpha 2.5", "Beta"])
    ids = [m["model_id"] for m in out["explanation"]["models"]]
    assert ids == ["a"]  # a model outside the ranking is dropped
    assert out["citations_removed"] == ["AA:bogus"] and "AA:alpha" in out["citations_used"]


def test_explanation_rejected_when_it_invents_a_number(tmp_path):
    svc, _ = gem(tmp_path, [_expl("It scores 91.3 on SWE-bench [AA:alpha].")])
    with pytest.raises(GeminiUnavailable, match="91.3"):
        svc.explain("q", PACK, VALID, ["Alpha 2.5", "Beta"])


# ================================================================== orchestration on the demo fixture
def test_live_advisor_end_to_end_with_mocks(demo_cfg, store, tmp_path):
    from modellens.live.advisor import LiveAdvisor
    from modellens.recommender import Recommender

    recs = [aa_record(m.model_id, creator=m.provider, index=40 + i) for i, m in enumerate(store.models)]
    http = mock_http(lambda r: httpx.Response(200, json=page(recs, 1, False)))
    aa = ArtificialAnalysisClient(FAKE_KEY, AA_CFG, JsonCache(tmp_path / "aa"), http=http, sleep=lambda s: None)
    gx = GeminiRequirements(task_type="coding", monthly_budget_usd=40, accuracy_priority="high")
    svc, fake = gem(tmp_path / "g", [gx, RuntimeError("explanation down")])
    adv = LiveAdvisor(demo_cfg, Recommender(demo_cfg, store), cache=JsonCache(tmp_path / "c"), gemini=svc, aa=aa,
                      hf=HuggingFaceClient(None, {}, JsonCache(tmp_path / "hf")))
    res = adv.run("Coding assistant, $40 per month, accuracy is very important.")
    assert res.requirements_source.startswith("gemini:gemini-test")
    assert res.rec.ranked and len(res.pack["top_models"]) <= 3
    assert sum(1 for e in res.bundle.models.values() if e.aa) == len(store.models)
    assert res.explanation is None and "Gemini (explanation)" in res.errors and res.template_explanation
    top = res.pack["top_models"][0]
    assert top["artificial_analysis"]["citation"] in res.citations and f"CAT:{top['model_id']}" in res.citations
    assert check_numbers(res.template_explanation, res.pack, [m.model_name for m in store.models]
                         + [m.provider for m in store.models]) == []


def test_live_advisor_survives_all_services_down(demo_cfg, store, tmp_path):
    from modellens.live.advisor import LiveAdvisor
    from modellens.recommender import Recommender

    aa = ArtificialAnalysisClient(FAKE_KEY, AA_CFG, JsonCache(tmp_path / "aa"),
                                  http=mock_http(lambda r: httpx.Response(500)), sleep=lambda s: None)
    adv = LiveAdvisor(demo_cfg, Recommender(demo_cfg, store), cache=JsonCache(tmp_path / "c"),
                      gemini=GeminiService(None, {}, JsonCache(tmp_path / "g"), ROOT / "prompts"), aa=aa,
                      hf=HuggingFaceClient(None, {}, JsonCache(tmp_path / "hf")))
    res = adv.run("cheap customer support bot for thousands of tickets per day")
    assert res.rec.ranked and res.requirements_source == "rule_based"
    assert "Artificial Analysis" in res.errors and "Gemini (requirements)" in res.errors
    for c in res.rec.ranked:
        bf = next(f for f in c.factors if f.factor == "benchmark_evidence")
        assert bf.missing and bf.score == 0.5  # neutral prior, flagged


def test_empty_query_rejected(demo_cfg, store, tmp_path):
    from modellens.live.advisor import LiveAdvisor
    from modellens.recommender import Recommender

    adv = LiveAdvisor(demo_cfg, Recommender(demo_cfg, store), cache=JsonCache(tmp_path))
    with pytest.raises(ValueError):
        adv.run("   ")


# ================================================================== credentials, redaction, freshness, cache
def test_credentials_env_then_streamlit_secrets(monkeypatch):
    from modellens.live import credentials as cr

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(cr, "_streamlit_secret", lambda n: "hf_fromsecrets123" if n == "HF_TOKEN" else None)
    assert cr.get_credential("HF_TOKEN") == "hf_fromsecrets123"
    monkeypatch.setenv("HF_TOKEN", "hf_fromenv12345")
    assert cr.get_credential("HF_TOKEN") == "hf_fromenv12345"
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaAliasKey")
    assert cr.get_credential("GEMINI_API_KEY") == "AIzaAliasKey"
    st = cr.credential_status()
    assert set(st) == {"Google Gemini", "Artificial Analysis", "Hugging Face"} and all(isinstance(v, bool) for v in st.values())


def test_redaction_patterns_and_configured_values(monkeypatch):
    from modellens.utils.logging import redact

    monkeypatch.setenv("ARTIFICIAL_ANALYSIS_API_KEY", "custom-secret-value-xyz")
    out = redact("a aa_ABCDEFGH12345 b AQ.FakeTestKeyZZabcdefghijklmn c hf_abcdefghijk d custom-secret-value-xyz "
                 "x-api-key: zzz")
    for leaked in ("aa_ABCDEFGH", "AQ.FakeTest", "hf_abcdefghijk", "custom-secret-value-xyz", "zzz"):
        assert leaked not in out


def test_freshness_levels():
    assert freshness(NOW - timedelta(hours=2), now=NOW)[0] == "fresh"
    assert freshness(NOW - timedelta(days=3), now=NOW)[0] == "aging"
    assert freshness(NOW - timedelta(days=30), now=NOW)[0] == "stale"
    assert freshness(None)[0] == "unknown"
    assert date_freshness((NOW - timedelta(days=400)).date(), now=NOW)[0] == "stale"


def test_json_cache_ttl(tmp_path):
    c = JsonCache(tmp_path)
    c.set("ns", "k", {"v": 1}, fetched_at=NOW - timedelta(hours=5))
    assert c.get("ns", "k", ttl_hours=1) is None
    assert c.get("ns", "k", ttl_hours=None)[0] == {"v": 1}


def test_no_credentials_in_tracked_config_or_example():
    """The repository must contain placeholders only."""
    import re

    pat = re.compile(r"(AQ\.[0-9A-Za-z_\-]{20,}|aa_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_\-]{20,})")
    for p in [ROOT / ".env.example", *(ROOT / "config").glob("*.yaml"), *(ROOT / "src" / "modellens" / "live").glob("*.py")]:
        assert not pat.search(p.read_text()), p
    assert "AAMetrics" in AAMetrics.__name__
