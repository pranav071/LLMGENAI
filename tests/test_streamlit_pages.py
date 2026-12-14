"""Headless render of every Streamlit page (demo mode, repository fixture) and one advisor submission.
Marked slow: needs the demo fixture in data/demo (built by `modellens demo`)."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["overview", "advisor", "comparison", "evidence_explorer", "three_way", "experiments", "annotation", "dataset"]

pytestmark = pytest.mark.slow


def _app(page: str, mode: str = "demo"):
    from streamlit.testing.v1 import AppTest

    # each page is a script; run it with the app directory on sys.path like `streamlit run` does
    script = f"""
import sys, os
sys.path.insert(0, {str(ROOT / 'app')!r}); os.chdir({str(ROOT / 'app')!r})
# reproduce a typical local .env (DEMO_MODE=true) for BOTH modes: research must come from the sidebar choice alone
os.environ["DEMO_MODE"] = "true"
os.environ.pop("MODELLENS_DATA_MODE", None)
exec(open({str(ROOT / 'app' / 'pages' / (page + '.py'))!r}).read())
"""
    return AppTest.from_string(script, default_timeout=180)


@pytest.mark.skipif(not (ROOT / "data" / "demo" / "catalog.jsonl").exists(), reason="demo fixture not built")
@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    at = _app(page)
    at.session_state["data_mode"] = "demo"
    at.run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.skipif(not (ROOT / "data" / "demo" / "catalog.jsonl").exists(), reason="demo fixture not built")
def test_advisor_submission_shows_recommendation():
    at = _app("advisor")
    at.session_state["data_mode"] = "demo"
    at.run()
    buttons = [b for b in at.button if "ecommend" in (b.label or "")]
    assert buttons, "recommend button not found"
    buttons[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "Recommended" in text or "recommend" in text.lower()


HAS_RESEARCH = (ROOT / "data" / "processed" / "pairs.jsonl").exists()


@pytest.mark.skipif(not HAS_RESEARCH, reason="research data bundle not present")
@pytest.mark.parametrize("page", PAGES)
def test_page_renders_in_research_mode(page):
    at = _app(page, "research")
    at.session_state["data_mode"] = "research"
    at.run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.skipif(not HAS_RESEARCH, reason="research data bundle not present")
def test_advisor_research_mode_recommendation():
    at = _app("advisor", "research")
    at.session_state["data_mode"] = "research"
    at.run()
    [b for b in at.button if "ecommend" in (b.label or "")][0].click().run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.skipif(not HAS_RESEARCH, reason="research data bundle not present")
def test_sidebar_research_mode_shows_real_counts_despite_demo_env():
    """Regression: DEMO_MODE=true in .env used to override the sidebar, so research mode showed the fixture
    (8 models / 22 claims / 218 pairs and 'Demo Provider' names)."""
    import json

    expected_pairs = sum(1 for _ in open(ROOT / "data" / "processed" / "pairs.jsonl"))
    expected_models = sum(1 for _ in open(ROOT / "data" / "processed" / "catalog.jsonl"))
    at = _app("overview", "research")
    at.session_state["data_mode"] = "research"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    metrics = {m.label: str(m.value) for m in at.metric}
    assert metrics["Claim–evidence pairs"] == str(expected_pairs)
    assert metrics["Model releases"] == str(expected_models)
    page = " ".join(str(m.value) for m in at.markdown) + " ".join(str(c.value) for c in at.caption)
    assert "Demo Provider" not in page and "synthetic fixture" not in page.lower()
    assert "research" in page and json  # caption names the loaded mode


@pytest.mark.skipif(not (ROOT / "data" / "processed" / "catalog.jsonl").exists(), reason="research catalog missing")
def test_live_advisor_page_offline_without_keys():
    """Live page with every credential blanked: no network, rule-based extraction, template explanation,
    and the page must never render a credential."""
    from streamlit.testing.v1 import AppTest

    script = f"""
import sys, os
for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ARTIFICIAL_ANALYSIS_API_KEY", "HF_TOKEN"):
    os.environ[k] = ""   # blank wins over .env (load_dotenv does not override)
sys.path.insert(0, {str(ROOT / 'src')!r})
import modellens.live.credentials as _cr
_cr._streamlit_secret = lambda name: None   # ignore any global ~/.streamlit/secrets.toml
sys.path.insert(0, {str(ROOT / 'app')!r}); os.chdir({str(ROOT / 'app')!r})
exec(open({str(ROOT / 'app' / 'pages' / 'live_advisor.py')!r}).read())
"""
    at = AppTest.from_string(script, default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("not configured" in m.value for m in at.markdown)
    [b for b in at.button if b.label == "Recommend"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Top" in s.value for s in at.subheader)
    rendered = " ".join(str(getattr(el, "value", "")) for el in [*at.markdown, *at.caption, *at.info, *at.warning])
    labels = " ".join(str(getattr(el, "label", "")) for el in [*at.toggle, *at.button, *at.expander])
    page = (rendered + labels).lower()  # candidate model names (e.g. "Gemini 3 Flash") are catalog data, allowed
    for phrase in ("google gemini", "use gemini", "to gemini", "gemini (", "gemini then", "with gemini", "gemini extracts"):
        assert phrase not in page, phrase


@pytest.mark.skipif(not (ROOT / "data" / "demo" / "catalog.jsonl").exists(), reason="demo fixture not built")
def test_sidebar_demo_mode_still_shows_fixture():
    at = _app("overview", "demo")
    at.session_state["data_mode"] = "demo"
    at.run()
    assert not at.exception
    page = " ".join(str(m.value) for m in at.markdown)
    assert "synthetic fixture" in page.lower()
