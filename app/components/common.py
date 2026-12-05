"""Shared helpers for the Streamlit app: config/data loading (cached), styling, banners, formatting."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:  # allow running without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

from modellens.config import load_config  # noqa: E402
from modellens.storage import DataStore  # noqa: E402
from modellens.utils.io import read_json  # noqa: E402
from modellens.utils.runs import latest_run, list_runs  # noqa: E402

CSS = """
<style>
  .block-container {padding-top: 2.2rem; max-width: 1280px;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  .ml-banner {border-radius: 8px; padding: 0.7rem 1rem; margin-bottom: 1rem; font-size: 0.92rem;}
  .ml-demo {background: #FFF4E5; border: 1px solid #F0B464; color: #5A3A00;}
  .ml-research {background: #E8F3EC; border: 1px solid #7DB892; color: #12401F;}
  .ml-card {border: 1px solid #E3E6EA; border-radius: 10px; padding: 1rem 1.1rem; background: #FFFFFF; height: 100%;}
  .ml-muted {color: #5F6B7A; font-size: 0.88rem;}
  .ml-pill {display:inline-block; padding: 0.1rem 0.55rem; border-radius: 999px; font-size: 0.78rem; margin-right: 0.3rem;
            border: 1px solid #D5DAE0; background: #F6F8FA; color: #2B3440;}
  .ml-pass {background:#E8F3EC; border-color:#7DB892; color:#12401F;}
  .ml-fail {background:#FDECEC; border-color:#E39A9A; color:#6B1414;}
  .ml-unknown {background:#FFF4E5; border-color:#F0B464; color:#5A3A00;}
  .ml-support {border-left: 4px solid #2E8B57; padding-left: 0.7rem; margin: 0.4rem 0;}
  .ml-contra {border-left: 4px solid #C0392B; padding-left: 0.7rem; margin: 0.4rem 0;}
  .ml-insuff {border-left: 4px solid #9AA5B1; padding-left: 0.7rem; margin: 0.4rem 0;}
  div[data-testid="stMetricValue"] {font-size: 1.6rem;}
</style>
"""

LABEL_CLASS = {"support": "ml-support", "contradiction": "ml-contra", "insufficient": "ml-insuff"}
STATUS_CLASS = {"pass": "ml-pass", "fail": "ml-fail", "unknown": "ml-unknown", "not_applicable": ""}


def setup_page(title: str) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)


@st.cache_resource(show_spinner=False)
def _cfg(mode: str) -> dict:
    return load_config(overrides={"data_mode": mode})


def current_mode() -> str:
    if "data_mode" not in st.session_state:
        st.session_state["data_mode"] = load_config()["data_mode"]
    return st.session_state["data_mode"]


def cfg() -> dict:
    return _cfg(current_mode())


@st.cache_resource(show_spinner="Loading dataset…")
def _store(mode: str) -> DataStore:
    return DataStore(_cfg(mode))


def store() -> DataStore:
    mode = current_mode()
    try:
        s = _store(mode)
    except Exception as e:  # SyntheticDataInResearchMode or unreadable data: show it, do not fall back
        st.error(f"Could not load **{mode}** data: {e}")
        st.stop()
    if s.mode != mode or (mode == "research" and s.is_synthetic):
        st.error(f"Data-mode mismatch: selected **{mode}** but the loaded dataset is **{s.mode}** "
                 f"({s.paths.data_dir}). Refusing to show it.")
        st.stop()
    return s


@st.cache_resource(show_spinner="Loading recommender (retrieval index, predictions)…")
def _recommender(mode: str, system: str):
    from modellens.recommender import Recommender

    return Recommender(_cfg(mode), _store(mode), system=system)


def recommender(system: str = "full"):
    return _recommender(current_mode(), system)


def clear_caches() -> None:
    st.cache_resource.clear()
    st.cache_data.clear()


def banner() -> None:
    s = store()
    if s.is_synthetic:
        st.markdown('<div class="ml-banner ml-demo"><b>Demo mode — synthetic fixture.</b> Every model, source, claim, '
                    'label and metric here is fictional and exists only to exercise the pipeline. Nothing on these '
                    'pages is a real recommendation or research finding.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="ml-banner ml-research"><b>Research mode.</b> Data collected from the configured '
                    'sources; catalog entries without a verification date are shown as <i>unverified</i>. Alignment '
                    'measures agreement between statements, not truth.</div>', unsafe_allow_html=True)


def require_data() -> DataStore:
    s = store()
    if not s.exists():
        mode = current_mode()
        st.warning(f"No dataset found for **{mode}** mode.")
        st.code("python -m modellens.cli demo" if mode == "demo" else
                "python -m modellens.cli --mode research collect --source catalog   # then see README", language="bash")
        st.stop()
    return s


def sidebar() -> None:
    with st.sidebar:
        st.markdown(f"### {cfg()['app']['name']}")
        st.caption(cfg()["app"].get("tagline", "Task-aware, evidence-grounded model recommendation"))
        modes = ["demo", "research"]
        choice = st.radio("Data mode", modes, index=modes.index(current_mode()), horizontal=True,
                          help="demo = synthetic fixture; research = data/processed (real collected data)")
        if choice != current_mode():
            st.session_state["data_mode"] = choice
            st.rerun()
        if st.button("Reload data", width="stretch"):
            clear_caches()
            st.rerun()


def fmt(x, nd: int = 2, none: str = "—") -> str:
    if x is None:
        return none
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def fmt_usd(x) -> str:
    return "not estimated" if x is None else f"${x:,.2f}"


def pill(text: str, cls: str = "") -> str:
    return f'<span class="ml-pill {cls}">{text}</span>'


def not_evaluated(what: str, how: str) -> None:
    st.info(f"**Not evaluated** — {what}")
    st.code(how, language="bash")


def runs(experiment: str) -> list[dict]:
    root = store().paths.results
    return list_runs(root, experiment) if root.exists() else []


def latest(experiment: str) -> tuple[dict | None, dict | None]:
    m = latest_run(store().paths.results, experiment, current_mode()) if store().paths.results.exists() else None
    if m is None:
        return None, None
    return m, read_json(Path(m["_dir"]) / "metrics.json")


def aggregated_df():
    import pandas as pd

    rows = store().aggregated()
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    models = store().model_index
    df["provider"] = df["model_id"].map(lambda m: models[m].provider if m in models else None)
    df["model_name"] = df["model_id"].map(lambda m: models[m].model_name if m in models else m)
    return df
