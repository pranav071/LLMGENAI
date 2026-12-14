"""ModelLens AI — Streamlit front end.   Run:  streamlit run app/streamlit_app.py"""

from __future__ import annotations

import streamlit as st
from components.common import cfg, sidebar

st.set_page_config(page_title=cfg()["app"]["name"], page_icon="🔎", layout="wide")

pages = {
    "Recommend": [
        st.Page("pages/live_advisor.py", title="Live Evidence Advisor", icon=":material/travel_explore:", default=True),
        st.Page("pages/overview.py", title="Overview", icon=":material/home:"),
        st.Page("pages/advisor.py", title="AI Model Advisor", icon=":material/assistant:"),
        st.Page("pages/comparison.py", title="Model Comparison", icon=":material/compare:"),
    ],
    "Evidence": [
        st.Page("pages/evidence_explorer.py", title="Evidence Explorer", icon=":material/manage_search:"),
        st.Page("pages/three_way.py", title="Three-Way Alignment", icon=":material/change_history:"),
    ],
    "Research": [
        st.Page("pages/experiments.py", title="Research Experiments", icon=":material/science:"),
        st.Page("pages/annotation.py", title="Human Annotation", icon=":material/edit_note:"),
        st.Page("pages/dataset.py", title="Dataset Explorer", icon=":material/dataset:"),
    ],
}
nav = st.navigation(pages)
sidebar()
nav.run()
