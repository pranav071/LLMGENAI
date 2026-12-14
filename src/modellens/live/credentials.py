"""Credential lookup for the three live services: environment / .env first, then Streamlit secrets.

Values are returned only to the client that sends them to their own service. Nothing here logs,
prints or returns a credential to the UI: ``credential_status`` exposes booleans only.
"""

from __future__ import annotations

import os

LIVE_CREDENTIALS = {
    "GEMINI_API_KEY": "Google Gemini",
    "ARTIFICIAL_ANALYSIS_API_KEY": "Artificial Analysis",
    "HF_TOKEN": "Hugging Face",
}
ALIASES = {"GEMINI_API_KEY": ("GOOGLE_API_KEY",)}


def _streamlit_secret(name: str) -> str | None:
    """Read st.secrets without creating a hard dependency on Streamlit (CLI / tests run without it).
    Accessing st.secrets when no secrets.toml exists raises; that simply means 'not configured'."""
    try:
        import streamlit as st

        v = st.secrets.get(name)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - no secrets file / not running under Streamlit
        return None
    return str(v) if v else None


def get_credential(name: str) -> str | None:
    for key in (name, *ALIASES.get(name, ())):
        v = os.environ.get(key)
        if v and v.strip():
            return v.strip()
    for key in (name, *ALIASES.get(name, ())):
        v = _streamlit_secret(key)
        if v and v.strip():
            return v.strip()
    return None


def credential_status() -> dict[str, bool]:
    """Service name -> configured? (booleans only; safe to display)."""
    return {label: get_credential(name) is not None for name, label in LIVE_CREDENTIALS.items()}
