from __future__ import annotations

import logging
import os
import re

_CONFIGURED = False
# Redact anything that looks like a credential before it reaches a log handler.
_SECRET_PATTERNS = [
    re.compile(r"(sk-[A-Za-z0-9_\-]{8,})"),
    re.compile(r"(hf_[A-Za-z0-9]{8,})"),
    re.compile(r"(gh[pousr]_[A-Za-z0-9]{8,})"),
    re.compile(r"(aa_[A-Za-z0-9]{8,})"),                 # Artificial Analysis
    re.compile(r"(AIza[0-9A-Za-z_\-]{20,})"),           # Google API key
    re.compile(r"(AQ\.[0-9A-Za-z_\-]{20,})"),           # Google AI Studio key (new format)
    re.compile(r"(?i)(api[_-]?key|authorization|x-api-key)(['\"]?\s*[:=]\s*['\"]?)([^\s'\"]+)"),
]


def redact(text: str) -> str:
    """Remove credential-looking substrings AND the literal values of configured secrets."""
    msg = str(text)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ARTIFICIAL_ANALYSIS_API_KEY", "HF_TOKEN", "OPENAI_API_KEY",
                 "ANTHROPIC_API_KEY", "GITHUB_TOKEN", "SEMANTIC_SCHOLAR_API_KEY", "REDDIT_CLIENT_SECRET"):
        v = os.environ.get(name)
        if v and len(v) >= 8:
            msg = msg.replace(v, "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        if pat.groups == 3:
            msg = pat.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", msg)
        else:
            msg = pat.sub("[REDACTED]", msg)
    return msg


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg, record.args = redact(record.getMessage()), ()
        return True


def get_logger(name: str = "modellens") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        level = os.environ.get("MODELLENS_LOG_LEVEL", "INFO").upper()
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        handler.addFilter(RedactingFilter())
        root = logging.getLogger("modellens")
        root.setLevel(level)
        root.addHandler(handler)
        root.propagate = False
        _CONFIGURED = True
    return logging.getLogger(name if name.startswith("modellens") else f"modellens.{name}")
