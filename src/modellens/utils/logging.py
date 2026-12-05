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
    re.compile(r"(?i)(api[_-]?key|authorization|x-api-key)(['\"]?\s*[:=]\s*['\"]?)([^\s'\"]+)"),
]


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for pat in _SECRET_PATTERNS:
            if pat.groups == 3:
                msg = pat.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", msg)
            else:
                msg = pat.sub("[REDACTED]", msg)
        record.msg, record.args = msg, ()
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
