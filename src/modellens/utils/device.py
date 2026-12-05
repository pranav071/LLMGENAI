from __future__ import annotations

import gc
import platform


def resolve_device(pref: str = "auto") -> str:
    """auto -> cuda > mps > cpu. Falls back to cpu if torch is unavailable."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if pref and pref != "auto":
        if pref == "cuda" and not torch.cuda.is_available():
            return "cpu"
        if pref == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return "cpu"
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def hardware_info() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(), "machine": platform.machine()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
        info["mps"] = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except ImportError:
        info["torch"] = None
    return info


def free_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            try:
                torch.mps.empty_cache()
            except RuntimeError:
                pass
    except ImportError:
        pass
