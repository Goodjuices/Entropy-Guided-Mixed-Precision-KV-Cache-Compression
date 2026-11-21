"""Entropy-guided mixed-precision KV cache compression (ELEC/COMP 576 final project)."""
from .config import PRESETS, CompressConfig, make_config

__all__ = ["CompressConfig", "PRESETS", "make_config", "load_model", "generate", "build_plan"]


def __getattr__(name):
    # Lazy imports so that config / budget / tiers can be used without torch installed.
    if name in ("load_model", "generate"):
        from . import runner as _g
        return getattr(_g, name)
    if name == "build_plan":
        from .planner import build_plan
        return build_plan
    raise AttributeError(name)