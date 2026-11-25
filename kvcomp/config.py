"""Compression settings and the five method presets used in the proposal.

All budgets are measured in "FP16-pair units": one unit is the cost of storing
one token's Key and Value for ONE KV head in FP16 (2 * head_dim * 2 bytes).
A head that keeps 512 tokens in FP16 therefore uses 512 units.
"""
from dataclasses import dataclass, asdict, replace
from typing import Tuple


@dataclass(frozen=True)
class CompressConfig:
    method: str = "full"
    enabled: bool = False                 # False = keep the full FP16 cache
    budget_per_head: int = 512            # average units per KV head, protected tokens included
    window: int = 32                      # observation window w = last w prompt tokens
    n_sink: int = 4                       # first tokens that are always kept
    pool_kernel: int = 7                  # max-pool kernel for selection scores (odd)
    alpha: float = 0.0                    # 0 = equal budgets (SnapKV); >0 = entropy budgets (A)
    shares: Tuple[float, float, float] = (1.0, 0.0, 0.0)  # byte shares for FP16 / INT8 / INT4 (B)
    group_size: int = 32                  # quantization group size
    key_quant_axis: str = "channel"       # Keys: per-channel groups (KIVI)
    value_quant_axis: str = "token"       # Values: per-token groups
    exact_budget: bool = False           # charge metadata for partial Key groups

    def __post_init__(self):
        if self.pool_kernel % 2 != 1:
            raise ValueError("pool_kernel must be odd")
        if abs(sum(self.shares) - 1.0) > 1e-6:
            raise ValueError(f"shares must sum to 1, got {self.shares}")
        if self.alpha < 0:
            raise ValueError("alpha must be >= 0")

    def to_dict(self):
        return asdict(self)


# The five methods compared in the proposal (Section 3, "Compared methods").
# alpha and shares here are defaults; tune alpha / window on the 20 tuning examples only.
PRESETS = {
    "full":     dict(enabled=False),
    "snapkv":   dict(enabled=True, alpha=0.0, shares=(1.0, 0.0, 0.0)),
    "a_only":   dict(enabled=True, alpha=0.5, shares=(1.0, 0.0, 0.0)),
    "b_only":   dict(enabled=True, alpha=0.0, shares=(0.5, 0.25, 0.25)),
    "a_plus_b": dict(enabled=True, alpha=0.5, shares=(0.5, 0.25, 0.25)),
}


def make_config(method: str, **overrides) -> CompressConfig:
    """make_config("a_plus_b", budget_per_head=1024, alpha=0.25)"""
    if method not in PRESETS:
        raise KeyError(f"unknown method {method!r}; choose from {list(PRESETS)}")
    base = CompressConfig(method=method, **PRESETS[method])
    return replace(base, **overrides) if overrides else base