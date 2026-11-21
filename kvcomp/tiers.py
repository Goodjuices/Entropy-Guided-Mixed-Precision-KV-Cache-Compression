"""Precision tiers inside one head (Component B). Owner: Member A.

Pure Python, no torch. Given a head's byte budget (in FP16-pair units) and the
byte shares (f16, f8, f4), decide how many candidate tokens are stored in
FP16, INT8 and INT4. The top-ranked tokens go to FP16, the next to INT8, the
next to INT4, the rest are evicted.

Example from the proposal: budget 256 units, shares 50/25/25, group size 32
    FP16: 0.50 * 256 / 1     = 128 tokens
    INT8: 0.25 * 256 / (9/16) = 113 tokens
    INT4: 0.25 * 256 / (5/16) = 204 tokens   -> 445 tokens instead of 256
"""
import math

from .bytes import cost_units

_EPS = 1e-9


def tier_counts(budget_units, n_candidates, shares, group_size=32):
    """Return (n16, n8, n4) for one head. Their total cost never exceeds budget_units."""
    n = int(n_candidates)
    if n <= 0 or budget_units <= 0:
        return 0, 0, 0
    # Enough budget to keep every candidate in FP16: no reason to quantize.
    if budget_units + _EPS >= n:
        return n, 0, 0
    f16, f8, f4 = shares
    n16 = math.floor(f16 * budget_units / cost_units(16, group_size) + _EPS)
    n8 = math.floor(f8 * budget_units / cost_units(8, group_size) + _EPS)
    n4 = math.floor(f4 * budget_units / cost_units(4, group_size) + _EPS)
    # Fewer candidates than slots: fill the higher-precision tiers first.
    n16 = min(n16, n)
    n8 = min(n8, n - n16)
    n4 = min(n4, n - n16 - n8)
    return n16, n8, n4


def units_used(n16, n8, n4, group_size=32):
    return n16 * cost_units(16, group_size) + n8 * cost_units(8, group_size) + n4 * cost_units(4, group_size)