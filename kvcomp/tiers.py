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

from .bytes import cost_units, exact_tier_units

_EPS = 1e-9


def _exact_count(budget, bits, candidates, head_dim, group_size):
    low, high = 0, candidates + 1
    while low + 1 < high:
        mid = (low + high) // 2
        if exact_tier_units(mid, bits, head_dim, group_size) <= budget + _EPS:
            low = mid
        else:
            high = mid
    return low


def tier_counts(budget_units, n_candidates, shares, group_size=32, *, head_dim=None):
    """Return (n16, n8, n4) for one head. Their total cost never exceeds budget_units."""
    n = int(n_candidates)
    if n <= 0 or budget_units <= 0:
        return 0, 0, 0
    # Enough budget to keep every candidate in FP16: no reason to quantize.
    if budget_units + _EPS >= n:
        return n, 0, 0
    if head_dim is not None:
        counts = []
        remaining = n
        for bits, share in zip((16, 8, 4), shares):
            count = 0
            if share > 0 and remaining > 0:
                count = _exact_count(share * budget_units, bits, remaining, head_dim, group_size)
            counts.append(count)
            remaining -= count
        return tuple(counts)

    f16, f8, f4 = shares
    n16 = math.floor(f16 * budget_units / cost_units(16, group_size) + _EPS)
    n8 = math.floor(f8 * budget_units / cost_units(8, group_size) + _EPS)
    n4 = math.floor(f4 * budget_units / cost_units(4, group_size) + _EPS)
    # Fewer candidates than slots: fill the higher-precision tiers first.
    n16 = min(n16, n)
    n8 = min(n8, n - n16)
    n4 = min(n4, n - n16 - n8)
    return n16, n8, n4


def units_used(n16, n8, n4, group_size=32, *, head_dim=None):
    if head_dim is not None:
        return sum(exact_tier_units(n, bits, head_dim, group_size)
                   for n, bits in zip((n16, n8, n4), (16, 8, 4)))
    return n16 * cost_units(16, group_size) + n8 * cost_units(8, group_size) + n4 * cost_units(4, group_size)