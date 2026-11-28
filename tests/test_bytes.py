import math

import pytest

from kvcomp.bytes import (bits_per_number, cost_units, exact_tier_units, full_cache_units, pair_bytes)


def test_cost_units():
    assert cost_units(16) == 1.0
    assert cost_units(8) == pytest.approx(9 / 16)
    assert cost_units(4) == pytest.approx(5 / 16)
    assert bits_per_number(8) == 9 and bits_per_number(4) == 5
    assert cost_units(4, group_size=64) == pytest.approx((4 + 0.5) / 16)
    with pytest.raises(ValueError):
        cost_units(3)


def test_pair_and_full_cache():
    assert pair_bytes(128) == 512
    assert full_cache_units(28, 2, 10_000) == 560_000
    # proposal, Fig. 1: 10,000 tokens of Qwen2.5-1.5B in FP16 = 273 MiB
    assert full_cache_units(28, 2, 10_000) * pair_bytes(128) / 2**20 == pytest.approx(273.4, abs=0.1)
    # capped budgets in Fig. 1: 1024 / 512 pairs per head -> 28 / 14 MiB
    assert 28 * 2 * 1024 * pair_bytes(128) / 2**20 == pytest.approx(28)
    assert 28 * 2 * 512 * pair_bytes(128) / 2**20 == pytest.approx(14)


def test_proposal_example_128_113_204():
    budget = 256
    f16, f8, f4 = 0.50, 0.25, 0.25
    n16 = math.floor(budget * f16 / cost_units(16))
    n8 = math.floor(budget * f8 / cost_units(8))
    n4 = math.floor(budget * f4 / cost_units(4))
    assert (n16, n8, n4) == (128, 113, 204)
    assert n16 + n8 + n4 == 445
    used = n16 * cost_units(16) + n8 * cost_units(8) + n4 * cost_units(4)
    assert used <= budget                        # rounding down never exceeds the budget


@pytest.mark.parametrize("budget", [512, 1024])
def test_rounding_never_exceeds_budget(budget):
    for f8 in (0.0, 0.1, 0.25, 0.4):
        for f4 in (0.0, 0.25, 0.3):
            f16 = 1 - f8 - f4
            if f16 < 0:
                continue
            ns = [math.floor(budget * f / cost_units(p)) for f, p in ((f16, 16), (f8, 8), (f4, 4))]
            used = sum(n * cost_units(p) for n, p in zip(ns, (16, 8, 4)))
            assert used <= budget + 1e-9


def test_exact_matches_model_when_tiers_are_multiples_of_group():
    for p in (8, 4):
        for n in (32, 64, 320):
            assert exact_tier_units(n, p) == pytest.approx(n * cost_units(p))
    assert exact_tier_units(100, 16) == 100 and exact_tier_units(0, 4) == 0


def test_partial_group_overhead_is_small_but_nonzero():
    """Keys are per-channel: a tier of n tokens pays for ceil(n/32) groups per channel."""
    for p in (8, 4):
        for n in (1, 5, 33, 113, 204):
            gap = exact_tier_units(n, p) - n * cost_units(p)
            assert 0 <= gap < 1.0                 # less than one FP16 token per tier per head
    # the proposal example: 113 INT8 + 204 INT4 tokens of a 256-unit head
    extra = (exact_tier_units(113, 8) - 113 * cost_units(8)) + (exact_tier_units(204, 4) - 204 * cost_units(4))
    assert 0 < extra < 2
    print(f"exact-vs-model gap for the proposal example: {extra:.3f} token-units of 256 ({extra/256:.3%})")
