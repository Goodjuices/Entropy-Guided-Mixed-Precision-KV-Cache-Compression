"""Pure-Python tests for budget allocation and tier counts (no torch needed)."""
import numpy as np
import pytest

from kvcomp.budget import allocate_budgets
from kvcomp.bytes import cost_units, exact_tier_units
from kvcomp.config import make_config
from kvcomp.tiers import tier_counts, units_used


# ---------- bytes ----------
def test_cost_units():
    assert cost_units(16) == 1.0
    assert cost_units(8) == pytest.approx(9 / 16)
    assert cost_units(4) == pytest.approx(5 / 16)


# ---------- budget ----------
def test_alpha_zero_is_equal_split():
    ent = np.random.default_rng(0).uniform(2, 8, size=(28, 2))
    alloc = allocate_budgets(ent, total_units=28 * 2 * 512, protected_units=36, caps=10_000, alpha=0.0)
    assert np.allclose(alloc, 512 - 36)


def test_total_never_exceeds_budget():
    rng = np.random.default_rng(1)
    for _ in range(50):
        ent = rng.uniform(1, 9, size=(28, 2))
        total = 28 * 2 * int(rng.integers(64, 2048))
        alloc = allocate_budgets(ent, total, protected_units=36, caps=int(rng.integers(100, 5000)), alpha=1.0)
        assert alloc.sum() <= total - 28 * 2 * 36 + 1e-6
        assert (alloc >= 0).all()


def test_higher_entropy_gets_more():
    ent = np.array([[1.0, 3.0, 5.0]])
    alloc = allocate_budgets(ent, total_units=3000, protected_units=0, caps=10_000, alpha=0.5)
    assert alloc[0, 0] < alloc[0, 1] < alloc[0, 2]
    assert alloc.sum() == pytest.approx(3000)


def test_caps_redistribute():
    # one head wants almost everything but can only use 100; the rest goes to the others
    ent = np.array([[10.0, 0.0, 0.0]])
    alloc = allocate_budgets(ent, total_units=900, protected_units=0, caps=100, alpha=1.0)
    assert alloc[0, 0] == pytest.approx(100)
    # the other two are also capped at 100 -> 600 units stay unused, never over-assigned
    assert alloc.sum() == pytest.approx(300)


def test_caps_partial():
    ent = np.array([[10.0, 0.0, 0.0]])
    alloc = allocate_budgets(ent, total_units=900, protected_units=0, caps=500, alpha=1.0)
    assert alloc[0, 0] == pytest.approx(500)
    assert alloc[0, 1] == pytest.approx(200) and alloc[0, 2] == pytest.approx(200)


def test_protected_exceeds_budget():
    alloc = allocate_budgets(np.ones((2, 2)), total_units=10, protected_units=36, caps=1000, alpha=0.5)
    assert (alloc == 0).all()


# ---------- tiers ----------
def test_proposal_example():
    # Proposal Fig. 3b: 256 units, 50/25/25 -> 128 + 113 + 204 = 445 tokens
    assert tier_counts(256, 10_000, (0.5, 0.25, 0.25)) == (128, 113, 204)


def test_fp16_only_is_snapkv():
    assert tier_counts(476, 10_000, (1.0, 0.0, 0.0)) == (476, 0, 0)


def test_tiers_within_budget():
    rng = np.random.default_rng(2)
    for _ in range(200):
        b = float(rng.uniform(0, 3000))
        n = int(rng.integers(0, 5000))
        f = rng.dirichlet([1, 1, 1])
        n16, n8, n4 = tier_counts(b, n, tuple(f))
        assert units_used(n16, n8, n4) <= b + 1e-6
        assert n16 + n8 + n4 <= n
        assert min(n16, n8, n4) >= 0


def test_everything_fits_in_fp16():
    assert tier_counts(1000, 300, (0.5, 0.25, 0.25)) == (300, 0, 0)


def test_few_candidates_fill_top_tiers_first():
    # budget too small for 300 FP16 tokens but tier slots (128+113+204) exceed 300
    assert tier_counts(256, 300, (0.5, 0.25, 0.25)) == (128, 113, 59)


# ---------- config ----------
def test_presets():
    assert make_config("snapkv").alpha == 0 and make_config("snapkv").shares == (1.0, 0.0, 0.0)
    assert make_config("a_plus_b", budget_per_head=1024).budget_per_head == 1024
    with pytest.raises(ValueError):
        make_config("b_only", shares=(0.5, 0.5, 0.5))


@pytest.mark.parametrize("budget, counts", [(444, (222, 195, 352)), (956, (478, 423, 764))])
def test_exact_mixed_tiers_pay_partial_key_groups(budget, counts):
    shares = (0.5, 0.25, 0.25)
    averaged = tier_counts(budget, 10_000, shares)
    assert units_used(*averaged, head_dim=128) > budget
    exact = tier_counts(budget, 10_000, shares, head_dim=128)
    assert exact == counts
    assert units_used(*exact, head_dim=128) <= budget
    for bits, share, n in zip((16, 8, 4), shares, exact):
        assert exact_tier_units(n, bits, 128) <= share * budget
        assert exact_tier_units(n + 1, bits, 128) > share * budget
