"""Task 4 (Member D): sinks and the observation window are always FP16 in the precision map.

Uses planner.build_plan on random scores, so no model is needed. Covers very short prompts
(N <= window + n_sink), the boundary N = window + n_sink and one below it, checks that no token is
counted twice in the stats, and that used_units never exceeds budget_units for all presets.
"""
import pytest
import torch

from kvcomp.config import PRESETS, make_config
from kvcomp.planner import build_plan

N_LAYERS, H_KV = 3, 2
METHODS = [m for m in PRESETS if PRESETS[m].get("enabled")]


def _scores(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.rand(H_KV, n, generator=g) for _ in range(N_LAYERS)]


def _protected_mask(n, window, n_sink):
    w = min(window, n)
    s = min(n_sink, n - w)
    mask = torch.zeros(n, dtype=torch.bool)
    mask[:s] = True
    mask[n - w:] = True
    return mask


def _lengths(cfg):
    edge = cfg.window + cfg.n_sink
    return sorted({1, 2, cfg.n_sink, cfg.window - 1, cfg.window, cfg.window + 1,
                   edge - 1, edge, edge + 1, edge + 50, 600, 3000})


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("budget", [512, 1024])
def test_protected_tokens_always_fp16(method, budget):
    cfg = make_config(method, budget_per_head=budget)
    for n in _lengths(cfg):
        precision, _ = build_plan(_scores(n, seed=n), cfg)
        mask = _protected_mask(n, cfg.window, cfg.n_sink)
        for prec in precision:
            assert prec.shape == (H_KV, n)
            assert (prec[:, mask] == 16).all(), f"N={n}: a protected token is not FP16"
            # the window is always the last min(w, N) tokens, the sinks always the first ones
            assert (prec[:, n - min(cfg.window, n):] == 16).all()
            assert (prec[:, :min(cfg.n_sink, max(0, n - cfg.window))] == 16).all()


@pytest.mark.parametrize("method", METHODS)
def test_short_prompts_keep_everything_in_fp16(method):
    cfg = make_config(method, budget_per_head=512)
    edge = cfg.window + cfg.n_sink
    for n in range(1, edge + 1):                  # N <= window + n_sink: no candidates at all
        precision, stats = build_plan(_scores(n, seed=n), cfg)
        assert stats["n_candidates"] == 0
        for prec in precision:
            assert (prec == 16).all(), f"N={n}"
        assert stats["tier_tokens"] == {"fp16": N_LAYERS * H_KV * n, "int8": 0, "int4": 0}
        assert stats["byte_ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("budget", [512, 1024])
def test_no_token_counted_twice(method, budget):
    """Stats per tier must equal what the precision map actually holds."""
    cfg = make_config(method, budget_per_head=budget)
    for n in _lengths(cfg):
        precision, stats = build_plan(_scores(n, seed=n + 1), cfg)
        p = torch.stack(precision)                # [L, H, N]
        assert set(p.unique().tolist()) <= {0, 4, 8, 16}
        assert stats["tier_tokens"]["fp16"] == int((p == 16).sum())
        assert stats["tier_tokens"]["int8"] == int((p == 8).sum())
        assert stats["tier_tokens"]["int4"] == int((p == 4).sum())
        assert stats["kept_tokens_per_head"] == pytest.approx(float((p > 0).sum()) / (N_LAYERS * H_KV))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("budget", [512, 1024])
def test_used_units_within_budget(method, budget):
    """With budget >= window + n_sink, the protected set fits and the total never exceeds the budget."""
    cfg = make_config(method, budget_per_head=budget)
    assert budget >= cfg.window + cfg.n_sink
    for n in _lengths(cfg):
        _, stats = build_plan(_scores(n, seed=n + 2), cfg)
        assert not stats["over_budget"]
        assert stats["used_units"] <= stats["budget_units"] + 1e-6, f"N={n}"
        assert stats["used_units"] <= stats["full_units"] + 1e-6


def test_protected_set_larger_than_budget_is_flagged():
    """Tiny budget: protected tokens alone exceed it; they stay FP16 and over_budget says so."""
    cfg = make_config("a_plus_b", budget_per_head=16)
    n = 500
    precision, stats = build_plan(_scores(n), cfg)
    mask = _protected_mask(n, cfg.window, cfg.n_sink)
    for prec in precision:
        assert (prec[:, mask] == 16).all()
        assert (prec[:, ~mask] == 0).all()        # nothing left for candidates
    assert stats["over_budget"]
