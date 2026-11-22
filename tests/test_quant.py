import pytest
import torch

from kvcomp.quant import fake_quant

AXES = ("token", "channel")
G = 32


def _groups(x, axis):
    """Yield (original_group, quantized_group_index) views so tests can compare group by group."""
    n, d = x.shape
    if axis == "token":
        return [(i, slice(j, j + G), None) for i in range(n) for j in range(0, d, G)]
    return [(slice(s, min(s + G, n)), c, None) for s in range(0, n, G) for c in range(d)]


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("n", [1, 31, 32, 33, 100])
def test_output_within_group_min_max(axis, bits, n):
    torch.manual_seed(0)
    x = torch.randn(n, 128) * 3
    y = fake_quant(x, bits, G, axis)
    assert y.shape == x.shape and y.dtype == x.dtype
    # scale / zero point are rounded to FP16, so allow a small tolerance (relative to the group range)
    for a, b, _ in _groups(x, axis):
        gx, gy = x[a, b], y[a, b]
        lo, hi = gx.min(), gx.max()
        tol = 2e-3 * max(hi.abs().item(), lo.abs().item(), 1e-6) + 2e-3 * (hi - lo).item()
        assert gy.min() >= lo - tol and gy.max() <= hi + tol


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("bits", [8, 4])
def test_constant_group_unchanged(axis, bits):
    x = torch.full((64, 128), 0.5)            # exactly representable in FP16
    assert torch.equal(fake_quant(x, bits, G, axis), x)
    x = torch.full((37, 128), 3.3)            # not representable: only FP16 rounding of the zero point
    assert (fake_quant(x, bits, G, axis) - x).abs().max() < 2e-3 * 3.3


@pytest.mark.parametrize("axis", AXES)
def test_int8_error_below_int4_error(axis):
    torch.manual_seed(1)
    x = torch.randn(200, 128)
    e8 = (fake_quant(x, 8, G, axis) - x).norm() / x.norm()
    e4 = (fake_quant(x, 4, G, axis) - x).norm() / x.norm()
    assert e8 < e4
    assert e8 < 0.01 and e4 < 0.15          # sanity ranges for Gaussian data


@pytest.mark.parametrize("n", [1, 5, 31, 33, 63, 65, 100])
def test_channel_axis_partial_last_group(n):
    torch.manual_seed(2)
    x = torch.randn(n, 128)
    y = fake_quant(x, 4, G, "channel")
    assert y.shape == x.shape and torch.isfinite(y).all()
    # the partial group must be quantized with its own min / max, not polluted by padding:
    # its error must be of the same size as for the full groups
    full = n - n % G
    if full and n % G:
        e_full = (y[:full] - x[:full]).abs().mean()
        e_part = (y[full:] - x[full:]).abs().mean()
        assert e_part < 3 * e_full + 1e-3


def test_channel_axis_groups_are_independent():
    x = torch.randn(64, 128)
    y1 = fake_quant(x, 4, G, "channel")
    x2 = x.clone()
    x2[32:] *= 100                              # change only the second group of tokens
    y2 = fake_quant(x2, 4, G, "channel")
    assert torch.equal(y1[:32], y2[:32])


def test_token_axis_requires_divisible_head_dim():
    with pytest.raises(ValueError):
        fake_quant(torch.randn(4, 100), 4, G, "token")


def test_passthrough_cases():
    x = torch.randn(10, 128)
    assert fake_quant(x, 16) is x
    assert fake_quant(torch.empty(0, 128), 4).numel() == 0


def test_dtype_preserved():
    x = torch.randn(40, 128).bfloat16()
    assert fake_quant(x, 4, G, "channel").dtype == torch.bfloat16


def test_known_limits_documented():
    """Not a failure of the code: FP16 scale / zero point limit the usable range. See docs notes."""
    x = torch.randn(32, 128) * 1e5               # beyond FP16 max (65504): zero point overflows
    assert not torch.isfinite(fake_quant(x, 4, G, "token")).all()
