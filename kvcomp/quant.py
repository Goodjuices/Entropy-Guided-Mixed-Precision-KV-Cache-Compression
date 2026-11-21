"""Simulated (fake) quantization. Owner: Member D (initial version written by Member A for integration).

Quantize -> dequantize in place of real low-bit storage: accuracy matches real
INT8/INT4 storage, memory is reported from the byte model in bytes.py.

Asymmetric min-max quantization per group:
    scale = (max - min) / (2^bits - 1),  q = round((x - min) / scale),  x_hat = q * scale + min
scale and min (the zero point) are rounded to FP16 because that is how they would be stored.
"""
import torch


@torch.no_grad()
def fake_quant(x, bits, group_size=32, axis="token"):
    """Quantize-dequantize a [n_tokens, head_dim] matrix.

    axis="token":   each group = `group_size` consecutive channels of one token (per-token, used for Values).
    axis="channel": each group = `group_size` consecutive tokens of one channel (per-channel, KIVI, used for Keys).
    Rows are expected in position order. Returns a tensor with x's shape and dtype.
    """
    if bits >= 16 or x.numel() == 0:
        return x
    if x.dim() != 2:
        raise ValueError("expected [n_tokens, head_dim]")
    n, d = x.shape
    xf = x.float()

    if axis == "token":
        if d % group_size != 0:
            raise ValueError(f"head_dim {d} not divisible by group_size {group_size}")
        g = xf.view(n, d // group_size, group_size)
        dim = -1
    elif axis == "channel":
        pad = (-n) % group_size
        if pad:  # repeat the last row: does not change the last group's min / max
            xf = torch.cat([xf, xf[-1:].expand(pad, d)], dim=0)
        g = xf.view(-1, group_size, d)
        dim = 1
    else:
        raise ValueError(f"unknown axis {axis!r}")

    qmax = 2 ** bits - 1
    mn = g.amin(dim=dim, keepdim=True)
    mx = g.amax(dim=dim, keepdim=True)
    scale = ((mx - mn) / qmax).half().float()
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))  # constant group: q = 0, x_hat = min exactly
    mn = mn.half().float()
    q = torch.round((g - mn) / scale).clamp_(0, qmax)
    out = (q * scale + mn).reshape(-1, d)[:n]
    return out.to(x.dtype)