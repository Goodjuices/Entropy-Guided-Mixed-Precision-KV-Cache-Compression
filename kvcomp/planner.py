"""From raw scores to a precision map (Steps 2-4). Owner: Member A.

Output: for every layer a tensor `precision` of shape [H_kv, N] (int8) with
    16 = keep in FP16, 8 = keep in INT8, 4 = keep in INT4, 0 = evicted.

Token layout of a prompt of length N:
    [0, n_sink)            sinks             -> always FP16 (protected)
    [n_sink, N - w)        candidates        -> ranked by pooled score, tiered or evicted
    [N - w, N)             observation window-> always FP16 (protected)
"""
import numpy as np
import torch

from .budget import allocate_budgets
from .bytes import full_cache_units
from .scoring import head_entropy, pool_scores
from .tiers import tier_counts, units_used


def _layout(n_tokens, window, n_sink):
    w = min(window, n_tokens)
    s = min(n_sink, n_tokens - w)
    return s, n_tokens - w, w  # cand_start, cand_end, w


@torch.no_grad()
def build_plan(raw_scores, cfg, *, head_dim=None):
    """
    Args:
        raw_scores: list (one per layer) of float tensors [H_kv, N] from scoring.window_scores.
        cfg:        CompressConfig.
        head_dim:   KV vector length when exact packed bytes are requested.

    Returns:
        precision: list of int8 tensors [H_kv, N] (on the same device as the scores).
        stats:     dict with budget use, tokens per tier, entropies and budgets per head.
    """
    if cfg.exact_budget:
        if head_dim is None or head_dim < 1:
            raise ValueError("Exact budget requires the KV head dimension")
        if any(cfg.shares[1:]):
            if (cfg.key_quant_axis, cfg.value_quant_axis) != ("channel", "token"):
                raise ValueError("Exact budget requires per-channel Keys and per-token Values")
            if cfg.group_size < 1 or head_dim % cfg.group_size:
                raise ValueError("Quantization group size must divide the KV head dimension")
    else:
        head_dim = None

    n_layers = len(raw_scores)
    h_kv, n = raw_scores[0].shape
    device = raw_scores[0].device
    c0, c1, w = _layout(n, cfg.window, cfg.n_sink)
    n_cand = max(0, c1 - c0)
    n_protect = n - n_cand                       # sinks + window, per head

    total_units = n_layers * h_kv * cfg.budget_per_head
    full_units = full_cache_units(n_layers, h_kv, n)

    if n_cand > 0:
        entropy = torch.stack([head_entropy(s, c0, c1) for s in raw_scores]).cpu().numpy()  # [L, H]
    else:
        entropy = np.zeros((n_layers, h_kv))
    alloc = allocate_budgets(entropy, total_units, n_protect, n_cand, cfg.alpha)

    precision, counts = [], np.zeros((n_layers, h_kv, 3), dtype=np.int64)
    for l, raw in enumerate(raw_scores):
        prec = torch.zeros(h_kv, n, dtype=torch.int8, device=device)
        prec[:, :c0] = 16
        prec[:, c1:] = 16
        if n_cand > 0:
            pooled = pool_scores(raw.float(), cfg.pool_kernel)[:, c0:c1]
            order = torch.argsort(pooled, dim=-1, descending=True) + c0          # [H, n_cand]
            for h in range(h_kv):
                n16, n8, n4 = tier_counts(
                    alloc[l, h], n_cand, cfg.shares, cfg.group_size, head_dim=head_dim)
                counts[l, h] = (n16, n8, n4)
                prec[h, order[h, :n16]] = 16
                prec[h, order[h, n16:n16 + n8]] = 8
                prec[h, order[h, n16 + n8:n16 + n8 + n4]] = 4
        precision.append(prec)

    used = n_layers * h_kv * n_protect + sum(
        units_used(*counts[l, h], cfg.group_size, head_dim=head_dim)
        for l in range(n_layers) for h in range(h_kv))
    kept = n_layers * h_kv * n_protect + counts.sum()
    stats = {
        "n_tokens": n,
        "n_candidates": n_cand,
        "budget_units": total_units,
        "used_units": float(used),
        "full_units": full_units,
        "byte_ratio": float(used) / full_units,          # compressed / full cache
        "over_budget": bool(used > total_units + 1e-6),  # True only if protected tokens alone exceed the budget
        "kept_tokens_per_head": float(kept) / (n_layers * h_kv),
        "tier_tokens": {"fp16": int(counts[..., 0].sum() + n_layers * h_kv * n_protect),
                        "int8": int(counts[..., 1].sum()), "int4": int(counts[..., 2].sum())},
        "entropy": entropy.tolist(),                      # [L][H], for the RQ2-style analysis
        "head_budget_units": alloc.tolist(),              # [L][H], candidate units per head
    }
    return precision, stats