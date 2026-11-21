"""Scoring of earlier tokens (Steps 1-2), shared by SnapKV and our method. Owner: Member A.

Shapes follow HuggingFace: query [B, H_q, T, d], key [B, H_kv, N, d].
Qwen2.5-1.5B: H_q = 12, H_kv = 2, so each KV head serves n_rep = 6 query heads.
Query head j belongs to KV head j // n_rep (same order as transformers' repeat_kv).
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def window_scores(query_obs, key, n_rep, scaling):
    """Attention mass each prompt token receives from the observation window.

    Args:
        query_obs: [1, H_q, w, d] post-RoPE Queries of the last w prompt tokens.
        key:       [1, H_kv, N, d] post-RoPE Keys of the whole prompt (N >= w).
        n_rep:     H_q // H_kv.
        scaling:   1 / sqrt(d).

    Returns:
        float32 tensor [H_kv, N]: for each KV head, the softmax attention weights
        from the w window Queries summed over the window and averaged over the
        n_rep Query heads of that group (raw scores, before pooling).
    """
    if query_obs.shape[0] != 1:
        raise ValueError("batch size must be 1")
    _, h_q, w, d = query_obs.shape
    _, h_kv, n, _ = key.shape
    assert h_q == h_kv * n_rep and n >= w

    # [1, H_kv, n_rep * w, d] -- groups query heads under their KV head, no K copy needed
    q = query_obs.float().reshape(1, h_kv, n_rep * w, d)
    k = key.float()
    logits = torch.matmul(q, k.transpose(-1, -2)) * scaling          # [1, H_kv, n_rep*w, N]
    logits = logits.view(1, h_kv, n_rep, w, n)

    # Causal mask inside the window: window row i sits at absolute position n - w + i
    rows = torch.arange(w, device=key.device).view(w, 1) + (n - w)
    cols = torch.arange(n, device=key.device).view(1, n)
    logits = logits.masked_fill(cols > rows, float("-inf"))

    probs = torch.softmax(logits, dim=-1)                              # [1, H_kv, n_rep, w, N]
    return probs.sum(dim=3).mean(dim=2)[0]                             # [H_kv, N]


def pool_scores(scores, kernel):
    """SnapKV max pooling: a peak also raises its neighbours. [H, N] -> [H, N]."""
    if kernel <= 1:
        return scores
    return F.max_pool1d(scores.unsqueeze(1), kernel_size=kernel, stride=1, padding=kernel // 2).squeeze(1)


def head_entropy(raw_scores, start, end):
    """Entropy (nats) of the normalized RAW scores over candidate positions [start, end).

    Sinks and the observation window are excluded: the sink tokens receive large
    attention in almost every head and would make all heads look alike.
    Returns float32 tensor [H].
    """
    s = raw_scores[:, start:end].float().clamp_min(0)
    p = s / s.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return -(p * torch.log(p.clamp_min(1e-12))).sum(dim=-1)