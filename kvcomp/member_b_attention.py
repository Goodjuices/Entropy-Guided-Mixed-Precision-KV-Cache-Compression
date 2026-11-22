"""Optional bounded-memory prefill for MPS/CPU. Owner: Member B.

Chunk QUERY rows only; every row still attends to its complete causal history.
The KV cache and rotary positions are unchanged. This is not input truncation
or chunked compression. It avoids MPS SDPA's quadratic temporary allocation.
"""
from functools import partial

import torch
import torch.nn.functional as F

from .attention import STATE, _repeat_kv, kvcomp_attention
from .scoring import window_scores

ATTN_NAME = 'kvcomp_b_chunked'


def chunked_attention(module, query, key, value, attention_mask, dropout=0.0,
                      scaling=None, chunk_size=128, **kwargs):
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    n = query.shape[-2]
    if n == 1:
        return kvcomp_attention(module, query, key, value, attention_mask,
                                dropout=dropout, scaling=scaling, **kwargs)
    if n != key.shape[-2] or query.shape[0] != 1:
        raise ValueError('Chunked prefill requires one complete prompt with an empty cache')
    if STATE.mode == 'masked':
        raise ValueError('Masked decoding supports one token per step')
    groups = query.shape[1] // key.shape[1]
    scale = scaling if scaling is not None else query.shape[-1] ** -0.5
    if STATE.mode == 'capture':
        w = min(STATE.window, n)
        STATE.raw_scores[module.layer_idx] = window_scores(query[:, :, -w:], key, groups, scale)
    k, v = _repeat_kv(key, groups), _repeat_kv(value, groups)
    result = torch.empty_like(query)
    cols = torch.arange(n, device=query.device)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        causal = cols[None, :] <= torch.arange(start, end, device=query.device)[:, None]
        mask = causal[None, None]
        if attention_mask is not None:
            existing = attention_mask[..., :n]
            if existing.shape[-2] != 1:
                existing = existing[..., start:end, :]
            mask = mask & existing if existing.dtype == torch.bool else existing.masked_fill(~mask, float('-inf'))
        result[:, :, start:end] = F.scaled_dot_product_attention(
            query[:, :, start:end], k, v, attn_mask=mask, dropout_p=0.0,
            is_causal=False, scale=scale)
    return result.transpose(1, 2).contiguous(), None


def register_chunked(chunk_size=128):
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    AttentionInterface.register(ATTN_NAME, partial(chunked_attention, chunk_size=chunk_size))
    AttentionMaskInterface.register(ATTN_NAME, sdpa_mask)
    return ATTN_NAME
