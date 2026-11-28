"""Custom attention function registered with HuggingFace transformers. Owner: Member A.

It behaves exactly like SDPA attention, plus two extra modes:
  * "capture": during prefill, compute the observation-window scores of every
    layer (needs the post-RoPE Queries, which only exist inside attention).
  * "masked":  during decoding, hide evicted tokens with a per-KV-head mask.
    Nothing is removed from the cache, so positions and RoPE stay unchanged.

Usage: call `register()` once, then load the model with attn_implementation="kvcomp".
Requires transformers >= 4.53 (AttentionInterface + AttentionMaskInterface).
"""
import torch
import torch.nn.functional as F

from .scoring import window_scores

ATTN_NAME = "kvcomp"


class KVCompState:
    """Global switch read by the attention function (batch size 1, one request at a time)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.mode = "off"        # "off" | "capture" | "masked"
        self.window = 32
        self.observation_span = None
        self.raw_scores = {}     # layer_idx -> [H_kv, N] float32
        self.keep = {}           # layer_idx -> [H_kv, N] bool

    def capture(self, layer, query, key, groups, scaling):
        if self.observation_span is None:
            width = min(self.window, query.shape[-2])
            scores = window_scores(query[..., -width:, :], key, groups, scaling)
        else:
            start, end = self.observation_span
            # Cropping Keys at end gives window_scores the original causal
            # positions for this span. Subsequent positions receive zero mass.
            scores = window_scores(query[..., start:end, :], key[..., :end, :], groups, scaling)
            scores = F.pad(scores, (0, key.shape[-2] - end))
        self.raw_scores[layer] = scores


STATE = KVCompState()


def _repeat_kv(x, n_rep):
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def kvcomp_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Signature expected by transformers' AttentionInterface.

    query [B, H_q, T, d], key / value [B, H_kv, S, d] (S includes the cache).
    Returns (attn_output [B, T, H_q, d], None).
    """
    layer = module.layer_idx
    _, h_q, q_len, d = query.shape
    h_kv, kv_len = key.shape[1], key.shape[2]
    n_rep = h_q // h_kv
    scaling = scaling if scaling is not None else d ** -0.5

    if STATE.mode == "capture" and q_len > 1:
        if kv_len != q_len:
            raise RuntimeError("capture mode expects the whole prompt in one forward pass with an empty cache")
        STATE.capture(layer, query, key, n_rep, scaling)

    mask = attention_mask
    if mask is not None:
        mask = mask[:, :, :, :kv_len]

    keep = STATE.keep.get(layer) if STATE.mode == "masked" else None
    if keep is not None:
        if q_len != 1:
            raise RuntimeError("masked mode supports one new token per step")
        n0 = keep.shape[1]
        head_keep = keep.repeat_interleave(n_rep, dim=0)                  # [H_q, n0]
        if kv_len > n0:  # tokens generated after compression are always visible
            head_keep = torch.cat(
                [head_keep, torch.ones(h_q, kv_len - n0, dtype=torch.bool, device=keep.device)], dim=1)
        head_keep = head_keep[None, :, None, :]                           # [1, H_q, 1, S]
        if mask is None:
            mask = head_keep
        elif mask.dtype == torch.bool:
            mask = mask & head_keep
        else:
            mask = torch.where(head_keep, mask, torch.tensor(float("-inf"), dtype=mask.dtype, device=mask.device))

    k = _repeat_kv(key, n_rep)
    v = _repeat_kv(value, n_rep)
    is_causal = mask is None and q_len > 1
    out = F.scaled_dot_product_attention(
        query, k, v, attn_mask=mask, dropout_p=0.0, scale=scaling, is_causal=is_causal)
    return out.transpose(1, 2).contiguous(), None


_REGISTERED = False


def register():
    """Register "kvcomp" as an attention implementation (and give it SDPA-style masks)."""
    global _REGISTERED
    if _REGISTERED:
        return
    try:
        from transformers import AttentionInterface
    except ImportError as e:
        raise ImportError("transformers >= 4.53 is required (AttentionInterface not found)") from e
    AttentionInterface.register(ATTN_NAME, kvcomp_attention)
    try:
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
        AttentionMaskInterface.register(ATTN_NAME, sdpa_mask)
    except ImportError:
        pass  # older versions build SDPA-style masks for custom implementations anyway