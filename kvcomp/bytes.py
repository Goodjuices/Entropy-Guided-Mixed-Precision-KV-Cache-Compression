"""Byte accounting. Owner: Member D (initial version written by Member A for integration).

Cost model (Proposal, Step 4): INT8 / INT4 numbers are stored in groups of
`group_size`; each group also stores an FP16 scale and an FP16 zero point
(32 extra bits per group). So with group_size = 32:
    FP16 -> 16 bits per number
    INT8 ->  8 + 32/32 = 9 bits per number
    INT4 ->  4 + 32/32 = 5 bits per number
"""

META_BITS_PER_GROUP = 32  # FP16 scale + FP16 zero point
PRECISIONS = (16, 8, 4)


def bits_per_number(precision: int, group_size: int = 32) -> float:
    if precision == 16:
        return 16.0
    if precision in (8, 4, 2):
        return precision + META_BITS_PER_GROUP / group_size
    raise ValueError(f"unsupported precision {precision}")


def cost_units(precision: int, group_size: int = 32) -> float:
    """Cost of one token (K and V, one head) relative to FP16. FP16 = 1.0, INT8 = 9/16, INT4 = 5/16."""
    return bits_per_number(precision, group_size) / 16.0


def pair_bytes(head_dim: int) -> int:
    """Bytes of one FP16 K/V pair for one head: Key + Value, head_dim numbers each, 2 bytes per number."""
    return 2 * head_dim * 2


def full_cache_units(n_layers: int, n_kv_heads: int, n_tokens: int) -> int:
    return n_layers * n_kv_heads * n_tokens

def exact_tier_units(n_tokens: int, precision: int, head_dim: int = 128, group_size: int = 32) -> float:
    """Exact cost (relative to FP16 pairs) of `n_tokens` tokens of one head stored at `precision`,
    counting the FP16 scale + zero point of every group that really exists.

    Values are quantized per token (head_dim/group_size groups per token). Keys are quantized per channel
    (groups of `group_size` tokens per channel), so a tier whose size is not a multiple of `group_size`
    pays for one partly filled group per channel. `cost_units(p) * n_tokens` ignores that.
    """
    if n_tokens == 0:
        return 0.0
    if precision == 16:
        return float(n_tokens)
    if head_dim % group_size:
        raise ValueError("head_dim must be divisible by group_size")
    n_groups_k = head_dim * -(-n_tokens // group_size)          # ceil(n / g) groups per channel
    n_groups_v = n_tokens * (head_dim // group_size)
    bits = 2 * n_tokens * head_dim * precision + (n_groups_k + n_groups_v) * META_BITS_PER_GROUP
    return bits / (2 * head_dim * 16)
