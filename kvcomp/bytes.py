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