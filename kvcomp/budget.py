"""Per-head budget allocation (Component A). Owner: Member A.

Pure numpy, no torch: easy to unit test.

Every KV head first gets its protected tokens (sinks + observation window) in
FP16. The rest of the total budget (the "shared" budget) is split across all
L x H_kv heads in proportion to exp(alpha * H), where H is the head's attention
entropy. alpha = 0 gives an equal split (SnapKV). A head never gets more than it
can use (its number of candidate tokens, all in FP16); the extra goes to the
other heads ("water filling").
"""
import numpy as np


def allocate_budgets(entropy, total_units, protected_units, caps, alpha):
    """Split the shared budget across heads.

    Args:
        entropy:          array [L, H] of attention entropies (nats).
        total_units:      total budget for the whole model, protected tokens included.
        protected_units:  units reserved per head for protected tokens (scalar or [L, H]).
        caps:             max useful units per head, i.e. number of candidate tokens (scalar or [L, H]).
        alpha:            entropy temperature; 0 = equal split.

    Returns:
        float array [L, H]: units for candidate tokens of each head (protected tokens NOT included).
        The sum never exceeds total_units - sum(protected_units).
    """
    entropy = np.asarray(entropy, dtype=np.float64)
    shape = entropy.shape
    protected = np.broadcast_to(np.asarray(protected_units, dtype=np.float64), shape)
    caps = np.broadcast_to(np.asarray(caps, dtype=np.float64), shape).ravel().copy()

    alloc = np.zeros(entropy.size)
    remaining = float(total_units) - protected.sum()
    if remaining <= 0:
        return alloc.reshape(shape)

    logits = alpha * entropy.ravel()
    weights = np.exp(logits - logits.max())          # numerically stable
    active = caps > 0

    # Water filling: give each active head its share; heads whose share exceeds
    # their cap are fixed at the cap and the rest is shared again.
    for _ in range(entropy.size + 1):
        if not active.any() or remaining <= 1e-9:
            break
        idx = np.flatnonzero(active)
        share = remaining * weights[idx] / weights[idx].sum()
        room = caps[idx] - alloc[idx]
        over = share >= room
        if not over.any():
            alloc[idx] += share
            remaining = 0.0
            break
        capped = idx[over]
        alloc[capped] = caps[capped]
        remaining -= room[over].sum()
        active[capped] = False

    return alloc.reshape(shape)