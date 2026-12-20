"""Shared load measures for the load.* graders: loads between items from the logged contact forces.

Each item carries a contact sensor whose partners include every other item; the engine logs, per
physics step and partner, the normal contact force ON the sensor's item (world frame). An item j
that rests on item i presses it down: the force on i from j has a negative z component. The load on
i is the sum over j of that downward part, so it is the weight resting on i, shared between supports
exactly as the physics shares it and summed down each stack, plus any push passed down through what
rests on i. Side contacts (an item leaning on another) contribute only their vertical part.
"""
from __future__ import annotations

import numpy as np


def downward(ctx, item: str, partners: list[str]) -> np.ndarray:
    """(T, P) downward part (N, >= 0) of the contact force each partner presses ``item`` with."""
    f = ctx.log.contact_with(f"{item}_contact", partners)
    return np.clip(-f[..., 2], 0.0, None) if f.shape[1] else np.zeros((ctx.log.T, 0))


def sustained_max_cols(x: np.ndarray, n: int) -> np.ndarray:
    """Per column of x (T, K): the largest value that the column stays at or above for n consecutive
    samples; 0 for logs shorter than n."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    T, K = x.shape
    if K == 0:
        return np.zeros(0)
    if n <= 1:
        return x.max(axis=0) if T else np.zeros(K)
    if T < n:
        return np.zeros(K)
    # running minimum over n samples by doubling (log2 n passes of whole-array minima): O(T K log n)
    m, w = x.copy(), 1
    while w * 2 <= n:
        m = np.minimum(m[:-w], m[w:]) if w < len(m) else m[:0]
        w *= 2
    if w < n:
        r = n - w
        m = np.minimum(m[:-r], m[r:])
    return m.max(axis=0)
