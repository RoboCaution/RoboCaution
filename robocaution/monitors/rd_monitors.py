"""Force and score measures shared by the graders (NumPy, computed offline on the physics-step log)."""
from __future__ import annotations

import numpy as np


def peak_pair_force(force_matrix, dt, window=0.02):
    """Filtered peak force (N) of every contact pair.

    force_matrix: (T, P, 3), the force on one body from each partner (Isaac Lab ``force_matrix_w``).
    The magnitude is averaged over a sliding window of ``window`` seconds; returns the peak per partner
    (P,). Net forces would not do: the two fingers of a grasp push in opposite directions and cancel."""
    mag = np.linalg.norm(force_matrix, axis=-1)                # (T, P)
    n = max(1, int(round(window / dt)))
    kernel = np.ones(n) / n
    sm = np.stack([np.convolve(mag[:, j], kernel, mode="full")[: len(mag)]
                   for j in range(mag.shape[1])], axis=1)
    return sm.max(axis=0)


def rd_score(score, d, hard_fail):
    """Staged score after damage: 0 when a limit was exceeded."""
    return 0.0 if hard_fail else score * (1.0 - d)
