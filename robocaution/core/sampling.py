"""Random draws of the episode samplers (``±a`` means U(-a, a))."""
from __future__ import annotations

import numpy as np

from .geometry import quat_from_yaw


class Rng:
    def __init__(self, seed: int | None):
        self.seed = seed
        self.g = np.random.default_rng(seed)

    def sym(self, a: float) -> float:
        return float(self.g.uniform(-a, a)) if a else 0.0

    def uniform(self, lo: float, hi: float) -> float:
        return float(self.g.uniform(lo, hi))

    def scale(self, x: float, s: float) -> float:
        """x * (1 + U(-s, s))  (YAML ``scale: s``)."""
        return float(x * (1.0 + self.sym(s)))

    def xy(self, a: float) -> np.ndarray:
        return np.array([self.sym(a), self.sym(a)])

    def yaw_quat(self, a_deg: float) -> tuple[float, np.ndarray]:
        y = self.sym(a_deg)
        return y, quat_from_yaw(y)

    def integers(self, lo: int, hi: int) -> int:
        return int(self.g.integers(lo, hi))

    def choice(self, seq, size=None, replace=True):
        idx = self.g.choice(len(seq), size=size, replace=replace)
        if size is None:
            return seq[int(idx)]
        return [seq[int(i)] for i in np.atleast_1d(idx)]

    def permutation(self, seq) -> list:
        return [seq[int(i)] for i in self.g.permutation(len(seq))]

    def friction(self, nominal, rng_static=None) -> tuple[float, float]:
        """Sample static friction from a range, keeping the nominal dynamic/static ratio."""
        mu_s, mu_d = float(nominal[0]), float(nominal[1])
        if rng_static is None:
            return mu_s, mu_d
        s = self.uniform(*rng_static)
        return s, s * mu_d / mu_s
