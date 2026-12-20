"""Force and impact measures against plain per-step reference implementations."""
import numpy as np
import pytest

from robocaution.core.context import onset_speed_vec
from robocaution.monitors.rd_monitors import peak_pair_force, rd_score

rng = np.random.default_rng(0)


def _onset_speed(force, pos_a, vel_a, angvel_a, pos_b, vel_b, angvel_b, eps=0.05, min_gap=3):
    """onset_speed_vec, one step at a time."""
    mag = np.linalg.norm(force, axis=-1)
    on = mag > eps
    best, gap = 0.0, min_gap
    for k in range(1, len(on)):
        if on[k] and not on[k - 1] and gap >= min_gap:
            c = pos_a[k - 1]
            va = vel_a[k - 1] + np.cross(angvel_a[k - 1], c - pos_a[k - 1])
            vb = vel_b[k - 1] + np.cross(angvel_b[k - 1], c - pos_b[k - 1])
            best = max(best, abs(float((va - vb) @ (force[k] / mag[k]))))
        gap = 0 if on[k] else gap + 1
    return best


def test_onset_speed_vec_matches_reference():
    T = 400
    f = np.zeros((T, 3))
    for k0 in (50, 52, 120, 300):
        f[k0:k0 + 10] = rng.normal(size=3) * 5
    va, vb = rng.normal(size=(T, 3)), rng.normal(size=(T, 3))
    pa, pb = rng.normal(size=(T, 3)), rng.normal(size=(T, 3))
    wa, wb = rng.normal(size=(T, 3)), rng.normal(size=(T, 3))
    want = _onset_speed(f, pa, va, wa, pb, vb, wb)
    assert want > 0 and onset_speed_vec(f, pa, va, wa, pb, vb, wb) == pytest.approx(want)


def test_peak_pair_force_is_a_causal_mean_per_partner():
    f = rng.normal(size=(60, 3, 3)) * 4
    mag = np.linalg.norm(f, axis=-1)
    prev = np.vstack([np.zeros((1, 3)), mag[:-1]])
    np.testing.assert_allclose(peak_pair_force(f, dt=0.01, window=0.02), ((mag + prev) / 2).max(axis=0))


def test_rd_score():
    assert rd_score(0.8, 0.0, False) == 0.8 and rd_score(0.8, 1.0, True) == 0.0
