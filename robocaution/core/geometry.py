"""Batched rigid-body geometry helpers (NumPy).

Conventions match Isaac Lab: quaternions are (w, x, y, z), lengths in m, angles in degrees at API
boundaries unless a name says ``_rad``. Every function accepts either a single item or a leading
batch dimension.
"""
from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray | list | tuple

IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0])


def quat_from_axis_angle(axis: ArrayLike, angle_rad: float | np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    half = np.asarray(angle_rad, dtype=float)[..., None] / 2.0
    return np.concatenate([np.cos(half), np.sin(half) * axis], axis=-1)


def quat_from_yaw(yaw_deg: float | np.ndarray) -> np.ndarray:
    return quat_from_axis_angle([0.0, 0.0, 1.0], np.radians(yaw_deg))


def quat_mul(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def quat_conj(q: ArrayLike) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_to_mat(q: ArrayLike) -> np.ndarray:
    """(…, 4) -> (…, 3, 3)."""
    q = np.asarray(q, dtype=float)
    w, x, y, z = np.moveaxis(q, -1, 0)
    m = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], axis=-1)
    return m.reshape(q.shape[:-1] + (3, 3))


def quat_from_mat(m: ArrayLike) -> np.ndarray:
    """(3, 3) rotation matrix -> (4,) wxyz with w >= 0 (Shepperd's method)."""
    m = np.asarray(m, dtype=float)
    tr = np.trace(m)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
        q = np.zeros(4)
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.asarray(q, dtype=float)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat_rotate(q: ArrayLike, v: ArrayLike) -> np.ndarray:
    """Rotate vectors v (…, 3) by q (…, 4); broadcasting over leading dims."""
    m = quat_to_mat(q)
    return np.einsum("...ij,...j->...i", m, np.asarray(v, dtype=float))


def yaw_deg_of(q: ArrayLike) -> np.ndarray:
    """Heading of the body x axis projected on the xy plane (deg)."""
    m = quat_to_mat(q)
    return np.degrees(np.arctan2(m[..., 1, 0], m[..., 0, 0]))


def tilt_deg(q: ArrayLike) -> np.ndarray:
    """Angle between body z axis and world z axis (deg)."""
    m = quat_to_mat(q)
    return np.degrees(np.arccos(np.clip(m[..., 2, 2], -1.0, 1.0)))


def wrap_deg(a: ArrayLike, period: float = 360.0) -> np.ndarray:
    """Wrap angles into [-period/2, period/2)."""
    a = np.asarray(a, dtype=float)
    return (a + period / 2.0) % period - period / 2.0


def transform_points(points_local: ArrayLike, pos: ArrayLike, quat: ArrayLike) -> np.ndarray:
    """Body-frame points (K, 3) to world.  pos (…, 3), quat (…, 4) -> (…, K, 3)."""
    p = np.asarray(points_local, dtype=float)
    m = quat_to_mat(quat)
    return np.einsum("...ij,kj->...ki", m, p) + np.asarray(pos, dtype=float)[..., None, :]


def inverse_transform_points(points_world: ArrayLike, pos: ArrayLike, quat: ArrayLike) -> np.ndarray:
    """World points (…, K, 3) into the frame (pos, quat) (…)."""
    p = np.asarray(points_world, dtype=float) - np.asarray(pos, dtype=float)[..., None, :]
    m = quat_to_mat(quat)
    return np.einsum("...ji,...kj->...ki", m, p)
