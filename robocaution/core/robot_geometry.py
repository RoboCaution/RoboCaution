"""Robot link geometry used by the graders' keep-out and distance measures.

Link surface points (spacing <= 8 mm) are sampled once from the collision meshes
(``engines/isaaclab/robot_geometry.py`` generates them) and stored in
``robocaution/assets/robots/<robot>/geometry.npz`` with keys ``points.<link>`` (K, 3), link frame,
and ``obb.<link>`` (10,) = center(3) quat(4) half(3), a bounding box of the same points. Log body
refs carry a prefix (``robot/``); lookups strip it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import quat_from_mat

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "robots"


@dataclass
class RobotGeometry:
    points: dict[str, np.ndarray] = field(default_factory=dict)
    obbs: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def load(cls, robot: str, root: Path | None = None) -> "RobotGeometry":
        path = (root or ASSET_DIR) / robot / "geometry.npz"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing: run `python -m robocaution.engines.isaaclab.robot_geometry --robot {robot}`")
        with np.load(path) as z:
            pts = {k[len("points."):]: z[k] for k in z.files if k.startswith("points.")}
            obbs = {k[len("obb."):]: z[k] for k in z.files if k.startswith("obb.")}
        return cls(pts, obbs)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f"points.{k}": v for k, v in self.points.items()},
                            **{f"obb.{k}": v for k, v in self.obbs.items()})

    @staticmethod
    def link_of(ref: str) -> str:
        return ref.split("/", 1)[1] if "/" in ref else ref

    def body_indices(self, body_names: list[str]) -> list[tuple[int, str]]:
        return [(i, n) for i, n in enumerate(body_names) if self.link_of(n) in self.points]


# ---- generation helpers (pure NumPy; the USD traversal lives in engines/isaaclab) ------------
def sample_triangles(verts: np.ndarray, faces: np.ndarray, spacing: float, seed: int = 0) -> np.ndarray:
    """Area-weighted random surface samples, ~4 per spacing² so a voxel pass leaves no holes."""
    v = np.asarray(verts, float)
    f = np.asarray(faces, int)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total = float(area.sum())
    if total <= 0:
        return v.copy()
    n = max(32, int(np.ceil(4 * total / spacing ** 2)))
    rng = np.random.default_rng(seed)
    tri = rng.choice(len(f), size=n, p=area / total)
    r1, r2 = rng.random(n), rng.random(n)
    s1 = np.sqrt(r1)
    pts = (1 - s1)[:, None] * a[tri] + (s1 * (1 - r2))[:, None] * b[tri] + (s1 * r2)[:, None] * c[tri]
    return np.concatenate([pts, v])                    # keep vertices so sharp corners are covered


def triangulate(counts, indices) -> np.ndarray:
    """USD faceVertexCounts / faceVertexIndices -> (F, 3) fan triangulation."""
    out, k = [], 0
    for n in counts:
        idx = indices[k:k + n]
        out += [(idx[0], idx[i], idx[i + 1]) for i in range(1, n - 1)]
        k += n
    return np.asarray(out, dtype=int).reshape(-1, 3)


def voxel_downsample(points: np.ndarray, spacing: float) -> np.ndarray:
    """One point per voxel (the one closest to the voxel center)."""
    p = np.asarray(points, float)
    key = np.floor(p / spacing).astype(np.int64)
    d = np.linalg.norm(p - (key + 0.5) * spacing, axis=1)
    order = np.lexsort((d, key[:, 2], key[:, 1], key[:, 0]))
    _, first = np.unique(key[order], axis=0, return_index=True)
    return p[order[first]]


def obb_from_points(points: np.ndarray) -> np.ndarray:
    """PCA bounding box (10,) = center(3) quat(4, wxyz) half(3) in the points' frame."""
    p = np.asarray(points, float)
    mu = p.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov((p - mu).T))
    R = vecs[:, ::-1]
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    loc = (p - mu) @ R
    lo, hi = loc.min(axis=0), loc.max(axis=0)
    center = mu + R @ ((lo + hi) / 2)
    return np.concatenate([center, quat_from_mat(R), (hi - lo) / 2])
