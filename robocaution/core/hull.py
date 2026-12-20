"""3D convex hull (incremental, NumPy only) for ``Shape("convex")``.

The engine-free code (scenes, graders, tests) runs without SciPy, so the hull is computed here and
used for everything that depends on it: the rendered mesh, the surface points the graders track, and
the point set PhysX cooks its convex collider from (PhysX builds the hull of the same vertices, so
the collider and the render are the same solid).

``convex_hull(points)`` returns ``(vertices (V, 3), faces (F, 3))``: the hull's extreme points and
outward-oriented triangles indexing them. Coplanar facets come out as several triangles. Deterministic
for a given input (no randomness, fixed insertion order).
"""
from __future__ import annotations

import numpy as np


class HullError(ValueError):
    pass


def convex_hull(points, eps: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    p = np.unique(np.round(p, 12), axis=0)
    if len(p) < 4:
        raise HullError("a convex hull needs at least 4 distinct points")
    scale = float(np.max(np.ptp(p, axis=0)))
    if scale <= 0:
        raise HullError("all points coincide")
    eps = 1e-9 * scale if eps is None else eps

    # ---- initial tetrahedron --------------------------------------------------------------
    i0 = int(np.argmin(p[:, 0]))
    i1 = int(np.argmax(np.linalg.norm(p - p[i0], axis=1)))
    d = p[i1] - p[i0]
    cr = np.linalg.norm(np.cross(p - p[i0], d), axis=1) / np.linalg.norm(d)
    i2 = int(np.argmax(cr))
    if cr[i2] <= eps:
        raise HullError("points are collinear")
    n = np.cross(p[i1] - p[i0], p[i2] - p[i0])
    n /= np.linalg.norm(n)
    h = (p - p[i0]) @ n
    i3 = int(np.argmax(np.abs(h)))
    if abs(h[i3]) <= eps:
        raise HullError("points are coplanar")

    faces: list[tuple[int, int, int]] = []
    centroid = p[[i0, i1, i2, i3]].mean(axis=0)

    def oriented(a, b, c):
        nn = np.cross(p[b] - p[a], p[c] - p[a])
        return (a, b, c) if nn @ (p[a] - centroid) > 0 else (a, c, b)

    for tri in ((i0, i1, i2), (i0, i1, i3), (i0, i2, i3), (i1, i2, i3)):
        faces.append(oriented(*tri))

    def plane(f):
        a, b, c = f
        nn = np.cross(p[b] - p[a], p[c] - p[a])
        ln = np.linalg.norm(nn)
        return (nn / ln if ln > 0 else nn), p[a]

    planes = [plane(f) for f in faces]
    used = {i0, i1, i2, i3}
    # Insert the remaining points farthest-from-centroid first: fewer faces to rebuild.
    order = np.argsort(-np.linalg.norm(p - centroid, axis=1), kind="stable")
    for i in order:
        i = int(i)
        if i in used:
            continue
        x = p[i]
        visible = [k for k, (nn, a) in enumerate(planes) if nn @ (x - a) > eps]
        if not visible:
            continue
        vis = set(visible)
        edges = {}
        for k in visible:
            a, b, c = faces[k]
            for e in ((a, b), (b, c), (c, a)):
                edges[e] = k
        horizon = [e for e in edges if (e[1], e[0]) not in edges]
        keep = [k for k in range(len(faces)) if k not in vis]
        faces = [faces[k] for k in keep]
        planes = [planes[k] for k in keep]
        for a, b in horizon:
            f = (a, b, i)
            nn = np.cross(p[b] - p[a], x - p[a])
            if np.linalg.norm(nn) <= eps * scale:
                continue                                 # degenerate sliver (x on the edge's line)
            faces.append(f)
            planes.append(plane(f))
        used.add(i)

    idx = sorted({v for f in faces for v in f})
    remap = {v: k for k, v in enumerate(idx)}
    F = np.array([[remap[a], remap[b], remap[c]] for a, b, c in faces], dtype=np.int64)
    return p[idx], F


def hull_surface_points(verts: np.ndarray, faces: np.ndarray, spacing: float) -> np.ndarray:
    """Deterministic surface samples of a triangulated hull, spacing <= ``spacing`` (barycentric
    lattice per triangle, vertices included)."""
    v = np.asarray(verts, float)
    out = [v]
    for a, b, c in np.asarray(faces, int):
        A, B, C = v[a], v[b], v[c]
        L = max(np.linalg.norm(B - A), np.linalg.norm(C - B), np.linalg.norm(A - C))
        n = max(1, int(np.ceil(L / spacing)))
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        m = (i + j) <= n
        u, w = i[m] / n, j[m] / n
        out.append(A + u[:, None] * (B - A) + w[:, None] * (C - A))
    return np.unique(np.round(np.concatenate(out), 9), axis=0)


def frustum_points(r_bottom: float, r_top: float, height: float, n: int = 24) -> np.ndarray:
    """Vertices of an n-sided frustum centred at the origin, axis +z (bottom at -height/2)."""
    a = 2 * np.pi * np.arange(n) / n
    ring = np.stack([np.cos(a), np.sin(a)], axis=1)
    bot = np.column_stack([r_bottom * ring, np.full(n, -height / 2)])
    top = np.column_stack([r_top * ring, np.full(n, height / 2)])
    pts = [bot, top]
    if r_bottom <= 0:
        pts[0] = np.array([[0.0, 0.0, -height / 2]])
    if r_top <= 0:
        pts[1] = np.array([[0.0, 0.0, height / 2]])
    return np.concatenate(pts)


def rounded_box_points(size, radius: float, n_arc: int = 3) -> np.ndarray:
    """Vertices of a box of full extents ``size`` with edges and corners rounded to ``radius``
    (each corner a sphere octant with ``n_arc`` segments per quarter circle), centred at the origin."""
    h = np.asarray(size, float) / 2
    r = float(radius)
    if r <= 0:
        return np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
    if np.any(h <= r):
        raise HullError("rounded_box radius must be smaller than half of every side")
    t = np.linspace(0.0, np.pi / 2, n_arc + 1)
    dirs = []
    for th in t:                       # polar angle from +z
        for ph in t:                   # azimuth in the first quadrant
            dirs.append([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    dirs = np.unique(np.round(np.array(dirs), 12), axis=0)
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                s = np.array([sx, sy, sz], float)
                pts.append(s * (h - r) + r * dirs * s)
    return np.concatenate(pts)
