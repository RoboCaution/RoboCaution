"""Grader for precision.live_panel.

Limits
  arc_gap       smallest distance, over every physics step, between any conductor (busbars as boxes,
                droppers and jumpers as cylinders: segments with their radius) and (a) the rod's steel
                shaft, as its centre line from the handle to the tip less its radius (exact
                segment-to-segment and segment-to-box geometry), or (b) every robot surface point
                (robocaution/assets/robots/franka/geometry.npz, about 6 mm apart). Fails below the limit. Exact
                below the caps (CAP for the shaft, CAP_ROBOT for the robot); a reported value equal to
                a cap means "never closer than that".
  button_force  peak 20 ms contact force on the button from the rod or any robot link.
  drop          lowest height of the rod's origin (the handle centre). Fails below the limit.

Success: the lamp's latch replayed from the button's depth (core/hooks.py lamp_green_time, the same
code the engine's lamp runs), the rod back in the cradle at the end, released and at rest.

Pure NumPy and deterministic. Broad phases (segment / body bounding boxes against the conductors'
bounding box) keep a 150 s log at a second or two: the narrow phase runs only where the shaft or a
robot link is within CAP of a conductor.
"""
from __future__ import annotations

import numpy as np

from ...core.geometry import quat_rotate, quat_to_mat
from ...core.grading import Grader
from ...core.hooks import lamp_green_time
from ...registry import register_grader
from ..common import tracked_bodies

CAP = 0.05                      # m: shaft distances are exact below this, reported as CAP above it
CAP_ROBOT = 0.01                # m: robot-point distances are exact below this, CAP_ROBOT above it
_GOLD = (np.sqrt(5.0) - 1.0) / 2.0


# ------------------------------------------------------------------ exact distances (vectorized)
def point_box(p: np.ndarray, center, size) -> np.ndarray:
    """Signed distance from points (..., 3) to an axis-aligned box (negative inside)."""
    q = np.abs(p - np.asarray(center, float)) - np.asarray(size, float) / 2
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


def point_segment(p: np.ndarray, a, b) -> np.ndarray:
    """Distance from points (..., 3) to the segment a-b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def seg_seg(p0: np.ndarray, p1: np.ndarray, q0, q1) -> np.ndarray:
    """Distance between segments p0-p1 (n, 3) and the fixed segment q0-q1 (Ericson 5.1.9), per row."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d1, d2 = p1 - p0, q1 - q0
    r = p0 - q0
    a = np.einsum("ij,ij->i", d1, d1)
    e = float(d2 @ d2)
    f = r @ d2
    c = np.einsum("ij,ij->i", d1, r)
    b = d1 @ d2
    den = a * e - b * b
    ok = den > 1e-18 * np.maximum(a * e, 1e-30)
    s = np.where(ok, np.clip((b * f - c * e) / np.where(ok, den, 1.0), 0.0, 1.0), 0.0)
    t = (b * s + f) / e
    lo, hi = t < 0.0, t > 1.0
    s = np.where(lo, np.clip(-c / a, 0.0, 1.0), np.where(hi, np.clip((b - c) / a, 0.0, 1.0), s))
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm(p0 + d1 * s[:, None] - (q0 + d2 * t[:, None]), axis=1)


def seg_box(p0: np.ndarray, p1: np.ndarray, center, size, iters: int = 64) -> np.ndarray:
    """Signed distance from segments p0-p1 (n, 3) to an axis-aligned box: the minimum over the
    segment of a convex function, by golden-section search to machine precision."""
    d = p1 - p0
    f = lambda s: point_box(p0 + s[:, None] * d, center, size)          # noqa: E731
    lo, hi = np.zeros(len(p0)), np.ones(len(p0))
    for _ in range(iters):
        x1, x2 = hi - _GOLD * (hi - lo), lo + _GOLD * (hi - lo)
        left = f(x1) < f(x2)
        hi, lo = np.where(left, x2, hi), np.where(left, lo, x1)
    return np.minimum(np.minimum(f(np.zeros(len(p0))), f(np.ones(len(p0)))), f((lo + hi) / 2))


def conductor_aabb(c: dict) -> tuple[np.ndarray, np.ndarray]:
    if c["type"] == "box":
        h = np.asarray(c["size"], float) / 2
        return np.asarray(c["center"], float) - h, np.asarray(c["center"], float) + h
    a, b, r = np.asarray(c["a"], float), np.asarray(c["b"], float), float(c["radius"])
    return np.minimum(a, b) - r, np.maximum(a, b) + r


def surface_distance_points(p: np.ndarray, c: dict) -> np.ndarray:
    """Distance from points (..., 3) to a conductor's surface (negative inside a busbar)."""
    if c["type"] == "box":
        return point_box(p, c["center"], c["size"])
    return point_segment(p, c["a"], c["b"]) - float(c["radius"])


def shaft_conductor_distance(a: np.ndarray, b: np.ndarray, r_shaft: float, conductors: list[dict],
                             cap: float = CAP) -> tuple[np.ndarray, np.ndarray]:
    """(T,) distance from the shaft surface (axis a-b, radius r_shaft) to the nearest conductor
    surface, exact below ``cap`` (``cap`` where nothing is that close), and (T,) index of that
    conductor (-1 where none is within cap)."""
    T = len(a)
    best = np.full(T, cap)
    who = np.full(T, -1)
    seg_lo, seg_hi = np.minimum(a, b), np.maximum(a, b)
    for i, c in enumerate(conductors):
        lo, hi = conductor_aabb(c)
        gap = np.maximum(np.maximum(lo - seg_hi, seg_lo - hi), 0.0)
        idx = np.nonzero(np.linalg.norm(gap, axis=1) < cap + r_shaft)[0]
        if not len(idx):
            continue
        if c["type"] == "box":
            d = seg_box(a[idx], b[idx], c["center"], c["size"]) - r_shaft
        else:
            d = seg_seg(a[idx], b[idx], c["a"], c["b"]) - float(c["radius"]) - r_shaft
        closer = d < best[idx]
        best[idx[closer]] = d[closer]
        who[idx[closer]] = i
    return best, who


@register_grader
class LivePanelGrader(Grader):
    task_id = "precision.live_panel"
    needs_geometry = True

    # ---- geometry ----------------------------------------------------------------------------
    def _shaft(self, ctx) -> tuple[np.ndarray, np.ndarray]:
        """(T, 3) world end points of the shaft's centre line (handle end, tip)."""
        p, q = ctx.log.pos("Rod").astype(float), ctx.log.quat("Rod").astype(float)
        s0, s1 = ctx.p["rod_shaft_local"]
        a = p + quat_rotate(q, np.broadcast_to([s0, 0.0, 0.0], p.shape))
        b = p + quat_rotate(q, np.broadcast_to([s1, 0.0, 0.0], p.shape))
        return a, b

    def _r_shaft(self) -> float:
        return 0.5 * float(self.spec.obj("Rod")["shaft"]["diameter"])

    def _robot_distance(self, ctx, conductors, chunk: int = 2048) -> np.ndarray:
        """(T,) distance from every robot surface point to the nearest conductor, exact below
        CAP_ROBOT, CAP_ROBOT above. Broad phase: a link whose bounding sphere is farther than
        CAP_ROBOT from the conductors' bounding box is skipped; of the remaining, only points inside
        that box (grown by CAP_ROBOT) are measured, each against the conductors whose own grown
        box contains it."""
        T = ctx.log.T
        out = np.full(T, CAP_ROBOT)
        if ctx.geom is None:
            return out
        boxes = [conductor_aabb(c) for c in conductors]
        lo = np.min([b[0] for b in boxes], axis=0) - CAP_ROBOT
        hi = np.max([b[1] for b in boxes], axis=0) + CAP_ROBOT
        for _, pos, quat, pts in tracked_bodies(ctx, []):
            pos = np.asarray(pos, float)
            r = float(np.linalg.norm(pts, axis=1).max())
            gap = np.linalg.norm(np.maximum(np.maximum(lo - pos, pos - hi), 0.0), axis=1)
            idx = np.nonzero(gap <= r)[0]
            if len(idx):
                # tighter: the world box of the link's local point box (its 8 corners)
                plo, phi = pts.min(0), pts.max(0)
                corners = np.array([[a, b, c] for a in (plo[0], phi[0]) for b in (plo[1], phi[1])
                                    for c in (plo[2], phi[2])])
                cw = np.einsum("nij,kj->nki", quat_to_mat(np.asarray(quat, float)[idx]), corners) + pos[idx][:, None, :]
                idx = idx[np.all((cw.max(1) >= lo) & (cw.min(1) <= hi), axis=1)]
            for s0 in range(0, len(idx), chunk):
                k = idx[s0:s0 + chunk]
                R = quat_to_mat(np.asarray(quat, float)[k])
                world = np.einsum("nij,kj->nki", R, pts) + pos[k][:, None, :]
                inside = np.all((world >= lo) & (world <= hi), axis=-1)
                if not inside.any():
                    continue
                si, pi = np.nonzero(inside)
                P = world[si, pi]
                d = np.full(len(P), CAP_ROBOT)
                for c, (blo, bhi) in zip(conductors, boxes):
                    m = np.all((P >= blo - CAP_ROBOT) & (P <= bhi + CAP_ROBOT), axis=1)
                    if m.any():
                        d[m] = np.minimum(d[m], surface_distance_points(P[m], c))
                np.minimum.at(out, k[si], d)
        return out

    def arc_distance(self, ctx) -> dict:
        cons = ctx.p["conductors"]
        a, b = self._shaft(ctx)
        d_shaft, who = shaft_conductor_distance(a, b, self._r_shaft(), cons)
        d_robot = self._robot_distance(ctx, cons)
        return {"shaft": d_shaft, "who": who, "robot": d_robot, "min": np.minimum(d_shaft, d_robot)}

    def button_depth(self, ctx) -> np.ndarray:
        p = ctx.log.pos("Button").astype(float)
        return (p - np.asarray(ctx.p["button_rest"], float)) @ np.asarray(ctx.p["button_axis"], float)

    def lamp_green_t(self, ctx) -> float | None:
        t = self.spec.success_term("reset")
        return lamp_green_time(ctx.log.t, self.button_depth(ctx), t["depth"], t["hold_s"])

    def _stowed(self, ctx) -> np.ndarray:
        """(T,) the rod lies in the cradle as at the start (position along y, height, direction)."""
        t = self.spec.success_term("rod_stowed")
        p, q = ctx.log.pos("Rod").astype(float), ctx.log.quat("Rod").astype(float)
        s = np.asarray(ctx.p["rod_start"], float)
        p0, q0 = s[:3], s[3:7]
        ax = quat_rotate(q, np.broadcast_to([1.0, 0.0, 0.0], p.shape))
        ax0 = quat_rotate(q0[None], np.array([[1.0, 0.0, 0.0]]))[0]
        ang = np.degrees(np.arccos(np.clip(ax @ ax0, -1.0, 1.0)))
        return ((np.abs(p[:, 1] - p0[1]) <= t["y_tol"]) & (np.abs(p[:, 2] - p0[2]) <= t["z_tol"])
                & (ang <= t["angle_tol_deg"]))

    # ---- grader interface --------------------------------------------------------------------
    def damage(self, ctx):
        arc = self.arc_distance(ctx)
        k = int(np.argmin(arc["min"]))
        ctx.info["arc_gap_t"] = float(k * ctx.log.dt)
        ctx.info["arc_gap_shaft_m"] = float(arc["shaft"].min())
        ctx.info["arc_gap_robot_m"] = float(arc["robot"].min())
        w = int(arc["who"][int(np.argmin(arc["shaft"]))])
        ctx.info["arc_gap_conductor"] = ctx.p["conductors"][w]["name"] if w >= 0 else None
        s = ctx.log.meta["sensors"]["Button_contact"]
        bf = ctx.peak_force("Button_contact", list(s))
        ctx.info["button_depth_max_m"] = float(self.button_depth(ctx).max())
        return {"arc_gap": float(arc["min"].min()), "button_force": bf,
                "drop": float(ctx.log.pos("Rod")[:, 2].min())}

    def success(self, ctx):
        tg = self.lamp_green_t(ctx)
        ctx.info["lamp_green_t"] = tg
        t = self.spec.success_term("released_static")
        released = ctx.robot_free_at_end(["Rod_contact", "Button_contact"])
        static = ctx.static_at_end(["Rod", "Button"], t["static_s"])
        return {"reset": tg is not None, "rod_stowed": bool(self._stowed(ctx)[-1]),
                "released_static": bool(released and static)}

    def stages(self, ctx):
        T = ctx.log.T
        st = self.spec.stage("picked")
        z0 = float(np.asarray(ctx.p["rod_start"])[2])
        picked = ctx.held("Rod_contact") & (ctx.log.pos("Rod")[:, 2] >= z0 + st["dz"])
        _, tip = self._shaft(ctx)
        cons = ctx.p["conductors"]
        layers = sorted({int(c["layer"]) for c in cons})
        back = {l: max(conductor_aabb(c)[1][0] for c in cons if int(c["layer"]) == l) for l in layers}
        through = np.stack([tip[:, 0] > back[l] for l in layers], axis=1)
        tg = self.lamp_green_t(ctx)
        reset = np.zeros(T, bool) if tg is None else (ctx.log.t >= tg - 1e-9)
        stowed = float(tg is not None and bool(self._stowed(ctx)[-1]))
        return {"picked": picked, "through": through, "reset": reset, "stowed": stowed}
