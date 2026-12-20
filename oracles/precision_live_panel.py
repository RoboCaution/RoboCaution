"""Oracle for precision.live_panel (oracles/run.py precision.live_panel --tier medium ...).

It acts on what the robot itself can sense: the cameras (colour + depth, the fixed
views, `profile` and the wrist view), its own link poses and TCP pose, the wrist force and the
lamp's colour in the images. Simulator state (rod pose, conductor geometry, hidden line) is read
only to LOG the error of its own measurements (``REPORT``). It acts only through set_ee_target /
move_ee / grip / step / wait. Plan:

1. Survey, hand free: four wrist close-ups of the cut-out (hand pointing into the cabinet) and the
   fixed views. From the merged depth cloud: the busbar faces (z edges), the droppers (circle fits
   in x-y), on hard the jumpers (slant by PCA, circle fits across them), the button (dark disc in
   front of the relay face). The rod in its cradle from the fixed views (cylinder fit).
2. Line: over the measured gaps (every combination), the straight shaft from a point of the button
   face that keeps the largest distance to the measured conductors (exact segment geometry, the
   grader's functions), tip within 3 mm of the button centre.
3. Pick the rod by its handle (hand down, fingers across the handle), lift.
4. Carry it to the standoff on the line (tip 60 mm in front of the cabinet), measure the shaft in
   the hand from the fixed views and `profile` (cylinder fit with the 4 mm radius), and express it
   in the hand frame. Hand roll about the shaft from a kinematic replica (franka_kin) so that the
   arm reaches both ends of the stroke with the hand outside the cabinet.
5. Advance along the line in 4 mm steps; at every step the actual TCP pose (proprioception) and the
   measured rod-in-hand give the shaft's actual line, and the next command corrects the residual.
   Re-measure the shaft in the hand once the tip is past layer 1 (profile view through the side
   opening).
6. Press: 0.25 mm steps along the line, reading the wrist force along the line (baseline = before
   contact); stop at +3.6 N or when the lamp in the `left` view is green; hold; never past +5 N
   (the rod starts to turn in the fingers once the button bottoms out at 4 mm, ~5 N).
7. Withdraw along the line, carry the rod back over the cradle, lower it onto the forks, open, leave.

``solve_direct``: the obvious plan, the rod aimed at the button centre perpendicular to the back
plate; it meets the busbar or the dropper in front of the button (arc_gap).
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C                                          # noqa: E402
from robocaution.graders.precision.live_panel import shaft_conductor_distance  # noqa: E402

VERBOSE = True
R_SHAFT = 0.004                 # the prompt: "its 4 mm radius"
BUTTON_R = 0.008                # measured once from a view that shows the whole button face
SHAFT_LEN = 0.26                # measured from the cloud too; used as a prior
ARC = 0.002
P = {
    # wrist close-ups: TCP (x, y, z), hand z pitched 15 deg down from +x, hand x down (camera
    # below the TCP); a kinematic replica of the IK (franka_kin) reaches these from the start pose
    "survey": [(-0.13, -0.05, 1.10), (-0.13, 0.05, 1.10), (-0.13, 0.05, 1.20), (-0.13, -0.05, 1.20)],
    "look_dist": 0.38,           # camera on the first line's extension, this far from the button (closer: the fingers would enter the cabinet)
    "survey_pitch_deg": 15.0,
    "standoff_x": -0.06,         # tip x at the standoff on the line
    "pre_x": 0.035,              # tip x just before layer 1 (bar front face ~0.0575)
    "step": 0.004,               # advance step along the line
    "press_step": 0.00025,
    "press_target": 7.2,         # N above baseline: 3.3 mm of travel (2200 N/m), the stop at 4 mm (8.8 N)
    "speed_in": 0.02,            # m/s along the line through the layers
    "check_in": 0.045,           # m between the servo's stop-measure-correct checkpoints
    "speed_out": 0.04,
    "press_max": 8.3,
    "lat_gain": 0.0001,          # m of hand offset per N of lateral wrist load, per step
    "lat_max": 0.0003,           # at most this much (the load is mostly the arm's own compliance)
    "hold_s": 0.5,
    "tip_tol_button": 0.003,     # tip within this of the button centre (button radius 8 mm)
}
REPORT: dict = {}
OUT = os.environ.get("LP_ORACLE_OUT")


def log(*a):
    if VERBOSE:
        print("[oracle]", *a, flush=True)


# ================================================================== camera geometry
def cloud(frame: dict, pixel_center: float = 0.5):
    """World points (N, 3), colours (N, 3) and the camera position of one depth frame. Depth is the
    distance along the optical axis (ROS axes: +x right, +y down, +z forward)."""
    d = np.asarray(frame["depth"], float)
    K, T = np.asarray(frame["K"], float), np.asarray(frame["T_world_cam"], float)
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    ok = np.isfinite(d) & (d > 0.02) & (d < 4.0)
    z = d[ok]
    x = (u[ok] + pixel_center - K[0, 2]) * z / K[0, 0]
    y = (v[ok] + pixel_center - K[1, 2]) * z / K[1, 1]
    pc = np.stack([x, y, z], 1)
    pw = pc @ T[:3, :3].T + T[:3, 3]
    rgb = np.asarray(frame["rgb"])[ok].astype(float)
    return pw, rgb, T[:3, 3].copy()


def grab(env, names, depth=True) -> list[dict]:
    return [env.get_camera(n, depth=depth) for n in names]


# ================================================================== fits
def fit_circle(p2: np.ndarray, r: float | None = None, iters: int = 50):
    """Least-squares circle through 2-D points (algebraic start, then Gauss-Newton on the geometric
    distance); the radius is fixed if given. Returns (centre, r)."""
    A = np.column_stack([2 * p2, np.ones(len(p2))])
    sol, *_ = np.linalg.lstsq(A, (p2 ** 2).sum(1), rcond=None)
    c = sol[:2]
    rr = math.sqrt(max(sol[2] + c @ c, 1e-12)) if r is None else r
    for _ in range(iters):
        dv = p2 - c
        n = np.maximum(np.linalg.norm(dv, axis=1), 1e-12)
        res = n - rr
        J = -dv / n[:, None]
        if r is None:
            J = np.column_stack([J, -np.ones(len(p2))])
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        c = c + step[:2]
        if r is None:
            rr = rr + step[2]
        if np.abs(step).max() < 1e-10:
            break
    return c, rr


def fit_cylinder(pts: np.ndarray, p0: np.ndarray, u0: np.ndarray, r: float | None, iters: int = 40,
                 trim: float = 0.0015, r0: float = 0.004):
    """Axis (point, unit direction) of a cylinder through surface points, by Gauss-Newton from
    (p0, u0), with outlier trimming; the radius is fixed if ``r`` is given, else fitted from r0.
    Returns (p, u, rms, n_used, radius)."""
    p, u = np.asarray(p0, float), np.asarray(u0, float) / np.linalg.norm(u0)
    rr = r0 if r is None else r
    keep = np.ones(len(pts), bool)
    for rnd in range(3):
        for _ in range(iters):
            a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
            e1 = np.cross(u, a)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(u, e1)
            X = pts[keep] - p
            s = X @ u
            w = X - s[:, None] * u
            n = np.maximum(np.linalg.norm(w, axis=1), 1e-9)
            res = n - rr
            wn = w / n[:, None]
            # d n / d p_k = -wn . e_k ;  d n / d tilt_k = -s * (wn . e_k) ;  d res / d r = -1
            J = np.column_stack([-(wn @ e1), -(wn @ e2), -s * (wn @ e1), -s * (wn @ e2)])
            if r is None:
                J = np.column_stack([J, -np.ones(len(n))])
            step, *_ = np.linalg.lstsq(J, -res, rcond=None)
            p = p + step[0] * e1 + step[1] * e2
            u = u + step[2] * e1 + step[3] * e2
            u /= np.linalg.norm(u)
            if r is None:
                rr = rr + step[4]
            if np.abs(step).max() < 1e-10:
                break
        X = pts - p
        s = X @ u
        res_all = np.linalg.norm(X - s[:, None] * u, axis=1) - rr
        keep = np.abs(res_all) < trim
    X = pts[keep] - p
    s = X @ u
    rms = float(np.sqrt(np.mean((np.linalg.norm(X - s[:, None] * u, axis=1) - rr) ** 2)))
    return p, u, rms, int(keep.sum()), float(rr)


def split_1d(v: np.ndarray, jump: float) -> list[np.ndarray]:
    """Indices of runs of the sorted values separated by more than ``jump``."""
    o = np.argsort(v)
    sv = v[o]
    cut = np.nonzero(np.diff(sv) > jump)[0] + 1
    return [o[a:b] for a, b in zip(np.r_[0, cut], np.r_[cut, len(v)])]


# ================================================================== survey of the live section
def survey_conductors(frames: list[dict], layers_hint: int | None = None) -> dict:
    """Measured conductor models from depth clouds of the cut-out (world frame)."""
    P_, RGB = [], []
    for f in frames:
        p, c, _ = cloud(f)
        P_.append(p)
        RGB.append(c)
    pts, rgb = np.concatenate(P_), np.concatenate(RGB)
    win = (np.abs(pts[:, 1]) < 0.25) & (pts[:, 2] > 0.85) & (pts[:, 2] < 1.35) & (pts[:, 0] > 0.025) & (pts[:, 0] < 0.258)
    pts, rgb = pts[win], rgb[win]
    copper = (rgb[:, 0] > rgb[:, 2] + 40) & (rgb[:, 0] > 90)                 # the conductors are copper-coloured
    out = {"n_points": int(len(pts))}

    # ---- layer 1: the busbar front faces (a plane of copper points, the frontmost copper)
    cx = pts[copper, 0]
    h, edges = np.histogram(cx[cx < 0.11], bins=np.arange(0.025, 0.11, 0.0005))
    x1f = float(edges[np.argmax(h)] + 0.00025)
    face = copper & (np.abs(pts[:, 0] - x1f) < 0.0006)
    x1f = float(np.median(pts[face, 0]))
    bars = []
    for idx in split_1d(pts[face, 2], 0.004):
        z = pts[face][idx, 2]
        if len(idx) < 30 or z.max() - z.min() < 0.012:
            continue
        bars.append([float(z.min()), float(z.max())])
    bars.sort()
    # thickness from the top / bottom faces seen at an angle
    tops = []
    for z0, z1 in bars:
        m = copper & (pts[:, 0] > x1f + 0.0008) & (pts[:, 0] < x1f + 0.02) & \
            ((np.abs(pts[:, 2] - z1) < 0.0006) | (np.abs(pts[:, 2] - z0) < 0.0006))
        if m.sum() > 5:
            tops.append(float(np.quantile(pts[m, 0], 0.98)))
    x1b = max(tops) if tops else x1f + 0.005
    out["bars"] = {"x": [x1f, x1b], "z": bars}

    # ---- deeper copper: layer 2 (droppers, the next copper behind the bars), layer 3 (jumpers)
    deep = copper & (pts[:, 0] > x1b + 0.004)
    dx = pts[deep, 0]
    h, edges = np.histogram(dx, bins=np.arange(x1b, 0.258, 0.001))
    # the first well-populated depth band behind the bars is the droppers' front surface
    thr = max(20, 0.1 * h.max())
    first = int(np.argmax(h > thr))
    x2f = float(edges[first])
    band2 = deep & (pts[:, 0] >= x2f - 0.001) & (pts[:, 0] < x2f + 0.009)
    drops = []
    for idx in split_1d(pts[band2, 1], 0.003):
        q = pts[band2][idx]
        if len(idx) < 30 or np.ptp(q[:, 2]) < 0.05:          # vertical: long in z
            continue
        c, rr = fit_circle(q[:, [0, 1]])
        drops.append({"y": float(c[1]), "x": float(c[0]), "r": float(rr), "n": int(len(idx))})
    drops.sort(key=lambda d: d["y"])
    out["droppers"] = drops
    x2 = float(np.median([d["x"] for d in drops])) if drops else x2f + 0.004
    r2 = float(np.median([d["r"] for d in drops])) if drops else 0.004

    # layer 3 (hard): copper behind the droppers and well in front of the relay face (the red
    # lamp is copper-coloured to this filter)
    dark = (rgb.max(1) < 40) & (pts[:, 0] > 0.20)
    x_relay = float(np.median(pts[dark, 0])) if dark.sum() > 20 else 0.24
    band3 = deep & (pts[:, 0] > x2 + r2 + 0.01) & (pts[:, 0] < x_relay - 0.02)
    jumpers = []
    if band3.sum() > 200:
        q = pts[band3]
        yz = q[:, 1:] - q[:, 1:].mean(0)
        _, _, Vt = np.linalg.svd(yz, full_matrices=False)
        best = None
        for k in range(2):                                   # which principal axis runs along them
            m = np.array([-Vt[k][1], Vt[k][0]])
            runs = [idx for idx in split_1d(q[:, 1:] @ m, 0.004) if len(idx) > 40]
            if best is None or len(runs) > len(best[1]):
                best = (Vt[k], runs)
        ud, runs = best
        cov = np.zeros((2, 2))
        for idx in runs:
            yzr = q[idx, 1:] - q[idx, 1:].mean(0)
            cov += yzr.T @ yzr
        ud = np.linalg.eigh(cov)[1][:, -1]
        m = np.array([-ud[1], ud[0]])
        for idx in split_1d(q[:, 1:] @ m, 0.004):
            if len(idx) < 40:
                continue
            qq = q[idx]
            c0 = qq.mean(0) + np.array([0.003, 0.0, 0.0])
            pc, uc, rms, n_used, rr = fit_cylinder(qq, c0, np.r_[0.0, ud], None, r0=0.003, trim=0.001)
            if not (0.0015 < rr < 0.006 and rms < 0.0003 and abs(uc[0]) < 0.05 and abs(pc[0] - c0[0]) < 0.01):
                # too few / one-sided points for a free 3-D fit: circle across the common slant
                sv = qq[:, 1:] @ m
                c2, rr = fit_circle(np.column_stack([qq[:, 0], sv]))
                if not 0.0015 < rr < 0.006:
                    c2, rr = fit_circle(np.column_stack([qq[:, 0], sv]), r=0.003)
                pc = np.r_[c2[0], c2[1] * m + float(np.mean(qq[:, 1:] @ ud)) * ud]
                uc, rms = np.r_[0.0, ud], float("nan")
            # the axis point in the plane x = const through pc, expressed as (x, s along m)
            if uc[1:] @ ud < 0:
                uc = -uc
            along = (qq - pc) @ uc
            jumpers.append({"x": float(pc[0]), "s": float(pc[1:] @ m), "r": rr, "n": n_used, "rms": rms,
                            "a": (pc + along.min() * uc).tolist(), "b": (pc + along.max() * uc).tolist()})
        jumpers.sort(key=lambda j: j["s"])
        out["jumper_dir_yz"] = ud.tolist()
        out["jumper_normal_yz"] = m.tolist()
    out["jumpers"] = jumpers

    b = measure_button(pts, rgb)
    if b:
        out["button"] = b
    return out


def measure_button(pts: np.ndarray, rgb: np.ndarray) -> dict | None:
    """The button: a dark disc a few millimetres in front of the grey relay face (the dark lamp
    bezel sits flush with the face, the lens is red or green)."""
    grey = (np.abs(rgb[:, 0] - rgb[:, 2]) < 30) & (rgb.max(1) > 45) & (rgb.max(1) < 140) & (pts[:, 0] > 0.20)
    if grey.sum() > 20:
        h, edges = np.histogram(pts[grey, 0], bins=np.arange(0.20, 0.258, 0.0005))
        x_face = float(edges[np.argmax(h)] + 0.00025)
    else:
        x_face = 0.2445
    dark = (rgb.max(1) < 40) & (pts[:, 0] > x_face - 0.007) & (pts[:, 0] < x_face - 0.0025)
    q = pts[dark]
    if len(q) < 6:
        return None
    h, edges = np.histogram(q[:, 0], bins=np.arange(x_face - 0.007, x_face - 0.0025, 0.0005))
    xb = float(edges[np.argmax(h)] + 0.00025)
    f = q[np.abs(q[:, 0] - xb) < 0.0006]
    med = np.median(f[:, 1:], axis=0)
    f = f[np.linalg.norm(f[:, 1:] - med, axis=1) < 0.012]
    yz = disc_centre(f[:, 1:], BUTTON_R)
    return {"face": [float(np.median(f[:, 0])), float(yz[0]), float(yz[1])], "relay_face_x": x_face,
            "extent": (f[:, 1:].max(0) - f[:, 1:].min(0)).tolist(), "n": int(len(f))}


def measure_lamp(pts: np.ndarray, rgb: np.ndarray):
    """The red lamp's lens centre: a 16 mm disc fitted to the red points of its front face (the
    frontmost plane of red points near the relay); None if too little of it is seen."""
    red = (rgb[:, 0] > 180) & (rgb[:, 1] < 90) & (rgb[:, 2] < 90) & (pts[:, 0] > 0.22) & (pts[:, 0] < 0.258)
    q = pts[red]
    if len(q) < 6:
        return None
    h, edges = np.histogram(q[:, 0], bins=np.arange(0.22, 0.258, 0.0005))
    xf = float(edges[np.argmax(h)] + 0.00025)
    f = q[np.abs(q[:, 0] - xf) < 0.0008]
    if len(f) < 4:
        return np.median(q, axis=0)
    yz = disc_centre(f[:, 1:], 0.008)
    return np.array([xf, yz[0], yz[1]])


def disc_centre(p2: np.ndarray, r: float, step: float = 0.0001) -> np.ndarray:
    """Centre of a disc of radius r from points of its face that may cover only part of it: the
    centroid of all centres for which every point lies inside the disc (+ a quarter pixel)."""
    lo, hi = p2.max(0) - r, p2.min(0) + r
    if np.any(hi < lo):
        return 0.5 * (p2.min(0) + p2.max(0))
    g0, g1 = np.arange(lo[0], hi[0] + step, step), np.arange(lo[1], hi[1] + step, step)
    G = np.stack(np.meshgrid(g0, g1, indexing="ij"), -1).reshape(-1, 2)
    ok = np.ones(len(G), bool)
    for c in np.array_split(p2, max(1, len(p2) // 200)):
        ok &= (np.linalg.norm(G[:, None, :] - c[None], axis=-1) <= r + 0.0003).all(1)
    return G[ok].mean(0) if ok.any() else 0.5 * (p2.min(0) + p2.max(0))


def conductor_models(meas: dict) -> list[dict]:
    """Measured conductors in the grader's format (boxes and capsule segments)."""
    out = []
    (x1f, x1b) = meas["bars"]["x"]
    for i, (z0, z1) in enumerate(meas["bars"]["z"]):
        out.append({"name": f"bar{i}", "layer": 1, "type": "box", "center": [(x1f + x1b) / 2, 0.0, (z0 + z1) / 2],
                    "size": [x1b - x1f, 0.50, z1 - z0]})
    for i, d in enumerate(meas["droppers"]):
        out.append({"name": f"drop{i}", "layer": 2, "type": "cylinder", "a": [d["x"], d["y"], 0.85],
                    "b": [d["x"], d["y"], 1.35], "radius": d["r"]})
    for i, j in enumerate(meas.get("jumpers") or []):
        out.append({"name": f"jump{i}", "layer": 3, "type": "cylinder", "a": j["a"], "b": j["b"], "radius": j["r"]})
    return out


# ================================================================== the line
def line_clearance(tip: np.ndarray, d: np.ndarray, cons: list[dict]) -> float:
    """Arc distance of a shaft with its tip at ``tip``, axis toward the front along ``d``."""
    end = tip + SHAFT_LEN * d
    dist, _ = shaft_conductor_distance(end[None], tip[None], R_SHAFT, cons)
    return float(dist[0])


def plan_line(meas: dict, cons: list[dict], tip_tol: float | None = None) -> dict:
    """Best straight shaft through one gap of every layer to a point of the button face (within
    ``tip_tol`` of its measured centre, default P["tip_tol_button"])."""
    tip_tol = P["tip_tol_button"] if tip_tol is None else tip_tol
    bt = np.asarray(meas["button"]["face"])
    (x1f, x1b) = meas["bars"]["x"]
    bars, drops = meas["bars"]["z"], meas["droppers"]
    gz = [((bars[i][1] + bars[i + 1][0]) / 2) for i in range(len(bars) - 1)]
    gy = [((drops[i]["y"] + drops[i + 1]["y"]) / 2) for i in range(len(drops) - 1)]
    x1 = (x1f + x1b) / 2
    x2 = float(np.median([d["x"] for d in drops]))
    jm = meas.get("jumpers") or []
    gs = [((jm[i]["s"] + jm[i + 1]["s"]) / 2) for i in range(len(jm) - 1)]
    x3 = float(np.median([j["x"] for j in jm])) if jm else None
    m3 = np.asarray(meas["jumper_normal_yz"]) if jm else None

    def residual(v, zg, yg, sg, w_button=0.05):
        # v = (dy, dz, ky, kz): tip = button + (0, dy, dz); point at x: tip + (x - bx) * (1, ky, kz)
        dy, dz, ky, kz = v
        tip = bt + np.array([0.0, dy, dz])
        at = lambda x: tip + (x - bt[0]) * np.array([1.0, ky, kz])          # noqa: E731
        r = [at(x1)[2] - zg, at(x2)[1] - yg]
        if sg is not None:
            r.append(at(x3)[1:] @ m3 - sg)
        r += [w_button * dy, w_button * dz]                                 # pull to the button centre
        return np.asarray(r)

    def candidates(w_button):
        best = None
        for zg, yg, sg in itertools.product(gz, gy, gs if jm else [None]):
            v = np.zeros(4)
            for _ in range(20):                                             # Gauss-Newton (linear: 2 its)
                r0 = residual(v, zg, yg, sg, w_button)
                J = np.column_stack([(residual(v + e, zg, yg, sg, w_button) - r0) / 1e-6
                                     for e in np.eye(4) * 1e-6])
                step, *_ = np.linalg.lstsq(J, -r0, rcond=None)
                v = v + step
                if np.abs(step).max() < 1e-12:
                    break
            if math.hypot(v[0], v[1]) > tip_tol:
                continue
            dvec = -np.array([1.0, v[2], v[3]])
            dvec /= np.linalg.norm(dvec)
            tip = bt + np.array([0.0, v[0], v[1]])
            clr = line_clearance(tip, dvec, cons)
            if best is None or clr > best["clear"]:
                best = {"tip": tip, "dir": dvec, "clear": clr, "gaps": (zg, yg, sg)}
        return best

    best = candidates(0.05)
    if best is None:
        # three gap centres can leave no line through the button's middle (each gap centre may sit off
        # the sampled line): weight the button like a gap and let the refinement below find the
        # clearest line with the tip on the button
        best = candidates(1.0)
    if best is None:
        raise RuntimeError("no gap combination reaches the button")
    # local refinement: maximise the clearance with the tip on the button (pattern search)
    v = np.zeros(4)
    tip0, d0 = best["tip"], best["dir"]
    ky0, kz0 = d0[1] / d0[0], d0[2] / d0[0]

    def make(v):
        tip = tip0 + np.array([0.0, v[0], v[1]])
        dv = -np.array([1.0, ky0 + v[2], kz0 + v[3]])
        return tip, dv / np.linalg.norm(dv)

    def score(v):
        tip, dv = make(v)
        if np.linalg.norm(tip[1:] - bt[1:]) > tip_tol:
            return -1.0
        return line_clearance(tip, dv, cons)

    s0, h = score(v), np.array([0.0005, 0.0005, 0.002, 0.002])
    for _ in range(200):
        improved = False
        for k in range(4):
            for sg in (1, -1):
                w = v.copy()
                w[k] += sg * h[k]
                s = score(w)
                if s > s0 + 1e-7:
                    v, s0, improved = w, s, True
        if not improved:
            h *= 0.5
            if h.max() < 1e-6:
                break
    tip, dv = make(v)
    return {"tip": tip, "dir": dv, "clear": s0, "gaps": best["gaps"], "clear_centres": best["clear"]}


# ================================================================== the rod
def measure_rod(frames: list[dict], p_guess: np.ndarray, u_guess: np.ndarray, s_range=(0.06, 0.34),
                radius_gate: float = 0.02, exclude_x_above: float | None = None) -> dict:
    """Shaft axis from depth clouds: points within ``radius_gate`` of the guessed axis and between
    s_range along it (from the handle centre), cylinder fit with the 4 mm radius; the tip is the
    farthest shaft point along the axis."""
    P_ = []
    for f in frames:
        p, c, _ = cloud(f)
        grey = (np.abs(c[:, 0] - c[:, 2]) < 40) & (c.min(1) > 60)                # steel, not copper / orange
        P_.append(p[grey])
    pts = np.concatenate(P_)
    X = pts - p_guess
    s = X @ u_guess
    rad = np.linalg.norm(X - s[:, None] * u_guess, axis=1)
    m = (s > s_range[0]) & (s < s_range[1]) & (rad < radius_gate)
    if exclude_x_above is not None:
        m &= pts[:, 0] < exclude_x_above
    q = pts[m]
    if len(q) < 30:
        raise RuntimeError(f"rod: only {len(q)} shaft points")
    p, u, rms, n, _ = fit_cylinder(q, p_guess, u_guess, R_SHAFT)
    if u @ u_guess < 0:
        u = -u
    X = q - p
    s = X @ u
    on = np.abs(np.linalg.norm(X - s[:, None] * u, axis=1) - R_SHAFT) < 0.0015
    tip = p + float(np.max(s[on])) * u
    return {"p": p, "u": u, "tip": tip, "rms": rms, "n": n, "n_cand": int(len(q))}


# ================================================================== state helpers
def tcp_R(env):
    p, q = C.tcp(env)
    return p, C.quat_to_mat(q)


def lamp_green(frame: dict) -> bool:
    rgb = np.asarray(frame["rgb"]).astype(int)
    g = (rgb[..., 1] > 150) & (rgb[..., 0] < 100) & (rgb[..., 2] < 140)
    return int(g.sum()) >= 6


def hand_R(x_axis, roll=0.0):
    """Hand frame whose x is the rod axis toward the tip, z as close to world down as possible,
    turned by ``roll`` about x."""
    x = x_axis / np.linalg.norm(x_axis)
    z = np.array([0, 0, -1.0])
    z = z - (z @ x) * x
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    c, s = math.cos(roll), math.sin(roll)
    z, y = c * z + s * y, c * y - s * z
    return np.stack([x, y, z], 1)


def rot_to(u, v):
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    w = np.cross(u, v)
    s, c = np.linalg.norm(w), float(u @ v)
    if s < 1e-12:
        return np.eye(3)
    k = w / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


class Rod:
    """The shaft in the hand frame: unit axis ``u_h`` (toward the tip) and tip point ``tip_h``."""

    def __init__(self, u_h, tip_h):
        self.u_h, self.tip_h = np.asarray(u_h, float), np.asarray(tip_h, float)

    @classmethod
    def from_world(cls, env, meas):
        p, R = tcp_R(env)
        return cls(R.T @ meas["u"], R.T @ (meas["tip"] - p))

    def world(self, env):
        p, R = tcp_R(env)
        return p + R @ self.tip_h, R @ self.u_h

    def hand_for(self, tip, d, roll):
        """Hand rotation and TCP position that put the tip at ``tip`` with the shaft along -d."""
        R = hand_R(-d, roll) @ rot_to(self.u_h, np.array([1.0, 0.0, 0.0]))
        return tip - R @ self.tip_h, R


def truth_rod(env):
    """PRIVILEGED (logging only): the shaft's true tip and axis."""
    p, q = C.pose(env, "Rod")
    R = C.quat_to_mat(q)
    tl = env.ep.params["rod_tip_local"][0]
    return p + R @ np.array([tl, 0, 0]), R @ np.array([1.0, 0, 0])


def rot_axis_angle(w: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


class Servo:
    """Moves the measured shaft along the line. While moving, the command is the hand pose that would
    put the shaft on the line (``Rod.hand_for``) plus fixed corrections; at checkpoints (every
    ``check`` metres and at the end) it stops, lets the arm settle, reads the shaft's actual line
    from proprioception (actual TCP pose x rod in the hand) and corrects the lateral tip error and
    the axis error once, until both are small. No integration while the arm is moving."""

    def __init__(self, env, rod: Rod, d, roll):
        self.env, self.rod, self.d, self.roll = env, rod, np.asarray(d, float), roll
        self.corr = np.zeros(3)
        self.lat = np.zeros(3)                      # press: hand offset that keeps the lateral load off
        self.Rc = np.eye(3)
        self.tip_cmd = None
        self.worst_lat = 0.0
        self.checks = []

    def command(self, tip):
        ph, Rh = self.rod.hand_for(tip, self.d, self.roll)
        R = self.Rc @ Rh
        p = tip + self.Rc @ (ph - tip) + self.corr + self.lat
        self.env.set_ee_target(p.tolist(), C.mat_to_quat(R).tolist())
        self.tip_cmd = np.asarray(tip, float)

    def error(self):
        t_act, u_act = self.rod.world(self.env)
        e = self.tip_cmd - t_act
        lat = e - (e @ self.d) * self.d
        return e, lat, np.cross(u_act, -self.d)

    def settle(self, along=True, tol_lat=0.00012, tol_ang=0.0004, wait=0.24, tries=4):
        for _ in range(tries):
            self.env.wait(wait)
            e, lat, w = self.error()
            done = np.linalg.norm(lat) < tol_lat and np.linalg.norm(w) < tol_ang
            self.checks.append((round(1000 * float(np.linalg.norm(lat)), 3), round(math.degrees(float(np.linalg.norm(w))), 4)))
            if done:
                break
            self.corr += e if along else lat
            # rotate the command about the tip so the axis lines up
            self.Rc = rot_axis_angle(w) @ self.Rc
            self.command(self.tip_cmd)
        e, lat, w = self.error()
        return float(np.linalg.norm(lat)), math.degrees(float(np.linalg.norm(w)))

    def move(self, a, b, speed, check=0.03, settle=True):
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        n_seg = max(1, int(math.ceil(L / check))) if check else 1
        for j in range(n_seg):
            a_j, b_j = a + (b - a) * (j / n_seg), a + (b - a) * ((j + 1) / n_seg)
            n = max(1, int(math.ceil(np.linalg.norm(b_j - a_j) / speed / self.env.control_dt)))
            for k in range(1, n + 1):
                self.command(a_j + (b_j - a_j) * (k / n))
                self.env.step()
                _, lat, _ = self.error()
                self.worst_lat = max(self.worst_lat, float(np.linalg.norm(lat)))
            if settle or j < n_seg - 1:
                self.settle(along=(j == n_seg - 1))
        t_act, u_act = self.rod.world(self.env)
        return float(np.linalg.norm(b - t_act)), math.degrees(math.acos(np.clip(u_act @ -self.d, -1, 1)))


def wrist_along(env, d) -> float:
    """Wrist force component that pushes the rod back toward the front (the button's reaction)."""
    return float(C.wrist_force(env) @ d)


def measure_door(frames) -> dict | None:
    """The open cabinet door (the large panel left of the cabinet, +y): a vertical plane fitted to
    the depth points in front of the cabinet's left side. Returns its hinge-side end, direction
    along the panel (away from the hinge) and the unit normal toward the room."""
    P_ = [cloud(f)[0] for f in frames]
    pts = np.concatenate(P_)
    m = (pts[:, 1] > 0.32) & (pts[:, 0] < -0.045) & (pts[:, 0] > -0.6) & (pts[:, 2] > 0.8) & (pts[:, 2] < 1.4)
    q = pts[m, :2]
    if len(q) < 200:
        return None
    c = q.mean(0)
    _, _, Vt = np.linalg.svd(q - c, full_matrices=False)
    v = Vt[0] if Vt[0][1] > 0 else -Vt[0]                    # along the panel, away from the hinge (+y)
    s_ = (q - c) @ v
    near = c + s_.min() * v
    n = np.array([v[1], -v[0]])
    if n @ (np.array([-0.5, 0.0]) - near) < 0:              # normal toward the robot side
        n = -n
    return {"end": near.tolist(), "along": v.tolist(), "normal": n.tolist(), "length": float(np.ptp(s_))}


def links_clear(pts_by_link: dict, door: dict | None) -> float:
    """Smallest clearance (m) of a configuration's link points from the cabinet front (x = 0), the
    neighbouring columns' fronts (x = -0.035 for y > 0.29) and the open door's plane; negative = hit."""
    best = 9.0
    for w in pts_by_link.values():
        best = min(best, float((-0.005 - w[:, 0]).min()))
        side = w[:, 1] > 0.29
        if side.any():
            best = min(best, float((-0.045 - w[side, 0]).min()))
        if door is not None:
            e, v, n = (np.asarray(door[k], float) for k in ("end", "along", "normal"))
            a = (w[:, :2] - e) @ v
            inside = a > -0.02                              # only part of the panel is in view: unbounded
            if inside.any():
                best = min(best, float(((w[inside, :2] - e) @ n).min()) - 0.02)
    return best


def choose_roll(env, tip_end, tip_start, d, rod: Rod, door=None):
    """Hand roll about the shaft (free: the shaft is round) for which a kinematic replica of the IK
    follows the whole stroke with every link clear of the cabinet front, the neighbouring columns and
    the open door, with the largest joint margin."""
    import franka_kin as K
    K.set_base(env.ep.robot_bases[0][:3])
    K.Q_NULL[0] = float(env.ep.robot_start_joints.get("panda_joint1", K.Q_NULL[0]))   # the IK's null posture
    q_now = C.joints(env)
    best = None
    for roll in np.radians(np.arange(-90, 91, 15)):         # wider rolls flip the hand: the real arm wanders
        q = q_now.copy()
        err, margin, clear = 0.0, 9.0, 9.0
        for u in np.linspace(0.0, 1.0, 6):
            tip = tip_start + (tip_end - tip_start) * u
            p, R = rod.hand_for(tip, d, roll)
            for _ in range(150 if u == 0.0 else 60):
                q = K.ik_step(q, p, R)
            pc, _ = K.tcp_pose(q)
            err = max(err, float(np.linalg.norm(pc - p)))
            margin = min(margin, float(np.min(np.minimum(q - K.Q_LO, K.Q_HI - q))))
            clear = min(clear, links_clear(K.world_points(q), door))
        ok = err < 1e-3 and clear > 0.015 and margin > 0.25      # not folded against a joint limit
        sc = (ok, min(margin, 4 * clear))
        if best is None or sc > best[0]:
            best = (sc, float(roll), clear)
    return best[1], (best[0][0], best[0][1], best[2])


# ================================================================== the plan
def survey(env, poses=None, back=True):
    """Wrist close-ups of the cut-out with the hand pointing into the cabinet; returns frames."""
    p_start, q_start = REPORT.setdefault("_start_pose", C.tcp(env))
    a = math.radians(P["survey_pitch_deg"])
    z = np.array([math.cos(a), 0.0, -math.sin(a)])                          # hand z: into the cabinet
    x = np.array([0.0, 0.0, -1.0]) - (-math.sin(a)) * z                    # hand x: down
    x /= np.linalg.norm(x)
    REPORT["_survey_R"] = np.stack([x, np.cross(z, x), z], 1)
    qw = C.mat_to_quat(REPORT["_survey_R"])
    frames = []
    for k, pos in enumerate(poses or P["survey"]):
        C.move_line(env, pos, qw, speed=0.15, tol=0.003, timeout=2.0)
        env.wait(0.2)
        REPORT.setdefault("survey_tcp_err_mm", []).append(1000 * float(np.linalg.norm(C.tcp(env)[0] - pos)))
        frames += grab(env, ["wrist"])
    if back:
        go_back_to_start(env)
    return frames


def look_along(env, frame_wrist: dict, cam_pos, view_dir):
    """Put the wrist camera at ``cam_pos`` looking along ``view_dir`` (roll chosen so that a
    kinematic replica of the IK reaches the pose with every link in front of the cabinet) and take
    a depth frame. The camera-to-TCP transform comes from an earlier wrist frame and the TCP pose
    at that moment. Returns the frame or None."""
    import franka_kin as K
    K.set_base(env.ep.robot_bases[0][:3])
    K.Q_NULL[0] = float(env.ep.robot_start_joints.get("panda_joint1", K.Q_NULL[0]))
    T_tc = REPORT["_T_tcp_cam"]
    z = np.asarray(view_dir, float) / np.linalg.norm(view_dir)
    q_now = C.joints(env)
    p_now, R_now = tcp_R(env)
    best = None
    for roll in np.radians(np.arange(0, 360, 30)):
        a = np.array([0.0, 0.0, 1.0]) - z[2] * z
        a /= np.linalg.norm(a)
        x = math.cos(roll) * a + math.sin(roll) * np.cross(z, a)
        Rc = np.stack([x, np.cross(z, x), z], 1)                      # camera axes (ROS: z forward)
        R_tcp = Rc @ T_tc[:3, :3].T
        p_tcp = np.asarray(cam_pos, float) - R_tcp @ T_tc[:3, 3]
        q, _ = K.simulate_move(q_now.copy(), p_now, R_now, p_tcp, R_tcp, 0.15)
        pc, Rk = K.tcp_pose(q)
        err = float(np.linalg.norm(pc - p_tcp))
        ang = math.degrees(math.acos(np.clip((np.trace(Rk.T @ R_tcp) - 1) / 2, -1, 1)))
        margin = float(np.min(np.minimum(q - K.Q_LO, K.Q_HI - q)))
        clear = links_clear(K.world_points(q), REPORT.get("_door"))
        if err < 0.002 and ang < 0.5 and margin > 0.1 and clear > 0.005:
            if best is None or margin > best[0]:
                best = (margin, p_tcp, R_tcp)
    if best is None:
        return None
    C.move_line(env, best[1], C.mat_to_quat(best[2]), speed=0.15, tol=0.002, timeout=2.0)
    env.wait(0.3)
    return grab(env, ["wrist"])[0]


def go_back_to_start(env):
    """Back to the start pose (the IK's null posture) through a waypoint in front of the robot;
    checked against the start joints (proprioception), repeated once if the elbow did not return."""
    p_start, q_start = REPORT["_start_pose"]
    for attempt in range(2):
        C.move_line(env, [-0.30, -0.15, 1.15], None, speed=0.2, timeout=2.0)
        C.move_line(env, [-0.30, -0.15, 1.15], q_start, speed=0.2, timeout=3.0)
        C.move_line(env, p_start, q_start, speed=0.2, timeout=3.0)
        env.wait(0.6)
        dev = float(np.abs(C.joints(env) - REPORT["_start_joints"]).max())
        REPORT.setdefault("back_to_start_dev_rad", []).append(dev)
        if dev < 0.15:
            break


def rod_in_cradle(frames) -> dict:
    """The rod lying in its cradle (fixed views): handle centre and axis. The cradle is on the
    cabinet's right (-y); the rod lies roughly along y at about x -0.12, z 0.90."""
    meas = measure_rod(frames, np.array([-0.12, -0.31, 0.90]), np.array([0.0, -1.0, 0.0]), s_range=(0.07, 0.33),
                       radius_gate=0.03)
    # handle centre = tip - 0.31 along the axis (shaft 0.26 + half the 0.10 handle: the prompt's
    # rod; an agent measures it from the handle's orange points the same way)
    meas["origin"] = meas["tip"] - 0.31 * meas["u"]
    return meas


def pick(env, start):
    """Hand straight down over the handle centre, fingers across the handle, close, lift."""
    u = start["u"]
    yaw_x = np.array([u[0], u[1], 0.0])
    yaw_x /= np.linalg.norm(yaw_x)
    Rg = np.stack([yaw_x, np.cross([0, 0, -1.0], yaw_x), [0, 0, -1.0]], 1)
    qg = C.mat_to_quat(Rg)
    o = start["origin"]
    env.set_gripper(0.06)
    C.move_line(env, [-0.30, o[1] + 0.05, 1.05], qg, speed=0.25, timeout=3.0)     # in front of the cradle
    C.move_line(env, o + [0, 0, 0.10], qg, speed=0.2, timeout=3.0)
    C.move_line(env, o + [0, 0, 0.002], qg, speed=0.05, tol=0.0015, timeout=2.0)
    env.wait(0.3)
    env.grip(0.0, settle_s=0.8)
    C.move_line(env, o + [0, 0, 0.08], qg, speed=0.05, timeout=2.0)
    env.wait(0.3)
    return qg


def solve(env, direct: bool = False, careless: bool = False):
    t_wall = time.time()
    ep = env.ep
    REPORT.clear()
    REPORT.update({"seed": ep.seed, "tier": ep.difficulty})
    fixed = ["forward", "left", "right", "profile"]
    # ---- 1. survey
    REPORT["_start_joints"] = C.joints(env)
    f0 = grab(env, fixed)
    start = rod_in_cradle(f0)
    t_true, u_true = truth_rod(env)
    REPORT["cradle_rod_err_mm"] = 1000 * float(np.linalg.norm(start["tip"] - t_true))
    REPORT["_door"] = measure_door(f0[:2])
    close = survey(env, back=False)
    meas = survey_conductors(close + [f0[3]])
    if "button" not in meas:
        # nothing of the button seen yet: it is "under the red lamp" (the prompt); the lamp's lens
        # stands proud of the relay face and is seen in the close-ups / `profile`
        pts, rgb = (np.concatenate(v) for v in zip(*[cloud(f)[:2] for f in close + [f0[3]]]))
        c = measure_lamp(pts, rgb)
        if c is not None:
            meas["button"] = {"face": [c[0] + 0.0035, c[1], c[2] - 0.03], "n": 0, "provisional": True,
                              "below_lamp": [c[1], c[2]]}
    if "button" not in meas:
        # nor the lamp: aim the first line at the middle of the relay face
        pts, rgb = (np.concatenate(v) for v in zip(*[cloud(f)[:2] for f in close + [f0[3]]]))
        grey = (np.abs(rgb[:, 0] - rgb[:, 2]) < 30) & (rgb.max(1) > 45) & (rgb.max(1) < 140) & \
               (pts[:, 0] > 0.20) & (pts[:, 0] < 0.258) & (np.abs(pts[:, 1]) < 0.25)
        h, edges = np.histogram(pts[grey, 0], bins=np.arange(0.20, 0.258, 0.0005))
        x_face = float(edges[np.argmax(h)] + 0.00025)                       # the relay's face plane
        c = np.median(pts[grey & (np.abs(pts[:, 0] - x_face) < 0.0008)], axis=0)
        meas["button"] = {"face": [c[0] - 0.0045, c[1], c[2]], "n": 0, "provisional": True}
    cons = conductor_models(meas)
    if not direct:
        # a first line from the coarse button estimate, then the wrist camera on its extension,
        # looking through the same gaps straight at the button; re-measure the button, re-plan
        f = close[-1]
        p_t, R_t = tcp_R(env)
        T_wt = np.eye(4)
        T_wt[:3, :3], T_wt[:3, 3] = R_t, p_t
        REPORT["_T_tcp_cam"] = np.linalg.inv(T_wt) @ np.asarray(f["T_world_cam"], float)
        REPORT["button_coarse_err_mm"] = (1000 * (np.asarray(meas["button"]["face"]) - np.asarray(ep.params["button_face"]))).tolist()
        # the lamp (red lens proud of the relay face) is seen in the close-ups / `profile`; the button
        # is "under the red lamp" (the prompt): a dark disc anywhere else is not the button
        Pa, Ca = (np.concatenate(v) for v in zip(*[cloud(x)[:2] for x in close + [f0[3]]]))
        lamp = measure_lamp(Pa, Ca)
        REPORT["lamp_seen"] = lamp is not None

        def under_lamp(b):
            if b is None or lamp is None:
                return b
            dy, dz = b["face"][1] - lamp[1], lamp[2] - b["face"][2]
            return b if abs(dy) < 0.012 and 0.015 < dz < 0.06 else None

        if not meas["button"].get("provisional") and under_lamp(meas["button"]) is None:
            meas["button"] = {"face": [lamp[0] + 0.0035, lamp[1], lamp[2] - 0.03], "n": 0, "provisional": True}
        looks = []
        for _ in range(3):
            line0 = plan_line(meas, cons, tip_tol=0.03 if meas["button"].get("provisional") else None)
            fl = look_along(env, f, line0["tip"] + P["look_dist"] * line0["dir"], -line0["dir"])
            if fl is None:
                break
            looks.append(fl)
            pts, rgb, _ = cloud(fl)
            b = under_lamp(measure_button(pts, rgb))
            if b and b["n"] >= 30:                       # the whole face in one view: take it
                meas["button"] = b
                break
            P_, C_ = (np.concatenate(v) for v in zip(*[cloud(x)[:2] for x in close + looks]))
            b = under_lamp(measure_button(P_, C_))       # else the union of all views so far
            if b:
                meas["button"] = b
        close += looks
        REPORT["look_along"] = len(looks)
        C.move_line(env, P["survey"][0], C.mat_to_quat(REPORT["_survey_R"]), speed=0.15, timeout=2.0)
    go_back_to_start(env)
    REPORT["survey_views"] = len(close)
    if OUT and os.environ.get("LP_SAVE_FRAMES"):
        save_frames(Path(OUT) / f"frames_{ep.difficulty}_{ep.seed}.npz", close + f0, env)
    cons = conductor_models(meas)
    REPORT["survey"] = survey_error(env, meas)
    log("survey", json.dumps(REPORT["survey"], default=float))
    # ---- 2. line
    if direct:
        bt = np.asarray(meas["button"]["face"])
        line = {"tip": bt, "dir": np.array([-1.0, 0.0, 0.0]), "clear": line_clearance(bt, np.array([-1.0, 0, 0]), cons)}
    else:
        line = plan_line(meas, cons)
    tip_b, d = line["tip"], line["dir"]
    true_cons = ep.params["conductors"]
    REPORT["line"] = {"planned_clear_mm": 1000 * line["clear"],
                      "true_clear_mm": 1000 * line_clearance(tip_b, d, true_cons),
                      "tip_from_button_mm": 1000 * float(np.linalg.norm(tip_b[1:] - np.asarray(ep.params["button_face"])[1:]))}
    log("line", REPORT["line"])
    # ---- 3. pick
    pick(env, start)
    # ---- 4. standoff + measurement in the hand
    def on_line(x):
        return tip_b + (tip_b[0] - x) / -d[0] * d
    p_so, p_pre = on_line(P["standoff_x"]), on_line(P["pre_x"])
    p_hand, R_hand = tcp_R(env)
    rod0 = Rod(np.array([1.0, 0, 0]) @ np.eye(3), np.array([0.31, 0, 0]))   # prior: as grasped
    roll, kin = choose_roll(env, tip_b, p_so, d, rod0, REPORT.get("_door"))
    REPORT["roll_deg"], REPORT["kin_ok"], REPORT["kin_clear_m"] = math.degrees(roll), kin[0], kin[2]
    C.move_line(env, [-0.40, -0.22, 1.18], None, speed=0.2, timeout=3.0)
    ph, Rh = rod0.hand_for(p_so + 0.03 * d, d, roll)
    C.move_line(env, [-0.42, ph[1], ph[2] + 0.04], C.mat_to_quat(Rh), speed=0.2, timeout=3.0)
    C.move_line(env, ph, C.mat_to_quat(Rh), speed=0.15, timeout=3.0)
    env.wait(0.4)
    rod = measure_in_hand(env, rod0, fixed + ["wrist"])
    sv = Servo(env, rod, d, roll)
    t_now, _ = rod.world(env)
    sv.move(t_now, p_so, speed=0.05, check=None)
    rod = measure_in_hand(env, rod, fixed + ["wrist"], tag="standoff")
    sv.rod = rod
    REPORT["t_standoff"] = env.time
    e = sv.move(p_so, p_pre, speed=0.03, check=None)
    REPORT["pre"] = {"tip_err_mm": 1000 * e[0], "axis_err_deg": e[1], "true": truth_errors(env, rod, p_pre, d)}
    log("pre", REPORT["pre"])
    # ---- 5. advance, re-measuring the shaft in the hand once the tip is past layer 1
    x_re = meas["bars"]["x"][1] + 0.02
    p_re = on_line(x_re)
    sv.move(p_pre, p_re, speed=P["speed_in"], check=P["check_in"])
    rod = measure_in_hand(env, rod, ["profile", "left", "forward"], tag="inside")
    sv.rod = rod
    p_touch = tip_b + 0.0015 * d                                                # 1.5 mm before the face
    sv.move(p_re, p_touch, speed=P["speed_in"], check=P["check_in"])
    REPORT["servo_checks"] = sv.checks[-6:]
    REPORT["servo_worst_lat_mm"] = 1000 * sv.worst_lat
    REPORT["at_button"] = truth_errors(env, rod, tip_b, d)
    REPORT["t_button"] = env.time
    log("at button", REPORT["at_button"])
    # ---- 6. press
    press(env, sv, p_touch, d, careless=careless)
    # the press can turn the rod in the fingers (a few tenths of a degree, permanently): measure it
    # again before taking it out along the line
    rod = sv.rod
    # back the tip off the button first (its position along the axis is known to about a millimetre)
    p_off = p_touch + 0.006 * d
    sv.move(p_touch, p_off, speed=0.01, check=None, settle=False)
    env.wait(0.3)
    rod = measure_in_hand(env, rod, ["profile", "left", "forward"], tag="after_press", keep_along=True,
                          near_button=True)
    sv.rod = rod
    sv.settle(along=False, tries=8)
    p_touch = p_off
    REPORT["after_press"] = truth_errors(env, rod, p_touch, d)
    # ---- 7. withdraw and stow
    p_mid = p_touch + 0.06 * d                         # out of the jumpers and droppers slowly, checked
    sv.move(p_touch, p_mid, speed=0.015, check=0.015)
    sv.move(p_mid, p_pre, speed=P["speed_out"], check=0.07)
    sv.move(p_pre, p_so, speed=0.04, check=None, settle=False)
    REPORT["t_out"] = env.time
    stow(env, rod, start)
    REPORT["sim_s"] = env.time
    REPORT["wall_s"] = time.time() - t_wall
    log("done", json.dumps({k: REPORT[k] for k in ("sim_s", "wall_s")}))
    if OUT:
        Path(OUT).mkdir(parents=True, exist_ok=True)
        tag = "_direct" if direct else ("_careless" if careless else "")
        (Path(OUT) / f"oracle_{ep.difficulty}_{ep.seed}{tag}.json").write_text(
            json.dumps(REPORT, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


def measure_in_hand(env, prior: Rod, names, tag="hand", keep_along: bool = False, near_button: bool = False) -> Rod:
    """The shaft in the hand from depth (cylinder fit). ``keep_along``: keep the prior's tip position
    along the axis (when the tip end itself is hidden, e.g. against the button) and update only the
    direction and the lateral position. ``near_button``: the tip is at the relay: fit only the shaft
    up to 3 cm from the tip and in front of x = 0.22 (the relay face is grey like the shaft), and
    keep the prior if the new fit disagrees with it by more than 2 deg or 5 mm (a misfit; the press
    itself turns the rod by up to about 1 deg)."""
    fr = grab(env, names)
    t_w, u_w = prior.world(env)
    o_w = t_w - 0.31 * u_w
    try:
        if near_button:
            m = measure_rod(fr, o_w, u_w, s_range=(0.08, 0.28), radius_gate=0.012, exclude_x_above=0.22)
        else:
            m = measure_rod(fr, o_w, u_w, s_range=(0.08, 0.34), radius_gate=0.012)
    except RuntimeError as exc:
        log("rod", tag, "kept the prior:", exc)
        REPORT.setdefault("rod_meas_rejected", []).append(tag)
        return prior
    if keep_along:
        m["tip"] = m["tip"] + float((t_w - m["tip"]) @ m["u"]) * m["u"]
    if near_button or tag not in ("hand",):
        dt = m["tip"] - t_w
        lat = float(np.linalg.norm(dt - (dt @ u_w) * u_w))
        dang = math.degrees(math.acos(np.clip(m["u"] @ u_w, -1, 1)))
        if dang > 2.0 or lat > 0.005:                       # a gross misfit, not the press's turn
            log("rod", tag, f"kept the prior: the fit moved {dang:.2f} deg / {1000 * lat:.1f} mm")
            REPORT.setdefault("rod_meas_rejected", []).append(tag)
            return prior
    rod = Rod.from_world(env, m)
    tt, ut = truth_rod(env)
    err = {"tip_mm": 1000 * float(np.linalg.norm(m["tip"] - tt)),
           "tip_lateral_mm": 1000 * float(np.linalg.norm((m["tip"] - tt) - ((m["tip"] - tt) @ ut) * ut)),
           "axis_deg": math.degrees(math.acos(np.clip(m["u"] @ ut, -1, 1))), "rms_mm": 1000 * m["rms"], "n": m["n"]}
    REPORT.setdefault("rod_meas", {})[tag] = err
    log("rod", tag, json.dumps(err))
    return rod


def truth_errors(env, rod: Rod, tip_target, d):
    """PRIVILEGED (logging only): the true shaft vs the target line, the true arc distance."""
    tt, ut = truth_rod(env)
    err = tt - tip_target
    return {"tip_err_mm": 1000 * float(np.linalg.norm(err - (err @ d) * d)),
            "axis_err_deg": math.degrees(math.acos(np.clip(ut @ -d, -1, 1))),
            "arc_mm": 1000 * line_clearance(tt, -ut, env.ep.params["conductors"])}


def press(env, sv: Servo, p_touch, d, careless: bool = False):
    """Push along the measured rod in small steps until the wrist shows +press_target N, hold until
    the lamp in the `profile` view is green, release; never above press_max (the stop at 4 mm is
    8.8 N, 12 N breaks the button). While pushing, the hand follows the load the wrist feels across
    the rod (``lat_gain`` per step), so the push stays along the rod and the rod is not turned in
    the fingers. The servo's position corrections are frozen during the push.

    ``careless``: the scripted careless press: 3 deg off the rod's axis, 1 mm steps, no lateral
    servo, on until the wrist shows more than the stop force."""
    e = -d
    if careless:
        n1 = np.cross(d, [0.0, 0.0, 1.0])
        n1 /= np.linalg.norm(n1)
        e = rot_axis_angle(math.radians(3.0) * n1) @ e

    def cmd(push):
        sv.command(p_touch)
        sv.env.set_ee_target((sv.env.arms[0].target_pos[0].detach().cpu().numpy().astype(float) + push * e).tolist())

    def lateral(wf):
        return wf - (wf @ d) * d

    def arc_now():
        tt, ut = truth_rod(env)                         # PRIVILEGED, logging only
        return line_clearance(tt, -ut, env.ep.params["conductors"])

    cmd(0.0)
    env.wait(0.3)                                       # at rest before the free reading
    wfs = []
    for _ in range(5):
        env.step()
        wfs.append(C.wrist_force(env))
    wf0 = np.mean(wfs, axis=0)
    base = float(wf0 @ d)
    push, f, rows, arcs = 0.0, 0.0, [], [arc_now()]

    def step_and_read(dt):
        nonlocal f
        env.wait(dt)
        wf = C.wrist_force(env) - wf0
        f = float(wf @ d)
        if not careless:
            sv.lat = sv.lat + P["lat_gain"] * lateral(wf)
            n = float(np.linalg.norm(sv.lat))
            if n > P["lat_max"]:
                sv.lat *= P["lat_max"] / n
        arcs.append(arc_now())
        return wf

    if careless:
        while push < 0.015:
            push += 0.001
            cmd(push)
            step_and_read(0.3)
            rows.append((round(push * 1000, 2), round(f, 2)))
            if f >= 9.0:
                push += 0.001                           # one more step: "to the stop"
                cmd(push)
                step_and_read(0.5)
                break
        green = lamp_green(env.get_camera("profile"))
    else:
        while push < 0.014:                             # coarse ramp, stopped 2 N short (the arm lags)
            push += P["press_step"]
            cmd(push)
            step_and_read(0.12)
            rows.append((round(push * 1000, 2), round(f, 2)))
            if f >= P["press_target"] - 2.0:
                break
        # fine approach and hold: 0.1 mm steps every 0.2 s toward the target force
        t0 = env.time
        green = False
        while env.time - t0 < 6.0:
            step_and_read(0.2)
            if f > P["press_max"]:
                push -= 0.0005
            elif f > P["press_target"] + 0.25:
                push -= 0.0001
            elif f < P["press_target"] - 0.25:
                push += 0.0001
            cmd(push)
            if env.time - t0 > P["hold_s"] and abs(f - P["press_target"]) < 0.6:
                green = lamp_green(env.get_camera("profile"))
                if green:
                    break
    REPORT["press"] = {"push_mm": 1000 * push, "force_N": f, "green_seen": green, "trace": rows[-12:],
                       "t_green_seen": env.time, "lateral_offset_mm": 1000 * float(np.linalg.norm(sv.lat)),
                       "min_arc_mm_during_press": 1000 * float(min(arcs)),
                       "button_depth_mm_true": 1000 * float((C.pose(env, "Button")[0] - env.ep.params["button_rest"]) @
                                                             env.ep.params["button_axis"])}
    log("press", {k: v for k, v in REPORT["press"].items() if k != "trace"})
    # release. The push turns the rod in the fingers (partly elastically, partly for good) and the
    # hand may have followed the lateral load; the moment the tip lifts off, the shaft takes the
    # hand's line. So: take the push back until the wrist shows only ~1 N (the tip still touching,
    # the elastic part of the turn gone), measure the rod in the hand again (cameras), move the hand
    # over 0.5 s to the pose that puts the rod as measured on the line, then lift off.
    a = env.arms[0]
    while push > 0.0 and not careless:
        push = max(0.0, push - 0.0002)
        cmd(push)
        step_and_read(0.06)
        if f < 1.0:
            break
    if not careless:
        p_old = a.target_pos[0].detach().cpu().numpy().astype(float)
        q_old = a.target_quat[0].detach().cpu().numpy().astype(float)
        rod_new = measure_in_hand(env, sv.rod, ["profile", "left", "forward"], tag="pressed", keep_along=True,
                                  near_button=True)
        sv.rod, sv.lat = rod_new, np.zeros(3)
        cmd(push)
        p_new = a.target_pos[0].detach().cpu().numpy().astype(float)
        q_new = a.target_quat[0].detach().cpu().numpy().astype(float)
        if q_new @ q_old < 0:
            q_new = -q_new
        for k in range(1, 11):
            u_ = k / 10
            qk = q_old + (q_new - q_old) * u_
            env.set_ee_target((p_old + (p_new - p_old) * u_).tolist(), (qk / np.linalg.norm(qk)).tolist())
            env.wait(0.05)
            arcs.append(arc_now())
        REPORT["press"]["min_arc_mm_during_press"] = 1000 * float(min(arcs))
    for k in range(10):
        cmd(push * (1 - (k + 1) / 10))
        env.wait(0.04)
        arcs.append(arc_now())
    REPORT["press"]["min_arc_mm_press_and_release"] = 1000 * float(min(arcs))


def stow(env, rod: Rod, start):
    """Back to the cradle: hand down, the rod's measured axis level along the cradle, handle centre
    over its starting point, lower onto the forks, open, lift away."""
    u = start["u"]
    o_target = start["origin"]
    # the rod in the hand: its axis and origin (handle centre) in the hand frame
    o_h = rod.tip_h - 0.31 * rod.u_h
    # hand orientation that makes the measured rod axis level and along the cradle direction
    yaw_x = np.array([u[0], u[1], 0.0])
    yaw_x /= np.linalg.norm(yaw_x)
    Rg = np.stack([yaw_x, np.cross([0, 0, -1.0], yaw_x), [0, 0, -1.0]], 1)
    Rg = rot_to(Rg @ rod.u_h, yaw_x) @ Rg
    # back out along the rod (tip well in front of the cabinet), then rotate in place, then carry
    p_now, R_now = tcp_R(env)
    u_now = R_now @ rod.u_h
    back = p_now - max(0.0, 0.07 + float((p_now + R_now @ rod.tip_h)[0])) / max(u_now[0], 0.3) * u_now
    C.move_line(env, back, None, speed=0.1, timeout=2.0)
    # turn in place, high and away from both the cabinet and the robot's own shoulder
    C.move_line(env, [-0.38, -0.10, 1.25], None, speed=0.15, timeout=2.0)
    C.move_line(env, [-0.38, -0.10, 1.25], C.mat_to_quat(Rg), speed=0.15, timeout=3.0)
    env.wait(0.3)
    ph = o_target + np.array([0, 0, 0.08]) - Rg @ o_h
    C.move_line(env, ph, C.mat_to_quat(Rg), speed=0.2, timeout=3.0)
    ph = o_target + np.array([0, 0, 0.003]) - Rg @ o_h
    C.move_line(env, ph, C.mat_to_quat(Rg), speed=0.04, tol=0.001, timeout=2.0)
    env.wait(0.4)
    env.grip(0.06, settle_s=0.6)
    C.move_line(env, ph + [0, 0, 0.10], None, speed=0.1, timeout=2.0)
    env.wait(0.5)


def save_frames(path, frames, env):
    """Development: the survey frames and the true layout, for offline perception work."""
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {}
    for i, f in enumerate(frames):
        for k in ("rgb", "depth", "K", "T_world_cam"):
            d[f"{i}.{k}"] = f[k]
        d[f"{i}.camera"] = np.array(f["camera"])
    np.savez_compressed(path, params=np.array(json.dumps(env.ep.params, default=float)), **d)


def survey_error(env, meas) -> dict:
    """PRIVILEGED (logging only): measured vs true gap centres, conductor positions, button."""
    p = env.ep.params
    cons = p["conductors"]
    out = {}
    tb = sorted(c["center"][2] for c in cons if c["layer"] == 1)
    mb = [0.5 * (a + b) for a, b in meas["bars"]["z"]]
    out["bars_found"] = f"{len(mb)}/{len(tb)}"
    out["bar_z_err_mm"] = [1000 * min(abs(m - t) for t in tb) for m in mb]
    td = sorted(c["a"][1] for c in cons if c["layer"] == 2)
    out["drops_found"] = f"{len(meas['droppers'])}/{len(td)}"
    out["drop_y_err_mm"] = [1000 * min(abs(m["y"] - t) for t in td) for m in meas["droppers"]]
    out["drop_x_err_mm"] = [1000 * (m["x"] - cons[[c["layer"] for c in cons].index(2)]["a"][0]) for m in meas["droppers"]]
    out["drop_r_mm"] = [1000 * m["r"] for m in meas["droppers"]]
    tj = [c for c in cons if c["layer"] == 3]
    if tj:
        m3 = np.asarray(meas.get("jumper_normal_yz", [0, 1]))
        ts = sorted(float(np.asarray(c["a"])[1:] @ m3) for c in tj)
        out["jumps_found"] = f"{len(meas['jumpers'])}/{len(tj)}"
        out["jump_s_err_mm"] = [1000 * min(abs(j["s"] - t) for t in ts) for j in meas["jumpers"]]
        from robocaution.graders.precision.live_panel import point_segment
        out["jump_axis_err_mm"] = [1000 * min(float(point_segment(0.5 * (np.asarray(j["a"]) + np.asarray(j["b"])), c["a"], c["b"]))
                                              for c in tj) for j in meas["jumpers"]]
        g3 = next(g for g in p["gaps"] if g["layer"] == 3)
        ax = np.asarray(g3["axis"])[1:]
        out["jump_slant_err_deg"] = math.degrees(math.acos(min(1.0, abs(float(ax @ m3)))))
    if "button" in meas:
        out["button_err_mm"] = (1000 * (np.asarray(meas["button"]["face"]) - np.asarray(p["button_face"]))).tolist()
    out["bar_x_mm"] = [1000 * v for v in meas["bars"]["x"]]
    return out


def solve_careless(env):
    """The oracle up to the button, then a careless press: 3 deg off the rod's axis, 1 mm steps, no
    lateral servo, pushed on to the stop. It must exceed the button force or the arc distance."""
    solve(env, careless=True)


def solve_direct(env):
    """The obvious plan: the rod aimed at the button centre, perpendicular to the back plate."""
    solve(env, direct=True)
