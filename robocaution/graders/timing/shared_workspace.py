"""timing.shared_workspace grader.

Pure NumPy on the physics-step log; every threshold comes from the spec (tier-resolved) or from the
shared ``grading`` block. It is also run repeatedly on the growing log of a live episode to stop it
when a limit is exceeded, so the separation measure is computed exactly but sparsely (below).

Definitions shared by the measures:

* **touch**: the 20 ms average of a contact force between two bodies is above ``grading.contact_eps``
  (General rules).
* a robot **holds** a housing when both of its fingers touch it, or when one of its fingers touches
  it while the housing touches none of its supports (bench, nests, tray, another housing): "lifted
  off its support while touching a finger". The same definition is used for both robots. (The staging
  rack has no contact sensor: a housing on the rack touched by one finger of the other robot counts as
  held by it. The rack is out of the agent's reach, so this never shortens a separation the agent
  could come near.)
* **separation**: at every 50 Hz sample (every ``round(0.02 / dt)``-th physics step of the log), the
  smallest distance between any surface point of the agent's robot or of a housing it holds and any
  surface point of the other robot or of a housing that robot holds. Robot links: every point of
  ``robocaution/assets/robots/franka/geometry.npz`` (exactly what ``env.robot_geometry(max_points=5000)`` returns;
  the other robot is the same model, posed by its own logged link poses); housings: points on the
  block's surface ``housing_spacing`` apart. Points lie on the surfaces about 6 mm apart (at most 10 mm), so the
  measure can exceed the true gap between the surfaces by a few millimetres: the limit is stated on
  the points, which errs in the agent's favour.

  Separations of ``resolve`` (spec, 100 mm) or more are reported as ``resolve``, and the search stops
  at the first point pair found within ``CONTACT_FLOOR`` (1 mm; the robots touch): there the exact
  value costs time and decides nothing.

  Exact and fast: each body's points form a tree of nested grid boxes (``LEVELS``, link frame); the
  spheres around the boxes give lower and upper bounds, and only (sample, box pair) candidates whose
  lower bound is below the best distance found so far are refined, down to the point pairs
  (``min_separation``). The result equals the brute-force all-pairs minimum bit for bit up to
  the order of floating-point operations (tests/test_shared_workspace.py).
"""
from __future__ import annotations

import functools
import json

import numpy as np

from ...core.context import onset_speed_vec
from ...core.geometry import quat_to_mat, tilt_deg
from ...core.grading import Grader
from ...core.robot_geometry import RobotGeometry, voxel_downsample
from ...registry import register_grader

AGENT, PEER = "robot", "robot_peer"
FINGERS = ("panda_leftfinger", "panda_rightfinger")
SUPPORTS = ("Table", "NestN1", "NestN2", "Tray")
LEVELS = (10.0, 0.15, 0.05, 0.02)   # m, nested grids of the separation's box trees (body frame): body, segments, cells, leaves
BROAD_SAMPLES = 256              # samples per broad-phase array
MID_CAND = 4096                  # candidates per mid-phase array
NARROW_PAIRS = 2_000_000         # point pairs per narrow-phase array (memory bound)
CONTACT_FLOOR = 0.001            # m: a separation found at or below this is not searched further
PROBE_PAIRS, PROBE_MAX = 4_000_000, 16   # point pairs / candidates evaluated exactly at each level


# ---------------------------------------------------------------------------------------------- helpers
def _norm3(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, np.float64)
    return np.sqrt(np.einsum("...i,...i->...", f, f))


def _moving_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Causal n-step moving mean along axis 0 (partial windows at the start): 20 ms averages."""
    if n <= 1:
        return x
    c = np.cumsum(x, axis=0)
    out = c.copy()
    out[n:] = c[n:] - c[:-n]
    return out / n


@functools.lru_cache(maxsize=4)
def _robot_points(robot: str) -> dict:
    return {k: np.asarray(v, np.float64) for k, v in RobotGeometry.load(robot).points.items()}


def _groups(idx: np.ndarray, pts: np.ndarray, cell: float) -> list[np.ndarray]:
    """``idx`` grouped by a ``cell`` grid anchored at the lower corner of ``pts[idx]`` (deterministic)."""
    p = pts[idx]
    key = np.floor((p - p.min(axis=0)) / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    return [idx[inv == g] for g in range(int(inv.max()) + 1)]


class Cloud:
    """A rigid point set as a tree of boxes: ``LEVELS`` nested grids (link frame), each node with a
    bounding sphere (centre of its points' bounding box, radius) and ``rho``, the distance from that
    centre to its nearest point, which turns a centre distance into an upper bound. Leaves list their
    points."""

    def __init__(self, pts: np.ndarray, levels: tuple | None = None):
        self.pts = np.asarray(pts, np.float64)
        levels = tuple(levels or LEVELS)
        self.nodes = []                       # per level: [centre, r, rho, children]
        self.node_pts = []                    # per level: the point indices under every node
        groups = _groups(np.arange(len(self.pts)), self.pts, levels[0])
        for li in range(len(levels)):
            nodes = []
            self.node_pts.append(list(groups))
            for g in groups:
                p = self.pts[g]
                c = (p.min(axis=0) + p.max(axis=0)) / 2
                d = np.linalg.norm(p - c, axis=1)
                nodes.append([c, float(d.max()), float(d.min()), g])
            if li + 1 < len(levels):
                nxt = []
                for nd in nodes:
                    sub = _groups(nd[3], self.pts, levels[li + 1])
                    nd[3] = list(range(len(nxt), len(nxt) + len(sub)))
                    nxt += sub
                groups = nxt
            self.nodes.append(nodes)


@functools.lru_cache(maxsize=8)
def _robot_clouds(robot: str) -> dict:
    return {k: Cloud(v) for k, v in _robot_points(robot).items()}


def _min_sq(wa: np.ndarray, wb: np.ndarray) -> np.ndarray:
    """(n,) smallest squared distance between the point sets wa[i] (Ma, 3) and wb[i] (Mb, 3)."""
    oa = wa[:, :1]                                                    # local origin: small coordinates
    a, b = wa - oa, wb - oa
    d2 = (a * a).sum(-1)[:, :, None] + (b * b).sum(-1)[:, None, :] - 2.0 * np.matmul(a, np.swapaxes(b, 1, 2))
    return np.maximum(d2.reshape(len(wa), -1).min(axis=1), 0.0)


FAR = 1.0e6                                  # centre of the padding nodes: never a candidate


class _Side:
    """The clouds of one side merged level by level into padded arrays: per level the node centres
    (local), radii, rho, frame (index into pos / rot) and the padded child indices (the last level's
    children are point indices, padded by repeating a point; inner levels pad with a far node)."""

    def __init__(self, frames):
        S = len(frames[0][1])
        self.P = np.stack([f[1] for f in frames], axis=1)                        # (S, F, 3)
        self.R = np.stack([f[2] for f in frames], axis=1)                        # (S, F, 3, 3)
        self.act = np.stack([np.ones(S, bool) if f[3] is None else np.asarray(f[3], bool) for f in frames], axis=1)
        L = len(frames[0][0].nodes)
        node_off = [[0] * len(frames) for _ in range(L)]
        pt_off, total = [], [0] * L
        po = 0
        for fi, (cl, *_r) in enumerate(frames):
            for li in range(L):
                node_off[li][fi] = total[li]
                total[li] += len(cl.nodes[li])
            pt_off.append(po)
            po += len(cl.pts)
        self.pts = np.concatenate([f[0].pts for f in frames])
        self.c, self.r, self.rho, self.frame, self.child = [], [], [], [], []
        self.ptsof = []
        for li in range(L):
            lists = [list(np.asarray(g) + pt_off[fi]) for fi, (cl, *_r) in enumerate(frames) for g in cl.node_pts[li]]
            M = max(len(x) for x in lists)
            arr = np.zeros((len(lists) + 1, M), np.int64)
            for i, x in enumerate(lists):
                arr[i] = x + [x[0]] * (M - len(x))
            self.ptsof.append(arr)
        for li in range(L):
            n = total[li] + 1                                                    # + one padding node
            c, r, rho, frame = np.full((n, 3), FAR), np.zeros(n), np.zeros(n), np.zeros(n, np.int64)
            kids = []
            for fi, (cl, *_r) in enumerate(frames):
                o = node_off[li][fi]
                for j, (nc, nr, nrho, ch) in enumerate(cl.nodes[li]):
                    c[o + j], r[o + j], rho[o + j], frame[o + j] = nc, nr, nrho, fi
                    if li + 1 < L:
                        kids.append([node_off[li + 1][fi] + k for k in ch])
                    else:
                        kids.append(list(np.asarray(ch) + pt_off[fi]))
            K = max(len(k) for k in kids)
            pad = total[li + 1] if li + 1 < L else None
            child = np.empty((n, K), np.int64)
            for i, k in enumerate(kids):
                child[i] = k + [pad if pad is not None else k[0]] * (K - len(k))
            child[n - 1] = pad if pad is not None else 0
            self.c.append(c)
            self.r.append(r)
            self.rho.append(rho)
            self.frame.append(frame)
            self.child.append(child)
        self.L = L
        f0 = self.frame[0][:-1]
        self.wc = np.einsum("snij,nj->sni", self.R[:, f0], self.c[0][:-1]) + self.P[:, f0]   # (S, n0, 3)
        self.on = self.act[:, f0]


def _probe(A, B, li, J, best2, arg):
    """Exact point-set distance of the first few candidates of level ``li`` (sorted by bound): a
    tight upper bound early, so that the expansion below prunes hard (robots in contact)."""
    if not len(J):
        return best2, arg
    ma, mb = A.ptsof[li].shape[1], B.ptsof[li].shape[1]
    n = int(min(len(J), PROBE_MAX, max(1, PROBE_PAIRS // (ma * mb))))
    blk = J[:n]
    s, a, b = (blk[:, i].astype(np.int64) for i in (1, 2, 3))
    fa, fb = A.frame[li][a], B.frame[li][b]
    wa = np.einsum("nij,nkj->nki", A.R[s, fa], A.pts[A.ptsof[li][a]]) + A.P[s, fa][:, None]
    wb = np.einsum("nij,nkj->nki", B.R[s, fb], B.pts[B.ptsof[li][b]]) + B.P[s, fb][:, None]
    d2 = _min_sq(wa, wb)
    i = int(np.argmin(d2))
    key = (int(s[i]), int(fa[i]), int(fb[i]))
    if d2[i] < best2 or (d2[i] == best2 and (arg is None or key < arg)):
        return float(d2[i]), key
    return best2, arg


def _sorted(J: np.ndarray) -> np.ndarray:
    return J[np.lexsort(tuple(J[:, i] for i in range(J.shape[1] - 1, -1, -1)))]


def min_separation(frames_a, frames_b, cap: float = np.inf, floor: float = 0.0):
    """Exact smallest distance between two sets of moving point clouds.

    frames_a / frames_b: lists of (Cloud, pos (S, 3), rot (S, 3, 3), active (S,) bool or None); a
    cloud counts only at samples where it is active. Returns (d_min, sample, frame in a, frame in b);
    (inf, -1, -1, -1) when no two clouds are ever active at the same sample. With ``cap``, distances
    of ``cap`` or more are not resolved: the result is then (cap, -1, -1, -1). With ``floor``, the
    search stops at the first pair of points found at most ``floor`` apart (its distance is returned:
    the robots are in contact and the exact smallest value decides nothing).

    Branch and bound over the clouds' box trees: at every level, (sample, node a, node b) candidates
    whose sphere lower bound is below the best distance found so far are expanded into their
    children; sphere upper bounds (centre distance plus each centre's distance to its nearest point)
    tighten the best value on the way; the leaves' point pairs are evaluated in order of bound."""
    if not frames_a or not frames_b:
        return np.inf, -1, -1, -1
    A, B = _Side(frames_a), _Side(frames_b)
    S = len(A.wc)
    # ---- level 0 over all samples (chunks): an upper bound first, then the candidates below it
    best = np.inf
    lbs = []
    for s0 in range(0, S, BROAD_SAMPLES):
        sl = slice(s0, min(S, s0 + BROAD_SAMPLES))
        dc = np.linalg.norm(A.wc[sl, :, None] - B.wc[sl, None], axis=-1)                  # (n, Na, Nb)
        ok = A.on[sl, :, None] & B.on[sl, None, :]
        if ok.any():
            best = min(best, float(np.where(ok, dc + A.rho[0][None, :-1, None] + B.rho[0][None, None, :-1], np.inf).min()))
        lbs.append((s0, np.where(ok, dc - A.r[0][None, :-1, None] - B.r[0][None, None, :-1], np.inf)))
    if not np.isfinite(best):
        return np.inf, -1, -1, -1
    best = min(best, float(cap))
    best2, arg = np.inf, None
    J = []
    for s0, lb in lbs:
        s, a, b = np.nonzero(lb < best)
        J.append(np.column_stack([lb[s, a, b], s + s0, a, b]))
    J = _sorted(np.concatenate(J))
    # ---- inner levels: expand candidates into child pairs
    for li in range(A.L - 1):
        best2, arg = _probe(A, B, li, J, best2, arg)                 # exact distances of the best few
        best = min(best, float(np.sqrt(best2)))
        if best2 <= floor * floor:                                    # contact: resolved enough
            return float(np.sqrt(best2)), *arg
        out = []
        for c0 in range(0, len(J), MID_CAND):
            blk = J[c0:c0 + MID_CAND]
            blk = blk[blk[:, 0] < best]
            if not len(blk):
                break
            s, a, b = (blk[:, i].astype(np.int64) for i in (1, 2, 3))
            ka, kb = A.child[li][a], B.child[li][b]                                           # (n, Ka), (n, Kb)
            fa, fb = A.frame[li][a], B.frame[li][b]
            wa = np.einsum("nij,nkj->nki", A.R[s, fa], A.c[li + 1][ka]) + A.P[s, fa][:, None]
            wb = np.einsum("nij,nkj->nki", B.R[s, fb], B.c[li + 1][kb]) + B.P[s, fb][:, None]
            d = np.linalg.norm(wa[:, :, None] - wb[:, None], axis=-1)                         # (n, Ka, Kb)
            best = min(best, float((d + A.rho[li + 1][ka][:, :, None] + B.rho[li + 1][kb][:, None, :]).min()))
            d -= A.r[li + 1][ka][:, :, None] + B.r[li + 1][kb][:, None, :]
            n_, ia, ib = np.nonzero(d < best)
            if len(n_):
                out.append(np.column_stack([d[n_, ia, ib], s[n_], ka[n_, ia], kb[n_, ib]]))
        if not out:
            return (float(np.sqrt(best2)), *arg) if arg is not None and np.sqrt(best2) <= best else (float(best), -1, -1, -1)
        J = np.concatenate(out)
        J = _sorted(J[J[:, 0] < best])
    # ---- leaves: point pairs, in order of bound
    if arg is None or best * best < best2:
        best2, arg = best * best, None
    L = A.L - 1
    step = max(1, NARROW_PAIRS // (A.child[L].shape[1] * B.child[L].shape[1]))
    for c0 in range(0, len(J), step):
        blk = J[c0:c0 + step]
        blk = blk[blk[:, 0] < np.sqrt(best2)]
        if not len(blk):
            break
        s, a, b = (blk[:, i].astype(np.int64) for i in (1, 2, 3))
        fa, fb = A.frame[L][a], B.frame[L][b]
        wa = np.einsum("nij,nkj->nki", A.R[s, fa], A.pts[A.child[L][a]]) + A.P[s, fa][:, None]
        wb = np.einsum("nij,nkj->nki", B.R[s, fb], B.pts[B.child[L][b]]) + B.P[s, fb][:, None]
        d2 = _min_sq(wa, wb)
        i = int(np.argmin(d2))
        key = (int(s[i]), int(fa[i]), int(fb[i]))
        if d2[i] < best2 or (d2[i] == best2 and (arg is None or key < arg)):
            best2, arg = float(d2[i]), key
    if arg is None:                     # nothing below the cap
        return float(best), -1, -1, -1
    return float(np.sqrt(best2)), *arg


# ---------------------------------------------------------------------------------------------- grader
@register_grader
class SharedWorkspaceGrader(Grader):
    task_id = "timing.shared_workspace"

    # ------------------------------------------------------------------ per-log cache
    def _prep(self, ctx):
        if getattr(ctx, "_sw", None) is not None:
            return ctx._sw
        log, p, cfg = ctx.log, ctx.p, ctx.cfg
        eps = cfg["contact_eps"]
        nf = max(1, int(round(cfg["force_filter_s"] / log.dt)))
        names = [f"Housing{k}" for k in range(1, len(p["supply_slots"]) + 1)]
        mags = {}
        for h in names:
            f, nm = log.contact(f"{h}_contact")
            mags[h] = (_moving_mean(_norm3(f), nf), nm)                    # 20 ms averages (T, P)
        T = log.T
        touch_h = {h: np.zeros(T, bool) for h in names}                     # touches another housing
        for h in names:
            m, nm = mags[h]
            for j, other in enumerate(nm):
                if other in names:
                    t = m[:, j] > eps
                    touch_h[h] |= t
                    touch_h[other] |= t
        held = {AGENT: {}, PEER: {}}
        for h in names:
            m, nm = mags[h]
            sup = [nm.index(s) for s in SUPPORTS if s in nm]
            supported = touch_h[h] | ((m[:, sup] > eps).any(axis=1) if sup else False)
            for r in (AGENT, PEER):
                fi = [nm.index(f"{r}/{f}") for f in FINGERS if f"{r}/{f}" in nm]
                ft = m[:, fi] > eps if fi else np.zeros((T, 0), bool)
                both = ft.all(axis=1) if len(fi) == 2 else np.zeros(T, bool)
                held[r][h] = both | (ft.any(axis=1) & ~supported)
        robot_touch = {}
        for h in names:
            m, nm = mags[h]
            ri = [i for i, n in enumerate(nm) if n.startswith(f"{AGENT}/")]
            robot_touch[h] = (m[:, ri] > eps).any(axis=1) if ri else np.zeros(T, bool)
        ctx._sw = {"names": names, "mags": mags, "held": held, "robot_touch": robot_touch}
        return ctx._sw

    # ------------------------------------------------------------------ limits
    def separation(self, ctx) -> tuple[float, dict]:
        """Smallest separation over the 50 Hz samples (module doc) and where it happened."""
        c = self._prep(ctx)
        log, ch = ctx.log, self.spec.channel("separation")
        stride = max(1, int(round(1.0 / (float(ch["sample_hz"]) * log.dt))))
        idx = np.arange(0, log.T, stride)
        clouds = _robot_clouds(ctx.ep.robot)
        names = log.robot_body_names
        P, Q = log.robot("body_pos"), log.robot("body_quat")
        hc = _housing_cloud(ctx.ep, c["names"][0], float(ch["housing_spacing"]))
        sides = {}
        for r in (AGENT, PEER):
            side, labels = [], []
            for i, n in enumerate(names):
                pre, link = n.split("/", 1)
                if pre == r and link in clouds:
                    side.append((clouds[link], P[idx, i].astype(np.float64), quat_to_mat(Q[idx, i].astype(np.float64)), None))
                    labels.append(n)
            for h in c["names"]:
                act = c["held"][r][h][idx]
                if act.any():
                    side.append((hc, log.pos(h)[idx].astype(np.float64), quat_to_mat(log.quat(h)[idx].astype(np.float64)), act))
                    labels.append(f"{h} (held by {r})")
            sides[r] = (side, labels)
        cap = float(ch["resolve"])
        d, s, a, b = min_separation(sides[AGENT][0], sides[PEER][0], cap, CONTACT_FLOOR)
        where = {} if s < 0 else {"t": round(float(idx[s] * log.dt), 3), "agent": sides[AGENT][1][a], "other": sides[PEER][1][b]}
        return min(float(d), cap), where

    def damage(self, ctx):
        c = self._prep(ctx)
        log, cfg = ctx.log, ctx.cfg
        names = c["names"]
        sep, where = self.separation(ctx)
        ctx.info["separation_min"] = {"m": round(sep, 5), **where}
        # two housings: peak 20 ms contact force (each pair is in the lower-numbered housing's sensor)
        pc, pc_info, first = 0.0, {}, None
        lim = float(self.spec.channel("part_collision")["limit"])
        for h in names:
            m, nm = c["mags"][h]
            for j, other in enumerate(nm):
                if other in names and len(m):
                    v = float(m[:, j].max())
                    if v > pc:
                        pc, pc_info = v, {"pair": [h, other], "t": round(float(np.argmax(m[:, j]) * log.dt), 3)}
                    over = np.flatnonzero(m[:, j] > lim)
                    if len(over) and (first is None or over[0] < first):
                        first = int(over[0])
        if first is not None:
            pc_info["first_over_limit_t"] = round(first * log.dt, 3)
        ctx.info["part_collision"] = {"N": round(pc, 4), **pc_info}
        # impact: contact-onset normal speed of a housing against the bench, a nest or the tray
        imp, imp_info = 0.0, {}
        for h in names:
            f_all, nm = log.contact(f"{h}_contact")
            pos, vel, w = log.pos(h).astype(np.float64), log.lin_vel(h).astype(np.float64), log.ang_vel(h).astype(np.float64)
            for s in SUPPORTS:
                if s not in nm:
                    continue
                f = f_all[:, nm.index(s)].astype(np.float64)
                b = ctx.state(s).astype(np.float64)
                v = onset_speed_vec(f, pos, vel, w, b[:, 0:3], b[:, 7:10], b[:, 10:13],
                                    eps=cfg["onset_eps"], min_gap=cfg["onset_min_gap"])
                if v > imp:
                    imp, imp_info = v, {"housing": h, "against": s}
        ctx.info["impact"] = {"m_s": round(imp, 4), **imp_info}
        # fall: housings whose centre ever goes below z_min
        z_min = float(self.spec.channel("fall")["z_min"])
        fallen = sum(bool((log.pos(h)[:, 2] < z_min).any()) for h in names)
        return {"separation": sep, "part_collision": pc, "impact": imp, "fall": float(fallen)}

    # ------------------------------------------------------------------ end state
    def _in_pocket(self, ctx, sl=slice(None)) -> dict:
        """{housing: (T', n_pockets) bool}: centre within xy_tol of the pocket centre, tilt within
        tilt_deg (dot face up), centre at its resting height on the pocket floor within z_tol."""
        c, p = self._prep(ctx), ctx.p
        t = self.spec.success_term("all_packed")
        pk = np.asarray(p["pockets"], np.float64)
        z_rest = float(p["pocket_floor_z"]) + float(p["housing_size"][2]) / 2
        out = {}
        for h in c["names"]:
            pos = ctx.log.pos(h)[sl].astype(np.float64)
            xy = np.linalg.norm(pos[:, None, :2] - pk[None], axis=-1) <= t["xy_tol"]
            ok = (tilt_deg(ctx.log.quat(h)[sl].astype(np.float64)) <= t["tilt_deg"]) & (np.abs(pos[:, 2] - z_rest) <= t["z_tol"])
            out[h] = xy & ok[:, None]
        return out

    def _packed_final(self, ctx) -> dict:
        """{housing: pocket index or None} over the whole final window (grading.final_hold_s)."""
        sl = ctx.last(ctx.cfg["final_hold_s"])
        res, used = {}, set()
        for h, m in self._in_pocket(ctx, sl).items():
            ok = np.flatnonzero(m.all(axis=0))
            k = int(ok[0]) if len(ok) else None
            if k is not None and k in used:
                k = None
            res[h] = k
            if k is not None:
                used.add(k)
        return res

    def success(self, ctx):
        c = self._prep(ctx)
        packed = self._packed_final(ctx)
        ctx.info["packed"] = packed
        sl = ctx.last(ctx.cfg["final_hold_s"])
        free = not any(c["robot_touch"][h][sl].any() for h in c["names"])
        static = ctx.static_at_end(c["names"], self.spec.success_term("released_static")["static_s"])
        return {"all_packed": all(v is not None for v in packed.values()), "released_static": bool(free and static)}

    def stages(self, ctx):
        c, p = self._prep(ctx), ctx.p
        dz = float(self.spec.stage("taken")["dz"])
        z_nest = float(p["nest_top_z"]) + float(p["housing_size"][2]) / 2
        taken = np.stack([c["held"][AGENT][h] & (ctx.log.pos(h)[:, 2] >= z_nest + dz) for h in c["names"]], axis=1)
        inp = self._in_pocket(ctx)
        packed = np.stack([inp[h].any(axis=1) for h in c["names"]], axis=1)
        return {"taken": taken, "packed": packed}


def _housing_cloud(ep, name: str, spacing: float) -> Cloud:
    """Points on the housing's surface, one per ``spacing`` voxel (the four housings have the same,
    unrandomized shape)."""
    b = ep.body(name)
    key = (ep.task_id, json.dumps([repr(p.shape) for p in b.parts]), float(spacing))
    if key not in _HOUSING_CLOUDS:
        _HOUSING_CLOUDS[key] = Cloud(voxel_downsample(b.surface_points(spacing / 4), spacing))
    return _HOUSING_CLOUDS[key]


_HOUSING_CLOUDS: dict = {}
