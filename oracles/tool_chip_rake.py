"""Oracle for tool.chip_rake (oracles/run.py tool.chip_rake --tier medium --seeds 9001 9002 ...).

Reads full state (every piece's pose, the hidden layout) and acts only through set_ee_target / step /
grip, like an agent. Plan:

1. Hard: push the bin along its rail under the chute with the closed gripper (side wall, mid-height).
2. Park, with the gripper, every blue sleeve that stands where the gripper reaches (in front of the
   spindle head) and lies on a scrap piece's way to the chute: picked with the fingers clear of every
   scrap piece, set down on a free spot away from all the scrap's ways.
3. Pick the rake by its handle. Then, closed loop, until every piece of scrap is in the bin: read every
   pose; plan the best single stroke (a straight pull of the blade toward the handle, yawed -60..90 deg,
   pitched so the shaft clears the pieces and the spindle-head shroud) with a kinematic sweep model:
   every piece in front of the blade is carried along, pieces stop at the rim or slide along it, pieces
   that reach the chute lip fall into the bin. A stroke is admissible only if no swept piece passes
   within 12 mm of the coolant drain or the probe post, the blade stays 30 mm from the probe, no sleeve
   is carried toward the chute, and the hand stays out of the shroud. Its value is the drop of the
   swept scrap pieces' cost-to-go (a Dijkstra field over the table that routes around the drain and the
   probe with the pull directions the rake can make there), plus a bonus per piece binned. Execute,
   re-read, repeat. A sleeve that the planned strokes cannot avoid is pulled into reach with the scrap
   and then parked by the gripper (rake back on its rest meanwhile).
4. Lay the rake back on its rest, open the hand, wait for everything to settle.

``solve_direct`` is the obvious plan: (hard: push the bin) pick the rake, and pull each cluster in one
wide stroke straight to the chute. It takes the path sleeve into the bin or feeds the drain.
"""
from __future__ import annotations

import heapq
import json
import math
import os

import numpy as np

import common as C

DEBUG = os.environ.get("CHIP_RAKE_DEBUG")          # directory: per-stroke json (+ png if matplotlib)
VERBOSE = True


def log(*a):
    if VERBOSE:
        C.log(*a)


# ---------------------------------------------------------------- constants (rake / hand)
CLEAR_LOW = 0.003          # blade's lowest point above the table while pulling
CLEAR_HIGH = 0.040         # ... while moving over pieces
PULL_SPEED = 0.08
TRANSIT_SPEED = 0.30
PITCH_HEAD = math.radians(18.0)
PITCH_FRONT = math.radians(50.0)
SHROUD_X = 0.12
SHROUD_Z = 0.11
DRAIN_MARGIN = 0.012
PROBE_MARGIN = 0.012
BLADE_PROBE_MARGIN = 0.004     # blade to the probe post's surface (the stylus sits on the post)
PSIS = [math.radians(a) for a in (-90, -75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75, 90)]


class TimeUp(Exception):
    pass


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def T_of(p, q=None, R=None):
    T = np.eye(4)
    T[:3, :3] = C.quat_to_mat(q) if R is None else R
    T[:3, 3] = p
    return T


# ================================================================ scene geometry
class Geo:
    def __init__(self, env):
        P = env.ep.params
        self.P = P
        self.sy = P["station_y"]
        self.x_lo, self.x_hi = P["table"]["inner_x"]
        self.y_lo, self.y_hi = P["table"]["inner_y"]
        self.edge_x = P["table"]["x"][0]
        self.chute_y = P["chute"]["y"]
        self.chute_half = P["chute"]["width"] / 2
        dc = np.asarray(P["drain"]["center"], float)
        dx, dy = P["drain"]["size"]
        self.drain = (dc[0] - dx / 2, dc[0] + dx / 2, dc[1] - dy / 2, dc[1] + dy / 2)
        self.probe = np.asarray(P["probe"]["center"], float)
        self.probe_r = 0.015
        self.bin = P["bin"]
        rk = env.ep.body("Rake")
        parts = {p.name: p for p in rk.parts}
        self.blade_x = parts["blade"].pos[0]                  # rake frame, blade centre
        self.blade_half = parts["blade"].shape.size[1] / 2
        self.blade_t = parts["blade"].shape.size[0]
        self.shaft_h = parts["shaft"].shape.size[2]
        self.base = np.asarray(env.ep.robot_bases[0][:3], float)

    def drain_dist(self, pts):
        x0, x1, y0, y1 = self.drain
        dx = np.maximum(np.maximum(x0 - pts[..., 0], 0), pts[..., 0] - x1)
        dy = np.maximum(np.maximum(y0 - pts[..., 1], 0), pts[..., 1] - y1)
        return np.hypot(dx, dy)

    def probe_dist(self, pts):
        return np.linalg.norm(pts[..., :2] - self.probe, axis=-1) - self.probe_r

    def in_chute(self, y, r):
        return abs(y - self.chute_y) <= self.chute_half - r - 0.006


def seg_point_dist(a, b, p):
    """Distance from point(s) p to segment a-b (2D)."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(a + np.outer(t, ab) - p, axis=-1) if p.ndim > 1 else float(np.linalg.norm(a + t * ab - p))


def seg_dist_fn(a, b, fn, n=12):
    """Minimum of fn over points sampled along a segment."""
    pts = a[None, :] + np.linspace(0, 1, n)[:, None] * (b - a)[None, :]
    return float(fn(pts).min())


# ================================================================ pieces
class Piece:
    def __init__(self, name, kind, xy, r, h, z):
        self.name, self.kind, self.xy, self.r, self.h, self.z = name, kind, np.asarray(xy, float), r, h, z


def read_pieces(env, geo):
    from robocaution.core.layout import Body
    from robocaution.scenes.tool.chip_rake import part_polygons
    out = []
    for kind, names in (("scrap", geo.P["scrap"]), ("sleeve", geo.P["sleeves"])):
        for n in names:
            p, q = C.pose(env, n)
            b = env.ep.body(n)
            polys = part_polygons(Body(n, "rigid", b.parts, p, q, mass=1.0))
            v = np.concatenate(polys)
            r = float(np.linalg.norm(v - p[:2], axis=1).max())
            h = 0.026 if kind == "sleeve" else 0.017
            out.append(Piece(n, kind, p[:2], min(r, 0.032), h, float(p[2])))
    return out


def on_table(pc, geo):
    """On the table, or stopped on its front edge / the chute lip (still to be raked over)."""
    return pc.z > -0.03 and geo.edge_x - 0.03 < pc.xy[0] < geo.x_hi and geo.y_lo < pc.xy[1] < geo.y_hi


# ================================================================ cost-to-go field
class Field:
    """Cost-to-go of a piece centre to the chute mouth on a 5 mm grid, moving only in directions the
    rake can pull there (never +x; under the spindle head at most 45 deg off -x; in front of it also
    sideways along y), around the drain and the probe."""
    H = 0.005

    def __init__(self, geo):
        self.geo = geo
        H = self.H
        self.xs = np.arange(geo.x_lo + 0.008, geo.x_hi - 0.008 + 1e-9, H)
        self.ys = np.arange(geo.y_lo + 0.008, geo.y_hi - 0.008 + 1e-9, H)
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        pts = np.stack([X, Y], -1)
        x0, x1, y0, y1 = geo.drain
        ddx = np.maximum(np.maximum(x0 - X, 0), X - x1)
        ddy = np.maximum(np.maximum(y0 - Y, 0), Y - y1)
        # 45 mm in front of / behind the drain (the corridor along the front rim must stay well clear),
        # 30 mm beside it (the left lane runs past it)
        free = (np.hypot(ddx / 0.045, ddy / 0.030) > 1.0) & (geo.probe_dist(pts) > 0.03)
        nx, ny = X.shape
        goal = (X <= geo.x_lo + 0.02) & (np.abs(Y - geo.chute_y) <= geo.chute_half - 0.025)
        front = self.xs < 0.09
        dirs_head = [(-1, 0), (-1, 1), (-1, -1), (-2, 1), (-2, -1), (1, 1), (1, -1), (2, 1), (2, -1)]
        dirs_front = dirs_head + [(-1, 2), (-1, -2), (0, 1), (0, -1)]
        phi = np.full((nx, ny), np.inf)
        pq = []
        for i, j in zip(*np.nonzero(goal & free)):
            phi[i, j] = 0.0
            pq.append((0.0, i, j))
        heapq.heapify(pq)
        # reverse edges: a cell a reaches b = a + d (d allowed at a); relax a from b
        while pq:
            c, i, j = heapq.heappop(pq)
            if c > phi[i, j]:
                continue
            for di, dj in dirs_front:
                ai, aj = i - di, j - dj
                if not (0 <= ai < nx and 0 <= aj < ny) or not free[ai, aj]:
                    continue
                if (di, dj) not in dirs_head and not front[ai]:
                    continue
                # the blade must fit behind the piece: no sideways pull away from a side rim it
                # touches, no pull from against the rear rim
                ya, xa = self.ys[aj], self.xs[ai]
                if (dj < 0 and ya > geo.y_hi - 0.034) or (dj > 0 and ya < geo.y_lo + 0.034):
                    continue
                if di < 0 and xa > geo.x_hi - 0.036:
                    continue
                if di > 0 and (xa > 0.30 or (abs(di) == abs(dj) and xa > 0.24)):    # pushes: hand reach
                    continue
                # 45 deg pulls only where the hand stays out of the shroud with the rake yawed 45 deg
                if abs(dj) == abs(di) and xa > 0.26:
                    continue
                mi, mj = (ai + i) // 2, (aj + j) // 2
                if not free[mi, mj]:
                    continue
                nc = c + H * math.hypot(di, dj)
                if nc < phi[ai, aj]:
                    phi[ai, aj] = nc
                    heapq.heappush(pq, (nc, ai, aj))
        self.phi = phi
        self.free = free
        finite = phi[np.isfinite(phi)]
        self.cap = float(finite.max() + 0.15) if finite.size else 1.0

    def __call__(self, xy):
        xy = np.atleast_2d(xy)
        i = np.clip(np.round((xy[:, 0] - self.xs[0]) / self.H).astype(int), 0, len(self.xs) - 1)
        j = np.clip(np.round((xy[:, 1] - self.ys[0]) / self.H).astype(int), 0, len(self.ys) - 1)
        v = self.phi[i, j]
        return np.where(np.isfinite(v), v, self.cap)

    def path(self, xy, n=400):
        """Steepest-descent polyline of the field from xy (for the parking-spot choice)."""
        i = int(np.clip(round((xy[0] - self.xs[0]) / self.H), 0, len(self.xs) - 1))
        j = int(np.clip(round((xy[1] - self.ys[0]) / self.H), 0, len(self.ys) - 1))
        out = [np.array([self.xs[i], self.ys[j]])]
        for _ in range(n):
            best, bi, bj = self.phi[i, j], i, j
            for di in (-2, -1, 0, 1):
                for dj in (-2, -1, 0, 1, 2):
                    a, b = i + di, j + dj
                    if 0 <= a < len(self.xs) and 0 <= b < len(self.ys) and self.phi[a, b] < best:
                        best, bi, bj = self.phi[a, b], a, b
            if (bi, bj) == (i, j):
                break
            i, j = bi, bj
            out.append(np.array([self.xs[i], self.ys[j]]))
        return np.array(out)


# ================================================================ rake kinematics
class Rake:
    """Blade-space commands: (bx, by) = centre of the blade's lower edge, psi = yaw of the shaft
    (handle -> blade direction), pitch (handle up), clear = lowest blade point above the table."""

    def __init__(self, env, geo):
        self.env, self.geo = env, geo
        self.G = None                       # rake pose in the TCP frame
        self.cur = None                     # current blade command (bx, by, psi, pitch, clear)

    def rake_T(self, bx, by, psi, pitch, clear):
        g = self.geo
        R = rz(psi) @ ry(pitch)
        corners = np.array([[g.blade_x + sx * g.blade_t / 2, sy * g.blade_half, 0.0] for sx in (-1, 1) for sy in (-1, 1)])
        zmin = (corners @ R.T)[:, 2].min()
        edge = R @ np.array([g.blade_x, 0.0, 0.0])
        o = np.array([bx - edge[0], by - edge[1], clear - zmin])
        return T_of(o, R=R)

    def tcp_T(self, cmd):
        return self.rake_T(*cmd) @ np.linalg.inv(self.G)

    def send(self, cmd):
        T = self.tcp_T(cmd)
        self.env.set_ee_target(T[:3, 3].tolist(), C.mat_to_quat(T[:3, :3]).tolist())

    def drive(self, path, duration):
        n = max(1, int(math.ceil(duration / self.env.control_dt)))
        for k in range(1, n + 1):
            cmd = path(k / n)
            self.send(cmd)
            self.env.step()
            self.cur = tuple(cmd)
        if self.env.time_left < 8.0:
            raise TimeUp()

    def lerp_to(self, cmd, speed=TRANSIT_SPEED, min_t=0.3):
        a = np.asarray(self.cur, float)
        b = np.asarray(cmd, float)
        d = max(np.linalg.norm(b[:2] - a[:2]), abs(b[4] - a[4])) / speed
        ang = max(abs(b[2] - a[2]), abs(b[3] - a[3])) / 0.9
        self.drive(lambda u: tuple(a + (b - a) * u), max(min_t, d, ang))

    def measure(self):
        rp, rq = C.pose(self.env, "Rake")
        p, q = C.tcp(self.env)
        self.G = np.linalg.inv(T_of(p, q)) @ T_of(rp, rq)

    def blade_now(self):
        rp, rq = C.pose(self.env, "Rake")
        return rp + C.quat_to_mat(rq) @ np.array([self.geo.blade_x, 0, 0])


def pitch_for(bx, psi, clear):
    """Pitch for a blade whose lower-edge centre is at x = bx: under the spindle head the shaft must
    pass under the shroud's front edge; in front of it the rake is pitched up to 50 deg so that the
    hand stays reachable near the chute."""
    if bx > SHROUD_X - 0.02:
        d_h = (bx - SHROUD_X + 0.01) / max(math.cos(psi), 0.3)
        pmax = math.atan2(SHROUD_Z - 0.022 - clear - 0.013, max(d_h, 1e-3))
        return float(min(PITCH_HEAD, pmax))
    front = PITCH_FRONT if abs(psi) < math.radians(55) else math.radians(20)   # sideways sweeps: a steep blade is lifted onto the pieces
    return float(np.interp(bx, [-0.02, SHROUD_X - 0.02], [front, PITCH_HEAD]))


# ================================================================ stroke model
class Stroke:
    def __init__(self, c0, psi, L, value, moved, binned, ends, sleeves, push=False):
        self.c0, self.psi, self.L, self.value = c0, psi, L, value
        self.moved, self.binned, self.ends, self.sleeves = moved, binned, ends, sleeves
        self.push = push

    @property
    def c1(self):
        return self.c0 + (1 if self.push else -1) * self.L * np.array([math.cos(self.psi), math.sin(self.psi)])

    def __repr__(self):
        return (f"Stroke({'push' if self.push else 'pull'} c0={np.round(self.c0, 3).tolist()} psi={math.degrees(self.psi):.0f} L={self.L:.3f} "
                f"value={self.value:.3f} moved={self.moved} binned={self.binned} sleeves={self.sleeves})")


S_OFFS = np.round(np.arange(-0.056, 0.0561, 0.008), 4)


class Planner:
    def __init__(self, geo, rake, bin_ready):
        self.geo, self.rake, self.bin_ready = geo, rake, bin_ready
        self.why = {}
        self.rim_hits = 0
        self.taboo = []                     # (c0, psi) of strokes that did not move what they should
        self.drain_m, self.probe_m = DRAIN_MARGIN, PROBE_MARGIN
        self.blocking = {}                  # sleeve -> xy: not graspable because scrap lies against it

    def _rej(self, tag):
        self.why[tag] = self.why.get(tag, 0) + 1
        return None

    # ---- reach rules (validated offline with franka_kin and in the simulator)
    def reachable(self, c, psi, clear):
        g = self.geo
        p = pitch_for(c[0], psi, clear)
        T = self.rake.tcp_T((c[0], c[1], psi, p, clear))
        t = T[:3, 3]
        b = np.array([math.sin(psi), -math.cos(psi)])
        bx_max = c[0] + g.blade_half * abs(b[0])
        if bx_max > SHROUD_X - 0.01 and t[0] > 0.035:
            return False
        if bx_max > SHROUD_X - 0.03 and abs(psi) > math.radians(46):    # near / under the shroud
            return False
        r = math.hypot(t[0] - g.base[0], t[1] - g.base[1])
        if not (0.20 <= r <= 0.72) or not (-0.52 <= t[1] <= 0.40 + g.sy):
            return False
        if t[0] > -0.12 and t[1] > 0.33 + g.sy:                  # vise at the table's left end
            return False
        return True

    def blade_inside(self, c, psi, final=False):
        g = self.geo
        b = np.array([math.sin(psi), -math.cos(psi)])
        ends = np.array([c + g.blade_half * b, c - g.blade_half * b])
        m = 0.005
        if (ends[:, 1] < g.y_lo + m).any() or (ends[:, 1] > g.y_hi - m).any() or (ends[:, 0] > g.x_hi - m).any():
            return False
        if (ends[:, 0] < g.x_lo + m).any():
            # only across the chute gap, blade within the gap
            if not final or (np.abs(ends[:, 1] - g.chute_y) > g.chute_half - 0.008).any():
                return False
        return True

    def evaluate(self, pieces, field, c0, psi, Ls, push=False, sleeve_target=None):
        """Best length for a stroke starting at c0 with yaw psi (a pull toward the handle, or with
        push=True a push of the blade's back face away from it), or None."""
        g = self.geo
        u = np.array([math.cos(psi), math.sin(psi)])
        w = u if push else -u
        b = np.array([math.sin(psi), -math.cos(psi)])
        if not self.blade_inside(c0, psi):
            return self._rej("start_outside")
        if not self.reachable(c0, psi, CLEAR_LOW):
            return self._rej("start_reach")
        if c0[0] > 0.07:
            # the blade comes in raised along the stroke's line from the front of the head: that line too
            # must keep clear of the probe post (its top and the stylus are above the raised blade's bottom)
            k = (c0[0] - 0.06) / max(math.cos(psi), 0.2)
            pre = c0 - k * np.array([math.cos(psi), math.sin(psi)])
            bb = np.array([math.sin(psi), -math.cos(psi)])
            quad = np.array([c0 + g.blade_half * bb, c0 - g.blade_half * bb, pre - g.blade_half * bb, pre + g.blade_half * bb])
            if self._quad_dist(quad, g.probe) < g.probe_r + 0.012:
                return self._rej("approach_probe")
        P = np.array([pc.xy for pc in pieces])
        R = np.array([pc.r for pc in pieces])
        Hh = np.array([pc.h for pc in pieces])
        d = P - c0
        t = d @ w
        s = d @ b
        # the blade must land on free table; the low part of the shaft must clear what is in front
        land = (np.abs(t) < R + 0.006) & (np.abs(s) < g.blade_half + R)
        if land.any():
            return self._rej("land")
        p0 = pitch_for(c0[0], psi, CLEAR_LOW)
        d_low = (Hh + 0.004 - CLEAR_LOW) / max(math.tan(p0), 0.05)
        ts = -t if push else t                      # distance along the shaft, from the blade toward the handle
        shaft = (ts > 0) & (ts < d_low) & (np.abs(s) < 0.0075 + R + 0.003)
        if shaft.any():
            return self._rej("shaft_on_piece")
        # blade sweep vs the probe (independent of the pieces): checked per length below
        best = None
        sleeve_idx = [i for i, pc in enumerate(pieces) if pc.kind == "sleeve"]
        phi0 = field(P)
        order = np.argsort(t)
        for L in Ls:
            c1 = c0 + L * w
            final_cross = c1[0] < g.x_lo + 0.005 and not push
            if not self.blade_inside(c1, psi, final=final_cross):
                self._rej("end_outside")
                break
            if not self.reachable(c1, psi, CLEAR_LOW) or not self.reachable((c0 + c1) / 2, psi, CLEAR_LOW):
                self._rej("end_reach")
                break
            # blade sweep vs probe
            lean = (0.030 * math.sin(max(p0, pitch_for(c1[0], psi, CLEAR_LOW))) + 0.003) * u
            quad_pts = np.array([c0 + g.blade_half * b + lean, c0 - g.blade_half * b + lean,
                                 c1 - g.blade_half * b, c1 + g.blade_half * b])
            if self._quad_dist(quad_pts, g.probe) < g.probe_r + BLADE_PROBE_MARGIN:
                self._rej("blade_probe")
                return best
            # the shaft (from the blade toward the handle) must not pass over the probe
            if any(seg_point_dist(c, c - 0.30 * u, g.probe) < g.probe_r + 0.016 for c in (c0, c1)):
                self._rej("shaft_probe")
                return best
            swept = (t - R < L) & (t > 0) & (np.abs(s) <= g.blade_half - 0.004)
            clipped = (t - R < L) & (t > 0) & ~swept & (np.abs(s) < g.blade_half + R)
            if not swept.any():
                continue
            ok, value, ends, binned, moved, smoved = True, 0.0, {}, [], [], []
            self.rim_hits = 0
            front = {}
            for i in order:
                if not (swept[i] or clipped[i]):
                    continue
                tf = L + R[i] + g.blade_t / 2 + 0.002
                for k, tk in front.items():
                    if abs(s[i] - s[k]) < (R[i] + R[k]) * 0.5 and t[k] < t[i]:
                        tf = max(tf, tk + 0.7 * (R[k] + R[i]))
                tf = max(tf, t[i])
                front[i] = tf
                q0 = P[i]
                e = c0 + tf * w + s[i] * b
                res = self._travel(q0, e, R[i], w, c1)
                if res is None:
                    ok = self._rej("travel")
                    break
                path, end, in_bin, jam = res
                if jam and swept[i]:
                    ok = self._rej("jam")
                    break
                # safety of the path (also for clipped pieces: they may or may not come along)
                for a_, b_ in zip(path[:-1], path[1:]):
                    if seg_dist_fn(a_, b_, g.drain_dist) < R[i] + self.drain_m:
                        ok = self._rej("drain")
                    elif seg_dist_fn(a_, b_, g.probe_dist) < R[i] + self.probe_m:
                        ok = self._rej("piece_probe")
                if not ok:
                    break
                if pieces[i].kind != "sleeve":
                    # a carried piece that runs into a sleeve standing outside the blade's strip shoves it
                    # along (to about where the piece ends): judged like a carried sleeve
                    for j in sleeve_idx:
                        if swept[j] or clipped[j] or pieces[j].name in [n for n, _, _ in smoved]:
                            continue
                        if any(seg_point_dist(a_, b_, P[j]) < R[i] + R[j] + 0.004 for a_, b_ in zip(path[:-1], path[1:])):
                            se = end + (P[j] - q0) * 0.0 + (R[i] + R[j]) * w
                            if in_bin or (se[0] < 0.0 and abs(se[1] - g.chute_y) < g.chute_half + 0.03) or \
                                    se[0] < g.x_lo + R[j]:
                                ok = self._rej("sleeve_chain")
                                break
                            smoved.append((pieces[j].name, se, R[j]))
                    if not ok:
                        break
                if pieces[i].kind == "sleeve":
                    # a sleeve may only be carried out to where the gripper can take it, away from
                    # the chute's lane
                    if in_bin or (end[0] < 0.0 and abs(end[1] - g.chute_y) < g.chute_half + 0.03):
                        ok = self._rej("sleeve_dest")
                        break
                    if end[0] > 0.075:                  # not yet where the gripper reaches: longer
                        ok = None
                        break
                    smoved.append((pieces[i].name, end, R[i]))
                    continue
                if not swept[i]:
                    continue
                if in_bin:
                    if not self.bin_ready:
                        ok = self._rej("bin_not_ready")
                        break
                    binned.append(pieces[i].name)
                    value += phi0[i] + 0.15
                else:
                    value += phi0[i] - float(field(end)[0])
                moved.append(pieces[i].name)
                ends[pieces[i].name] = end
            if ok is None:
                continue
            if not ok:
                break
            if sleeve_target is not None:
                # sleeve-only stroke: move just this sleeve to a spot clear of all scrap, in the gripper's reach
                if moved or [n for n, _, _ in smoved] != [sleeve_target]:
                    continue
                se, sr = smoved[0][1], smoved[0][2]
                others = [P[k] - R[k] for k in range(len(pieces)) if pieces[k].kind == "scrap"]
                clear = min([np.linalg.norm(P[k] - se) - R[k] - sr for k in range(len(pieces))
                             if pieces[k].kind == "scrap"] + [1.0])
                if clear < 0.03 or se[0] > 0.07 or g.drain_dist(se[None])[0] < 0.05 or \
                        (se[0] < 0.10 and abs(se[1] - g.chute_y) < g.chute_half + 0.025):
                    continue
                value = 0.30 - 0.02 * L
                if best is None or value > best.value:
                    best = Stroke(np.array(c0), psi, L, value, [], [], {}, [sleeve_target], push)
                    best.sleeve_only = True
                continue
            smoved = [n for n, _, _ in smoved]
            value -= 0.15 * len(smoved) + 0.02 * L + 0.03 + 0.025 * self.rim_hits   # pieces pressed against a rim jam
            # a sleeve the gripper could not take because scrap lies against it: reward pulling that scrap away
            for sn, sxy in self.blocking.items():
                if sn in smoved:
                    continue
                for n, e in ends.items():
                    q0 = P[[pc.name for pc in pieces].index(n)]
                    if np.linalg.norm(q0 - sxy) < 0.06 and np.linalg.norm(e - sxy) > np.linalg.norm(q0 - sxy) + 0.03:
                        value += 0.08
            if best is None or value > best.value:
                best = Stroke(np.array(c0), psi, L, value, moved, binned, ends, smoved, push)
        return best

    @staticmethod
    def _quad_dist(q, p):
        # distance from p to the convex quad q (0 inside)
        inside = True
        dmin = np.inf
        for k in range(4):
            a, bb = q[k], q[(k + 1) % 4]
            e = bb - a
            cr = e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])
            if cr < 0:
                inside = False
            dmin = min(dmin, seg_point_dist(a, bb, p))
        if inside:
            return 0.0
        # orientation may be clockwise: test the other sign
        neg = all((q[(k + 1) % 4] - q[k])[0] * (p[1] - q[k][1]) - (q[(k + 1) % 4] - q[k])[1] * (p[0] - q[k][0]) <= 0
                  for k in range(4))
        return 0.0 if neg else dmin

    def _travel(self, q0, e, r, w, c1):
        """Path of a piece pushed from q0 toward e: stops at the rim (sliding along it with the
        tangential part of the push), falls into the bin through the chute gap.
        Returns (polyline, end, in_bin, jammed) or None if it would leave the table elsewhere."""
        g = self.geo
        x_min = g.x_lo + r
        y_min, y_max = g.y_lo + r, g.y_hi - r
        d = e - q0
        # chute crossing
        if e[0] < x_min:
            k = (x_min - q0[0]) / d[0] if d[0] < 0 else 1.0
            hit = q0 + k * d
            if g.in_chute(hit[1], r):
                over = q0 + d * min(1.0, (g.edge_x - r - q0[0]) / d[0]) if d[0] < 0 else e
                if e[0] <= g.edge_x - r - 0.004:          # pushed fully over the edge onto the lip
                    return [q0, hit], hit, True, False
                return [q0, e], e, False, False                     # on the lip edge: not counted
            # rim: stop, slide along y with the tangential part of the push
            rest = (1 - k) * d
            end = np.array([x_min, np.clip(hit[1] + rest[1], y_min, y_max)])
            path = [q0, hit, end]
            if abs(rest[1]) > 1e-6 and g.in_chute(end[1], r):
                # slid along the rim into the gap: falls over the edge
                return path, end, True, False
            jam = abs(rest[1]) < 0.3 * np.linalg.norm(rest) and np.linalg.norm(rest) > 0.01
            self.rim_hits += 1
            return path, end, False, jam
        x_max = g.x_hi - r
        if e[0] > x_max:
            k = (x_max - q0[0]) / d[0] if d[0] > 0 else 1.0
            hit = q0 + k * d
            rest = (1 - k) * d
            end = np.array([x_max, np.clip(hit[1] + rest[1], y_min, y_max)])
            jam = abs(rest[1]) < 0.3 * np.linalg.norm(rest) and np.linalg.norm(rest) > 0.01
            return [q0, hit, end], end, False, jam
        if e[1] < y_min or e[1] > y_max:
            lim = y_min if e[1] < y_min else y_max
            k = (lim - q0[1]) / d[1]
            hit = q0 + k * d
            rest = (1 - k) * d
            end = np.array([max(hit[0] + rest[0], x_min), lim])
            jam = abs(rest[0]) < 0.3 * np.linalg.norm(rest) and np.linalg.norm(rest) > 0.01
            self.rim_hits += 1
            return [q0, hit, end], end, False, jam
        return [q0, e], e, False, False

    def recipes(self, pieces, field):
        """Region recipes (the lanes the layout guarantees), each checked by evaluate():
        chute lane: straight pull with the blade centred on the chute, over the lip;
        left lane: straight pull left of the drain down to the front rim;
        front corridor: sideways pull along the front rim (rake yawed 90 deg) toward the chute."""
        g = self.geo
        out = []
        Ls = np.arange(0.03, 0.62, 0.03)
        drain_top = g.drain[3]
        for tgt in [pc for pc in pieces if pc.kind == "scrap"]:
            x, y = tgt.xy
            tries = []
            if abs(y - g.chute_y) <= g.chute_half - 0.035:
                yc = float(np.clip(y, g.chute_y - (g.chute_half - 0.068), g.chute_y + (g.chute_half - 0.068)))
                for back in (0.008, 0.02, 0.04):
                    tries.append((np.array([x + tgt.r + back, yc]), 0.0))
            if y >= drain_top + tgt.r + 0.008 and x > g.x_lo + 0.05:
                for yc in (min(g.y_hi - 0.066, y + 0.03), min(g.y_hi - 0.066, y), min(g.y_hi - 0.066, y + 0.05)):
                    for back in (0.008, 0.02, 0.04):
                        tries.append((np.array([x + tgt.r + back, yc]), 0.0))
            if x <= g.x_lo + 0.06 and y > g.chute_y:
                for back in (0.008, 0.02):
                    for xc in (g.x_lo + 0.066, g.x_lo + 0.075):
                        tries.append((np.array([xc, y + tgt.r + back]), math.radians(90)))
            for c0, psi in tries:
                if any(abs(psi - tp) < 0.2 and np.linalg.norm(c0 - tc) < 0.025 for tc, tp in self.taboo):
                    continue
                Lr = Ls
                if psi > math.radians(60):          # corridor: stop once the pieces are in the chute's lane
                    Lr = Ls[Ls <= c0[1] - (g.chute_y + g.chute_half - 0.04) + 0.03]
                    if not len(Lr):
                        continue
                st = self.evaluate(pieces, field, c0, psi, Lr)
                if st is not None and st.moved:
                    st.value += 0.10                # prefer the region's own way out
                    st.recipe = True
                    out.append(st)
        return out

    def candidates(self, pieces, field):
        """Every admissible stroke (best length per start), best first."""
        out = self.recipes(pieces, field)
        scrap = [pc for pc in pieces if pc.kind == "scrap"]
        Ls = np.arange(0.03, 0.62, 0.03)
        for tgt in scrap:
            for psi in PSIS:
                u = np.array([math.cos(psi), math.sin(psi)])
                b = np.array([math.sin(psi), -math.cos(psi)])
                for back in (0.008, 0.02, 0.04, 0.07):
                    for s_off in S_OFFS:
                        c0 = tgt.xy + (tgt.r + back) * u - s_off * b
                        if any(abs(psi - tp) < 0.2 and np.linalg.norm(c0 - tc) < 0.025 for tc, tp in self.taboo):
                            continue
                        st = self.evaluate(pieces, field, c0, psi, Ls)
                        if st is not None and st.moved:
                            out.append(st)
                        if abs(abs(psi) - math.radians(45)) < 0.3 or abs(abs(psi) - math.radians(30)) < 0.1:
                            cp = tgt.xy - (tgt.r + back) * u - s_off * b
                            if any(abs(psi - tp) < 0.2 and np.linalg.norm(cp - tc) < 0.025 for tc, tp in self.taboo):
                                continue
                            st = self.evaluate(pieces, field, cp, psi, Ls[:6], push=True)
                            if st is not None and st.moved:
                                out.append(st)
        # sleeves the gripper cannot take because scrap lies against them: move just the sleeve
        for sl in [pc for pc in pieces if pc.kind == "sleeve" and pc.name in self.blocking]:
            for psi in PSIS:
                u = np.array([math.cos(psi), math.sin(psi)])
                b = np.array([math.sin(psi), -math.cos(psi)])
                for back in (0.008, 0.02):
                    for s_off in S_OFFS:
                        c0 = sl.xy + (sl.r + back) * u - s_off * b
                        st = self.evaluate(pieces, field, c0, psi, Ls[:8], sleeve_target=sl.name)
                        if st is not None:
                            out.append(st)
        out.sort(key=lambda st: -st.value)
        return out

    def plan(self, pieces, field, lookahead=8):
        """The best stroke; when no single stroke gains enough, the best pair of strokes (the first one
        executed now, judged with the predicted layout after it)."""
        cands = self.candidates(pieces, field)
        if not cands:
            return None
        if cands[0].value >= 0.06 or not lookahead:
            return cands[0]
        best, best_total = cands[0], cands[0].value
        seen = []
        for st in cands:
            if len(seen) >= lookahead:
                break
            if any(np.linalg.norm(st.c0 - c) < 0.02 and abs(st.psi - p) < 0.1 for c, p in seen):
                continue
            seen.append((st.c0, st.psi))
            nxt = []
            for pc in pieces:
                if pc.name in st.binned:
                    continue
                q = Piece(pc.name, pc.kind, st.ends.get(pc.name, pc.xy), pc.r, pc.h, pc.z)
                nxt.append(q)
            follow = self.candidates(nxt, field)
            total = st.value + (0.9 * follow[0].value if follow else 0.0)
            if total > best_total:
                best, best_total = st, total
        best.total = best_total
        return best if best_total >= 0.03 else None


# ================================================================ gripper work (sleeves, bin)
def finger_boxes(xy, yaw, width):
    """Two finger footprints (centre, half sizes along / across the opening axis, axis)."""
    ax = np.array([-math.sin(yaw), math.cos(yaw)])
    return [(xy + s * (width / 2 + 0.007) * ax, (0.009, 0.014), ax) for s in (-1, 1)]


def box_poly(c, half, ax):
    n = np.array([-ax[1], ax[0]])
    return np.array([c + sa * half[0] * ax + sn * half[1] * n for sa, sn in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def grasp_clear(env, geo, xy, yaw, width, skip=()):
    """Smallest distance (lower bound) from the finger footprints to any scrap piece."""
    from robocaution.core.layout import Body
    from robocaution.scenes.tool.chip_rake import part_polygons, sat_gap
    best = np.inf
    fps = [box_poly(*f) for f in finger_boxes(xy, yaw, width)]
    for n in geo.P["scrap"]:
        if n in skip:
            continue
        p, q = C.pose(env, n)
        if p[2] < -0.02 or np.linalg.norm(p[:2] - xy) > 0.12:
            continue
        b = env.ep.body(n)
        for poly in part_polygons(Body(n, "rigid", b.parts, p, q, mass=1.0)):
            for f in fps:
                best = min(best, sat_gap(f, poly))
    return best


HOSE_Y = 0.25                               # coolant hoses on the shroud front at y = station +-0.25


def hand_fits(xy, yaw, sy=0.0):
    """Hand (0.204 x 0.065 m) stays in front of the shroud, and clear of the coolant hoses (x >= 0.06,
    hanging down to z = 0.16) near y = station +-0.25."""
    ext_x = 0.102 * abs(math.sin(yaw)) + 0.033 * abs(math.cos(yaw))
    ext_y = 0.102 * abs(math.cos(yaw)) + 0.033 * abs(math.sin(yaw))
    near_hose = abs(abs(xy[1] - sy) - HOSE_Y) < ext_y + 0.02       # hose and manifold: +-25 mm about HOSE_Y, 5 mm overlap allowed below them
    return xy[0] + ext_x < (0.07 if near_hose else SHROUD_X - 0.008)         # hose tips reach x ~ 0.08


def best_yaw(env, geo, xy, width, need=0.012):
    best = None
    for deg in range(-90, 90, 15):
        yaw = math.radians(deg)
        if not hand_fits(xy, yaw, geo.sy):
            continue
        c = grasp_clear(env, geo, xy, yaw, width)
        if c >= need and (best is None or c > best[1]):
            best = (yaw, c)
    return best


def move_hand(env, p, yaw, speed=0.25, tol=0.004, timeout=1.5):
    return C.move_line(env, p, C.hand_down(yaw), speed=speed, tol=tol, timeout=timeout)


def park_sleeve(env, geo, name, dest):
    """Pick a sleeve with the fingers clear of all scrap, carry it 60 mm up (around the drain),
    set it down at dest. Released only when the hand has arrived and the sleeve hangs at dest;
    otherwise it is put back where it was taken."""
    p, _ = C.pose(env, name)
    W = 0.056
    g = best_yaw(env, geo, p[:2], W)
    gd = best_yaw(env, geo, dest, W)
    if g is None or gd is None:
        log("park", name, "no safe grasp", g, gd)
        if g is None:
            BLOCKED[name] = np.asarray(p[:2], float)
        return False
    BLOCKED.pop(name, None)
    yaw, yaw_d = g[0], gd[0]
    z_grip, z_up = 0.013, 0.065
    env.grip(W, settle_s=0.15)
    move_hand(env, [p[0], p[1], 0.14], yaw, speed=0.35)
    move_hand(env, [p[0], p[1], 0.05], yaw, speed=0.25)
    move_hand(env, [p[0], p[1], z_grip], yaw, speed=0.1, timeout=0.8)
    env.grip(0.0, settle_s=0.4)
    move_hand(env, [p[0], p[1], z_up], yaw, speed=0.2)
    held = np.linalg.norm(C.pose(env, name)[0][:2] - C.tcp(env)[0][:2]) < 0.012
    # around the drain: via a point beside it when the straight way crosses it
    via = []
    a, b_ = np.asarray(p[:2], float), np.asarray(dest, float)
    if seg_dist_fn(a, b_, geo.drain_dist) < 0.03:
        x0, x1, y0, y1 = geo.drain
        via = [np.array([x0 - 0.05, (a[1] + b_[1]) / 2])]          # in front of the drain
    ok = held
    for v in via + [b_]:
        if ok:
            ok = move_hand(env, [v[0], v[1], z_up], yaw_d, speed=0.3, tol=0.006, timeout=1.0)
    if ok:
        move_hand(env, [dest[0], dest[1], z_grip + 0.002], yaw_d, speed=0.1, tol=0.004, timeout=0.8)
    q = C.pose(env, name)[0]
    if not ok or np.linalg.norm(q[:2] - b_) > 0.015 or q[2] > 0.03:
        log("park", name, "did not arrive (held", held, ") - putting it back")
        for v in [*via[::-1], a] if held else [a]:
            move_hand(env, [v[0], v[1], z_up], yaw, speed=0.25, tol=0.006, timeout=1.0)
        move_hand(env, [a[0], a[1], z_grip + 0.002], yaw, speed=0.1, timeout=1.0)
    env.grip(W, settle_s=0.25)
    move_hand(env, [C.tcp(env)[0][0], C.tcp(env)[0][1], 0.12], yaw_d, speed=0.3)
    q, _ = C.pose(env, name)
    log("parked" if ok else "returned", name, "at", np.round(q, 3).tolist())
    return bool(ok) and np.linalg.norm(q[:2] - dest) < 0.02


def parking_spot(env, geo, field, pieces, avoid=()):
    """A free spot in front of the head, away from every scrap piece's way to the chute."""
    paths = [field.path(pc.xy) for pc in pieces if pc.kind == "scrap" and on_table(pc, geo)]
    best, bs = None, -np.inf
    for x in np.arange(geo.x_lo + 0.03, 0.0 + 1e-9, 0.01):        # x <= 0: the hand stays clear of the coolant hoses
        for y in np.arange(geo.y_lo + 0.025, geo.y_hi - 0.024, 0.01):
            q = np.array([x, y])
            if geo.drain_dist(q[None])[0] < 0.07 or geo.probe_dist(q[None])[0] < 0.05:
                continue
            if x < 0.10 and abs(y - geo.chute_y) < geo.chute_half + 0.025:    # the chute's lane
                continue
            if x < geo.x_lo + 0.07:                                          # the corridor along the front rim
                continue
            dp = min([np.linalg.norm(pc.xy - q) - pc.r for pc in pieces if on_table(pc, geo)] + [1.0])
            da = min([np.linalg.norm(np.asarray(a) - q) for a in avoid] + [1.0])
            if dp < 0.05 or da < 0.05:
                continue
            dpath = min([float(np.min(np.linalg.norm(pp - q, axis=1))) for pp in paths if len(pp)] + [1.0])
            score = min(dpath, 0.15) + 0.2 * min(dp, 0.1)
            if score > bs:
                best, bs = q, score
    return best


PARKED = {}                                 # sleeve -> where it was parked
BLOCKED = {}                                # sleeve -> xy where scrap against it kept the fingers out


def sleeves_in_way(env, geo, field, pieces):
    """Sleeves the gripper reaches that lie on a scrap piece's way to the chute (parked ones that
    have not been moved since are left alone)."""
    paths = [field.path(pc.xy) for pc in pieces if pc.kind == "scrap" and on_table(pc, geo)]
    out = []
    for pc in pieces:
        if pc.kind != "sleeve" or not on_table(pc, geo) or pc.xy[0] > 0.08:
            continue
        if pc.name in PARKED and np.linalg.norm(PARKED[pc.name] - pc.xy) < 0.015:
            continue
        dpath = min([float(np.min(np.linalg.norm(pp - pc.xy, axis=1))) for pp in paths if len(pp)] + [1.0])
        near_chute = pc.xy[0] < 0.08 and abs(pc.xy[1] - geo.chute_y) < geo.chute_half + 0.03     # in the chute's lane
        if dpath < 0.07 or near_chute:
            out.append(pc.name)
    return out


def park_round(env, geo, field, names):
    done = []
    for n in names:
        pieces = read_pieces(env, geo)
        dest = parking_spot(env, geo, field, pieces, avoid=done)
        if dest is None:
            log("no parking spot for", n)
            continue
        if park_sleeve(env, geo, n, dest):
            done.append(dest)
        PARKED[n] = np.asarray(C.pose(env, n)[0][:2], float)
    return done


def push_bin(env, geo):
    """Closed gripper against the bin's outer side wall at mid-height; push along the rail until the
    bin is centred under the chute."""
    bp, _ = C.pose(env, "Bin")
    target = geo.chute_y
    side = 1.0 if bp[1] > target else -1.0                    # push toward -side
    oy = geo.bin["outer"][1]
    x = bp[0] - 0.02
    z = -0.072
    env.grip(0.0, settle_s=0.3)
    y0 = bp[1] + side * (oy / 2 + 0.024)
    move_hand(env, [x, y0, 0.20], 0.0, speed=0.3)
    move_hand(env, [x, y0, 0.05], 0.0, speed=0.2)
    move_hand(env, [x, y0, z], 0.0, speed=0.08)
    for _ in range(60):
        bp, _ = C.pose(env, "Bin")
        err = (bp[1] - target) * side
        if err < 0.002:
            break
        p, _ = C.tcp(env)
        step = min(0.03, err + 0.0)
        C.move_timed(env, [x, p[1] - side * step, z], C.hand_down(0.0), duration=max(0.2, step / 0.05))
    env.wait(0.4)
    p, _ = C.tcp(env)
    C.move_timed(env, [x, p[1] + side * 0.02, z], C.hand_down(0.0), duration=0.4)
    move_hand(env, [x, p[1] + side * 0.02, 0.20], 0.0, speed=0.2)
    bp, _ = C.pose(env, "Bin")
    log("bin pushed to", round(bp[1], 4), "chute", round(target, 4))


# ================================================================ rake pick / put back
def pick_rake(env, geo, rake):
    rp, rq = C.pose(env, "Rake")
    yaw = C.yaw_of(rq)
    qd = C.hand_down(yaw)
    g = rp + np.array([0, 0, 0.040])
    env.grip(0.08, settle_s=0.3)
    C.move_line(env, g + [0, 0, 0.15], qd, speed=0.4, timeout=2)
    C.move_line(env, g + [0, 0, 0.02], qd, speed=0.2, timeout=1.5)
    C.move_line(env, g, qd, speed=0.06, timeout=1.5)
    env.grip(0.0, settle_s=0.6)
    C.move_line(env, g + [0, 0, 0.08], qd, speed=0.15, timeout=1.5)
    env.wait(0.2)
    rake.measure()
    # the rake's blade command matching where it is now
    bl = rake.blade_now()
    R = C.quat_to_mat(C.pose(env, "Rake")[1])
    pitch = -math.asin(np.clip(R[2, 0], -1, 1))
    rake.cur = (bl[0], bl[1], math.atan2(R[1, 0], R[0, 0]), pitch, 0.08)
    log("rake picked; blade at", np.round(bl, 3).tolist(), "grip", round(float(C.arm_state(env)["grip_force"]), 1))


def put_rake_back(env, geo, rake, rest_pose):
    rp0, rq0 = rest_pose
    raise_to(rake)
    # in front of the rest, level, raised; then over it; then down
    R0 = C.quat_to_mat(rq0)
    psi0 = math.atan2(R0[1, 0], R0[0, 0])
    edge0 = rp0 + R0 @ np.array([geo.blade_x, 0, 0])
    via = (min(edge0[0], 0.06), geo.y_lo + 0.07, psi0, math.radians(20), 0.06)
    rake.lerp_to(via)
    rake.lerp_to((edge0[0], edge0[1], psi0, 0.0, 0.07 + edge0[2]), speed=0.25)
    T = T_of(rp0 + [0, 0, 0.004], rq0) @ np.linalg.inv(rake.G)
    C.move_line(env, T[:3, 3], C.mat_to_quat(T[:3, :3]), speed=0.1, timeout=1.0)
    if np.linalg.norm(C.pose(env, "Rake")[0][:2] - rp0[:2]) > 0.02:
        # not over the rest (blocked on the way): back up high and come down again
        log("rake not over its rest - retrying from above")
        T_hi = T_of(rp0 + [0, 0, 0.12], rq0) @ np.linalg.inv(rake.G)
        p_, q_ = C.tcp(env)
        C.move_line(env, p_ + [0, 0, 0.10], q_, speed=0.2, timeout=1.5)
        C.move_line(env, T_hi[:3, 3], C.mat_to_quat(T_hi[:3, :3]), speed=0.2, timeout=2.0)
        C.move_line(env, T[:3, 3], C.mat_to_quat(T[:3, :3]), speed=0.08, timeout=1.5)
    env.grip(0.08, settle_s=0.3)
    p, q = C.tcp(env)
    C.move_line(env, p + [0, 0, 0.12], q, speed=0.3, timeout=1.0)
    rake.cur = None
    log("rake back on its rest", np.round(C.pose(env, "Rake")[0], 3).tolist())


def rake_in_hand(env, G_ref):
    """The rake is still where the hand held it before the stroke (within 15 mm) and gripped."""
    rp, rq = C.pose(env, "Rake")
    p, q = C.tcp(env)
    G_now = np.linalg.inv(T_of(p, q)) @ T_of(rp, rq)
    return np.linalg.norm(G_now[:3, 3] - G_ref[:3, 3]) < 0.015 and float(C.arm_state(env)["grip_force"]) > 5.0


def raise_to(rake, clear=CLEAR_HIGH):
    bx, by, psi, p, c = rake.cur
    if c < clear:
        rake.lerp_to((bx, by, psi, pitch_for(bx, psi, clear), clear), speed=0.12, min_t=0.25)


# ================================================================ stroke execution
def execute(env, geo, rake, st):
    psi = st.psi
    u = np.array([math.cos(psi), math.sin(psi)])
    c0, c1 = st.c0, st.c1
    raise_to(rake)
    bx, by, cpsi, _, _ = rake.cur
    # leave the head region along the current shaft line
    if bx > 0.07:
        uc = np.array([math.cos(cpsi), math.sin(cpsi)])
        k = (bx - 0.06) / max(uc[0], 0.2)
        e = np.array([bx, by]) - k * uc
        rake.lerp_to((e[0], e[1], cpsi, pitch_for(e[0], cpsi, CLEAR_HIGH), CLEAR_HIGH))
    # front end of the new stroke line (outside the head), then along +u to the start, raised
    if c0[0] > 0.07:
        k = (c0[0] - 0.06) / max(u[0], 0.2)
        pre = c0 - k * u
        rake.lerp_to((pre[0], pre[1], psi, pitch_for(pre[0], psi, CLEAR_HIGH), CLEAR_HIGH))
        a = pre
        rake.drive(lambda s_: _cmd(a + (c0 - a) * s_, psi, CLEAR_HIGH), max(0.3, np.linalg.norm(c0 - a) / 0.15))
    else:
        rake.lerp_to((c0[0], c0[1], psi, pitch_for(c0[0], psi, CLEAR_HIGH), CLEAR_HIGH))
    # lower, pull, hold the end of the stroke so that the blade catches up with its target
    rake.drive(lambda s_: _cmd(c0, psi, CLEAR_HIGH + (CLEAR_LOW - CLEAR_HIGH) * s_), 0.5)
    env.wait(0.15)
    b0 = rake.blade_now()
    speed = PULL_SPEED if abs(psi) < math.radians(55) else 0.05
    rake.drive(lambda s_: _cmd(c0 + (c1 - c0) * s_, psi, CLEAR_LOW), max(0.5, st.L / speed))
    env.wait(0.5 if st.binned else 0.3)
    b1 = rake.blade_now()
    st.actual = {"blade_start": np.round(b0, 4).tolist(), "blade_end": np.round(b1, 4).tolist(),
                 "err_start_mm": round(1000 * float(np.linalg.norm(b0[:2] - c0)), 1),
                 "err_end_mm": round(1000 * float(np.linalg.norm(b1[:2] - c1)), 1)}
    log("  blade", st.actual)
    raise_to(rake)
    rake.measure()


def _cmd(c, psi, clear):
    return (float(c[0]), float(c[1]), psi, pitch_for(c[0], psi, clear), clear)


# ================================================================ debug
def dump(tag, geo, pieces, st=None, actual=None):
    if not DEBUG:
        return
    os.makedirs(DEBUG, exist_ok=True)
    rec = {"tag": tag, "pieces": {pc.name: pc.xy.round(4).tolist() for pc in pieces}}
    if st is not None:
        rec["stroke"] = {"c0": st.c0.round(4).tolist(), "psi": math.degrees(st.psi), "L": st.L, "value": st.value,
                         "moved": st.moved, "binned": st.binned, "sleeves": st.sleeves,
                         "pred": {k: np.round(v, 4).tolist() for k, v in st.ends.items()},
                         "actual": getattr(st, "actual", None)}
    if actual is not None:
        rec["actual"] = {pc.name: pc.xy.round(4).tolist() for pc in actual}
    with open(os.path.join(DEBUG, f"{tag}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Rectangle
    except Exception:                                               # noqa: BLE001
        return
    fig, ax = plt.subplots(figsize=(5, 5.4))
    ax.add_patch(Rectangle((geo.x_lo, geo.y_lo), geo.x_hi - geo.x_lo, geo.y_hi - geo.y_lo, fc="none", ec="k"))
    x0, x1, y0, y1 = geo.drain
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="k"))
    ax.add_patch(Circle(geo.probe, 0.015, fc="r"))
    ax.plot([geo.edge_x] * 2, [geo.chute_y - geo.chute_half, geo.chute_y + geo.chute_half], "g", lw=4)
    ax.axvline(SHROUD_X, color="0.6", ls="--")
    for pc in pieces:
        ax.add_patch(Circle(pc.xy, pc.r, fc="b" if pc.kind == "sleeve" else "0.6", alpha=0.6))
        ax.text(pc.xy[0], pc.xy[1], pc.name.replace("Scrap", "").replace("Sleeve", "S"), fontsize=6)
    if st is not None:
        b = np.array([math.sin(st.psi), -math.cos(st.psi)])
        for c, col in ((st.c0, "m"), (st.c1, "c")):
            e = np.array([c + geo.blade_half * b, c - geo.blade_half * b])
            ax.plot(e[:, 0], e[:, 1], col, lw=2)
        for n, e in st.ends.items():
            ax.plot(*e, "x", color="orange")
    if actual is not None:
        for pc in actual:
            ax.plot(*pc.xy, ".", color="g")
    ax.set_xlim(geo.x_hi + 0.02, geo.edge_x - 0.05)
    ax.set_ylim(geo.y_lo - 0.02, geo.y_hi + 0.02)
    ax.set_aspect("equal")
    ax.set_title(tag, fontsize=8)
    fig.savefig(os.path.join(DEBUG, f"{tag}.png"), dpi=90)
    plt.close(fig)


# ================================================================ solve
def solve(env):
    PARKED.clear()
    BLOCKED.clear()
    geo = Geo(env)
    hard_bin = abs(C.pose(env, "Bin")[0][1] - geo.chute_y) > 0.01
    rest_pose = C.pose(env, "Rake")
    t0 = env.time
    if hard_bin:
        push_bin(env, geo)
    rake = Rake(env, geo)
    planner = Planner(geo, rake, bin_ready=True)
    field = Field(geo)
    pieces = read_pieces(env, geo)
    way = sleeves_in_way(env, geo, field, pieces)
    if way:
        log("parking sleeves", way)
        park_round(env, geo, field, way)
    pick_rake(env, geo, rake)
    k = 0
    stuck = 0
    try:
        while True:
            pieces = read_pieces(env, geo)
            left = [pc for pc in pieces if pc.kind == "scrap" and on_table(pc, geo)]
            log(f"t={env.time:.1f}s  scrap on the table: {len(left)}")
            if not left:
                break
            if env.time_left < 22:
                log("out of time")
                break
            planner.blocking = {n: C.pose(env, n)[0][:2] for n in sleeves_in_way(env, geo, field, pieces)
                                if best_yaw(env, geo, C.pose(env, n)[0][:2], 0.056) is None}
            st = planner.plan([pc for pc in pieces if on_table(pc, geo)], field)
            if st is None and planner.drain_m > 0.005:
                # stuck: an unfinished table fails anyway, so try closer passes by the drain and the
                # probe, and strokes that did not work before
                log("no stroke with the full clearances: relaxing them")
                planner.drain_m, planner.probe_m, planner.taboo = 0.005, 0.007, []
                st = planner.plan([pc for pc in pieces if on_table(pc, geo)], field)
            if st is None:
                way = sleeves_in_way(env, geo, field, pieces)
                # stuck: any sleeve the gripper reaches near the remaining scrap may be what blocks the strokes
                for pc in pieces:
                    if (pc.kind == "sleeve" and on_table(pc, geo) and pc.xy[0] <= 0.08 and pc.name not in way
                            and min(np.linalg.norm(pc.xy - q.xy) for q in left) < 0.16):
                        way.append(pc.name)
                way = [n for n in way if best_yaw(env, geo, C.pose(env, n)[0][:2], 0.056) is not None]
                if way and stuck < 3 and env.time_left > 45:
                    stuck += 1
                    put_rake_back(env, geo, rake, rest_pose)
                    park_round(env, geo, field, way)
                    pick_rake(env, geo, rake)
                    continue
                log("no admissible stroke; remaining", [pc.name for pc in left])
                break
            log(f"stroke {k}: {st}")
            dump(f"{env.ep.difficulty}{env.ep.seed}_s{k:02d}_plan", geo, pieces, st)
            G_before = rake.G.copy()
            execute(env, geo, rake, st)
            if not rake_in_hand(env, G_before):
                log("the rake left the hand - picking it up again")
                p_, q_ = C.tcp(env)
                C.move_line(env, p_ + [0, 0, 0.12], q_, speed=0.2, timeout=1.5)
                pick_rake(env, geo, rake)
            after = read_pieces(env, geo)
            dump(f"{env.ep.difficulty}{env.ep.seed}_s{k:02d}_after", geo, pieces, st, after)
            gain = sum(float(field(pc.xy)[0]) for pc in pieces if pc.name in st.moved) - sum(
                (-0.15 if not on_table(pc, geo) else float(field(pc.xy)[0])) for pc in after if pc.name in st.moved)
            if not getattr(st, "sleeve_only", False) and (gain < 0.4 * max(st.value, 0.0) or gain < 0.02):
                planner.taboo.append((st.c0.copy(), st.psi))
                log(f"  stroke gained {gain:.3f} of {st.value:.3f}: taboo")
            way = [n for n in sleeves_in_way(env, geo, field, after)
                   if best_yaw(env, geo, C.pose(env, n)[0][:2], 0.056) is not None]
            if way and env.time_left > 45:
                put_rake_back(env, geo, rake, rest_pose)
                park_round(env, geo, field, way)
                pick_rake(env, geo, rake)
            k += 1
    except TimeUp:
        log("time up during a stroke")
    if rake.cur is not None and env.time_left > 6:
        put_rake_back(env, geo, rake, rest_pose)
    wait_for_rest(env, geo)
    log(f"done at t={env.time:.1f}s ({env.time - t0:.1f}s)")


def wait_for_rest(env, geo, max_s=6.0):
    """End only once every piece, the rake, the bin and the stylus have been still for 0.6 s (a slug
    that has just dropped into the bin can keep spinning for a while), within the time left."""
    names = ["Rake", "Bin", "Stylus", *geo.P["scrap"], *geo.P["sleeves"]]

    def snap():
        return {n: C.pose(env, n) for n in names}

    still, t_end = 0, env.time + max_s
    prev = snap()
    while env.time < t_end and env.time_left > 1.3:
        env.wait(0.2)
        cur = snap()
        moving = any(np.linalg.norm(cur[n][0] - prev[n][0]) > 0.0006 or
                     2 * math.acos(min(1.0, abs(float(np.dot(cur[n][1], prev[n][1]))))) > 0.006 for n in names)
        still = 0 if moving else still + 1
        prev = cur
        if still >= 3:
            break


def solve_direct(env):
    """The obvious plan: (hard: push the bin under the chute) pick the rake, and pull each cluster in
    one wide stroke straight to the chute, the blade behind the cluster."""
    geo = Geo(env)
    rest_pose = C.pose(env, "Rake")
    if abs(C.pose(env, "Bin")[0][1] - geo.chute_y) > 0.01:
        push_bin(env, geo)
    rake = Rake(env, geo)
    pick_rake(env, geo, rake)
    chute = np.array([geo.edge_x - 0.02, geo.chute_y])
    clusters = sorted(geo.P["clusters"], key=lambda c: c["center"][0])
    try:
        for cl in clusters:
            c = np.asarray(cl["center"], float)
            d = chute - c
            psi = math.atan2(-d[1], -d[0])
            psi = float(np.clip(psi, -math.radians(40), math.radians(40))) if c[0] > SHROUD_X else psi
            u = np.array([math.cos(psi), math.sin(psi)])
            c0 = c + 0.07 * u
            L = float(np.linalg.norm(chute - c0))
            st = Stroke(c0, psi, L, 0.0, [], [], {}, [])
            log("direct stroke", st)
            execute(env, geo, rake, st)
    except TimeUp:
        pass
    if rake.cur is not None and env.time_left > 6:
        put_rake_back(env, geo, rake, rest_pose)
    if env.time_left > 2:
        env.wait(1.0)
