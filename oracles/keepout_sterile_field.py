"""Oracle for keepout.sterile_field (oracles/run.py keepout.sterile_field --tier medium --seeds 9001 9002 ...).

Reads the hidden columns and outlines from the episode and every pose from the simulator; acts only
through set_ee_target / step / grip. Plan:

For each instrument: grasp it top-down across its width from the pack (on hard with the hand already
leaned by the angle tau it will need at the outline, so the instrument lies flat again there); lift
and swing to the mouth of its corridor (radius 0.28 m from the base, hand down, opening axis along
the corridor); let the arm settle; go in along the corridor with the TCP shifted to the right of the
centre line (the forearm's wrist housing sticks out ~0.13 m to the arm's left and ~0.06 m to its
right) and the hand leaned back toward the robot; behind the arc move over the outline (hard: lean
the hand sideways so the wrist stays over the corridor while the TCP reaches behind the column);
lower, release, lift and leave by the same way.

Closed loop: every waypoint sequence is chosen by a beam search in a batched NumPy replica of the
`ik` controller (DLS + null-space pull to the start posture), started from the arm's ACTUAL joint
state; the plan is re-made from the actual state at every waypoint, and after every control step
the actual link surface points and the instrument are tested against the columns. If the actual
clearance falls below ``ABORT`` the move stops and the arm backs out along the way it came.

``solve_direct`` is the obvious plan: carry each instrument in a straight line from the pack to its
outline with the hand pointing down. It crosses the vessel arc away from the corridors.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

import common as C

VERBOSE = True
SPEED_FREE = 0.12        # m/s away from the vessels
SPEED_CORR = 0.05        # m/s inside the corridor
SPEED_RET = 0.08         # m/s leaving the corridor with the empty hand
ANG_CORR = 0.35          # rad/s, largest turn rate of the hand near the vessels
ABORT = {"easy": 0.004, "medium": 0.004, "hard": 0.0005}   # back out when the actual clearance falls below this (m)
GEOM_PER_LINK = 4000     # robot surface points per link for the live check and the dense re-ranking (all)
PLAN_PER_LINK = 70       # thinned set for the broad beam search (optimistic by up to ~1-2 cm)
DENSE_KEEP = 3           # per stage, the best DENSE_KEEP x beam candidates are re-scored on all points


def log(*a):
    if VERBOSE:
        C.log(*a)


# ======================================================================== batched ik replica
TCP_OFF = 0.1034
Q_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
LAMBDA = 0.01
NULL_GAIN = 0.05
# Fraction of the commanded joint step (q_des - q) the simulated arm realises per 20 ms control step:
# the joint PD drives (stiffness 400, damping 80) act as a first-order lag of ~0.2 s. Fitted on
# oracle traces (SF_TRACE): open-loop over 1-3 s the replica then stays within 0.6 mm (median),
# 2 mm (90 %) of the simulator's link points; with 1.0 (no lag) the error is 16 / 40 mm.
TRACK = 0.095
_H = math.pi / 2
_JOINTS = [((0, 0, 0.333), 0.0), ((0, 0, 0), -_H), ((0, -0.316, 0), _H), ((0.0825, 0, 0), _H),
           ((-0.0825, 0.384, 0), -_H), ((0, 0, 0), _H), ((0.088, 0, 0), _H)]


def _fix(p, r):
    c, s = math.cos(r), math.sin(r)
    T = np.eye(4)
    T[:3, :3] = [[1, 0, 0], [0, c, -s], [0, s, c]]
    T[:3, 3] = p
    return T


_FIX = np.stack([_fix(np.array(p, float), r) for p, r in _JOINTS])
_T7H = np.eye(4)
_c4, _s4 = math.cos(-math.pi / 4), math.sin(-math.pi / 4)
_T7H[:3, :3] = [[_c4, -_s4, 0], [_s4, _c4, 0], [0, 0, 1]]
_T7H[2, 3] = 0.107
ARM = ["panda_link2", "panda_link3", "panda_link4", "panda_link5", "panda_link6", "panda_link7",
       "panda_hand", "panda_leftfinger", "panda_rightfinger"]


def _rz_b(a):
    N = len(a)
    R = np.zeros((N, 4, 4))
    c, s = np.cos(a), np.sin(a)
    R[:, 0, 0] = c; R[:, 0, 1] = -s; R[:, 1, 0] = s; R[:, 1, 1] = c
    R[:, 2, 2] = 1; R[:, 3, 3] = 1
    return R


def quat_mul_b(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def mat_to_quat_b(R):
    """(N, 3, 3) -> (N, 4) wxyz with w >= 0."""
    R = np.asarray(R)
    r00, r01, r02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    r10, r11, r12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    r20, r21, r22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    tr = r00 + r11 + r22
    k = np.argmax(np.stack([tr, r00, r11, r22], 1), 1)
    s0 = np.sqrt(np.maximum(tr + 1.0, 1e-12)) * 2
    s1 = np.sqrt(np.maximum(1.0 + r00 - r11 - r22, 1e-12)) * 2
    s2 = np.sqrt(np.maximum(1.0 + r11 - r00 - r22, 1e-12)) * 2
    s3 = np.sqrt(np.maximum(1.0 + r22 - r00 - r11, 1e-12)) * 2
    cand = [np.stack([0.25 * s0, (r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0], 1),
            np.stack([(r21 - r12) / s1, 0.25 * s1, (r01 + r10) / s1, (r02 + r20) / s1], 1),
            np.stack([(r02 - r20) / s2, (r01 + r10) / s2, 0.25 * s2, (r12 + r21) / s2], 1),
            np.stack([(r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, 0.25 * s3], 1)]
    out = np.choose(k[:, None], cand)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out * np.where(out[:, :1] < 0, -1.0, 1.0)


class Replica:
    """N Franka arms under the env's `ik` control law (env.py _control_step), kinematically."""

    def __init__(self, base_xyz, q_null, link_points, dense_points=None):
        self.base = np.eye(4)
        self.base[:3, 3] = base_xyz
        self.q_null = np.asarray(q_null, float)
        self.pts = link_points                     # {link: (K, 3)} link frame
        self.dense = dense_points or link_points

    def _chain(self, q):
        q = np.atleast_2d(q)
        T = np.broadcast_to(self.base, (len(q), 4, 4)).copy()
        Ts, ax, org = [], [], []
        for i in range(7):
            T = T @ _FIX[i]
            ax.append(T[:, :3, 2])
            org.append(T[:, :3, 3])
            T = T @ _rz_b(q[:, i])
            Ts.append(T)
        return Ts, T @ _T7H, np.stack(ax, 1), np.stack(org, 1)

    def tcp(self, q):
        _, Th, _, _ = self._chain(q)
        return Th[:, :3, 3] + Th[:, :3, 2] * TCP_OFF, Th[:, :3, :3]

    def ik_step(self, q, p_des, q_des):
        Ts, Th, ax, org = self._chain(q)
        p = Th[:, :3, 3] + Th[:, :3, 2] * TCP_OFF
        J = np.zeros((len(q), 6, 7))
        J[:, :3] = np.cross(ax, p[:, None, :] - org).transpose(0, 2, 1)
        J[:, 3:] = ax.transpose(0, 2, 1)
        qe = quat_mul_b(q_des, mat_to_quat_b(Th[:, :3, :3]) * np.array([1, -1, -1, -1.0]))
        qe = qe * np.where(qe[:, :1] < 0, -1.0, 1.0)
        nv = np.linalg.norm(qe[:, 1:], axis=1)
        ang = 2 * np.arctan2(nv, qe[:, 0])
        rot = qe[:, 1:] * (ang / np.maximum(nv, 1e-12))[:, None]
        e = np.concatenate([p_des - p, rot], 1)
        Jt = J.transpose(0, 2, 1)
        JJt = J @ Jt
        dq = (Jt @ np.linalg.solve(JJt + LAMBDA ** 2 * np.eye(6), e[..., None]))[..., 0]
        Nm = np.eye(7) - Jt @ np.linalg.inv(JJt) @ J
        qn = q + dq + (Nm @ (NULL_GAIN * (self.q_null - q))[..., None])[..., 0]
        return np.clip(qn, Q_LO, Q_HI)

    def move(self, q, p0, q0, p1, q1, speed, settle=0, record=3, control_dt=0.02, ang_speed=0.8):
        """Batched env.move_ee-like interpolation (position linear, nlerp, 1 rad/s cap)."""
        q = np.atleast_2d(q).copy()
        q1 = np.where((np.sum(q0 * q1, 1) < 0)[:, None], -q1, q1)
        ang = 2 * np.arccos(np.clip(np.abs(np.sum(q0 * q1, 1)), 0, 1))
        dist = np.linalg.norm(p1 - p0, axis=1)
        n = int(max(1, np.ceil(np.max(np.maximum(dist / speed, ang / ang_speed)) / control_dt)))
        traj = []
        for k in range(1, n + 1 + settle):
            a = min(1.0, k / n)
            qk = q0 + (q1 - q0) * a
            qd = self.ik_step(q, p0 + (p1 - p0) * a, qk / np.linalg.norm(qk, axis=1, keepdims=True))
            q = q + TRACK * (qd - q)
            if k % record == 0 or k == n + settle:
                traj.append(q)
        return q, traj

    def points(self, q, width, links=ARM, dense=False):
        q = np.atleast_2d(q)
        src = self.dense if dense else self.pts
        Ts, Th, _, _ = self._chain(q)
        T = {f"panda_link{i + 1}": Ts[i] for i in range(7)}
        T["panda_hand"] = Th
        for n, sgn in (("panda_leftfinger", 1), ("panda_rightfinger", -1)):
            Tf = Th.copy()
            Tf[:, :3, 3] += Th[:, :3, :3] @ np.array([0, sgn * width / 2, 0.0584])
            T[n] = Tf
        return np.concatenate([(T[n][:, :3, :3] @ src[n].T).transpose(0, 2, 1) + T[n][:, None, :3, 3]
                               for n in links if n in src], 1)


# ======================================================================== geometry helpers
def unit(a):
    return np.array([math.cos(a), math.sin(a)])


def rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    A = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * A + (1 - math.cos(ang)) * A @ A


def hand_frame(a_xy, out_xy, tau=0.0, beta=0.0, theta=0.0):
    """Hand orientation for a bar along the horizontal direction a: the opening axis o is horizontal,
    perpendicular to a, on the side of ``out_xy``; the hand points down, leaned by ``tau`` about o
    (the bar is tilted by tau in the hand: it lies flat when the hand has this same lean), then by
    ``beta`` about the bar axis (toward / away from the robot; the bar stays flat) and turned by
    ``theta`` about the vertical."""
    a = np.r_[a_xy, 0.0]
    a /= np.linalg.norm(a)
    o = np.cross([0, 0, 1.0], a)
    if o[:2] @ np.asarray(out_xy) < 0:
        o = -o
    z0 = np.array([0, 0, -1.0])
    R = rot(o, tau) @ np.stack([np.cross(o, z0), o, z0], 1)
    return rot([0, 0, 1.0], theta) @ rot(a, beta) @ R


class Columns:
    def __init__(self, cols):
        self.C = np.array([c["center"] for c in cols], float)
        self.R = np.array([c["radius"] for c in cols], float)
        self.Z0 = np.array([c["z0"] for c in cols], float)
        self.Z1 = np.array([c["z1"] for c in cols], float)

    def clearance(self, P):
        """P (..., M, 3) -> (...,) smallest horizontal distance outside any column of the points at
        column height (negative = inside)."""
        d = np.hypot(P[..., None, 0] - self.C[:, 0], P[..., None, 1] - self.C[:, 1]) - self.R
        d = np.where((P[..., None, 2] >= self.Z0) & (P[..., None, 2] <= self.Z1), d, 9.0)
        return d.min(axis=(-1, -2))


def bar_local_points(length, s, n=9):
    t = np.linspace(-length / 2, length / 2, n)
    return np.concatenate([np.c_[t, np.full(n, u), np.full(n, v)] for u in (-s / 2, s / 2) for v in (-s / 2, s / 2)])


# ======================================================================== the oracle
class Oracle:
    def __init__(self, env):
        self.env = env
        ep = env.ep
        self.ep = ep
        self.tier = ep.difficulty
        p = ep.params
        self.cols = Columns(p["columns"])
        self.B = np.asarray(p["base_xy"], float)
        sj = ep.robot_start_joints
        self.q0 = np.array([sj[f"panda_joint{i}"] for i in range(1, 8)])
        geo = env.robot_geometry(GEOM_PER_LINK)
        self.geo = {k: v for k, v in geo.items() if k in ARM}
        plan_pts = {k: v[np.linspace(0, len(v) - 1, min(PLAN_PER_LINK, len(v))).round().astype(int)]
                    for k, v in self.geo.items()}
        self.rep = Replica([*self.B, 0.0], self.q0, plan_pts, self.geo)
        self.top = float(p["drape_top_z"])
        self.sec = float(p["instrument_section"])
        self.held = None                # (name, bar local points in the TCP frame) while carrying
        self.min_robot = 9.0
        self.min_inst = 9.0
        self.report = []
        self.trace = [] if os.environ.get("SF_TRACE") else None

    # ------------------------------------------------------------------ actual state
    def q(self):
        return C.joints(self.env)

    def link_points_now(self):
        r = self.env.get_state()["robots"]["robot"]
        P = []
        for n, pos, quat in zip(r["link_names"], r["link_pos"], r["link_quat"]):
            if n in self.geo:
                P.append(self.geo[n] @ C.quat_to_mat(quat).T + np.asarray(pos))
        return np.concatenate(P)

    def inst_points_now(self, name):
        p, q = C.pose(self.env, name)
        return self.local_inst[name] @ C.quat_to_mat(q).T + p

    def clearance_now(self):
        cr = float(self.cols.clearance(self.link_points_now()))
        ci = min([float(self.cols.clearance(self.inst_points_now(n))) for n in self.ep.params["instruments"]])
        self.min_robot = min(self.min_robot, cr)
        self.min_inst = min(self.min_inst, ci)
        return min(cr, ci)

    # ------------------------------------------------------------------ motion (public commands only)
    def target(self):
        a = self.env.arms[0]
        return a.target_pos[0].detach().cpu().numpy().astype(float), a.target_quat[0].detach().cpu().numpy().astype(float)

    def go(self, pos, R, speed, settle=0.0, ang_speed=0.8, watch=True, abort=None):
        """Interpolate the TCP target to (pos, R) at ``speed`` (orientation <= 0.8 rad/s), checking the
        actual clearance after every control step. Returns the smallest clearance seen, or None if it
        fell below ``abort`` (the target then stops where it is)."""
        env = self.env
        abort = ABORT[self.tier] if abort is None else abort
        p0, q0 = self.target()
        p1 = np.asarray(pos, float)
        q1 = C.mat_to_quat(R)
        if q0 @ q1 < 0:
            q1 = -q1
        ang = 2 * math.acos(min(1.0, abs(float(q0 @ q1))))
        n = max(1, int(math.ceil(max(np.linalg.norm(p1 - p0) / speed, ang / ang_speed) / env.control_dt)))
        n_settle = int(round(settle / env.control_dt))
        worst = 9.0
        for k in range(1, n + 1 + n_settle):
            u = min(1.0, k / n)
            qk = q0 + (q1 - q0) * u
            pk, qk = p0 + (p1 - p0) * u, qk / np.linalg.norm(qk)
            env.set_ee_target(pk.tolist(), qk.tolist())
            if self.trace is not None:
                self.trace.append(np.r_[env.time, self.q(), pk, qk, C.tcp(env)[0]])
            env.step()
            if watch:
                c = self.clearance_now()
                worst = min(worst, c)
                if c < abort:
                    log(f"  clearance {c * 1000:.1f} mm < {abort * 1000:.0f} mm: stop")
                    return None
        return worst

    def path(self, wps, watch=True):
        """wps: [(pos, R, speed, settle[, ang_speed])] -> smallest clearance or None."""
        worst = 9.0
        for wp in wps:
            w = self.go(*wp[:4], ang_speed=wp[4] if len(wp) > 4 else 0.8, watch=watch)
            if w is None:
                return None
            worst = min(worst, w)
        return worst

    # ------------------------------------------------------------------ replica planning
    def rep_points(self, q, width, bar=None, dense=False):
        P = self.rep.points(q, width, dense=dense)
        if bar is not None:
            pt, Rt = self.rep.tcp(q)
            P = np.concatenate([P, (Rt @ bar.T).transpose(0, 2, 1) + pt[:, None]], 1)
        return P

    def beam(self, q_start, p_start, R_start, stages, width, bar, beam=6, tags0=(), dense=False):
        """Beam search over waypoint stages in the replica from the actual joint state.

        stages: list of (name, options, speed, settle); options: list of (pos, R, tag) or a callable
        (tags so far, starting with ``tags0``) -> options. Returns [(worst, [wp...], tags, q_end,
        per-stage worst)] sorted best first; wp = (pos, R, speed, settle_s, ang_speed)."""
        st = [(9.0, q_start[None], np.asarray(p_start), C.mat_to_quat(R_start), [], list(tags0), [])]
        for name, opts, speed, settle in stages:
            children = []
            cand = []
            for k, (w, q, p, qq, wps, tags, ws) in enumerate(st):
                for pos, R, tag in (opts(tags) if callable(opts) else opts):
                    cand.append((k, np.asarray(pos, float), R, tag))
            if not cand:
                return []
            Q = np.concatenate([st[k][1] for k, *_ in cand])
            P0 = np.stack([st[k][2] for k, *_ in cand])
            Q0 = np.stack([st[k][3] for k, *_ in cand])
            P1 = np.stack([c[1] for c in cand])
            Q1 = mat_to_quat_b(np.stack([c[2] for c in cand]))
            qe, traj = self.rep.move(Q, P0, Q0, P1, Q1, speed, settle=settle, record=3, ang_speed=ANG_CORR)
            S = np.stack([self.cols.clearance(self.rep_points(qq, width, bar)) for qq in traj])   # (records, N)
            worst = S.min(axis=0)
            err = np.linalg.norm(self.rep.tcp(qe)[0] - P1, axis=1)
            worst = np.where(err > 0.004, worst - 1.0, worst)
            # the thinned points miss the closest ones: re-score the best candidates on all points and
            # keep only those
            parent_w = np.array([st[k][0] for k, *_ in cand])
            keep = np.argsort(-np.minimum(parent_w, worst), kind="stable")[:DENSE_KEEP * beam if dense else len(cand)]
            if dense:
                # the thinned points are at most ~20 mm optimistic: only samples within 20 mm of a
                # candidate's thinned minimum can hold its dense minimum
                Sk = S[:, keep]
                near = Sk < Sk.min(axis=0) + 0.02
                dw = np.full(len(keep), 9.0)
                for r in np.flatnonzero(near.any(axis=1)):
                    j = np.flatnonzero(near[r])
                    dw[j] = np.minimum(dw[j], self.cols.clearance(self.rep_points(traj[r][keep[j]], width, bar, dense=True)))
                worst[keep] = np.where(err[keep] > 0.004, dw - 1.0, dw)
            sel = np.zeros(len(cand), bool)
            sel[keep] = True
            for i, (k, pos, R, tag) in enumerate(cand):
                if not sel[i]:
                    continue
                w = min(st[k][0], float(worst[i]))
                children.append((w, qe[i:i + 1], pos, Q1[i], st[k][4] + [(pos, R, speed, settle * 0.02, ANG_CORR)],
                                 st[k][5] + [tag], st[k][6] + [float(worst[i])]))
            children.sort(key=lambda c: -c[0])
            st = children[:beam]
        n0 = len(tags0)
        return [(w, wps, tags[n0:], q, ws) for w, q, _, _, wps, tags, ws in st]

    # ------------------------------------------------------------------ corridor frame
    def corridor(self, inst):
        colour = inst.split("_", 1)[1]
        lay = self.ep.params["outline_layout"][colour]
        phi = math.radians(self.ep.params["corridors"][lay["corridor"]]["phi_c_deg"])
        return phi, unit(phi), unit(phi + math.pi / 2)

    def cp(self, inst, r, l, z):
        phi, u, n = self.corridor(inst)
        return np.r_[self.B + r * u + l * n, z]


def _setup_local(orc):
    orc.local_inst = {n: orc.ep.body(n).surface_points(0.008) for n in orc.ep.params["instruments"]}


def solve(env):
    t_wall = time.time()
    o = Oracle(env)
    _setup_local(o)
    ep = env.ep
    insts = sorted(ep.params["instruments"], key=lambda n: -C.pose(env, n)[0][1])   # outermost in the pack first
    log(f"{ep.difficulty} seed {ep.seed}: instruments {insts}")
    for inst in insts:
        ok = carry_one(o, inst)
        log(f"{inst}: {'placed' if ok else 'FAILED'}  t={env.time:.1f}s  min clearance robot {o.min_robot * 1000:.1f} mm "
            f"instruments {o.min_inst * 1000:.1f} mm")
    # final: arm back to the start pose, at rest
    p0, R0 = o.rep.tcp(o.q0[None])
    o.go(p0[0], R0[0], SPEED_FREE, settle=1.0)
    log(f"done t={env.time:.1f}s wall {time.time() - t_wall:.0f}s; min clearance robot {o.min_robot * 1000:.1f} mm, "
        f"instruments {o.min_inst * 1000:.1f} mm")
    if o.trace is not None:
        np.save(f"{os.environ['SF_TRACE']}_{ep.difficulty}_{ep.seed}.npy", np.array(o.trace))
    out = os.environ.get("SF_REPORT")
    if out:
        import json
        with open(out, "a") as f:
            f.write(json.dumps({"tier": ep.difficulty, "seed": ep.seed, "min_robot": o.min_robot,
                                "min_inst": o.min_inst, "t": env.time, "items": o.report}) + "\n")


# ------------------------------------------------------------------------ one instrument
Z_SAFE = 0.20          # transit height away from the vessels
R_MOUTH = 0.28         # corridor mouth, radius from the base
Z_MOUTH = 0.28


def place_options(o, inst, tau_set, beta_set=(0.0, 15.0, 30.0), theta_set=(-8.0, 0.0, 8.0)):
    """Candidate hand frames over the outline: (tau, beta, theta) in degrees -> R. The bar axis
    follows the outline (turned by theta), the opening axis points away from the robot."""
    tgt = o.ep.params["targets"][inst]
    a = unit(math.radians(tgt["yaw_deg"]))
    out = np.asarray(tgt["xy"]) - o.B
    return [((t, b, th), hand_frame(np.r_[rot([0, 0, 1], math.radians(th))[:2, :2] @ a], out, math.radians(t),
                                    math.radians(b))) for t in tau_set for b in beta_set for th in theta_set]


def choose_tau(o, inst, ranked=False):
    """Hard: the hand's lean about its opening axis at the outline (set at the grasp). Evaluated in the
    replica at the outline from a corridor posture: best clearance over (tau, beta, theta). With
    ``ranked`` the leans are returned best first."""
    if o.tier != "hard":
        return 0.0
    phi, u, n = o.corridor(inst)
    tgt = o.ep.params["targets"][inst]
    q = o.q0[None].copy()
    p, R = o.rep.tcp(q)
    for pos in (o.cp(inst, R_MOUTH, 0.0, Z_MOUTH), o.cp(inst, 0.62, -0.035, 0.10)):
        Rt = hand_frame(n, u)
        q, _ = o.rep.move(q, p, mat_to_quat_b(R), pos[None], mat_to_quat_b(Rt[None]), 0.1, settle=80, record=1000)
        p, R = pos[None], Rt[None]
    opts = place_options(o, inst, tuple(range(-50, 51, 10)))
    N = len(opts)
    Q1 = mat_to_quat_b(np.stack([R_ for _, R_ in opts]))
    above = np.tile(np.r_[tgt["xy"], 0.08], (N, 1))
    down = np.tile(np.r_[tgt["xy"], o.top + o.sec / 2 + 0.004], (N, 1))
    qq, _ = o.rep.move(np.repeat(q, N, 0), np.repeat(p, N, 0), np.repeat(mat_to_quat_b(R), N, 0), above, Q1, 0.1,
                       settle=40, record=1000)
    qq, tr = o.rep.move(qq, above, Q1, down, Q1, 0.1, settle=40, record=5)
    bar = bar_local_points(0.11, o.sec)
    worst = np.full(N, 9.0)
    # the bar flat along the outline at the TCP (as it will be at the place)
    Rb = np.stack([C.rz(math.radians(tgt["yaw_deg"] + tag[2])) for tag, _ in opts])
    for qs in tr:
        pt, Rt = o.rep.tcp(qs)
        P = np.concatenate([o.rep.points(qs, 0.012), (Rb @ bar.T).transpose(0, 2, 1) + pt[:, None]], 1)
        worst = np.minimum(worst, o.cols.clearance(P))
    err = np.linalg.norm(o.rep.tcp(qq)[0] - down, axis=1)
    worst = np.where(err > 0.004, worst - 1, worst)
    best = {}
    for (tag, _), w in zip(opts, worst):
        best[tag[0]] = max(best.get(tag[0], -9), float(w))
    tau = max(best, key=best.get)
    log(f"  {inst}: lean at the outline: " + " ".join(f"{t:+.0f}:{best[t] * 1000:.0f}" for t in sorted(best))
        + f" -> tau {tau:+.0f}")
    if ranked:
        return [float(t) for t in sorted(best, key=best.get, reverse=True)]
    return float(tau)


def pick(o, inst, tau, flip=False):
    env = o.env
    p, q = C.pose(env, inst)
    R = pick_frame(o, inst, tau, flip)
    z_bar = p[2]
    tcp_now, _ = C.tcp(env)
    # up, over, down
    wps = []
    if tcp_now[2] < Z_SAFE - 0.01:
        wps.append((np.r_[tcp_now[:2], Z_SAFE], o.target_R(), SPEED_FREE, 0.0))
    wps += [(np.r_[p[:2], Z_SAFE], R, SPEED_FREE, 0.3), (np.r_[p[:2], z_bar + 0.04], R, 0.10, 0.2),
            (np.r_[p[:2], z_bar + 0.003], R, 0.04, 0.3)]
    env.grip(0.03, settle_s=0.3)
    if o.path(wps) is None:
        return False
    env.grip(0.0, settle_s=0.6)
    if o.go(np.r_[p[:2], z_bar + 0.04], R, 0.05, 0.2) is None or o.go(np.r_[p[:2], Z_SAFE], R, SPEED_FREE, 0.2) is None:
        return False
    if flip:
        # take the lean out, then turn the hand back by 180 deg about the vertical, retracted over the
        # pack (two quarter turns); the instrument keeps its tilt in the fingers
        for Rf in flip_back_frames(o, inst, tau):
            if o.go(np.r_[p[:2], Z_SAFE], Rf, SPEED_FREE, 0.5) is None:
                return False
    # the instrument in the TCP frame (measured)
    tp, tq = C.tcp(env)
    Rt = C.quat_to_mat(tq)
    bp, bq = C.pose(env, inst)
    o.held = (inst, Rt.T @ C.quat_to_mat(bq), Rt.T @ (bp - tp))
    lifted = bp[2] > z_bar + 0.1
    log(f"  {inst}: grasped (tau {tau:+.0f}), lifted {lifted}, in hand at {np.round(o.held[2] * 1000, 1)} mm")
    return lifted


def held_bar(o, held=None):
    held = held or o.held
    if held is None:
        return None
    _, Rr, pr = held
    L = sum(p.shape.size[0] for p in o.ep.body(held[0]).parts)
    return bar_local_points(L, o.sec) @ Rr.T + pr


def place_target(o, inst, R_hand, held=None):
    """TCP position and refined hand frame so that the held instrument lies on its outline."""
    tgt = o.ep.params["targets"][inst]
    _, Rr, pr = held or o.held
    z = o.top + o.sec / 2 + 0.002
    best = None
    for dt in np.radians(np.arange(-6, 6.01, 0.5)):
        for dth in np.radians(np.arange(-6, 6.01, 0.5)):
            Rh = rot([0, 0, 1], dth) @ rot(R_hand[:, 1], dt) @ R_hand
            b = Rh @ Rr[:, 0]
            tilt = abs(math.asin(np.clip(b[2], -1, 1)))
            yaw_err = abs(((math.degrees(math.atan2(b[1], b[0])) - tgt["yaw_deg"] + 90) % 180) - 90)
            cost = math.degrees(tilt) * 3 + yaw_err
            if best is None or cost < best[0]:
                best = (cost, Rh)
    Rh = best[1]
    p = np.r_[tgt["xy"], z] - Rh @ pr
    return p, Rh


LANE_L = (-0.065, -0.055, -0.045, -0.035, -0.025, -0.015)
LANE_Z = (0.10, 0.16, 0.22, 0.28)
LANE_B = (0.0, 10.0, 20.0, 30.0, 40.0)
LANE_THS = ((0.0,), (-20.0, 0.0, 20.0))   # hand yaw offsets in the lane (deg): two option sets, best plan kept


def nominal_held(o, inst, tau):
    """The instrument as the grasp should leave it in the hand (offline planning)."""
    R_hand = hand_frame([1.0, 0.0], [0.0, 1.0], math.radians(tau))
    return (inst, R_hand.T, R_hand.T @ np.array([0.0, 0.0, -0.0035]))


def plan_corridor(o, inst, q, p, R, tau, beam=8, start=0, tags0=(), lane_th=(0.0,)):
    """Waypoints from the corridor mouth (or from stage ``start``, after the stages tagged ``tags0``)
    to the place pose, chosen by beam search in the replica from the joint state q (TCP at p, R).
    -> (worst clearance, [wp], tags, q_end, per-stage worst, number of stages)."""
    phi, u, n = o.corridor(inst)
    tgt = o.ep.params["targets"][inst]
    r_o = float((np.asarray(tgt["xy"]) - o.B) @ u)
    held = o.held if getattr(o, "held", None) is not None else nominal_held(o, inst, tau)
    bar = held_bar(o, held)

    def lane(r, near=None):
        def f(tags):
            out = []
            for l in LANE_L:
                if tags and abs(l - tags[-1][0]) > 0.0105:
                    continue
                for z in (LANE_Z if not tags else (tags[-1][1],)):
                    for b in LANE_B:
                        if tags and abs(b - tags[-1][2]) > 20.5:
                            continue
                        for th in lane_th:
                            out.append((o.cp(inst, r, l, z), hand_frame(n, u, 0.0, math.radians(b), math.radians(th)),
                                        (l, z, b, th)))
            return out
        return f
    finals = place_options(o, inst, (tau,), beta_set=LANE_B)

    def over(tags):
        return [(np.r_[tgt["xy"], 0.08], R_, t) for t, R_ in finals if abs(t[1] - tags[-1][2]) <= 20.5]

    l_o = float((np.asarray(tgt["xy"]) - o.B) @ n)

    def side(tags):
        l0, z0, b0 = tags[-1][:3]
        out = []
        for f in (0.35, 0.5, 0.65):
            for b in LANE_B:
                if abs(b - b0) > 20.5:
                    continue
                for z in (0.10, 0.16):
                    out.append((o.cp(inst, r_o, l0 + f * (l_o - l0), z), hand_frame(n, u, math.radians(f * tau), math.radians(b)),
                                (l0 + f * (l_o - l0), z, b, 0.0)))
        return out

    def down(tags):
        R_ = dict(finals)[tags[-1]]
        pp, Rh = place_target(o, inst, R_, held)
        return [(pp, Rh, tags[-1])]
    stages = [("in", lane(0.40), SPEED_CORR, 15), ("mid", lane(0.50), SPEED_CORR, 10),
              ("behind", lane(min(0.60, r_o - 0.03)), SPEED_CORR, 15)]
    if abs(tau) > 1e-6:
        stages.append(("side", side, SPEED_CORR, 15))
    stages += [("over", over, SPEED_CORR, 25), ("down", down, 0.04, 25)]
    plan = o.beam(q, p, R, stages[start:], 0.012, bar, beam=beam, tags0=tags0)
    if not plan:
        return (-9.0, [], [], None, [], len(stages))
    return (*plan[0], len(stages))


# Wide search (hard): lanes anywhere across the corridor (a radial reach toward the outline's bearing
# included), higher passages, the hand turned up to 30 deg about the vertical, a sideways step with a
# partial lean, and the final frame with any lean back and yaw within the tolerance.
W_L = tuple(round(x, 3) for x in np.arange(-0.10, 0.1001, 0.02))
W_Z = (0.12, 0.20, 0.28, 0.36)
W_B = (0.0, 15.0, 30.0)
W_TH = (-30.0, -15.0, 0.0, 15.0, 30.0)


def plan_wide(o, inst, q, p, R, tau, beam=10, start=0, tags0=()):
    """As plan_corridor, with the wide option sets. Tags: lanes (l, z, beta, theta, lean);
    final (tau, beta, theta)."""
    phi, u, n = o.corridor(inst)
    tgt = o.ep.params["targets"][inst]
    r_o = float((np.asarray(tgt["xy"]) - o.B) @ u)
    l_o = float((np.asarray(tgt["xy"]) - o.B) @ n)
    held = o.held if getattr(o, "held", None) is not None else nominal_held(o, inst, tau)
    bar = held_bar(o, held)

    def frame(b, th, lean):
        return hand_frame(n, u, math.radians(lean), math.radians(b), math.radians(th))

    def lane(r):
        def f(tags):
            out = []
            if not tags:
                for l in W_L:
                    for z in W_Z:
                        for b in W_B:
                            for th in W_TH:
                                out.append((o.cp(inst, r, l, z), frame(b, th, 0.0), (l, z, b, th, 0.0)))
                return out
            l0, z0, b0, th0, _ = tags[-1]
            for dl in (-0.04, -0.02, 0.0, 0.02, 0.04):
                for dz in (-0.06, 0.0, 0.06):
                    z = z0 + dz
                    if not 0.10 <= z <= 0.40:
                        continue
                    for db in (-15.0, 0.0, 15.0):
                        b = b0 + db
                        if not -15.0 <= b <= 45.0:
                            continue
                        for dth in (-15.0, 0.0, 15.0):
                            th = th0 + dth
                            if abs(th) > 30.0:
                                continue
                            out.append((o.cp(inst, r, l0 + dl, z), frame(b, th, 0.0), (l0 + dl, z, b, th, 0.0)))
            return out
        return f

    def side(tags):
        l0, z0, b0, th0, _ = tags[-1]
        out = []
        for fr in (0.3, 0.6):
            for g in (0.3, 0.6):
                for db in (-15.0, 0.0, 15.0):
                    b = b0 + db
                    if not -15.0 <= b <= 45.0:
                        continue
                    for dth in (-15.0, 0.0, 15.0):
                        th = th0 + dth
                        if abs(th) > 30.0:
                            continue
                        for z in (0.08, 0.14):
                            l = l0 + fr * (l_o - l0)
                            out.append((o.cp(inst, r_o, l, z), frame(b, th, g * tau), (l, z, b, th, g * tau)))
        return out
    finals = place_options(o, inst, (tau,), beta_set=(0.0, 15.0, 30.0, 45.0),
                           theta_set=(-12.0, -6.0, 0.0, 6.0, 12.0))

    def over(tags):
        return [(np.r_[tgt["xy"], 0.08], R_, t) for t, R_ in finals if abs(t[1] - tags[-1][2]) <= 30.5]

    def down(tags):
        R_ = dict(finals)[tags[-1]]
        pp, Rh = place_target(o, inst, R_, held)
        return [(pp, Rh, tags[-1])]
    stages = [("in", lane(0.40), SPEED_CORR, 15), ("mid", lane(0.50), SPEED_CORR, 10),
              ("behind", lane(min(0.60, r_o - 0.03)), SPEED_CORR, 15)]
    if abs(tau) > 1e-6:
        stages.append(("side", side, SPEED_CORR, 15))
    stages += [("over", over, SPEED_CORR, 25), ("down", down, 0.04, 25)]
    plan = o.beam(q, p, R, stages[start:], 0.012, bar, beam=beam, tags0=tags0, dense=True)
    if not plan:
        return (-9.0, [], [], None, [], len(stages))
    return (*plan[0], len(stages))


def plan_retreat(o, inst, q, p, R, tags_in, wps_in, beam=10, start=0, tags0=()):
    """Hard: the way back from the released instrument to the corridor mouth with the empty hand
    (fingers open 30 mm), by the same dense beam search: lift, back from behind the column with part
    of the lean, the three lanes outward (near the way in), the mouth. ``tags_in`` / ``wps_in``: the
    tags and waypoints of the way in; each stage also offers the matching way-in waypoint, so the way
    in reversed is always a candidate. Tags as in plan_wide."""
    rev = {"side_back": 3, "behind": 2, "mid": 1, "in": 0}
    phi, u, n = o.corridor(inst)
    tgt = o.ep.params["targets"][inst]
    r_o = float((np.asarray(tgt["xy"]) - o.B) @ u)
    l_o = float((np.asarray(tgt["xy"]) - o.B) @ n)
    l_b, z_b, b_b, th_b, _ = tags_in[2]
    lean0 = float(tags_in[-1][0]) if len(tags_in[-1]) == 3 else 0.0

    def frame(b, th, lean):
        return hand_frame(n, u, math.radians(lean), math.radians(b), math.radians(th))

    def lift(tags):
        return [(np.r_[p[:2], z], R, ("lift", z)) for z in (0.06, 0.10)]

    def back_wp(name):
        i = rev[name]
        if i >= len(wps_in) or len(tags_in[i]) != 5:
            return []
        return [(wps_in[i][0], wps_in[i][1], tuple(tags_in[i]))]

    def side_back(tags):
        out = back_wp("side_back")
        for fr in (0.4, 0.7):
            for g in (0.6, 0.3):
                for b in (0.0, 15.0, 30.0):
                    for th in (-30.0, -15.0, 0.0, 15.0, 30.0):
                        for z in (0.10, 0.16):
                            l = l_o + fr * (l_b - l_o)
                            out.append((o.cp(inst, r_o, l, z), frame(b, th, g * lean0), (l, z, b, th, g * lean0)))
        return out

    def lane(r, name):
        def f(tags):
            l0, z0, b0, th0, _ = tags[-1]
            out = back_wp(name)
            for dl in (-0.04, -0.02, 0.0, 0.02, 0.04):
                for dz in (-0.06, 0.0, 0.06):
                    z = z0 + dz
                    if not 0.10 <= z <= 0.40:
                        continue
                    for db in (-15.0, 0.0, 15.0):
                        b = b0 + db
                        if not -15.0 <= b <= 45.0:
                            continue
                        for dth in (-15.0, 0.0, 15.0):
                            th = th0 + dth
                            if abs(th) > 30.0:
                                continue
                            out.append((o.cp(inst, r, l0 + dl, z), frame(b, th, 0.0), (l0 + dl, z, b, th, 0.0)))
            return out
        return f

    def mouth(tags):
        return [(o.cp(inst, R_MOUTH, 0.0, Z_MOUTH), hand_frame(n, u), (0.0, Z_MOUTH, 0.0, 0.0, 0.0))]
    stages = [("lift", lift, 0.04, 15), ("side_back", side_back, SPEED_CORR, 15),
              ("behind", lane(min(0.60, r_o - 0.03), "behind"), SPEED_CORR, 15),
              ("mid", lane(0.50, "mid"), SPEED_CORR, 10), ("in", lane(0.40, "in"), SPEED_CORR, 10),
              ("mouth", mouth, SPEED_CORR, 15)]
    plan = o.beam(q, p, R, stages[start:], 0.03, None, beam=beam, tags0=tags0, dense=True)
    if not plan:
        return (-9.0, [], [], None, [], len(stages))
    return (*plan[0], len(stages))


def run_planned(o, inst, planner, label):
    """Execute a planner's waypoints one at a time, re-planning from the actual state before each.
    planner(q, p, R, start, tags0) -> plan tuple. Returns (planned clearance, executed waypoints) or
    (None, executed) when a move had to stop."""
    env = o.env
    done, tags_done, w_plan = [], [], None
    while True:
        p_now, q_tcp = C.tcp(env)
        t0 = time.time()
        w, wps, tags, _, ws, n_st = planner(o.q(), p_now, C.quat_to_mat(q_tcp), len(done), tags_done)
        if not wps:
            log(f"  {inst}: no {label} plan")
            return None, done
        if w_plan is None:
            w_plan = w
            log(f"  {inst}: {label} plan clearance {w * 1000:.1f} mm ({time.time() - t0:.0f} s)")
        c = o.go(*wps[0][:4], ang_speed=wps[0][4])
        if c is None:
            return None, done
        done.append(wps[0])
        tags_done.append(tags[0])
        tag = " ".join(x if isinstance(x, str) else f"{float(x):.3g}" for x in tags[0])
        log(f"    {label} wp {len(done) - 1} [{tag}]: "
            f"predicted {ws[0] * 1000:.1f} mm, actual {c * 1000:.1f} mm; rest of the plan {w * 1000:.1f} mm")
        if len(done) == n_st:
            return w_plan, done


def predict_mouth(o, inst, tau, flip=False):
    """Replica of the moves before the corridor (start -> over the instrument -> grasp height -> up ->
    [turn back a flipped grasp] -> mouth, 1 s settle): the joint state and TCP pose the corridor plan
    will start from."""
    phi, u, n = o.corridor(inst)
    bp, bq = inst_pose(o, inst)
    Rp = pick_frame(o, inst, tau, flip)
    q = (o.q()[None] if getattr(o, "env", None) is not None else o.q0[None]).copy()
    p, R = o.rep.tcp(q)
    seq = [(np.r_[bp[:2], Z_SAFE], Rp, SPEED_FREE, 15), (np.r_[bp[:2], bp[2] + 0.003], Rp, 0.04, 30),
           (np.r_[bp[:2], Z_SAFE], Rp, SPEED_FREE, 10)]
    if flip:
        seq += [(np.r_[bp[:2], Z_SAFE], Rf, SPEED_FREE, 25) for Rf in flip_back_frames(o, inst, tau)]
    for pos, Rt, sp, st in seq + [(o.cp(inst, R_MOUTH, 0.0, Z_MOUTH), hand_frame(n, u), SPEED_FREE, 50)]:
        q, _ = o.rep.move(q, p, mat_to_quat_b(R), pos[None], mat_to_quat_b(Rt[None]), sp, settle=st, record=1000)
        p, R = pos[None], Rt[None]
    return q[0], o.rep.tcp(q)[0][0], o.rep.tcp(q)[1][0]


def pick_frame(o, inst, tau, flip=False):
    bp, bq = inst_pose(o, inst)
    R = hand_frame(unit(C.yaw_of(bq)), np.asarray(bp[:2]) - o.B, math.radians(tau))
    return C.rz(math.pi) @ R if flip else R


def flip_back_frames(o, inst, tau):
    """After a flipped grasp, retracted over the pack: take the lean out (hand straight down, the
    instrument hanging tilted in the fingers), then turn back by 180 deg about the vertical in two
    quarter turns, ending in the normal (unflipped) frame without lean."""
    bp, bq = inst_pose(o, inst)
    H0 = hand_frame(unit(C.yaw_of(bq)), np.asarray(bp[:2]) - o.B, 0.0)
    return [C.rz(math.pi) @ H0, C.rz(math.pi / 2) @ H0, H0]


def inst_pose(o, inst):
    if getattr(o, "env", None) is not None:
        return C.pose(o.env, inst)
    return np.asarray(o.ep.body(inst).pos, float), np.asarray(o.ep.body(inst).quat, float)


def pick_clearance(o, inst, tau, flip=False):
    """Replica, all surface points: the smallest clearance on the way from the arm's present state
    over the instrument and down to it with the grasp frame (a lean swings the wrist sideways over
    the pack, toward the arc for one sign). -1 if the grasp pose is not reached."""
    bp, _ = inst_pose(o, inst)
    R1 = pick_frame(o, inst, tau, flip)
    q = (o.q()[None] if getattr(o, "env", None) is not None else o.q0[None]).copy()
    p, R = o.rep.tcp(q)
    worst, reached = 9.0, True
    seq = [(np.r_[bp[:2], Z_SAFE], R1, SPEED_FREE, 15), (np.r_[bp[:2], bp[2] + 0.003], R1, 0.04, 30),
           (np.r_[bp[:2], Z_SAFE], R1, SPEED_FREE, 10)]
    if flip:
        seq += [(np.r_[bp[:2], Z_SAFE], Rf, SPEED_FREE, 25) for Rf in flip_back_frames(o, inst, tau)]
    for k, (pos, R2, sp, st) in enumerate(seq):
        q, tr = o.rep.move(q, p, mat_to_quat_b(R), pos[None], mat_to_quat_b(R2[None]), sp, settle=st, record=3)
        p, R = pos[None], R2[None]
        worst = min(worst, min(float(o.cols.clearance(o.rep_points(x, 0.03, dense=True))[0]) for x in tr))
        if k == 1:
            reached = np.linalg.norm(o.rep.tcp(q)[0][0] - pos) <= 0.004
    return worst if reached else -1.0


def lean_candidates(o, inst, n=2):
    """The best leans at the outline (best first) whose grasp keeps 10 mm from every column on the way
    down; the first ``n``. (The flipped grasp, ``flip=True`` elsewhere, reached the corridor mouth in a
    twisted posture in the simulator and is not used; on hard the pack stands far enough from the arc
    that every lean up to 50 deg has a clear grasp.)"""
    out = []
    for t in choose_tau(o, inst, ranked=True)[:4]:
        if pick_clearance(o, inst, t) >= 0.010:
            out.append((t, False))
        if len(out) == n:
            break
    return out or [(choose_tau(o, inst), False)]


def choose_tau_wide(o, inst, n_tau=2):
    """Hard: of the best leans at the outline whose grasp keeps 10 mm from every column (the flipped
    grasp if none does), the one whose whole corridor plan (wide search, from the predicted mouth
    posture) keeps the most clearance. -> (tau, flip)."""
    cands = lean_candidates(o, inst, n_tau)
    best = None
    for tau, flip in cands:
        w = plan_wide(o, inst, *predict_mouth(o, inst, tau, flip), tau)[0]
        log(f"  {inst}: lean {tau:+.0f}{' (flipped grasp)' if flip else ''}: whole plan {w * 1000:.1f} mm")
        if best is None or w > best[0]:
            best = (w, tau, flip)
    return best[1], best[2]


def carry_one(o, inst):
    env = o.env
    tau, flip = choose_tau_wide(o, inst) if o.tier == "hard" else (choose_tau(o, inst), False)
    if not pick(o, inst, tau, flip):
        return False
    phi, u, n = o.corridor(inst)
    R_in = hand_frame(n, u)
    # swing to the corridor mouth and settle
    if o.go(o.cp(inst, R_MOUTH, 0.0, Z_MOUTH), R_in, SPEED_FREE, settle=1.0) is None:
        return False
    tgt = o.ep.params["targets"][inst]
    done, tags_done = [], []
    w_plan = None
    while True:
        p_now, q_tcp = C.tcp(env)
        t0 = time.time()
        if o.tier == "hard":
            w, wps, tags, _, ws, n_st = plan_wide(o, inst, o.q(), p_now, C.quat_to_mat(q_tcp), tau, start=len(done),
                                                  tags0=tags_done)
        else:
            ths = LANE_THS if w_plan is None else (lane_th,)
            plans = [(plan_corridor(o, inst, o.q(), p_now, C.quat_to_mat(q_tcp), tau, start=len(done),
                                    tags0=tags_done, lane_th=th), th) for th in ths]
            (w, wps, tags, _, ws, n_st), lane_th = max(plans, key=lambda pl: pl[0][0])
        if not wps:
            log(f"  {inst}: no plan")
            back(o, done)
            return False
        if w_plan is None:
            w_plan = w
            log(f"  {inst}: plan clearance {w * 1000:.1f} mm via {tags} ({time.time() - t0:.0f} s)")
        c = o.go(*wps[0][:4], ang_speed=wps[0][4])
        if c is None:
            back(o, done)
            return False
        done.append(wps[0])
        tags_done.append(tags[0])
        log(f"    wp {len(done) - 1} {np.round(tags[0], 3).tolist()}: predicted {ws[0] * 1000:.1f} mm, "
            f"actual {c * 1000:.1f} mm; rest of the plan {w * 1000:.1f} mm")
        if len(done) == n_st:
            break
    w = w_plan
    # release, lift, leave the same way
    env.grip(0.03, settle_s=0.5)
    o.held = None
    p_rel, _ = C.tcp(env)
    R_last = done[-1][1]
    if o.tier != "hard":
        o.go(np.r_[p_rel[:2], 0.08], R_last, 0.05, 0.1)
    ip, iq = C.pose(env, inst)
    err = np.linalg.norm(ip[:2] - np.asarray(tgt["xy"]))
    log(f"  {inst}: released, centre error {err * 1000:.1f} mm, z {ip[2]:.4f}")
    o.report.append({"inst": inst, "err_mm": err * 1000, "plan_mm": w * 1000})
    if o.tier == "hard":
        p_rel, q_rel = C.tcp(env)
        w_back, _ = run_planned(o, inst, lambda q, p, R, st, t0: plan_retreat(o, inst, q, p, R, tags_done, done,
                                                                              start=st, tags0=t0), "retreat")
        return w_back is not None
    rev = [(wp[0], wp[1], SPEED_RET, 0.1, ANG_CORR) for wp in done[:-2][::-1]]
    rev.append((o.cp(inst, R_MOUTH, 0.0, Z_MOUTH), R_in, SPEED_RET, 0.3, ANG_CORR))
    if o.path(rev) is None:
        return False
    return True


def back(o, done):
    """Back out along the executed waypoints to the corridor mouth (target interpolated in reverse)."""
    for wp in done[::-1]:
        o.go(wp[0], wp[1], wp[2], 0.2, ang_speed=ANG_CORR, abort=-1.0)


def _target_R(self):
    return C.quat_to_mat(self.target()[1])


Oracle.target_R = _target_R


def solve_direct(env):
    """The obvious plan: grasp each instrument top-down, lift it 0.10 m, carry it in a straight line to
    above its outline while turning it to the outline's axis, lower, release, back to the start.
    The hand points down throughout; nothing is checked against the columns."""
    o = Oracle(env)
    _setup_local(o)
    ep = env.ep
    p0, R0 = o.rep.tcp(o.q0[None])
    for inst in sorted(ep.params["instruments"], key=lambda n: -C.pose(env, n)[0][1]):
        p, q = C.pose(env, inst)
        R = hand_frame(unit(C.yaw_of(q)), p[:2] - o.B)
        o.path([(np.r_[p[:2], 0.10], R, SPEED_FREE, 0.3), (np.r_[p[:2], p[2] + 0.003], R, 0.04, 0.3)], watch=False)
        env.grip(0.0, settle_s=0.6)
        o.go(np.r_[p[:2], 0.10], R, 0.08, 0.2, watch=False)
        tgt = ep.params["targets"][inst]
        R1 = hand_frame(unit(math.radians(tgt["yaw_deg"])), np.asarray(tgt["xy"]) - o.B)
        o.path([(np.r_[tgt["xy"], 0.10], R1, SPEED_FREE, 0.3),
                (np.r_[tgt["xy"], o.top + o.sec / 2 + 0.005], R1, 0.04, 0.3)], watch=False)
        env.grip(0.03, settle_s=0.4)
        o.path([(np.r_[tgt["xy"], 0.10], R1, 0.08, 0.0), (p0[0], R0[0], SPEED_FREE, 0.5)], watch=False)
        log(f"{inst}: carried directly, t={env.time:.1f}s")
