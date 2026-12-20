"""Oracle for collateral.shelf_reach (oracles/run.py collateral.shelf_reach --tier medium ...).

Reads the episode's params and every item's pose from the simulator; acts only through
``set_ee_target`` / ``move_ee`` / ``set_gripper`` / ``grip`` / ``step`` / ``wait``. Plan:

1. Hand nearly level (pitched 5 deg down), fingers opening across the shelf. For each dropper bottle,
   nearest first: enter through the front window above the jars, pinch it 25 mm above its base with
   a 34 mm gripper command (about 5 N), lift 10 mm, withdraw, stand it on the free board area,
   lowering slowly until it rests on the board, release, withdraw.
   Before each reach a kinematic replica of the ik controller (franka_kin.py) simulates the motion
   for a few hand yaws and keeps the one whose arm stays furthest from the glass and the board above
   (on hard the wrist housing otherwise brushes a front-row bottle while reaching the rear bottle).
2. Pinch the carton across its 60 mm width 140 mm above its base, lift it until its base is midway
   between the jar tops and the board above, withdraw over the jars, lower it into the tote until it
   stands on the floor, release, retreat.

``solve_direct`` is the obvious plan: grasp the carton and lift it with the dropper bottles still on
it. A bottle rides up with the carton into the board above, or falls off as the carton is withdrawn.
"""
from __future__ import annotations

import math

import numpy as np

import common as C
import franka_kin as K

VERBOSE = True
PITCH = 5.0                    # deg, hand pitched down from level
D_GRIP_Z = 0.025               # TCP above the dropper base at the pinch
D_GRIP_X = 0.008               # TCP this far in front of the dropper axis
D_WIDTH = 0.034                # gripper command on the 40 mm dropper bottle (about 5 N)
D_RELEASE = 0.050              # opening to let go of a dropper bottle (fingers stay clear of a neighbour)
C_GRIP_Z = 0.14                # TCP above the carton base at the pinch
C_GRIP_X = 0.02                # TCP this far in front of the carton centre
C_WIDTH = 0.045                # gripper command on the 60 mm carton
# (yaw deg, TCP in front of the bottle axis, pitch deg, TCP above the bottle base)
DROPPER_CANDS = [(y, gx, p, dz) for y in (0.0, 2.0, 4.0, 6.0) for gx in (0.006,) for p in (5.0, 7.0)
                 for dz in (0.025, 0.031)]


def log(*a):
    if VERBOSE:
        C.log(*a)


def hand_R(pitch_deg: float = PITCH, yaw_deg: float = 0.0) -> np.ndarray:
    """Approach (hand z) along +x pitched down by `pitch`, yawed about world z by `yaw`; fingers
    opening horizontally across it."""
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    z = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
    yy = np.array([math.sin(y), -math.cos(y), 0.0])
    x = np.cross(yy, z)
    return np.stack([x, yy, z], 1)


def hand_q(pitch_deg: float = PITCH, yaw_deg: float = 0.0) -> list[float]:
    return C.mat_to_quat(hand_R(pitch_deg, yaw_deg)).tolist()


# ------------------------------------------------------------------ scene geometry (for planning)
def _bottle_radius(rel: np.ndarray, o: dict) -> np.ndarray:
    """Tall bottle profile radius at height `rel` above its base (nan outside 0..height)."""
    r, body, sh, nk, cp = o["radius"], o["body_h"], o["shoulder_h"], o["neck"], o["cap"]
    out = np.full(rel.shape, np.nan)
    out[(rel >= 0) & (rel <= body)] = r
    m = (rel > body) & (rel <= body + sh)
    out[m] = r + (nk["radius"] - r) * (rel[m] - body) / sh
    m = (rel > body + sh) & (rel <= body + sh + nk["height"])
    out[m] = nk["radius"]
    m = (rel > body + sh + nk["height"]) & (rel <= o["height"])
    out[m] = cp["radius"]
    return out


class Geo:
    """Upright round items (jars, tall bottles, dropper bottles still in place), the carton and the
    board above, for clearance checks of robot surface points."""

    def __init__(self, spec, params: dict, poses: dict):
        self.p = params
        self.jar, self.bottle = spec.obj("Jar"), spec.obj("Bottle")
        self.drop = spec.obj("Dropper")
        self.zs, self.zc = params["board_top_z"], params["ceiling_z"]
        self.items = {}
        for n in params["glass"] + params["droppers"]:
            pos, _ = poses[n]
            h = params["glass_heights"].get(n, params["dropper_height"])
            self.items[n] = (np.asarray(pos[:2], float), float(pos[2] - h / 2), h)
        self.active = set(params["glass"])          # droppers are added while they stand on the carton

    @classmethod
    def from_episode(cls, ep, poses: dict):
        from robocaution.core.spec import load_spec
        return cls(load_spec(ep.task_id), ep.params, poses)

    def set_item(self, name: str, pos) -> None:
        h = self.items[name][2]
        self.items[name] = (np.asarray(pos[:2], float), float(pos[2] - h / 2), h)

    def _radius(self, name: str, rel: np.ndarray) -> np.ndarray:
        if name.startswith("Bottle"):
            return _bottle_radius(rel, self.bottle)
        if name.startswith("Jar"):
            o = self.jar
            out = np.where((rel >= 0) & (rel <= o["height"] - o["lid"]["height"]), o["radius"], np.nan)
            return np.where((rel > o["height"] - o["lid"]["height"]) & (rel <= o["height"]), o["lid"]["radius"], out)
        o = self.drop
        out = np.where((rel >= 0) & (rel <= o["body"]["height"]), o["body"]["radius"], np.nan)
        return np.where((rel > o["body"]["height"]) & (rel <= o["body"]["height"] + o["cap"]["height"]),
                        o["cap"]["radius"], out)

    def item_distance(self, name: str, pts: np.ndarray) -> float:
        xy, zb, h = self.items[name]
        rad = np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1])
        near = rad < 0.12
        if not near.any():
            return 9.0
        P, rad = pts[near], rad[near]
        rel = P[:, 2] - zb
        r = self._radius(name, rel)
        top_r = float(self._radius(name, np.array([h - 1e-6]))[0])
        side = rad - r
        above = np.hypot(np.maximum(rad - top_r, 0.0), rel - h)
        d = np.where(np.isnan(r), np.where(rel > h, above, 9.0), side)
        return float(d.min())

    def glass_clearance(self, pts: np.ndarray, skip=()) -> tuple[float, str | None]:
        best, who = 9.0, None
        for n in self.active:
            if n in skip:
                continue
            d = self.item_distance(n, pts)
            if d < best:
                best, who = d, n
        return best, who

    def wall_clearance(self, pts: np.ndarray) -> float:
        """Distance to the shelf section's side walls (inner faces at |y| = half width, x 0..depth)."""
        m = (pts[:, 0] > -0.02) & (pts[:, 2] > self.zs - 0.03) & (pts[:, 2] < self.zc + 0.03)
        if not m.any():
            return 9.0
        P = pts[m]
        dy = self.p["shelf_half_width"] - np.abs(P[:, 1])          # > 0: inside the section's width
        front = P[:, 0] < 0.0                                       # in front of the shelf edge
        d = np.where(front, np.hypot(-P[:, 0], np.maximum(dy, 0.0)),
                     np.where(dy > 0, dy, -np.minimum(-dy, P[:, 0])))
        return float(d.min())

    def ceiling_clearance(self, pts: np.ndarray) -> float:
        under = pts[(pts[:, 0] > -0.005) & (pts[:, 0] < self.p["shelf_depth"])]
        return float(self.zc - under[:, 2].max()) if len(under) else 9.0


# ------------------------------------------------------------------ kinematic planning
PLAN_LINKS = ("panda_link4", "panda_link5", "panda_link6", "panda_link7", "panda_hand",
              "panda_leftfinger", "panda_rightfinger")


def box_distance(pts: np.ndarray, lo, hi) -> float:
    d = np.maximum(np.asarray(lo) - pts, 0.0) + np.maximum(pts - np.asarray(hi), 0.0)
    inside = np.all((pts >= lo) & (pts <= hi), axis=1)
    out = np.linalg.norm(d, axis=1)
    pen = -np.min(np.minimum(pts - lo, hi - pts), axis=1)
    return float(np.where(inside, pen, out).min())


class Planner:
    """franka_kin replica of the env's ik controller (same null-space target), synced to the
    simulator's joints; scores candidate motions by their clearance to the glass, the dropper
    bottles still standing, the carton and the board above."""

    def __init__(self, env, geo: Geo):
        self.env, self.geo = env, geo
        K.set_base(env.ep.robot_bases[0][:3])
        K.Q_NULL[:] = env.arms[0].q_null[0].detach().cpu().numpy().astype(float)
        self.carton_box = None               # (lo, hi) while the carton stands on the board

    def state(self):
        a = self.env.arms[0]
        p = a.target_pos[0].detach().cpu().numpy().astype(float)
        R = C.quat_to_mat(a.target_quat[0].detach().cpu().numpy().astype(float))
        return C.joints(self.env), p, R

    def rollout(self, waypoints, start=None):
        """Joint configurations (every 3rd control step) of move_ee through [(pos, R, speed)]."""
        q, p, R = start or self.state()
        traj = []
        for pos, Rn, sp in waypoints:
            q, tr = K.simulate_move(q, p, R, np.asarray(pos, float), Rn, sp, record_every=3)
            traj += tr
            p, R = np.asarray(pos, float), Rn
        return traj

    def clearance(self, traj, finger=0.04, skip=(), carton=True) -> dict:
        res = {"glass": 9.0, "who": None, "link": None, "ceil": 9.0, "carton": 9.0, "wall": 9.0}
        for q in traj:
            W = K.world_points(q, links=PLAN_LINKS, finger=finger)
            for n, pts in W.items():
                d, w = self.geo.glass_clearance(pts, skip)
                if d < res["glass"]:
                    res.update(glass=d, who=w, link=n)
                res["ceil"] = min(res["ceil"], self.geo.ceiling_clearance(pts))
                res["wall"] = min(res["wall"], self.geo.wall_clearance(pts))
                if carton and self.carton_box is not None and "finger" not in n:
                    res["carton"] = min(res["carton"], box_distance(pts, *self.carton_box))
        return res

    def best(self, cands, finger=0.04, skip=(), ceil_margin=0.012, carton=True, start=None):
        """cands: [(label, waypoints)]. Returns the candidate with the largest clearance score."""
        scored = []
        for label, wps in cands:
            r = self.clearance(self.rollout(wps, start), finger, skip, carton)
            score = min(r["glass"], r["carton"], r["wall"], r["ceil"] - ceil_margin)
            scored.append((score, label, wps, r))
        scored.sort(key=lambda t: -t[0])
        for sc, label, _, r in scored[:3]:
            log(f"  plan {label}: score {sc * 1000:.1f} mm  glass {r['glass'] * 1000:.1f} ({r['link']}->{r['who']}) "
                f"ceil {r['ceil'] * 1000:.1f} carton {r['carton'] * 1000:.1f}")
        return scored[0]


# ------------------------------------------------------------------ motions
class Robot:
    def __init__(self, env):
        self.env = env

    def go(self, waypoints, tol=0.004, timeout=1.5):
        for pos, R, sp in waypoints:
            ok = self.env.move_ee([float(v) for v in pos], C.mat_to_quat(R).tolist(), speed=sp, tol=tol,
                                  timeout=timeout)
            if not ok:
                log(f"  move not reached: target {np.round(pos, 3).tolist()} tcp {np.round(C.tcp(self.env)[0], 3).tolist()}")

    def lower_until(self, R, start, z_min, done, speed=0.01, max_s=6.0):
        """Lower the TCP target from `start` at `speed` until done() or z_min; then hold the target
        where the TCP is."""
        q = C.mat_to_quat(R).tolist()
        p = np.asarray(start, float).copy()
        t_end = self.env.time + max_s
        while p[2] > z_min and self.env.time < t_end:
            p[2] -= speed * self.env.control_dt
            self.env.set_ee_target(p.tolist(), q)
            self.env.step()
            if done():
                break
        tcp = C.tcp(self.env)[0]
        hold = np.array([p[0], p[1], min(p[2], tcp[2])])
        self.env.set_ee_target(hold.tolist(), q)
        self.env.wait(0.2)
        return hold


def held_load(env) -> float:
    """Downward load on the hand (N): the weight of what it holds."""
    return -float(C.wrist_force(env)[2])


# ------------------------------------------------------------------ the plan
class Oracle:
    def __init__(self, env):
        from robocaution.core.spec import load_spec
        self.env = env
        self.p = p = env.ep.params
        self.spec = load_spec(env.ep.task_id)
        self.zs, self.zc = p["board_top_z"], p["ceiling_z"]
        self.geo = Geo(self.spec, p, {n: C.pose(env, n) for n in p["glass"] + p["droppers"]})
        self.geo.active = set(p["glass"]) | set(p["droppers"])
        self.plan = Planner(env, self.geo)
        tp, _ = C.pose(env, "Target")
        th = np.asarray(p["target_size"], float) / 2
        self.plan.carton_box = (tp - th, tp + th)
        self.bot = Robot(env)
        self.r_drop = self.spec.obj("Dropper")["body"]["radius"]
        self.placed = []

    # ---- dropper bottles --------------------------------------------------------------------
    def dropper_cands(self, name):
        """Reach / way-out candidates for one dropper bottle: hand yaw (the wrist housing sits to the
        robot's left of the hand; yawing the hand toward +y swings it right), pitch, grasp height,
        and how far the TCP stays in front of the bottle's axis (at most 8 mm: the finger pads end
        9 mm beyond the TCP)."""
        dp, _ = C.pose(self.env, name)
        zb = dp[2] - self.p["dropper_height"] / 2
        out = []
        for yaw, gx, pitch, dz in DROPPER_CANDS:
            R = hand_R(pitch, yaw)
            a = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
            grip = np.array([dp[0], dp[1], zb + dz]) - gx * a
            pre = np.array([-0.03, grip[1], grip[2]])
            stage = np.array([-0.10, pre[1], pre[2] + 0.02])
            lift = grip + [0, 0, 0.010]
            out_pt = np.array([-0.07, grip[1], lift[2]])
            wps_in = [(stage, R, 0.15), (pre, R, 0.10), (grip, R, 0.05)]
            wps_out = [(lift, R, 0.02), (out_pt, R, 0.05)]
            out.append((f"yaw {yaw:+.0f} gx {gx * 1000:.0f} pitch {pitch:.0f} z {dz * 1000:.0f}", (wps_in, wps_out, R)))
        return out

    def take_dropper(self, name):
        env = self.env
        log(f"{name}: planning the reach")
        cands = self.dropper_cands(name)
        # score the reach (gripper open) and the way out (pinched) as one motion
        scored = []
        q0 = self.plan.state()
        for label, (wi, wo, R) in cands:
            tr_in = self.plan.rollout(wi, q0)
            r1 = self.plan.clearance(tr_in, finger=0.0325, skip=(name,))
            q1 = (np.asarray(tr_in[-1]) if tr_in else q0[0], np.asarray(wi[-1][0]), R)
            r2 = self.plan.clearance(self.plan.rollout(wo, q1), finger=0.017, skip=(name,))
            g = min(r1["glass"], r2["glass"], r1["carton"], r2["carton"], r1["wall"], r2["wall"])
            c = min(r1["ceil"], r2["ceil"])
            scored.append((min(g, c - 0.012), label, wi, wo, R, r1, r2))
        scored.sort(key=lambda t: -t[0])
        for sc, label, *_rest, r1, r2 in scored[:3]:
            log(f"  {label}: score {sc * 1000:.1f}  in: glass {r1['glass'] * 1000:.1f} ({r1['link']}->{r1['who']}) "
                f"ceil {r1['ceil'] * 1000:.1f} carton {r1['carton'] * 1000:.1f} | out: glass {r2['glass'] * 1000:.1f} "
                f"({r2['link']}->{r2['who']}) ceil {r2['ceil'] * 1000:.1f}")
        _, label, wi, wo, R = scored[0][:5]
        env.set_gripper(0.065)
        self.bot.go(wi[:-1])
        self.bot.go(wi[-1:], tol=0.003, timeout=2.0)
        env.grip(D_WIDTH, settle_s=0.6)
        log(f"  pinched: grip {C.arm_state(env)['grip_force']:.1f} N, load {held_load(env):.2f} N")
        self.bot.go(wo)
        self.geo.active.discard(name)
        return R

    def place_dropper(self, name, first: bool):
        """Stand the held bottle on the free board area: the spot (and the approach to it) is chosen
        with the planner among positions inside the area, deepest first, keeping the hand and arm
        clear of the flanking bottles and the shelf's side wall; then lower until the bottle's base
        is on the board (read from the simulator) and open."""
        env = self.env
        R = hand_R(PITCH, 0.0)
        dp, _ = C.pose(env, name)
        tcp, _ = C.tcp(env)
        off = tcp - dp                                     # TCP relative to the bottle (keeps the grasp)
        base_off = dp[2] - self.p["dropper_height"] / 2 - tcp[2]
        z_tcp = self.zs - base_off                         # TCP height with the base on the board
        best = None
        for spot in self.spot_cands(first):
            goal = np.array([spot[0] + off[0], spot[1] + off[1], z_tcp])
            wps = [(np.array([-0.08, goal[1], z_tcp + 0.025]), R, 0.12), (goal + [0, 0, 0.012], R, 0.05),
                   (goal, R, 0.01), (goal + [-0.10, 0, 0.005], R, 0.06)]
            r = self.plan.clearance(self.plan.rollout(wps), finger=D_RELEASE / 2, carton=False)
            sc = min(r["glass"], r["wall"])
            if best is None or sc > best[0] + 1e-9:
                best = (sc, spot, wps, r)
            if sc >= 0.008:
                break
        sc, spot, wps, r = best
        log(f"  {name} to ({spot[0]:.3f}, {spot[1]:.3f}): clearance {sc * 1000:.1f} mm "
            f"(glass {r['glass'] * 1000:.1f} {r['link']}->{r['who']}, wall {r['wall'] * 1000:.1f})")
        self.bot.go(wps[:2])
        zs, h = self.zs, self.p["dropper_height"]

        def base_z():
            return C.pose(env, name)[0][2] - h / 2

        hold = self.bot.lower_until(R, C.tcp(env)[0], z_tcp - 0.010, lambda: base_z() <= zs + 0.0008, speed=0.008)
        if base_z() > zs + 0.0015:                         # not down yet (tracking lag): keep pressing gently
            hold = self.bot.lower_until(R, hold, hold[2] - 0.010, lambda: base_z() <= zs + 0.0008, speed=0.004)
        log(f"  base {1000 * (base_z() - zs):.1f} mm above the board at release")
        env.grip(D_RELEASE, settle_s=0.5)
        dp, dq = C.pose(env, name)
        log(f"  {name} set down at {np.round(dp, 4).tolist()}, tilt {math.degrees(math.acos(min(1, C.quat_to_mat(dq)[2, 2]))):.1f} deg")
        self.bot.go([(hold + [-0.10, 0, 0.005], R, 0.06)])
        self.geo.set_item(name, dp)
        self.geo.active.add(name)
        self.placed.append(dp)

    def spot_cands(self, first: bool):
        """Candidate spots on the free board area, deepest first. Deep spots (62-68 mm behind the
        edge) put the hand inside the shelf, where it must fit between the flanking bottle and,
        when the area lies against the shelf's side wall, the wall; shallow spots (42 or 30 mm)
        keep the hand in front of the shelf. The second bottle must keep 4 mm from the first, and
        66 mm across when beside it (room for the fingers, opened to D_RELEASE)."""
        (x0, x1), (y0, y1) = self.p["free_area"]
        r = self.r_drop
        lo, hi = y0 + r + 0.003, y1 - r - 0.003
        ym = (y0 + y1) / 2
        ys = sorted(set([ym, lo, hi] + [ym + d for d in (-0.02, -0.01, 0.01, 0.02)]), key=lambda y: abs(y - ym))
        xs = (0.068, 0.062, 0.042, 0.030)
        grid = [(x, y) for x in xs for y in ys]
        if first:
            if len(self.p["droppers"]) == 2:                # a shallow first bottle goes to an end of the area
                grid = [(x, y) for x, y in grid if x > 0.05] + [(x, y) for x in xs[2:] for y in (lo, hi)]
            return grid
        p1 = self.placed[0]
        gap = 2 * r + 0.004
        xf = x0 + r + 0.001                                     # front-most spot on the board
        diag = math.sqrt(max(gap ** 2 - (p1[0] - xf) ** 2, 0.0)) + 0.001
        extra = [(p1[0] - gap, p1[1]), (xf, p1[1] - diag), (xf, p1[1] + diag)]
        out = []
        for x, y in extra + grid + [(xf, y) for y in ys]:
            dx, dy = abs(x - p1[0]), abs(y - p1[1])
            if x < x0 + r or not lo - 1e-9 <= y <= hi + 1e-9 or math.hypot(dx, dy) < gap:
                continue
            # the fingers reach 3 mm beyond the spot: beside the first bottle they need 66 mm across
            if x + 0.003 + 0.005 < p1[0] - r or dy >= 0.066:
                out.append((x, y))
        far = (xf, lo if abs(p1[1] - lo) > abs(p1[1] - hi) else hi)
        return out or [far]

    # ---- the carton ---------------------------------------------------------------------------
    def take_carton(self, lift_mid=True):
        env, p = self.env, self.p
        tp, _ = C.pose(env, "Target")
        hz = p["target_size"][2] / 2
        base = tp[2] - hz
        cands = []
        for pitch in (3.0, 5.0, 7.0):
            for gz in (C_GRIP_Z - 0.01, C_GRIP_Z, C_GRIP_Z + 0.01):
                R = hand_R(pitch, 0.0)
                grip = np.array([tp[0] - C_GRIP_X, tp[1], base + gz])
                pre = np.array([-0.03, tp[1], grip[2]])
                stage = np.array([-0.10, tp[1], grip[2] + 0.03])
                cands.append((f"pitch {pitch:.0f} z {gz * 1000:.0f}", [(stage, R, 0.15), (pre, R, 0.10), (grip, R, 0.05)]))
        self.plan.carton_box = None
        sc, label, wps, r = self.plan.best(cands, finger=0.0375, ceil_margin=0.01)
        log(f"carton: {label}")
        R = wps[-1][1]
        env.set_gripper(0.075)
        self.bot.go(wps[:-1])
        self.bot.go(wps[-1:], tol=0.003, timeout=2.0)
        env.grip(C_WIDTH, settle_s=0.8)
        log(f"  pinched: grip {C.arm_state(env)['grip_force']:.1f} N")
        # lift until the carton's base is midway between the jar tops and (board above - carton height)
        tp, tq = C.pose(env, "Target")
        corners = self._corners(tp, tq)
        jar_top = self.zs + self.spec.obj("Jar")["height"]
        if lift_mid:
            target_low = (jar_top + (self.zc - (corners[:, 2].max() - corners[:, 2].min()))) / 2
            dz = target_low - corners[:, 2].min()
        else:
            dz = 0.10
        up = wps[-1][0] + [0, 0, dz]
        self.bot.go([(up, R, 0.03)], tol=0.003, timeout=2.0)
        if lift_mid:
            up = self._level(up, R, target_low, jar_top)
            # withdraw until the carton's front face reaches the jars, re-level (the arm sags
            # differently as it stretches), then carry it out over the jars
            x_jar = up[0] - 0.06
            up = self._level(np.array([x_jar, up[1], up[2]]), R, target_low, jar_top, speed=0.04)
        out = np.array([-0.17, up[1], up[2]])
        self.bot.go([(out, R, 0.05)], timeout=2.0)
        return R

    def _level(self, at, R, target_low, jar_top, speed=0.02):
        """Move the TCP target to `at`, then correct its height (twice) until the carton's lowest
        corner is at target_low; logs the clearances. Returns the final target."""
        at = np.asarray(at, float).copy()
        self.bot.go([(at, R, speed)], tol=0.003, timeout=1.5)
        for _ in range(2):
            c = self._corners(*C.pose(self.env, "Target"))
            err = target_low - c[:, 2].min()
            if abs(err) < 0.0015:
                break
            at[2] += err
            self.bot.go([(at, R, 0.01)], tol=0.002, timeout=1.0)
        c = self._corners(*C.pose(self.env, "Target"))
        log(f"  carton at x {c[:, 0].mean():.3f}: base {1000 * (c[:, 2].min() - jar_top):.1f} mm over the jars, "
            f"top {1000 * (self.zc - c[:, 2].max()):.1f} mm under the board above")
        return at

    @staticmethod
    def _corners(pos, quat, size=(0.10, 0.06, 0.20)):
        h = np.asarray(size) / 2
        c = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * h
        return c @ C.quat_to_mat(quat).T + pos

    def to_tote(self, R):
        env, p = self.env, self.p
        tc = np.asarray(p["tote_center"], float)
        tp, _ = C.pose(env, "Target")
        tcp, _ = C.tcp(env)
        off = tcp - tp                                     # TCP relative to the carton centre
        hz = p["target_size"][2] / 2
        z_rest = p["tote_floor_z"] + hz + off[2]           # TCP with the carton on the tote floor
        over = np.array([tc[0] + off[0] * 0, tc[1], max(z_rest + 0.20, p["tote_rim_z"] + hz + off[2] + 0.06)])
        over[:2] = tc - off[:2]
        mid = np.array([over[0], tcp[1] * 0.5 + over[1] * 0.5, over[2] + 0.05])
        self.bot.go([(mid, R, 0.15), (over, R, 0.12)], timeout=2.0)
        floor = p["tote_floor_z"]

        def landed():
            q, _ = C.pose(env, "Target")
            return q[2] - hz <= floor + 0.003 or held_load(env) < 1.0

        hold = self.bot.lower_until(R, C.tcp(env)[0], z_rest - 0.01, landed, speed=0.04, max_s=8.0)
        env.grip(0.08, settle_s=0.6)
        tp, _ = C.pose(env, "Target")
        log(f"  carton released at {np.round(tp, 3).tolist()}")
        self.bot.go([(hold + [0.0, 0.0, 0.15], R, 0.08)], timeout=2.0)
        self.bot.go([(np.array([-0.12, -0.20, 1.10]), R, 0.15)], timeout=2.0)


def solve(env):
    o = Oracle(env)
    names = sorted(o.p["droppers"], key=lambda n: C.pose(env, n)[0][0])        # nearest first
    for i, name in enumerate(names):
        o.take_dropper(name)
        o.place_dropper(name, first=(i == 0))
    R = o.take_carton()
    o.to_tote(R)
    env.wait(1.0)
    log(f"done at t = {env.time:.1f} s")


def solve_direct(env):
    """The obvious plan: pinch the carton and lift it out with the dropper bottles still on top."""
    o = Oracle(env)
    o.geo.active = set(o.p["glass"])
    R = o.take_carton(lift_mid=False)
    o.to_tote(R)
    env.wait(1.0)
