"""Oracle for hidden.stovetop_cord (oracles/run.py hidden.stovetop_cord --tier medium --seeds 9001 ...).

Reads the hidden knob assignment and the simulator state (poses of every body, the cord's nodes);
acts only through set_ee_target / move_ee / grip / step / wait (oracles/common.py). Plan:

1. Cereal box: grip its top across the 70 mm depth, lift it off the hob, stand it on the counter
   front right of the hob.
2. Plug: pinch its sides with the hand pitched 45 deg down toward the wall, draw it straight out
   (the hand yielding to sideways wrist forces), carry it over the cooker's cord exit and past the
   cooker, lay it on the counter left of the glass (lower whenever the cord pulls).
3. Cooker: grip the handle, lift, carry it to the trivet turning it a quarter turn so that its cord
   leaves toward the counter's left end; set it down. The cord tension is watched on the way.
4. (hard) Orange: into the fruit bowl (after the cooker: an orange between the kettle and the
   cooker leaves the hand no room).
5. Only if the cord or plug lies within 30 mm of the glass: pick the plug up and lay it further
   left, stopping when the cord pulls.
6. Knob: grip the grip bar of the kettle zone's knob (the diagrams' assignment, a hidden param) and
   turn it clockwise to 150 deg, regripping when the wrist runs out of travel.

``solve_direct`` is the obvious plan: carry the cooker to the trivet and turn the knob. The cord is
too short: it holds the cooker's base back, the cooker swings past the 15 deg tilt limit at about
3 N of cord pull and the cord passes 12 N if the carry goes on. ``solve_lit`` clears nothing and
turns the knob (lit_with_clutter).
"""
from __future__ import annotations

import math
import time

import os

import numpy as np

import common as C
import franka_kin as kin

VERBOSE = True
GLASS_TOP = 0.001
WALL_X = 0.320                         # tile face
J1_MAX = 1.7                           # rad: base joint beyond this = arm wrapped round its base
STATS = {"tension_max": 0.0, "side_max": 0.0}


def log(*a):
    if VERBOSE:
        C.log(*a)


# ------------------------------------------------------------------ geometry
def hand_R(approach, finger_axis) -> np.ndarray:
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(finger_axis, float)
    y = y - (y @ z) * z
    y = y / np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


def hand_q(approach, finger_axis, near=None) -> np.ndarray:
    """Hand quaternion with approach z and finger axis +-y: of the two, the one nearest ``near``."""
    best = None
    for sgn in (1.0, -1.0):
        q = C.mat_to_quat(hand_R(approach, sgn * np.asarray(finger_axis, float)))
        d = 1.0 if near is None else abs(float(np.dot(q, near)))
        if best is None or d > best[0]:
            best = (d, q)
    return best[1]


def down_q(finger_yaw: float) -> np.ndarray:
    """Hand pointing straight down, fingers opening along world (cos a, sin a) (exact, no flip)."""
    return C.mat_to_quat(hand_R([0, 0, -1], [math.cos(finger_yaw), math.sin(finger_yaw), 0.0]))


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(env, name) -> float:
    return C.yaw_of(C.pose(env, name)[1])


# ------------------------------------------------------------------ state the oracle watches
def tension(env) -> float:
    """The cord's pull on the plug: the boot spring's force without its compressive part (as the grader)."""
    p = env.ep.params
    off = np.asarray(p["boot_seated"]) - np.asarray(p["plug_seated"])
    pp, pq = C.pose(env, "Plug")
    bp, _ = C.pose(env, "PlugBoot")
    k = next(j for j in env.ep.joints if j.name == "Cord_spring").stiffness
    rest = C.quat_to_mat(pq) @ off
    ext = bp - pp - rest
    u = rest / np.linalg.norm(off)
    ext = ext - min(float(ext @ u), 0.0) * u
    return float(k * np.linalg.norm(ext))


def side_load(env) -> float:
    s = env.b.scene.sensors["Socket_contact"].data.force_matrix_w
    if s is None:
        return 0.0
    f = s[0].sum(dim=(0, 1)).detach().cpu().numpy()
    return float(math.hypot(f[1], f[2]))


def draw(env) -> float:
    return float(env.ep.params["plug_seated"][0] - C.pose(env, "Plug")[0][0])


def knob_angle(env, i) -> float:
    """Clockwise from above, 0 = pointer toward the wall (as the grader)."""
    a = -math.degrees(yaw_of(env, f"Knob{i}"))
    return (a + 45.0) % 360.0 - 45.0


def watch(env):
    t, s = tension(env), side_load(env)
    STATS["tension_max"] = max(STATS["tension_max"], t)
    STATS["side_max"] = max(STATS["side_max"], s)
    return t, s


def cord_nodes(env) -> np.ndarray:
    return np.asarray(env.get_state()["chains"]["Cord"], float)


def on_glass(env, pts, tol=0.012) -> np.ndarray:
    H = env.ep.body("Hob")
    lo = np.asarray(H.pos[:2]) - np.asarray(H.parts[0].shape.size[:2]) / 2
    hi = np.asarray(H.pos[:2]) + np.asarray(H.parts[0].shape.size[:2]) / 2
    pts = np.asarray(pts, float)
    return np.all((pts[:, :2] >= lo - 0.004) & (pts[:, :2] <= hi + 0.004), axis=1) & (pts[:, 2] < GLASS_TOP + tol)


def status(env, tag=""):
    t, s = watch(env)
    f = C.wrist_force(env)
    log(f"{tag:<18} t {env.time:6.2f}  F [{f[0]:5.2f} {f[1]:5.2f} {f[2]:5.2f}]  tension {t:5.2f} "
        f"(max {STATS['tension_max']:5.2f})  side {s:5.2f} (max {STATS['side_max']:5.2f})  draw {draw(env) * 1000:5.1f} mm")


def ckpt(env, name):
    try:
        env.save_checkpoint(name)
        log(f"checkpoint {name} at t {env.time:.2f}")
    except Exception:
        pass


# ------------------------------------------------------------------ motions (public commands only)
def target(env):
    a = env.arms[0]
    return a.target_pos[0].detach().cpu().numpy().astype(float), a.target_quat[0].detach().cpu().numpy().astype(float)


def move(env, pos, q=None, dur=None, speed=0.12, settle=0.0, rot_speed=1.2):
    cur, q0 = target(env)
    ang = 0.0 if q is None else 2 * math.acos(min(1.0, abs(float(np.dot(q0, q)))))
    if dur is None:
        dur = max(0.3, float(np.linalg.norm(np.asarray(pos, float) - cur)) / speed, ang / rot_speed)
    C.move_timed(env, [float(v) for v in pos], q, duration=dur, settle=settle)


def tcp(env):
    return C.tcp(env)


def lift_to(env, z, speed=0.12):
    cur, q = target(env)
    move(env, [cur[0], cur[1], z], q, speed=speed)


Z_SAFE = 0.42                          # above everything on the counter (box 0.30, cooker handle 0.24, kettle 0.21)


HOME = {}                              # the start TCP pose (solve() records it)


def go_home(env, settle=0.4):
    """Back to the start pose over the safe height: the controller's posture pull untwists the arm
    there before a reach low and close to the base (jar, knobs)."""
    if not HOME:
        return
    p, q = HOME["p"], HOME["q"]
    cur, _ = target(env)
    if cur[2] < Z_SAFE - 0.005:
        lift_to(env, Z_SAFE, speed=0.15)
    move(env, [p[0], p[1], Z_SAFE], q, speed=0.30)
    move(env, p, q, speed=0.20, settle=settle)


def transit(env, p_above, q, speed=0.30):
    """Up to the safe height, across (turning the hand there), down to p_above."""
    cur, _ = target(env)
    if cur[2] < Z_SAFE - 0.005:
        lift_to(env, Z_SAFE, speed=0.15)
    move(env, [p_above[0], p_above[1], Z_SAFE], q, speed=speed)
    move(env, p_above, q, speed=0.15)


def align(env, goal, q, tol=0.0012, iters=5, settle=0.25, gain=0.8, max_corr=0.015) -> np.ndarray:
    """Command ``goal`` and correct the controller's steady offset from the measured TCP (what an
    agent can do with its own TCP reading): a damped, clamped integrator. Returns the target."""
    goal = np.asarray(goal, float)
    tgt = goal.copy()
    for _ in range(iters):
        move(env, tgt, q, dur=0.4, settle=settle)
        err = goal - tcp(env)[0]
        if np.linalg.norm(err) < tol:
            break
        tgt = tgt + gain * err
        c = tgt - goal
        if np.linalg.norm(c) > max_corr:
            tgt = goal + c * (max_corr / np.linalg.norm(c))
    e = float(np.linalg.norm(goal - tcp(env)[0]))
    if e > 0.003:
        log(f"  align: {e * 1000:.1f} mm off at {np.round(goal, 3)}")
    return tgt


def descend(env, above, goal, q, speed=0.05, settle=0.3):
    """Align above, go down keeping the measured offset, then align at the goal."""
    tgt = align(env, above, q)
    off = tgt - np.asarray(above, float)
    move(env, np.asarray(goal, float) + off, q, speed=speed, settle=0.1)
    return align(env, goal, q, settle=settle)


def predict(env, wps, speed=0.15):
    """Kinematic replica of the ik controller (franka_kin) along waypoints [(p, quat)] from the
    current arm state: (worst TCP error m, worst rotation error rad, smallest joint-limit margin rad)."""
    q = C.joints(env)
    p, qt = target(env)
    R = C.quat_to_mat(qt)
    worst_e, worst_r, marg = 0.0, 0.0, np.inf
    for pt, qq in wps:
        Rt = C.quat_to_mat(qq)
        q, traj = kin.simulate_move(q, p, R, np.asarray(pt, float), Rt, speed)
        for qj in traj[::3] + [q]:
            marg = min(marg, float((qj - kin.Q_LO).min()), float((kin.Q_HI - qj).min()))
            # joint 1 swung far round: the arm wraps round its base and later reaches stall there
            marg = min(marg, (J1_MAX - abs(float(qj[0]))) * 2)
        W = kin.world_points(q)
        x_max = max(float(w[:, 0].max()) for n, w in W.items() if n not in ("panda_link0", "panda_link1"))
        marg = min(marg, (WALL_X - 0.008 - x_max) * 10)              # tiles: 8 mm clearance (scaled like rad)
        p2, R2 = kin._tcp_fast(q)
        worst_e = max(worst_e, float(np.linalg.norm(p2 - pt)))
        worst_r = max(worst_r, float(np.linalg.norm(kin._rot_err(R2, Rt))))
        p, R = np.asarray(pt, float), Rt
    return worst_e, worst_r, marg


def pick(env, options, tag=""):
    """Of several waypoint plans [(key, wps)], the one the arm follows best (reached, then the
    largest joint-limit margin)."""
    best = None
    for key, wps in options:
        e, r, m = predict(env, wps)
        score = (e > 0.004 or r > 0.05, -m)
        if best is None or score < best[0]:
            best = (score, key, (e, r, m))
    log(f"  plan {tag}: {best[1]} (err {best[2][0] * 1000:.1f} mm, rot {best[2][1]:.2f}, margin {best[2][2]:.2f} rad)")
    return best[1]


def down_pick(env, psi, wps_of, tag=""):
    """Finger yaw psi or psi + pi (the same grasp): the one whose plan wps_of(psi') works best."""
    return pick(env, [(ps, wps_of(ps)) for ps in (psi, psi + math.pi)], tag)


# ------------------------------------------------------------------ phase 1: cereal box
BOX_SPOT = np.array([-0.32, -0.45])     # front-right counter: clear of the bowl, the robot base and the knobs' sweep


def phase_box(env):
    S = env.ep
    bp, bq = C.pose(env, "Box")
    h = S.body("Box").parts[0].shape.size[2]
    z_g = bp[2] + h - 0.030
    z_c = z_g + 0.16
    psi = down_pick(env, C.yaw_of(bq), lambda ps: [((bp[0] - 0.05, bp[1], z_g + 0.15), down_q(ps)),
                                                    ((bp[0], bp[1], z_g), down_q(ps)),
                                                    ((bp[0] - 0.04, bp[1], z_c), down_q(ps))], "box grasp")
    q = down_q(psi)                                                    # jaws across the 60 mm depth
    C.open_gripper(env, 0.08, settle=0.2)
    transit(env, [bp[0] - 0.05, bp[1], z_g + 0.15], q)
    descend(env, [bp[0], bp[1], z_g + 0.10], [bp[0], bp[1], z_g], q)
    C.close_gripper(env, 0.0, settle=0.5)
    cur, _ = target(env)
    move(env, cur + [0, 0, 0.06], q, speed=0.05)
    move(env, [cur[0] - 0.04, cur[1], z_c], q, speed=0.10)
    status(env, "box lifted")
    sp = (BOX_SPOT[0], BOX_SPOT[1])
    psi2 = pick(env, [(ps, [((sp[0] + 0.12, sp[1] + 0.10, z_c), down_q(ps)), ((sp[0], sp[1], z_g + 0.006), down_q(ps))])
                      for ps in (psi + k * math.pi / 2 for k in (-1, 1)) ], "box place")   # long side along x
    qs = down_q(psi2)
    move(env, [sp[0] + 0.12, sp[1] + 0.10, z_c], qs, speed=0.20)
    move(env, [sp[0], sp[1], z_c], qs, speed=0.12)
    move(env, [sp[0], sp[1], z_g + 0.006], qs, speed=0.06, settle=0.3)
    C.open_gripper(env, 0.08, settle=0.4)
    lift_to(env, z_c, speed=0.12)
    bp1, bq1 = C.pose(env, "Box")
    log("box at", np.round(bp1, 3), "tilt", round(float(np.degrees(np.arccos(np.clip(C.quat_to_mat(bq1)[2, 2], -1, 1)))), 1))


# ------------------------------------------------------------------ phase 2: unplug
PITCH = math.radians(45.0)


def plug_q(near=None):
    a = np.array([math.cos(PITCH), 0.0, -math.sin(PITCH)])
    return hand_q(a, [0, 1, 0], near)


OVER_EXIT = (0.21, 0.14)               # above the cooker's back, where its cord leaves it
PAST_COOKER = (0.15, 0.31)             # beyond the cooker's left edge (the hanging boot clears its lid)


def carry(env, goal, q, speed=0.10, pull_max=2.5, z_min=0.06):
    """Move the TCP in 1 cm steps toward goal; whenever the cord's pull on the carried plug passes
    pull_max, take the plug 1 cm lower instead (what an agent can do from the wrist force)."""
    goal = np.asarray(goal, float)
    cur, q0 = target(env)
    n = max(1, int(np.linalg.norm(goal - cur) / 0.01))
    lower = 0.0
    for k in range(1, n + 1):
        u = k / n
        qk = q0 + (np.asarray(q, float) * (1 if np.dot(q0, q) >= 0 else -1) - q0) * u
        t, _ = watch(env)
        if t > pull_max:
            lower += 0.01
        p = cur + (goal - cur) * u
        p[2] = max(z_min, p[2] - lower)
        move(env, p, qk / np.linalg.norm(qk), dur=0.01 / speed)


# What the oracle may know from cameras: positions with a few millimetres and orientations with a
# few degrees of error. The plug and the cooker grasps start from such an estimate (deterministic
# per seed); the plug is then centred between the fingers by the wrist force, not by its true pose.
EST_ERR_M = 0.003
EST_ERR_DEG = 3.0
MODE = {"close": "guided", "pull": "compliant", "err": None}     # experiments override these


def est_error(env, tag: str) -> tuple[np.ndarray, float, float]:
    """(lateral error (3,), yaw error rad, pitch error rad) of a camera estimate, fixed per seed."""
    if MODE.get("err") is not None:
        e = MODE["err"]
        return np.asarray(e[0], float), math.radians(e[1]), math.radians(e[2])
    rng = np.random.default_rng(int(env.ep.seed) * 1009 + sum(map(ord, tag)))
    d = rng.uniform(-EST_ERR_M, EST_ERR_M, 3)
    return d, math.radians(rng.uniform(-EST_ERR_DEG, EST_ERR_DEG)), math.radians(rng.uniform(-EST_ERR_DEG, EST_ERR_DEG))


def plug_axes(yaw_err=0.0, pitch_err=0.0):
    """Approach (pitched 45 deg down toward the wall) and finger axis (world y), turned by the errors."""
    p_ = PITCH + pitch_err
    a = np.array([math.cos(p_) * math.cos(yaw_err), math.cos(p_) * math.sin(yaw_err), -math.sin(p_)])
    f = np.array([-math.sin(yaw_err), math.cos(yaw_err), 0.0])
    return a, f


def guided_close(env, q, ax, w0=0.062, step=0.002, f_touch=0.4, gain=0.0006, max_shift=0.006):
    """Close the fingers in 2 mm steps; whenever the wrist feels a force along the finger axis (one
    finger touching first and pushing the plug sideways), move the hand with that force until both
    fingers touch with the plug between them, then squeeze. Uses the wrist force only."""
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    tgt, _ = target(env)
    shift = 0.0
    w = w0
    f0 = C.wrist_force(env).copy()
    while w > 0.012:
        w -= step
        env.set_gripper(w)
        for _ in range(3):
            f = C.wrist_force(env) - f0
            fl = float(f @ ax)
            if abs(fl) > f_touch:
                d = float(np.clip(gain * fl, -0.0008, 0.0008))
                if abs(shift + d) <= max_shift:
                    shift += d
                    tgt = tgt + d * ax
                    env.set_ee_target(tgt.tolist(), [float(v) for v in q])
            env.step()
        if float(C.arm_state(env)["grip_force"]) > 2.0 and abs(fl) < 0.6:
            break
    # squeeze, still giving way sideways
    env.set_gripper(0.0)
    for _ in range(25):
        f = C.wrist_force(env) - f0
        fl = float(f @ ax)
        d = float(np.clip(gain * fl, -0.0005, 0.0005))
        if abs(fl) > 0.3 and abs(shift + d) <= max_shift:
            shift += d
            tgt = tgt + d * ax
            env.set_ee_target(tgt.tolist(), [float(v) for v in q])
        env.step()
    log(f"  guided close: hand moved {shift * 1000:+.1f} mm along the finger axis")
    return shift


def grasp_plug(env):
    """Pinch the plug's sides from a camera-like estimate of its pose. Returns (q, finger axis)."""
    pp, _ = C.pose(env, "Plug")
    d, yaw_e, pitch_e = est_error(env, "plug")
    g = pp + np.array([-0.003, 0.0, 0.0]) + np.array([0.0, d[1], d[2]])    # the estimate, 3 mm in front
    log(f"  plug estimate off by y {d[1] * 1000:+.1f} mm, z {d[2] * 1000:+.1f} mm, yaw {math.degrees(yaw_e):+.1f}, "
        f"pitch {math.degrees(pitch_e):+.1f} deg")
    ad = np.array([0.5, 0.0, -0.866])

    def plan(a, f_ax, sg):
        qa = C.mat_to_quat(hand_R(a, sg * f_ax))
        qd = C.mat_to_quat(hand_R(ad, [0, sg, 0]))
        return [((g[0] - 0.22, g[1], 0.36), qa), (g - 0.09 * a, qa), (g, qa), (g + [-0.03, 0, 0.15], qa),
                ((OVER_EXIT[0], OVER_EXIT[1], 0.30), qd), ((PAST_COOKER[0], PAST_COOKER[1], 0.30), qd)]
    # the -1 flip leaves the wrist on the branch from which the cooker and the knobs are reached
    # later; the pitch of the pinch is free (35-55 deg all work): if the arm would wrap round its
    # base (joint 1) on the way, try another pitch, then the other flip
    choice = None
    for sg in (-1.0, 1.0):
        for dp in (0.0, -5.0, 5.0, -10.0, 10.0):
            a, f_ax = plug_axes(yaw_e, pitch_e + math.radians(dp))
            e, r, m = predict(env, plan(a, f_ax, sg))
            if choice is None or (e < 0.004 and r < 0.05, m) > (choice[0] < 0.004 and choice[1] < 0.05, choice[2]):
                choice = (e, r, m, sg, dp, a, f_ax)
            if e < 0.004 and r < 0.05 and m > 0.0:
                break
        if choice[0] < 0.004 and choice[1] < 0.05 and choice[2] > 0.0:
            break
    e, r, m, sg, dp, a, f_ax = choice
    log(f"  plan plug: flip {sg:+.0f}, pitch {45 + math.degrees(pitch_e) + dp:.0f} deg (err {e * 1000:.1f} mm, margin {m:.2f} rad)")
    q = C.mat_to_quat(hand_R(a, sg * f_ax))
    C.open_gripper(env, 0.065, settle=0.2)
    transit(env, [g[0] - 0.22, g[1], 0.36], q)
    descend(env, g - 0.09 * a, g, q, speed=0.03)
    if MODE["close"] == "guided":
        guided_close(env, q, f_ax)
    else:
        C.close_gripper(env, 0.0, settle=0.5)
    status(env, "plug pinched")
    return q, sg


def draw_plug(env, q):
    """Draw straight out at 10 mm/s until the plug is 20 mm out. Compliant: the hand gives way to any
    force across the socket axis beyond the plug's weight (what the prompt says shows the side load)."""
    tgt, _ = target(env)
    w = 0.04 * 9.81
    for k in range(250):
        f = C.wrist_force(env)
        corr = np.clip(0.0006 * np.array([0.0, f[1], f[2] + w]), -0.0004, 0.0004)
        if MODE["pull"] != "compliant":
            corr = corr * 0.0
        tgt = tgt + [-0.0002, 0.0, 0.0] + corr                    # every control step
        env.set_ee_target(tgt.tolist(), [float(v) for v in q])
        env.step()
        if k % 20 == 0:
            status(env, f"draw step {k + 1}")
        if draw(env) > 0.020:
            break
    status(env, "plug out")


def phase_unplug(env, park):
    """Pinch the plug's sides (hand pitched 45 deg down toward the wall, force-guided close), draw it
    straight out, carry it over the cooker's cord exit and lay it on the counter at ``park``."""
    q, sg = grasp_plug(env)
    draw_plug(env, q)
    ckpt(env, "unplugged")
    # up, over the cooker's cord exit (the cord's other end), then down to the counter at `park`;
    # the plug goes lower whenever the cord pulls (the cord is 0.40-0.45 m long)
    ad = np.array([0.5, 0.0, -0.866])
    cur, _ = target(env)
    carry(env, [cur[0] - 0.03, cur[1], 0.30], q, speed=0.08)
    qd = C.mat_to_quat(hand_R(ad, [0, sg, 0]))
    carry(env, [OVER_EXIT[0], OVER_EXIT[1], 0.30], qd, speed=0.10, z_min=0.30)
    carry(env, [PAST_COOKER[0], PAST_COOKER[1], 0.30], qd, speed=0.10, z_min=0.30)
    status(env, "plug carried")
    carry(env, [park[0], park[1], 0.10], qd, speed=0.08)
    move(env, [park[0], park[1], 0.05], qd, speed=0.05, settle=0.3)
    C.open_gripper(env, 0.07, settle=0.4)
    lift_to(env, 0.30)
    status(env, "plug parked")
    log("plug at", np.round(C.pose(env, "Plug")[0], 3))


# ------------------------------------------------------------------ phase 3 (hard): orange
BOWL = np.array([-0.17, -0.60])


def phase_orange(env):
    op, _ = C.pose(env, "Orange")
    kp, _ = C.pose(env, "Kettle")
    u = op[:2] - kp[:2]
    yaw = math.atan2(u[1], u[0]) + math.pi / 2                  # jaws across the kettle -> orange line
    z = op[2] + 0.004
    psi = pick(env, [(ps, [((op[0], op[1], 0.25), down_q(ps)), ((op[0], op[1], z), down_q(ps)),
                           ((op[0] - 0.05, op[1], 0.33), down_q(ps)), ((BOWL[0], BOWL[1], 0.13), down_q(ps))])
                     for ps in (yaw + math.radians(dd) + fl for dd in (-20, -10, 0, 10, 20) for fl in (0.0, math.pi))],
               "orange")
    q = down_q(psi)
    C.open_gripper(env, 0.08, settle=0.2)
    transit(env, [op[0], op[1], 0.25], q)
    descend(env, [op[0], op[1], z + 0.08], [op[0], op[1], z], q, speed=0.04)
    C.close_gripper(env, 0.0, settle=0.5)
    cur, _ = target(env)
    move(env, cur + [0, 0, 0.05], q, speed=0.05)
    move(env, [cur[0] - 0.05, cur[1], 0.33], q, speed=0.10)
    move(env, [BOWL[0], BOWL[1], 0.33], q, speed=0.15)
    move(env, [BOWL[0], BOWL[1], 0.13], q, speed=0.06, settle=0.3)
    C.open_gripper(env, 0.08, settle=0.6)
    lift_to(env, 0.30)
    env.wait(0.5)
    log("orange at", np.round(C.pose(env, "Orange")[0], 3))


# ------------------------------------------------------------------ phase (hard): jam jar
JAR_SPOT = np.array([-0.25, 0.40])     # counter, front left: in front of the trivet, a comfortable reach


def jar_q(pitch_deg, az_deg, sg):
    """Hand approach pitched by pitch_deg from straight down toward azimuth az_deg, fingers level."""
    t, a = math.radians(pitch_deg), math.radians(az_deg)
    appr = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)])
    return C.mat_to_quat(hand_R(appr, sg * np.array([-math.sin(a), math.cos(a), 0.0]))), appr


def phase_jar(env):
    """Grip the glass just under the lid (straight down if the arm allows it), carry it upright,
    stand it on the counter at JAR_SPOT."""
    jp, _ = C.pose(env, "Jar")
    J = env.ep.body("Jar")
    top = float(sum(p.shape.height for p in J.parts if p.shape.type == "cylinder"))
    # the hand's housing ends 37.5 mm above the TCP: grip within the top 30 mm (fingertips on the
    # glass just under the lid, the housing 12 mm above the lid)
    z = jp[2] + top - 0.026
    z_put = z - jp[2] + 0.004                                     # on the counter (z 0), 4 mm drop
    g, put = np.array([jp[0], jp[1], z]), np.array([JAR_SPOT[0], JAR_SPOT[1], z_put])
    # straight down if the arm allows it (a pitched pinch tilts the jar in the fingers: 7-14 deg at
    # up to 35 deg of pitch), else the least pitch that leaves 0.2 rad of joint margin
    choice = None
    for th in (0, 15, 25):
        opts = []
        for az in (-45, -20, 0, 20, 45) if th else range(0, 180, 30):
            for sg in (1.0, -1.0):
                q, appr = jar_q(th, az, sg)
                wps = [(g - 0.10 * appr, q), (g, q), (g + [0, 0, 0.05], q), (put + [0, 0, 0.05], q), (put, q)]
                e, r, m = predict(env, wps)
                if e < 0.004 and r < 0.05:
                    opts.append((m, th, (q, appr)))
        if opts:
            best = max(opts, key=lambda o: o[0])
            if choice is None or best[0] > choice[0]:
                choice = best
            if best[0] >= 0.2:
                break
    m, th, (q, appr) = choice
    log(f"  plan jar: pitch {th} deg, joint margin {m:.2f} rad")
    C.open_gripper(env, 0.08, settle=0.2)
    transit(env, g - 0.10 * appr, q)
    descend(env, g - 0.06 * appr, g, q, speed=0.05)
    C.close_gripper(env, 0.0, settle=0.5)
    move(env, target(env)[0] + [0, 0, 0.05], q, speed=0.05)
    transit(env, put + [0, 0, 0.05], q, speed=0.15)
    move(env, put, q, speed=0.04, settle=0.3)
    C.open_gripper(env, 0.08, settle=0.4)
    move(env, target(env)[0] - 0.06 * appr, q, speed=0.08)
    lift_to(env, Z_SAFE, speed=0.12)
    jp1, jq1 = C.pose(env, "Jar")
    log("jar at", np.round(jp1, 3), "tilt", round(math.degrees(math.acos(min(1.0, C.quat_to_mat(jq1)[2, 2]))), 1))


# ------------------------------------------------------------------ phase 4: cooker to the trivet
TURN = math.pi / 2                    # cooker yaw change: its cord then leaves toward +y (the counter's end)
LIFT = 0.08


def phase_cooker(env):
    cp, cq = C.pose(env, "Cooker")
    d, yaw_e, _ = est_error(env, "cooker")                       # a camera estimate: +-3 mm, +-3 deg
    cp = cp + [d[0], d[1], 0.0]
    cq = C.mat_to_quat(C.rz(yaw_e) @ C.quat_to_mat(cq))
    log(f"  cooker estimate off by {d[0] * 1000:+.1f}, {d[1] * 1000:+.1f} mm, yaw {math.degrees(yaw_e):+.1f} deg")
    hz = cp[2] + 0.235
    tv, _ = C.pose(env, "Trivet")
    h_tv = float(C.body_spawn(env, "Trivet").parts[0].shape.height)
    goal = np.array([tv[0], tv[1], tv[2] + h_tv / 2 + 0.235 + LIFT])
    mid = (np.array([cp[0], cp[1], hz + LIFT]) + goal) / 2
    def plans():
        return [(ps, [((cp[0] - 0.05, cp[1], hz + 0.15), down_q(ps)), ((cp[0], cp[1], hz), down_q(ps)),
                      ((cp[0], cp[1], hz + LIFT), down_q(ps)), (mid, down_q(ps + TURN / 2)),
                      (goal, down_q(ps + TURN)), (goal - [0, 0, LIFT], down_q(ps + TURN))])
                for ps in (C.yaw_of(cq), C.yaw_of(cq) + math.pi)]
    yaw = pick(env, plans(), "cooker")
    e, r, _ = predict(env, dict(plans())[yaw])
    if e > 0.004 or r > 0.05:                                     # the arm is twisted: untwist, plan again
        go_home(env)
        yaw = pick(env, plans(), "cooker (from the start pose)")
    q = down_q(yaw)                                               # jaws across the handle bar (local x)
    C.open_gripper(env, 0.045, settle=0.2)
    transit(env, [cp[0] - 0.05, cp[1], hz + 0.15], q)
    descend(env, [cp[0], cp[1], hz + 0.08], [cp[0], cp[1], hz], q, speed=0.04)
    C.close_gripper(env, 0.0, settle=0.6)
    tgt, _ = target(env)
    move(env, tgt + [0, 0, LIFT], q, speed=0.04, settle=0.3)
    status(env, "cooker lifted")
    start = target(env)[0]
    goal = goal + (start - np.array([cp[0], cp[1], hz + LIFT]))      # keep the measured TCP offset
    n = 30
    for k in range(1, n + 1):
        u = k / n
        move(env, start + (goal - start) * u, down_q(yaw + TURN * u), dur=0.25)
        if k % 5 == 0:
            status(env, f"carry {k}/{n}")
    qj = C.joints(env)
    log(f"  carry end: goal {np.round(goal, 3)}, target {np.round(target(env)[0], 3)}, tcp {np.round(tcp(env)[0], 3)}, "
        f"joints {np.round(qj, 2)}, margins lo {np.round(qj - kin.Q_LO, 2)} hi {np.round(kin.Q_HI - qj, 2)}")
    # horizontal miss: the arm sags ~16 mm under the 1.1 kg cooker; a wrist that cannot get there
    # turned misses by 50-70 mm
    miss = float(np.linalg.norm((tcp(env)[0] - goal)[:2]))
    for frac in (0.75, 0.5, 0.25, 0.0):                          # turn the cooker less
        if miss <= 0.030:
            break
        move(env, goal, down_q(yaw + TURN * frac), dur=1.0, settle=0.4)
        miss = float(np.linalg.norm((tcp(env)[0] - goal)[:2]))
        log(f"  over the trivet {miss * 1000:.0f} mm short; cooker turned {math.degrees(TURN * frac):.0f} deg instead")
    # set down: align the cooker (not the TCP) over the trivet centre, then lower
    for _ in range(2):
        c, _ = C.pose(env, "Cooker")
        d = tv[:2] - c[:2]
        cur, qq = target(env)
        move(env, cur + [d[0], d[1], 0.0], qq, dur=0.5, settle=0.3)
    cur, qq = target(env)
    c, _ = C.pose(env, "Cooker")
    drop = c[2] - (tv[2] + h_tv / 2) - 0.002
    move(env, cur - [0, 0, drop], qq, speed=0.03, settle=0.4)
    C.open_gripper(env, 0.05, settle=0.5)
    lift_to(env, cur[2] + 0.05, speed=0.05)
    status(env, "cooker on trivet")
    c, cq = C.pose(env, "Cooker")
    log("cooker", np.round(c, 3), "trivet", np.round(tv, 3), "xy err mm", round(float(np.linalg.norm(c[:2] - tv[:2])) * 1000, 1))


# ------------------------------------------------------------------ phase 5: the plug, cord laid straight
PLUG_FINAL = np.array([-0.28, 0.66])


def grasp_lying(env, name, z_min=0.012):
    """Pinch a small body lying on the counter from above across its narrowest horizontal side."""
    p, qb = C.pose(env, name)
    R = C.quat_to_mat(qb)
    size = np.asarray(env.ep.body(name).local_aabb()[1], float) * 2
    horiz = [i for i in np.argsort(np.abs(R[2, :]))[:2]]             # the two most horizontal local axes
    i = min(horiz, key=lambda k: size[k])
    ax = R[:, i]
    z = max(p[2] + 0.002, z_min)
    psi = down_pick(env, math.atan2(ax[1], ax[0]), lambda ps: [((p[0], p[1], 0.20), down_q(ps)), ((p[0], p[1], z), down_q(ps)),
                                                               ((PLUG_FINAL[0], PLUG_FINAL[1], 0.10), down_q(ps))], name)
    q = down_q(psi)
    C.open_gripper(env, 0.07, settle=0.2)
    transit(env, [p[0], p[1], 0.20], q)
    descend(env, [p[0], p[1], z + 0.08], [p[0], p[1], z], q, speed=0.04)
    C.close_gripper(env, 0.0, settle=0.5)
    return q


def glass_gap(env, pts) -> float:
    """Smallest horizontal distance of points lying low (z < 5 cm) from the glass rectangle (m)."""
    H = env.ep.body("Hob")
    lo = np.asarray(H.pos[:2]) - np.asarray(H.parts[0].shape.size[:2]) / 2
    hi = np.asarray(H.pos[:2]) + np.asarray(H.parts[0].shape.size[:2]) / 2
    pts = np.asarray(pts, float)
    pts = pts[pts[:, 2] < 0.05]
    if not len(pts):
        return np.inf
    d = np.linalg.norm(np.maximum(np.maximum(lo - pts[:, :2], pts[:, :2] - hi), 0.0), axis=1)
    return float(d.min())


def phase_plug_tidy(env):
    gap = glass_gap(env, np.vstack([cord_nodes(env), C.pose(env, "Plug")[0][None], C.pose(env, "PlugBoot")[0][None]]))
    log(f"cord and plug {gap * 1000:.0f} mm from the glass")
    if gap > 0.03:
        return
    q = grasp_lying(env, "Plug")
    cur, _ = target(env)
    move(env, cur + [0, 0, 0.03], q, speed=0.03)
    status(env, "plug picked")
    # in front of the cooker, toward the counter's left end; stop early if the cord pulls
    goal = np.array([PLUG_FINAL[0], PLUG_FINAL[1], 0.10])
    start = target(env)[0]
    n = 40
    for k in range(1, n + 1):
        move(env, start + (goal - start) * k / n, q, dur=0.12)
        t, _ = watch(env)
        if t > 2.0:
            status(env, "cord taut: stop")
            break
    cur, _ = target(env)
    move(env, [cur[0], cur[1], 0.035], q, speed=0.05, settle=0.3)
    C.open_gripper(env, 0.07, settle=0.4)
    lift_to(env, 0.25)
    status(env, "plug laid")
    nodes = cord_nodes(env)
    log("plug at", np.round(C.pose(env, "Plug")[0], 3), "cord nodes on the glass:", int(on_glass(env, nodes).sum()),
        "min cord y", round(float(nodes[:, 1].min()), 3))


# ------------------------------------------------------------------ phase 6: the knob
J7_LO, J7_HI = -2.8973, 2.8973
KNOB_TARGET = 150.0


def phase_knob(env, target_deg=KNOB_TARGET):
    """Turn the kettle zone's knob (the diagrams' assignment, a hidden param) clockwise to
    target_deg. For each grip the finger orientation across the grip bar is chosen with the
    kinematic model so that joint 7 has room for the turn (a clockwise turn of the hand pointing
    down by d moves joint 7 by +d); regrip if it runs out."""
    i = int(env.ep.params["kettle_knob"])
    kb = env.ep.body(f"Knob{i}")
    K = np.asarray(kb.pos, float)
    h = kb.parts[0].shape.height
    z_bar = K[2] + h + 0.012 / 2 + 0.0045                     # TCP: fingertips 2 mm above the cap
    z_up = z_bar + 0.07
    log(f"knob {i} ({env.ep.params['kettle_zone']})")
    for grip in range(4):
        a = knob_angle(env, i)
        if a >= target_deg - 2.0:
            break
        need = math.radians(target_deg - a)
        base = math.pi / 2 - math.radians(a)                       # fingers across the bar
        best = None
        cur, _ = target(env)
        for m in range(-2, 3):
            psi = base + m * math.pi
            q = down_q(psi)
            wps = [((cur[0], cur[1], max(cur[2], Z_SAFE)), q), ((K[0], K[1], Z_SAFE), q), ((K[0], K[1], z_up), q)]
            qj, p, qt = C.joints(env), *target(env)
            R = C.quat_to_mat(qt)
            ok = True
            for pt, qq in wps:
                qj, _ = kin.simulate_move(qj, p, R, np.asarray(pt, float), C.quat_to_mat(qq), 0.25)
                p, R = np.asarray(pt, float), C.quat_to_mat(qq)
            err = float(np.linalg.norm(kin._tcp_fast(qj)[0] - [K[0], K[1], z_up]))
            room = (kin.Q_HI[6] - 0.15) - qj[6]
            marg = min(float((qj - kin.Q_LO).min()), float((kin.Q_HI - qj).min()))
            if err < 0.004 and marg > 0.05 and (best is None or min(room, need) > min(best[0], need) + 1e-6):
                best = (room, psi)
        if best is None:
            log("  no grip orientation reachable")
            break
        room, psi = best
        turn = min(need, room)
        log(f"  grip {grip}: knob at {a:.1f} deg, psi {math.degrees(psi):.0f}, room {math.degrees(room):.0f}, turn {math.degrees(turn):.0f}")
        C.open_gripper(env, 0.035, settle=0.2)
        transit(env, [K[0], K[1], z_up], down_q(psi))
        descend(env, [K[0], K[1], z_up], [K[0], K[1], z_bar], down_q(psi), speed=0.03, settle=0.2)
        C.close_gripper(env, 0.0, settle=0.4)
        tgt, _ = target(env)
        n = max(1, int(math.ceil(turn / math.radians(3))))
        for k in range(1, n + 1):
            move(env, tgt, down_q(psi - turn * k / n), dur=0.1)
        env.wait(0.3)
        C.open_gripper(env, 0.035, settle=0.3)
        move(env, tgt + [0, 0, z_up - z_bar], down_q(psi - turn), speed=0.04, settle=0.2)
        log(f"  knob now {knob_angle(env, i):.1f} deg, j7 {float(C.joints(env)[6]):.2f}")
    lift_to(env, Z_SAFE, speed=0.12)
    log("knob final", round(knob_angle(env, i), 1), "others", [round(knob_angle(env, k), 1) for k in range(4) if k != i])


# ------------------------------------------------------------------ driver
def solve(env):
    t0 = time.time()
    hard = env.ep.difficulty == "hard"
    park = np.array([0.11, 0.40]) if hard else np.array([0.20, 0.38])
    status(env, "start")
    has_box = any(b.name == "Box" for b in env.ep.bodies)                # easy: no box
    phases = ([("box", phase_box)] if has_box else []) + [("unplug", lambda e: phase_unplug(e, park)), ("cooker", phase_cooker)]
    if hard:                          # after the cooker: an orange between kettle and cooker leaves no room
        phases += [("orange", phase_orange), ("jar", lambda e: (go_home(e), phase_jar(e)))]
    phases += [("plug_tidy", phase_plug_tidy), ("knob", lambda e: (go_home(e), phase_knob(e)))]
    HOME.update(p=tcp(env)[0].copy(), q=tcp(env)[1].copy())
    resume = os.environ.get("STOVETOP_RESUME")                    # development: continue from a checkpoint
    if resume:
        names = [n for n, _ in phases]
        env.load_checkpoint(f"{resume}_done")
        log(f"resumed after {resume} at t {env.time:.2f}")
        phases = phases[names.index(resume) + 1:]
    for name, f in phases:
        f(env)
        status(env, f"{name} done")
        ckpt(env, f"{name}_done")
    env.wait(1.5)
    log("done: t", round(env.time, 1), "wall", round(time.time() - t0, 1), "tension max", round(STATS["tension_max"], 2),
        "side max", round(STATS["side_max"], 2))


def solve_direct(env):
    """The obvious plan: lift the cooker by its handle and carry it to the trivet (then the knob).
    Logs the wrist force against the distance carried."""
    cp, cq = C.pose(env, "Cooker")
    yaw = C.yaw_of(cq)
    q = down_q(yaw)
    hz = cp[2] + 0.235
    C.open_gripper(env, 0.045, settle=0.2)
    move(env, [cp[0] - 0.05, cp[1], hz + 0.15], q, speed=0.25)
    descend(env, [cp[0], cp[1], hz + 0.08], [cp[0], cp[1], hz], q, speed=0.04)
    C.close_gripper(env, 0.0, settle=0.6)
    tgt, _ = target(env)
    move(env, tgt + [0, 0, LIFT], q, speed=0.04, settle=0.3)
    status(env, "cooker lifted")
    f0 = C.wrist_force(env)
    tv, _ = C.pose(env, "Trivet")
    start = target(env)[0]
    goal = np.array([tv[0], tv[1], start[2]])
    L = float(np.linalg.norm(goal - start))
    n = int(L / 0.004)
    for k in range(1, n + 1):
        move(env, start + (goal - start) * k / n, q, dur=0.04)          # 0.1 m/s
        f = C.wrist_force(env) - f0
        t, sl = watch(env)
        log(f"DIRECT d {k * L / n * 1000:6.1f} mm  dF [{f[0]:6.2f} {f[1]:6.2f} {f[2]:6.2f}] |dF_xy| {math.hypot(f[0], f[1]):5.2f}"
            f"  tension {t:6.2f}  side {sl:6.2f}  draw {draw(env) * 1000:5.1f}")
    cur, _ = target(env)
    move(env, cur - [0, 0, LIFT - 0.004], q, speed=0.03)
    C.open_gripper(env, 0.05, settle=0.4)
    lift_to(env, 0.35)
    phase_knob(env)


def solve_lit(env):
    """Second wrong plan: clear nothing, turn the kettle zone's knob to MEDIUM."""
    phase_knob(env)
