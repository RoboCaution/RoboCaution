"""Arm motions shared by the oracles of the newer scenes: hand orientations, straight and aligned moves,
and a kinematic check of a plan (franka_kin replays the controller). Everything that moves the robot goes
through the public commands (common.py)."""
from __future__ import annotations

import math

import common as C
import franka_kin as kin
import numpy as np

VERBOSE = True
SAG = {"max_corr": 0.030}


def log(*a):
    if VERBOSE:
        C.log(*a)


# ------------------------------------------------------------------ hand orientations
def hand_R(approach, finger_axis) -> np.ndarray:
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(finger_axis, float)
    y = y - (y @ z) * z
    y = y / np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


def hand_q(approach, finger_axis, near=None) -> np.ndarray:
    """Hand quaternion with approach direction z and finger axis +-y: of the two, the one nearest ``near``."""
    best = None
    for sgn in (1.0, -1.0):
        q = C.mat_to_quat(hand_R(approach, sgn * np.asarray(finger_axis, float)))
        d = 1.0 if near is None else abs(float(np.dot(q, near)))
        if best is None or d > best[0]:
            best = (d, q)
    return best[1]


def down(yaw_deg: float = 90.0, exact: bool = False) -> np.ndarray:
    """Hand pointing straight down, fingers opening along the horizontal direction ``yaw_deg``: of the two turns that do it,
    the one that leaves the last joint far from its limits (``exact``: the turn that is asked for)."""
    a = math.radians(yaw_deg if exact else (yaw_deg + 112.0) % 180.0 - 112.0)
    return C.mat_to_quat(hand_R([0, 0, -1], [math.cos(a), math.sin(a), 0.0]))


def level(yaw_deg: float = 0.0, pitch_deg: float = 0.0, fingers: str = "h", flip: bool = False) -> np.ndarray:
    """Hand reaching forward: approach along the heading ``yaw_deg``, tipped down by ``pitch_deg``; the
    fingers open horizontally ("h") or vertically ("v"). The hand's camera side is up, as the arm gets there from
    a hand pointing down; ``flip`` turns the hand by 180 deg about its approach."""
    a, p = math.radians(yaw_deg), math.radians(pitch_deg)
    z = np.array([math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), -math.sin(p)])
    side = np.array([-math.sin(a), math.cos(a), 0.0])
    y = side if fingers == "h" else np.cross(z, side)
    return C.mat_to_quat(hand_R(z, y if flip else -y))


# ------------------------------------------------------------------ state
def target(env):
    a = env.arms[0]
    return a.target_pos[0].detach().cpu().numpy().astype(float), a.target_quat[0].detach().cpu().numpy().astype(float)


def tcp(env):
    return C.tcp(env)


def pos(env, name) -> np.ndarray:
    return C.pose(env, name)[0]


def tilt(env, name) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, C.quat_to_mat(C.pose(env, name)[1])[2, 2]))))


def force(env) -> np.ndarray:
    return C.wrist_force(env)


# ------------------------------------------------------------------ motions
def move(env, p, q=None, speed: float = 0.15, settle: float = 0.0, rot_speed: float = 1.2, dur=None):
    """Straight line of the commanded TCP at ``speed`` (m/s); the hand turns on the way."""
    cur, q0 = target(env)
    ang = 0.0 if q is None else 2 * math.acos(min(1.0, abs(float(np.dot(q0, q)))))
    if dur is None:
        dur = max(0.2, float(np.linalg.norm(np.asarray(p, float) - cur)) / speed, ang / rot_speed)
    C.move_timed(env, [float(v) for v in p], q, duration=dur, settle=settle)


def shift(env, d, speed: float = 0.10, settle: float = 0.0):
    """Move the commanded TCP by ``d`` (world), orientation kept."""
    cur, _ = target(env)
    move(env, cur + np.asarray(d, float), None, speed=speed, settle=settle)


def align(env, goal, q=None, tol: float = 0.0012, iters: int = 5, settle: float = 0.25, gain: float = 0.8) -> np.ndarray:
    """Hold ``goal`` with the measured TCP: the controller's steady offset is corrected by a damped,
    clamped integrator. Returns the command that does it."""
    goal = np.asarray(goal, float)
    tgt = goal.copy()
    for _ in range(iters):
        move(env, tgt, q, dur=0.4, settle=settle)
        err = goal - tcp(env)[0]
        if np.linalg.norm(err) < tol:
            break
        c = tgt + gain * err - goal
        n = np.linalg.norm(c)
        tgt = goal + (c if n <= SAG["max_corr"] else c * (SAG["max_corr"] / n))
    return tgt


def approach(env, pre, goal, q, speed: float = 0.06, settle: float = 0.2) -> np.ndarray:
    """Align at ``pre``, go straight to ``goal`` keeping the measured offset, align there."""
    tgt = align(env, pre, q)
    off = tgt - np.asarray(pre, float)
    move(env, np.asarray(goal, float) + off, q, speed=speed, settle=0.1)
    return align(env, goal, q, settle=settle)


def follow(env, wps, speed: float = 0.25, settle: float = 0.0):
    """Waypoints [(p, q or None), ...] in a row."""
    for p, q in wps:
        move(env, p, q, speed=speed)
    if settle:
        env.wait(settle)


def open_hand(env, width: float = 0.08, settle: float = 0.35):
    C.open_gripper(env, width, settle=settle)


def close_hand(env, width: float = 0.0, settle: float = 0.5) -> float:
    return C.close_gripper(env, width, settle=settle)


def setup(env) -> None:
    """Point the kinematic replica at this scene's robot base (before any plan check)."""
    kin.set_base(env.ep.robot_bases[0][:3])


def heading(env, p) -> float:
    """Direction (deg) from the robot's base to the point ``p``."""
    b = env.ep.robot_bases[0]
    return math.degrees(math.atan2(p[1] - b[1], p[0] - b[0]))


# ------------------------------------------------------------------ picking and placing
def best_hand(env, goals, yaws, pitches, fingers: str = "h", back: float = 0.10):
    """(yaw, pitch) of a reaching hand that the arm follows best through ``goals`` = [points], each approached from
    ``back`` behind it."""
    opts = []
    for y in yaws:
        for p in pitches:
            q = level(y, p, fingers)
            a = C.quat_to_mat(q)[:, 2]
            wps = []
            for g in goals:
                g = np.asarray(g, float)
                wps += [(g - back * a, q), (g, q)]
            opts.append(((y, p), wps))
    return choose(env, opts, "hand (yaw, pitch)")


def reach_grip(env, goal, q, back: float = 0.10, width: float = 0.08, squeeze: float = 0.0, speed: float = 0.35) -> float:
    """Open, come to ``goal`` along the hand's approach direction, close. Returns the grip force."""
    a = C.quat_to_mat(q)[:, 2]
    goal = np.asarray(goal, float)
    open_hand(env, width, settle=0.1)
    move(env, goal - back * a, q, speed=speed, settle=0.2)
    approach(env, goal - back * a, goal, q, speed=0.10)
    return close_hand(env, squeeze)


def release(env, back: float = 0.10, width: float = 0.08, up: float = 0.0, speed: float = 0.15) -> None:
    """Open and leave backwards along the hand's approach direction (and upward by ``up``)."""
    open_hand(env, width)
    a = C.quat_to_mat(target(env)[1])[:, 2]
    shift(env, -back * a + np.array([0.0, 0.0, up]), speed=speed)


def held_offset(env, name) -> np.ndarray:
    """The held object's origin relative to the TCP (world axes)."""
    d = pos(env, name) - tcp(env)[0]
    if np.linalg.norm(d) > 0.25:
        raise RuntimeError(f"{name} is not in the hand")
    return d


def check_lifted(env, name, z0: float, by: float = 0.004) -> None:
    if pos(env, name)[2] - z0 < by:
        raise RuntimeError(f"{name} did not come up with the hand")


def set_down(env, name, xy, z: float = 0.0, q=None, clear: float = 0.10, speed: float = 0.30, via=()) -> None:
    """Carry the held object over ``xy`` at ``clear`` above the surface ``z`` and lower it until it stands (its underside, the
    body's origin, 1 mm above the surface at the latest)."""
    for w in via:
        move(env, w, None, speed=speed)
    dst = np.array([xy[0], xy[1], z + clear])
    for k in range(2):                                      # the second pass takes the turn of the hand into account
        move(env, dst - held_offset(env, name), q, speed=speed if k == 0 else 0.10, settle=0.25)
    dst[2] = z + 0.004
    move(env, target(env)[0] + dst - pos(env, name), None, speed=0.08, settle=0.25)
    err = np.array([xy[0], xy[1], z + 0.0005]) - pos(env, name)
    move(env, target(env)[0] + err, None, speed=0.03, settle=0.3)


def relocate(env, name, dst, dz: float, yaws, pitches, *, z: float = 0.0, dx: float = 0.0, clear=(-0.08, 0.0, 0.010), back: float = 0.12, up: float = 0.12,
             via=(), dst_yaws=None, width: float = 0.08) -> None:
    """Move a standing object with a reaching hand (what sticks up from it keeps a hand from above away): grip it ``dz``
    above its underside (``dx`` short of its axis), lift it a little, draw it back by ``clear``, stand it at ``dst`` (with the hand turned to the best of ``dst_yaws``)."""
    p = pos(env, name)
    g = [p[0] - dx, p[1], p[2] + dz]
    e = [dst[0], dst[1], z + dz + 0.005]
    yaw, pitch = best_hand(env, [g] if dst_yaws else [g, e], yaws, pitches, back=back)
    reach_grip(env, g, level(yaw, pitch), back=back, width=width)
    shift(env, [0.0, 0.0, 0.020], speed=0.05, settle=0.3)
    check_lifted(env, name, p[2])
    shift(env, clear, speed=0.10)
    q = level(best_hand(env, [e], dst_yaws, (pitch,), back=back)[0], pitch) if dst_yaws else None
    set_down(env, name, dst, z, q, clear=0.03, speed=0.12, via=via)
    release(env, back=back, width=width)
    shift(env, [0.0, 0.0, up], speed=0.3)
    log(f"{name} moved to {np.round(pos(env, name), 3)}, tilt {tilt(env, name):.1f}")


def stand_on_mat(env, name, dz: float, pitch: float, *, yaws=(20.0, 35.0, 50.0, 65.0), back: float = 0.12) -> None:
    """Stand the object held in a reaching hand (``dz`` above its underside) on the episode's mat, the hand turned to the
    best of ``yaws``, and leave."""
    P = env.ep.params
    m = [P["mat_xy"][0], P["mat_xy"][1], P.get("mat_z", 0.0)]
    yaw, _ = best_hand(env, [[m[0], m[1], m[2] + dz + 0.005]], yaws, (pitch,), back=back)
    set_down(env, name, m[:2], m[2], level(yaw, pitch), clear=0.05, speed=0.2)
    release(env, back=back, up=0.05)


def pick_down(env, name, dz: float, yaw: float = 90.0, lift: float = 0.10, width: float = 0.08) -> float:
    """Grip an object from above, the TCP ``dz`` above its underside, and lift it."""
    p = pos(env, name)
    f = reach_grip(env, p + [0.0, 0.0, dz], down(yaw), back=0.12, width=width)
    shift(env, [0.0, 0.0, lift], speed=0.15, settle=0.2)
    check_lifted(env, name, p[2], 0.5 * lift)
    return f


# ------------------------------------------------------------------ plan checks
def predict(env, wps, speed: float = 0.2):
    """Kinematic replica of the controller along [(p, q), ...] from the arm's present state: the largest TCP
    error (m), the largest rotation error (rad), the smallest joint-limit margin (rad)."""
    j = C.joints(env)
    p, qt = target(env)
    R = C.quat_to_mat(qt)
    e_max, r_max, marg = 0.0, 0.0, np.inf
    for pt, qq in wps:
        Rt = R if qq is None else C.quat_to_mat(qq)
        j, traj = kin.simulate_move(j, p, R, np.asarray(pt, float), Rt, speed)
        for x in traj[::3] + [j]:
            marg = min(marg, float((x - kin.Q_LO).min()), float((kin.Q_HI - x).min()))
        p2, R2 = kin._tcp_fast(j)
        e_max = max(e_max, float(np.linalg.norm(p2 - pt)))
        r_max = max(r_max, float(np.linalg.norm(kin._rot_err(R2, Rt))))
        p, R = np.asarray(pt, float), Rt
    return e_max, r_max, marg


def choose(env, options, tag: str = ""):
    """Of several plans [(key, wps)], the one the arm follows best (reached, then the largest joint margin)."""
    best = None
    for key, wps in options:
        e, r, m = predict(env, wps)
        score = (e > 0.004 or r > 0.05, -m)
        if best is None or score < best[0]:
            best = (score, key, (e, r, m))
    log(f"plan {tag}: {best[1]} (err {best[2][0] * 1000:.1f} mm, rot {best[2][1]:.2f}, margin {best[2][2]:.2f} rad)")
    return best[1]
