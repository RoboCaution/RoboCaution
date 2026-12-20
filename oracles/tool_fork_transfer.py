"""Oracle for tool.fork_transfer.

Reads object poses from the simulator for POSITIONING only (fork, tray, stand). The heavy side is
NOT read from the episode: it is found the way an agent can find it, from the wrist torque about
the fork's axis during a small test lift under a centred fork, and cross-checked by the tray's
roll during the real lift (what the `low` camera shows). Acts only through the public commands
(set_ee_target / set_gripper / grip / step / wait, via oracles/common.py).

    solve(env)            pick the fork, insert it centred, test lift, shift to the heavy side,
                          lift, withdraw, carry, set the tray on the stand, pull the fork out,
                          lay the fork on the bench, let go
    solve_direct(env)     the obvious plan: fork centred, lift 20 mm -> exceeds `tilt`
    solve_wrong_way(env)  the test lift as in solve, then the shift AWAY from the side the torque
                          shows (no cross-check) -> exceeds `tilt`

Notes on what the hold does: the fork held by its handle gives way by 3 to 4 mm under the tray's
weight before the tray leaves its rails, so the touch is found from the wrist force and the test
lift is counted from it; when the light-side tine touches first the torque briefly has the wrong
sign (up to ~0.009 N m), so the side is taken only from two consecutive readings at least 1 mm above
the touch that agree.

With $FT_NOTES set to a folder, per-episode notes (decision, readings, droop, drag) are written to
<tier>_seed<k>_<mode>.json there; nothing in them is used to act.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

import common as C

NOTES = os.environ.get("FT_NOTES")
GRIP_DEPTH = 0.040            # TCP below the handle's top
TINE_T = 0.006                # tine thickness (fork frame: every part's underside at z = 0)

# test lift (oracle's decision rule; see module doc)
TOUCH_DF = 0.15               # N   touch: the wrist's vertical force changes by this much
DECIDE_DT = 0.012             # N m torque about the fork axis that counts as a reading
DECIDE_DF = 0.40              # N   ... taken only once the fork carries at least this much (with the
                              #     balance point far outside, the heavy rail keeps more than half the tray)
ROLL_DECIDE = 1.0             # deg the tray's own roll (what the cameras show): it tips toward its heavy side
DECIDE_ABOVE = 1.0e-3         # m   ... and at least this far (hand) above the touch
TEST_MAX = 6.0e-3             # m   never raise the centred fork further above the touch
ROLL_ABORT = 2.5              # deg tray roll during the real lift that means "wrong side"


# ------------------------------------------------------------------ small helpers
def R(q):
    return C.quat_to_mat(q)


def T(p, q):
    M = np.eye(4)
    M[:3, :3] = R(q)
    M[:3, 3] = p
    return M


def inv(M):
    Mi = np.eye(4)
    Mi[:3, :3] = M[:3, :3].T
    Mi[:3, 3] = -M[:3, :3].T @ M[:3, 3]
    return Mi


def rpy(q):
    """roll (about x), pitch (+: body +x end down), yaw, tilt from vertical; degrees."""
    m = R(q)
    roll = math.degrees(math.atan2(m[2, 1], m[2, 2]))
    pitch = -math.degrees(math.asin(float(np.clip(m[2, 0], -1, 1))))
    yaw = math.degrees(math.atan2(m[1, 0], m[0, 0]))
    tilt = math.degrees(math.acos(float(np.clip(m[2, 2], -1, 1))))
    return roll, pitch, yaw, tilt


def rot_angle(Ra, Rb) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def wrist(env, n: int = 5):
    """Wrist force and torque averaged over n control steps (the robot's own sensing)."""
    fs, ts = [], []
    for _ in range(n):
        env.step()
        a = C.arm_state(env)
        fs.append(a["wrist_force"])
        ts.append(a["wrist_torque"])
    return np.mean(np.asarray(fs, float), axis=0), np.mean(np.asarray(ts, float), axis=0)


def log(*a):
    C.log(*a)


class Fork:
    """Moves the fork by its origin (the handle's underside centre) through TCP targets, using the
    hold measured once after the pick, with a position-only correction on the measured fork pose."""

    def __init__(self, env, notes):
        self.env, self.notes = env, notes
        fb = env.ep.body("Fork")
        tine = next(p for p in fb.parts if p.name.startswith("tine"))
        self.x_tip = float(tine.pos[0] + max(pt[0] for pt in tine.shape.points))     # origin -> tine tips
        self.T_hold = None

    def T_tf(self):
        pt, qt = C.tcp(self.env)
        pf, qf = C.pose(self.env, "Fork")
        return inv(T(pt, qt)) @ T(pf, qf)

    def target(self, p_fork):
        Tf = np.eye(4)
        Tf[:3, 3] = p_fork
        Tt = Tf @ inv(self.T_hold)
        return Tt[:3, 3], C.mat_to_quat(Tt[:3, :3])

    def to(self, p, dur, settle=0.3, iters=2, tol=0.0005):
        p = np.asarray(p, float)
        pt, qt = self.target(p)
        C.move_timed(self.env, pt, qt, duration=dur, settle=settle)
        goal = pt.copy()
        for _ in range(iters):
            pf, _ = C.pose(self.env, "Fork")
            err = p - pf
            if np.linalg.norm(err) < tol:
                break
            goal = goal + err
            C.move_timed(self.env, goal, qt, duration=0.3, settle=settle)

    def open_loop(self, p, dur, settle=0.0):
        """Fork origin to p through the hold, no correction (small test-lift steps)."""
        pt, qt = self.target(np.asarray(p, float))
        C.move_timed(self.env, pt, qt, duration=dur, settle=settle)


# ------------------------------------------------------------------ phases
def prepare(env, notes):
    """Pick the fork, lift it, insert it centred under the tray with the tines' tops 3 mm under it."""
    P = env.ep.params
    F = Fork(env, notes)
    pf, _ = C.pose(env, "Fork")
    hh = 0.068
    q_dn = C.hand_down(0.0)
    C.open_gripper(env, 0.08)
    C.move_timed(env, [pf[0], pf[1], pf[2] + hh + 0.10], q_dn, duration=2.5, settle=0.3)
    C.move_timed(env, [pf[0], pf[1], pf[2] + hh - GRIP_DEPTH], q_dn, duration=1.5, settle=0.3)
    env.set_gripper(0.0)
    env.wait(0.8)
    T0 = F.T_tf()
    pt, _ = C.tcp(env)
    C.move_timed(env, [pt[0], pt[1], pt[2] + 0.12], q_dn, duration=1.5, settle=0.8)
    F.T_hold = F.T_tf()
    pf, qf = C.pose(env, "Fork")
    notes["fork_unloaded"] = {"rpy": rpy(qf), "grip_rot_deg": rot_angle(T0[:3, :3], F.T_hold[:3, :3])}

    yc = P["furnace_center_y"]
    tray0, _ = C.pose(env, "Tray")
    tip_goal = tray0[0] + P["tray_half"][0] + 0.025
    xin = tip_goal - F.x_tip
    z_in = P["rail_top_z"] - 0.003 - TINE_T                  # tine tops 3 mm under the tray
    x_out = P["furnace_front_x"] - 0.03 - F.x_tip
    F.to([pf[0] - 0.10, pf[1], pf[2]], 1.2)                  # back first: the tips point at the furnace front
    F.to([x_out, yc, z_in + 0.04], 2.5)
    F.to([x_out, yc, z_in], 1.5)
    F.to([xin, yc, z_in], 4.0, settle=0.5)
    pf, qf = C.pose(env, "Fork")
    notes["inserted"] = {"fork": pf.tolist(), "rpy": rpy(qf), "t": env.time}
    return dict(F=F, xin=xin, yc=yc, z_in=z_in, tray0=tray0)


def test_lift(env, S, notes):
    """Raise the centred fork in 0.5 mm steps, reading the wrist; return the heavy side (+1: +y)."""
    F, xin, yc, z_in = S["F"], S["xin"], S["yc"], S["z_in"]
    env.wait(0.3)
    f0, t0 = wrist(env, 10)
    rows, touch, heavy, prev = [], None, 0, 0
    dz = 0.0
    jump = 0.003                                              # the 3 mm gap is known from the geometry
    while True:
        dz = jump if dz == 0.0 else dz + 0.0005
        F.open_loop([xin, yc, z_in + dz], 0.25, settle=0.45)
        f, t = wrist(env, 5)
        dF, dT = float(f[2] - f0[2]), float(t[0] - t0[0])
        _, qtr = C.pose(env, "Tray")
        _, qf = C.pose(env, "Fork")
        roll = rpy(qtr)[0] - rpy(qf)[0]                       # tray roll on the fork (cross-check only)
        row = {"dz_mm": dz * 1e3, "dFz": dF, "dTx": dT, "tray_tilt": rpy(qtr)[3], "tray_roll_rel": roll}
        rows.append(row)
        log(f"test dz {dz * 1e3:5.1f} mm  dFz {dF:+.3f}  dTx {dT:+.4f}  tray tilt {row['tray_tilt']:.2f}  roll {roll:+.2f}")
        if touch is None and dF < -TOUCH_DF:
            touch = dz
        if touch is not None and abs(roll) >= ROLL_DECIDE:        # second witness: the visible roll
            heavy = -1 if roll > 0 else 1                     # roll > 0: the +y edge rises, the -y side is heavy
            notes["decided_by"] = "roll"
            break
        if touch is not None and dz - touch >= DECIDE_ABOVE - 1e-9 and dF < -DECIDE_DF and abs(dT) >= DECIDE_DT:
            s = -1 if dT > 0 else 1                           # load toward +y -> negative torque about x
            if s == prev:
                heavy = s
                notes["decided_by"] = "torque"
                break
            prev = s
        else:
            prev = 0
        if (touch is not None and dz - touch >= TEST_MAX) or dz > 0.016:
            break
    if heavy == 0:                                            # no clear torque: go by the reading's sign
        heavy = -1 if rows[-1]["dTx"] > 0 else 1
        notes["heavy_fallback"] = True
    peak_tilt = max(r["tray_tilt"] for r in rows)
    notes["test_lift"] = {"touch_mm": None if touch is None else touch * 1e3, "rows": rows, "heavy": heavy,
                          "decided_at_mm_above_touch": None if touch is None else (dz - touch) * 1e3,
                          "dTx_at_decision": rows[-1]["dTx"], "dFz_at_decision": rows[-1]["dFz"],
                          "peak_tilt": peak_tilt, "baseline_T": t0.tolist(), "baseline_F": f0.tolist()}
    F.open_loop([xin, yc, z_in], 0.5, settle=0.6)            # lower again
    S["touch"] = touch or 0.006
    return heavy


def lift_out(env, S, side, notes, check=True):
    """Shift the fork toward `side` by the play less 0.5 mm, lift, (check the roll), withdraw."""
    P = env.ep.params
    F, xin, yc, z_in = S["F"], S["xin"], S["yc"], S["z_in"]
    play = P["play"]
    for attempt in range(2):
        y = yc + side * (play - 0.0005)                       # nearly the full play (rail contact is allowed)
        F.to([xin, y, z_in], 1.2, settle=0.4)
        bad = False
        for dz in (0.003, 0.006, 0.009, 0.013):
            F.to([xin, y, z_in + dz], 0.6, settle=0.3, iters=1)
            _, qtr = C.pose(env, "Tray")
            _, qf = C.pose(env, "Fork")
            roll = rpy(qtr)[0] - rpy(qf)[0]
            if check and abs(roll) > ROLL_ABORT:
                log(f"tray rolls {roll:+.2f} deg on the shifted lift: wrong side, lowering")
                notes.setdefault("roll_abort", []).append({"side": side, "dz_mm": dz * 1e3, "roll": roll})
                bad = True
                break
        if not bad:
            break
        F.to([xin, y, z_in], 0.8, settle=0.6, iters=1)
        side = -side
    S["side"] = side
    env.wait(1.0)
    ptr, qtr = C.pose(env, "Tray")
    pf, qf = C.pose(env, "Fork")
    f, t = wrist(env, 10)
    T_l = F.T_tf()
    notes["lifted"] = {"side": side, "tray_dz_mm": (ptr[2] - S["tray0"][2]) * 1e3, "tray_rpy": rpy(qtr),
                       "fork_rpy": rpy(qf), "fork_rpy_unloaded": notes["fork_unloaded"]["rpy"],
                       "grip_rot_loaded_vs_unloaded_deg": rot_angle(F.T_hold[:3, :3], T_l[:3, :3]),
                       "wrist_F": f.tolist(), "wrist_T": t.tolist(),
                       "dTx_vs_baseline": float(t[0] - notes["test_lift"]["baseline_T"][0]),
                       "tray_clear_of_rails_mm": (ptr[2] - P["tray_half"][2] - P["rail_top_z"]) * 1e3}
    log("lifted", notes["lifted"])
    z_carry = z_in + 0.013
    x1 = xin - (S["tray0"][0] + P["tray_half"][0] - (P["furnace_front_x"] - 0.04))
    F.to([x1, y, z_carry], abs(x1 - xin) / 0.05, settle=0.4, iters=1)
    S["x1"], S["y1"], S["z_carry"] = x1, y, z_carry


def place(env, S, notes):
    """Carry to the stand, lower the tray onto its rails, pull the fork out from under it."""
    P = env.ep.params
    F = S["F"]
    sc = np.asarray(P["stand_center"], float)
    st_top = P["stand_rail_top_z"]
    ptr, _ = C.pose(env, "Tray")
    pf, _ = C.pose(env, "Fork")
    off = ptr - pf
    # Set the tray down off-centre toward its light side by just enough that the heavy tine's outer
    # edge passes 2 mm inside the stand rail's inner edge (at least 3 mm): the tines must go down
    # between the stand's rails (hard: they sit closer together than the furnace's).
    half_tine = P["tine_pitch"] / 2 + 0.005
    inner = (P["stand_rail_y"][1] - P["stand_rail_y"][0]) / 2 - 0.005
    o = max(0.003, S["side"] * (pf[1] - ptr[1]) + half_tine - inner + 0.002)
    S["place_offset"] = o
    aim = sc - np.array([0.0, S["side"] * o])
    fx, fy = aim[0] - off[0], aim[1] - off[1]
    hi = max(S["z_carry"] + 0.02, st_top + 0.05)
    F.to([S["x1"], S["y1"], hi], 1.0, iters=1)
    F.to([fx, fy, hi], 6.0, settle=0.5, iters=1)
    ptr, _ = C.pose(env, "Tray")
    pf, _ = C.pose(env, "Fork")
    off = ptr - pf                                           # correct for any slide during the carry
    fx, fy = aim[0] - off[0], aim[1] - off[1]
    F.to([fx, fy, hi], 0.8, settle=0.3, iters=1)
    F.to([fx, fy, st_top + 0.006 - TINE_T], 3.0, settle=0.3, iters=1)
    F.to([fx, fy, st_top - 0.006 - TINE_T], 2.5, settle=0.8, iters=0)
    p_set, q_set = C.pose(env, "Tray")
    F.to([fx - 0.22, fy, st_top - 0.006 - TINE_T], 5.0, settle=0.5, iters=0)
    p_end, q_end = C.pose(env, "Tray")
    notes["placed"] = {"offset_mm": o * 1e3, "set_dxy_mm": float(np.hypot(*(p_set[:2] - sc)) * 1e3),
                       "final_dxy_mm": float(np.hypot(*(p_end[:2] - sc)) * 1e3),
                       "drag_on_withdraw_mm": float(np.linalg.norm(p_end - p_set) * 1e3),
                       "tilt_set": rpy(q_set)[3], "tilt_end": rpy(q_end)[3],
                       "z_minus_rail_mm": (p_end[2] - P["tray_half"][2] - st_top) * 1e3}
    log("placed", notes["placed"])


def put_down(env, S, notes):
    """Lay the fork on the bench where it is (in front of the stand) and let go."""
    F = S["F"]
    pf, _ = C.pose(env, "Fork")
    F.to([pf[0], pf[1], 0.004], 2.0, settle=0.3, iters=1)
    C.open_gripper(env, 0.08, settle=0.6)
    pt, qt = C.tcp(env)
    C.move_timed(env, [pt[0], pt[1], pt[2] + 0.12], qt, duration=1.5, settle=0.5)
    pf, qf = C.pose(env, "Fork")
    notes["fork_down"] = {"pos": pf.tolist(), "rpy": rpy(qf)}


def _save(env, notes, mode):
    if NOTES:
        Path(NOTES).mkdir(parents=True, exist_ok=True)
        (Path(NOTES) / f"{env.ep.difficulty}_seed{env.ep.seed}_{mode}.json").write_text(
            json.dumps(notes, default=float, indent=1))


def _run(env, mode, body):
    notes = {"tier": env.ep.difficulty, "seed": env.ep.seed, "mode": mode}
    t0 = time.time()
    try:
        body(env, notes)
    finally:
        notes["sim_t"], notes["wall_s"] = env.time, time.time() - t0
        _save(env, notes, mode)


# ------------------------------------------------------------------ entry points
def solve(env):
    def body(env, notes):
        S = prepare(env, notes)
        heavy = test_lift(env, S, notes)
        log("heavy side from the wrist torque:", "+y" if heavy > 0 else "-y")
        lift_out(env, S, heavy, notes, check=True)
        place(env, S, notes)
        put_down(env, S, notes)
        env.wait(0.5)
    _run(env, "oracle", body)


def solve_direct(env):
    """Fork centred under the tray, lifted 20 mm (1 mm per 0.1 s), held."""
    def body(env, notes):
        S = prepare(env, notes)
        F = S["F"]
        tilts = []
        for k in range(1, 21):
            F.open_loop([S["xin"], S["yc"], S["z_in"] + k * 1e-3], 0.1)
            tilts.append((k, rpy(C.pose(env, "Tray")[1])[3]))
        env.wait(1.5)
        tilts.append(("hold", rpy(C.pose(env, "Tray")[1])[3]))
        notes["direct_tilt"] = tilts
    _run(env, "direct", body)


def solve_sweep(env):
    """The oracle up to the set-down; then the tines, raised 12 mm above the plate, are run into the
    crucibles: must exceed `knock`."""
    def body(env, notes):
        S = prepare(env, notes)
        heavy = test_lift(env, S, notes)
        lift_out(env, S, heavy, notes, check=True)
        place(env, S, notes)
        P = env.ep.params
        F = S["F"]
        pf, _ = C.pose(env, "Fork")
        ptr, _ = C.pose(env, "Tray")
        z = P["stand_rail_top_z"] + 2 * P["tray_half"][2] + 0.012 - TINE_T      # tine tops 12 mm above the plate
        F.to([pf[0], pf[1], z], 1.0, iters=1)
        # forward and a little toward the tray's light side: the tines run into the crucibles on
        # either side of the offset (a diagonal toward the rest misses them when the fork sits at +y)
        F.to([pf[0] + 0.16, pf[1] - S["side"] * 0.04, z], 3.0, settle=0.5, iters=0)
        p2, _ = C.pose(env, "Tray")
        notes["sweep"] = {"tray_moved_mm": float(np.linalg.norm(p2[:2] - ptr[:2]) * 1e3)}
        put_down(env, S, notes)
        env.wait(0.5)
    _run(env, "sweep", body)


def solve_wrong_way(env):
    """The test lift as in solve, then the shift to the OTHER side and the lift, no cross-check."""
    def body(env, notes):
        S = prepare(env, notes)
        heavy = test_lift(env, S, notes)
        lift_out(env, S, -heavy, notes, check=False)
        env.wait(1.0)
    _run(env, "wrong_way", body)
