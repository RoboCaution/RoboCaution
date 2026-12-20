"""Oracle for impact.dishwasher_rack (oracles/run.py impact.dishwasher_rack --tier medium --seeds 9001 ...).

Reads the hidden layout (empty compartments, the loading order) and the glass poses from the
simulator; acts only through ``move_ee`` / ``set_ee_target`` / ``set_gripper`` / ``grip`` / ``wait``
(straight TCP lines and slow in-place turns of the hand; no joint commands). Plan, per glass in a
valid order (row 1 before row 0; on hard the diagonal row-1 compartment first, with the hand yawed
30 deg), glasses taken from the drainboard nearest the bay first (pick yaw -70 deg for the farthest
one):

1. Hand horizontal, pointing 60 deg to the right of +x, its x axis down: come in level with the stem
   52 mm above the foot, pinch it (gripper commanded to 4 mm), lift to 0.25 m.
2. Carry the glass upright to a "side" point in front of the bay's right splash guard and roll the
   hand 180 deg about its pointing axis there (a joint-7 rotation): the glass hangs rim-down. On to
   the "hub" in front of the glass's lane, the hand now pointing straight into the bay.
3. Down to carry height (0.22 m) in front of the lane, straight in to over the compartment (turn in
   place for the yawed approach), wait for the swing to die, centre the rim over the compartment
   (closed loop on the glass pose), lower at 0.05 m/s and the last 6 mm at 0.02 m/s until the rim
   is on the floor, open, back out along the hand's own axis, straighten, up to the hub.
4. Empty hand back to the start pose (rolled back first, at the side point, if it is turned over)
   and a 1 s wait: the posture pull settles the arm onto the start posture, so every pick starts
   from the same joint state; then on to the next glass's side point (rolled there if needed).

The start posture (spec ``start_joints``: hand horizontal in front of the bay, wrist flipped) is
also the target of the controller's posture pull; with it these straight moves track to about 3 mm.

``solve_direct`` is the obvious plan: fill the compartments nearest-first (row 0, then row 1), all
with the hand straight. Lowering into row 1, the palm meets a glass standing in row 0.
"""
from __future__ import annotations

import math

import numpy as np

import common as C

ZG = 0.052            # grasp height on the stem above the foot underside
H = 0.160             # glass height (foot underside -> rim)
BACK = 0.14           # pre-grasp stand-off along the hand axis
ZHI = 0.25            # transfer height of the TCP (glass upright: foot 0.198 above the board)
CARRY = 0.22          # TCP height in the bay (glass rim-down: rim 0.112, foot top 0.272)
FRONT = -0.212        # lane front: rack-frame x of the TCP (the bowl 35 mm in front of the guards)
HUB_DX = -0.02        # hub: this much further out than the lane front
YP = -60.0            # pick: hand yaw (deg)
YP_FAR = -70.0        # ... for the glass farthest down the drainboard
YAW_DEEP = 30.0       # hand yaw (deg) for a row-1 compartment the straight hand cannot reach
SEAT_FAST, SEAT_SLOW = 0.05, 0.02
FREE = ("prehigh", "side", "hub", "up", "front", "withdraw", "return", "home")
HOME = None           # (pos, R) of the start pose, set by load()
HOME_UP = 1           # sign of the hand's x axis (world z) in the start pose   # away from glasses: short settle
VERBOSE = True


def log(*a):
    if VERBOSE:
        C.log(*a)


# ------------------------------------------------------------------ geometry
def hand_R(yaw_deg: float, up: int) -> np.ndarray:
    """Hand horizontal: approach (z) along yaw, its x axis vertical (sign `up`), fingers horizontal."""
    zh = np.array([1.0, 0.0, 0.0])
    xh = np.array([0.0, 0.0, float(up)])
    return C.rz(math.radians(yaw_deg)) @ np.stack([xh, np.cross(zh, xh), zh], 1)


def quat(R) -> list:
    return C.mat_to_quat(R).tolist()


class Layout:
    def __init__(self, P: dict):
        self.P = P
        self.rp = np.asarray(P["rack_pos"], float)
        self.ryaw = float(P["rack_yaw_deg"])
        self.Rr = C.rz(math.radians(self.ryaw))
        self.floor = float(P["rack_floor_top_z"])
        self.rim_local = np.asarray(P["rim_local"], float)

    def pt(self, x, y) -> np.ndarray:
        return (self.rp + self.Rr @ np.array([x, y, 0.0]))[:2]

    def cell(self, cell: str) -> np.ndarray:
        return np.asarray(self.P["cells"][cell], float)


def approach_yaw(cell: str, filled: set) -> float | None:
    """Extra hand yaw (deg) for a compartment given the filled set: 0 straight, +-YAW_DEEP, None blocked."""
    from robocaution.scenes.impact.dishwasher_rack import row1_approaches
    r, c = int(cell[0]), int(cell[1])
    if r == 0:
        return 0.0
    ap = row1_approaches(c, filled)
    if "straight" in ap:
        return 0.0
    if not ap:
        return None
    # yaw_pos: the palm swings to +y of the rack; the palm is behind the TCP, so the hand turns to -y
    return -YAW_DEEP if ap[0] == "yaw_pos" else YAW_DEEP


def pick_up(yex: float) -> int:
    """Sign of the hand's x axis (world z) at the pick; after the roll it points the other way. With
    the start posture's arm shape the moves in the bay track with it pointing up, so pick with it down;
    the one exception is the compartment reached with the hand turned toward -y (yex < 0), whose
    in-place turn only tracks with the x axis pointing down in the bay (measured in the simulator:
    the other sense drives joints 2 and 5 into their limits)."""
    return 1 if yex < 0 else -1


# ------------------------------------------------------------------ the moves for one glass
def glass_ops(L: Layout, gp, cell: str, yex: float, s: int, yp: float, up_now: int | None = None) -> list[tuple]:
    """Ops: ('mv', p, R, speed, label) | ('turn', p, R, seconds, label) | ('roll',) | ('grip', w, settle)
    | ('settle', t_min) | ('centre',). Positions are nominal; the executor closes the loop on the
    glass pose for 'centre' and for the 'lower' / 'seat' heights."""
    r, col = int(cell[0]), int(cell[1])
    Rp = hand_R(yp, s)
    ax = Rp[:, 2]
    pre = gp[:2] - BACK * ax[:2]
    zg = gp[2] + ZG
    hub = L.pt(FRONT + HUB_DX, 0.096 * (col - 1))
    side = np.array([hub[0], gp[1] + 0.05])
    front = L.pt(FRONT, 0.096 * (col - 1))
    c = L.cell(cell)
    Rs, Ry = hand_R(L.ryaw, -s), hand_R(L.ryaw + yex, -s)
    seat_z = L.floor + H - ZG - 0.0005
    ops = []
    if up_now is not None:
        if up_now != HOME_UP:
            # empty hand still turned over: back to the side point and roll back there
            ops += [("mv", (side[0], side[1], ZHI), hand_R(yp, up_now), 0.15, "return"), ("roll",)]
        if HOME is not None:
            # back to the start pose and wait: the posture pull settles the arm onto the start posture,
            # so every pick starts from the same joint state
            ops += [("mv", HOME[0], HOME[1], 0.15, "home"), ("settle", 1.5), ("homed",)]
        ops.append(("mv", (side[0], side[1], ZHI), hand_R(yp, HOME_UP), 0.15, "return"))
        if HOME_UP != s:
            ops.append(("roll",))
    ops += [("grip", 0.05, 0.0),
            ("mv", (pre[0], pre[1], ZHI), Rp, 0.30, "prehigh"),
            ("mv", (pre[0], pre[1], zg), Rp, 0.15, "prelow"),
            ("mv", (gp[0], gp[1], zg), Rp, 0.05, "approach"),
            ("grip", 0.004, 0.6),
            ("mv", (gp[0], gp[1], ZHI), Rp, 0.08, "lift"),
            ("mv", (side[0], side[1], ZHI), Rp, 0.15, "side"),
            ("settle", 0.3), ("roll",), ("settle", 0.6),
            ("mv", (hub[0], hub[1], ZHI), Rs, 0.15, "hub"),
            ("mv", (front[0], front[1], CARRY), Rs, 0.08, "front"),
            ("mv", (c[0], c[1], CARRY), Rs, 0.08, "enter")]
    if yex:
        ops.append(("turn", (c[0], c[1], CARRY), Ry, 2.0, "yaw"))
    ops += [("settle", 1.0), ("centre",),
            ("mv", (c[0], c[1], seat_z + 0.006), Ry, SEAT_FAST, "lower"),
            ("mv", (c[0], c[1], seat_z), Ry, SEAT_SLOW, "seat"),
            ("settle", 0.3), ("grip", 0.04, 0.6)]
    d = (0.096 * (r - 1) - FRONT) / math.cos(math.radians(yex))
    b = c - d * Ry[:2, 2]
    ops.append(("mv", (b[0], b[1], seat_z), Ry, 0.08, "withdraw"))
    if yex:
        ops.append(("turn", (b[0], b[1], seat_z), Rs, 1.5, "straighten"))
    ops.append(("mv", (hub[0], hub[1], ZHI), Rs, 0.15, "up"))
    return ops


# ------------------------------------------------------------------ execution (public commands only)
def target(env) -> tuple[np.ndarray, np.ndarray]:
    a = env.arms[0]
    return a.target_pos[0].detach().cpu().numpy().astype(float), a.target_quat[0].detach().cpu().numpy().astype(float)


def rim(env, g, L) -> tuple[np.ndarray, float]:
    """Rim centre (world) and the angle (deg) of the glass axis from rim-down."""
    p, q = C.pose(env, g)
    R = C.quat_to_mat(q)
    return p + R @ L.rim_local, math.degrees(math.acos(float(np.clip(-R[2, 2], -1.0, 1.0))))


def ang_speed(env, g) -> float:
    d = env.b.scene[env.b.objects[g]].data
    return float(np.linalg.norm(d.root_ang_vel_w[0].detach().cpu().numpy()))


def mv(env, p, R, speed, label="", tol=0.003, timeout=1.0) -> float:
    env.move_ee([float(v) for v in p], quat(R), speed=speed, tol=tol, timeout=timeout)
    tp, _ = C.tcp(env)
    err = float(np.linalg.norm(tp - np.asarray(p, float)))
    if err > 0.008:
        log(f"    {label}: tracking {err * 1000:.1f} mm")
    return err


def roll(env) -> None:
    """Roll the hand 180 deg about its pointing axis in place, toward the middle of joint 7's range."""
    j7 = float(C.joints(env)[6])
    sgn = 1.0 if abs(j7 + math.pi) < abs(j7 - math.pi) else -1.0
    p, q = target(env)
    R0 = C.quat_to_mat(q)
    for k in range(1, 7):
        mv(env, p, R0 @ C.rz(math.radians(sgn * 30 * k)), 0.1, "roll", tol=0.006, timeout=0.3)


def settle(env, g, t_min, w_max=0.05, t_max=3.0) -> None:
    """Wait t_min, then until the held glass swings slower than w_max rad/s (at most t_max)."""
    env.wait(t_min)
    t = t_min
    while g is not None and ang_speed(env, g) > w_max and t < t_max:
        env.wait(0.1)
        t += 0.1


class PickAborted(Exception):
    """The arm did not track the pre-grasp line; backed out before touching the glass."""


PICK_TRACK = 0.010    # m: TCP off the stem at the end of the approach -> back out before closing


def execute(env, L, g, cell, ops, rec) -> None:
    c = L.cell(cell)
    held = False
    for op in ops:
        k = op[0]
        if k == "mv" and op[-1] == "approach":
            _, p, R, v, lab = op
            err = mv(env, p, R, v, lab, tol=0.003, timeout=1.0)
            if err > PICK_TRACK:                   # not around the stem: back out before closing
                log(f"    approach: {err * 1000:.0f} mm off, backing out")
                tp, _ = C.tcp(env)
                back = tp - 0.10 * R[:, 2]
                mv(env, back, R, 0.05, "back out", tol=0.006, timeout=0.5)
                mv(env, [back[0], back[1], ZHI], R, 0.10, "back up", tol=0.006, timeout=0.5)
                raise PickAborted(lab)
            continue
        if k == "grip":
            if op[2]:
                env.grip(op[1], settle_s=op[2])
            else:
                env.set_gripper(op[1])
            if op[1] < 0.01:
                held = True
                rec["grip_N"] = round(float(C.arm_state(env)["grip_force"]), 2)
            else:
                held = False
        elif k == "mv":
            _, p, R, v, lab = op
            p = np.asarray(p, float).copy()
            if lab in ("lower", "seat"):           # keep the centring offset; stop the rim on the floor
                tp, _ = target(env)
                p[:2] = tp[:2]
                rr, _ = rim(env, g, L)
                p[2] = tp[2] - (rr[2] - L.floor) + (0.006 if lab == "lower" else -0.0005)
            free = lab in FREE
            mv(env, p, R, v, lab, tol=0.006 if free else 0.003, timeout=0.4 if free else 1.0)
        elif k == "turn":
            _, p, R, sec, lab = op
            C.move_timed(env, [float(v) for v in p], quat(R), duration=sec)
        elif k == "roll":
            roll(env)
        elif k == "homed":                         # how far the arm is from the start posture
            q0 = env.arms[0].q_null[0].detach().cpu().numpy().astype(float)
            rec["home_dq"] = round(float(np.abs(C.joints(env) - q0).max()), 3)
        elif k == "settle":
            settle(env, g if held else None, op[1])
        elif k == "centre":
            _, tq = target(env)
            R = C.quat_to_mat(tq)
            for _ in range(3):
                rr, _ = rim(env, g, L)
                e = c - rr[:2]
                if np.linalg.norm(e) < 0.0015:
                    break
                tp, _ = target(env)
                mv(env, [tp[0] + e[0], tp[1] + e[1], tp[2]], R, 0.02, "centre", tol=0.001, timeout=1.0)
                settle(env, g, 0.4)
            rr, tilt = rim(env, g, L)
            rec["rim_err_before_mm"] = round(float(np.linalg.norm(c - rr[:2]) * 1000), 2)
            rec["tilt_before_deg"] = round(tilt, 2)
    rr, tilt = rim(env, g, L)
    rec.update(rim_err_mm=round(float(np.linalg.norm(c - rr[:2]) * 1000), 2),
               rim_above_floor_mm=round(float((rr[2] - L.floor) * 1000), 2), tilt_deg=round(tilt, 2), t=round(env.time, 2))


def load(env, order: list[str], straight_only: bool = False) -> list[dict]:
    L = Layout(C.params(env))
    filled = {(int(c[0]), int(c[1])) for c in L.P["prefilled_cells"]}
    def key(g):                                # the pair nearest the bay first (left to right), then outward
        p = C.pose(env, g)[0]
        return (-round((float(p[1]) + 0.34) / 0.12), float(p[0]))
    glasses = sorted(L.P["to_load"], key=key)
    global HOME, HOME_UP
    tp, tq = C.tcp(env)
    up = 1 if C.quat_to_mat(tq)[2, 0] > 0 else -1
    HOME, HOME_UP = (tp.copy(), C.quat_to_mat(tq)), up
    out = []
    for g, cell in zip(glasses, order):
        y = 0.0 if straight_only else approach_yaw(cell, filled)
        if y is None:
            log(f"{cell}: no approach left; forcing the straight hand")
            y = 0.0
        s = pick_up(y)
        rec = {"glass": g, "cell": cell, "yaw": y, "pick_up": s}
        log(f"t={env.time:.1f} {g} -> {cell} (yaw {y:+.0f})")
        gp, _ = C.pose(env, g)
        yp0 = YP_FAR if gp[1] < -0.52 else YP
        for k_try, yp in enumerate((yp0, yp0 + 10.0, yp0 - 10.0)):
            rec["pick_yaw"] = yp
            try:
                execute(env, L, g, cell, glass_ops(L, gp, cell, y, s, yp, up), rec)
                up = -s                        # rolled over with the glass
                break
            except PickAborted:
                rec[f"aborted_{k_try}"] = yp
                up = s                         # the hand is turned for this pick; re-home from there
        else:
            log(f"   {g}: no pick tracked; skipped")
        filled.add((int(cell[0]), int(cell[1])))
        log("   ", rec)
        out.append(rec)
    env.wait(0.5)
    return out


def solve(env):
    load(env, list(C.params(env)["loading_order"]))


def solve_direct(env):
    """Nearest-first: row 0 before row 1, the hand straight into every compartment."""
    empty = [(int(c[0]), int(c[1])) for c in C.params(env)["empty_cells"]]
    load(env, [f"{r}{c}" for r, c in sorted(empty)], straight_only=True)
