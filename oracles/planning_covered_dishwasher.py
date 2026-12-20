"""Oracle for planning.covered_dishwasher (oracles/run.py planning.covered_dishwasher --tier medium ...).

Reads the hidden layout (slots, machine front, spot) and the dish poses from the simulator; acts only
through ``move_ee`` / ``set_ee_target`` / ``grip`` / ``wait``. Plan:

1. Plates out, nearest first. Hand horizontal pointing +x, fingers closing along y on the tab
   (TCP 26 mm in front of the slot mark, 60 mm above the deck), squeeze to about 6.5 N, lift 10 mm,
   pull straight out under the roof, rise and turn to 69 deg (1.2 rad) and stand the plate on the
   counter front-left of the machine: a row of spots, the first plate deepest.
2. Glass: picked from its stand with the hand turned -0.55 rad, gripped 35 mm above its centre,
   carried upright into the cleared cavity along a line turned +0.25 rad (toward the robot's left),
   so that the wrist (link 6, which sits 67 mm to the hand's left) stays clear of the front parked
   plate. Set down on the spot (closed loop on the glass pose), released, hand backed out.
3. Plates back, deepest first (the plate parked last is the deepest slot's), each set down with its
   foot on its stripe (closed loop on the plate pose), released, hand backed out.

``solve_direct`` is the obvious plan: the glass carried standing straight through the side lane with
all plates in place. The fingers around the glass meet the side wall's front edge before the glass
enters; pushed on, the squeeze on the glass exceeds the grip limit.
"""
from __future__ import annotations

import math

import numpy as np

import common as C

S2 = 2 ** -0.5
FRONT = np.array([0.0, S2, 0.0, S2])     # hand +z along world +x, fingers along world y, hand x up

TAB_BACK = 0.026        # TCP behind (in front of) the plate frame origin when pinching the tab
TAB_Z = 0.060           # TCP above the deck / counter when pinching the tab
LIFT = 0.010            # plates are lifted this much to slide out / in
PARK_PSI = 1.2          # parked plates turned 69 deg
PARK = [(-0.09, 0.535), (-0.12, 0.46), (-0.149, 0.385)]   # counter spots, first plate out deepest
GLASS_PSI = -0.55       # hand yaw at the stand
GLASS_IN_PSI = 0.25     # hand yaw while carrying the glass into the machine
GLASS_GZ = 0.035        # TCP above the glass centre while held
PLATE_N, GLASS_N = 6.5, 5.5   # squeeze targets (N)

VERBOSE = True
REC: dict = {}


def log(*a):
    if VERBOSE:
        C.log(*a)


def qyaw(psi: float) -> np.ndarray:
    """FRONT turned about world z by psi (the hand points along (cos psi, sin psi, 0))."""
    return C.mat_to_quat(C.rz(psi) @ C.quat_to_mat(FRONT))


def axis(psi: float) -> np.ndarray:
    return np.array([math.cos(psi), math.sin(psi), 0.0])


def mv(env, pos, psi=0.0, speed=0.10, tol=0.003, timeout=2.0, label="") -> float:
    env.move_ee([float(v) for v in pos], qyaw(psi).tolist(), speed=speed, tol=tol, timeout=timeout)
    err = float(np.linalg.norm(C.tcp(env)[0] - np.asarray(pos, float)))
    if err > 0.006:
        log(f"  {label} move to {np.round(pos, 3)} err {err * 1000:.1f} mm")
    return err


def squeeze(env, start: float, target: float, name: str) -> float:
    """Close in 0.8 mm steps from `start` until the grip force reaches `target`."""
    env.grip(start + 0.004, settle_s=0.2)
    f, w = 0.0, start
    for k in range(1, 20):
        w = start - 0.0008 * k
        env.grip(w, settle_s=0.10)
        f = float(C.arm_state(env)["grip_force"])
        if f >= target:
            break
    env.wait(0.15)
    f = float(C.arm_state(env)["grip_force"])
    log(f"  squeeze {name}: width cmd {w:.4f} -> {f:.2f} N")
    return f


def yaw_of(env, name) -> float:
    return C.yaw_of(C.pose(env, name)[1])


def tab_point(origin, psi) -> np.ndarray:
    return np.asarray(origin, float) - TAB_BACK * axis(psi) + [0.0, 0.0, TAB_Z]


def held_offset(env, name) -> np.ndarray:
    """Body position minus TCP position (world), while it is held."""
    return C.pose(env, name)[0] - C.tcp(env)[0]


class Layout:
    def __init__(self, env):
        p = C.params(env)
        self.plates = list(p["plates"])
        self.slots = [np.asarray(s, float) for s in p["slots"]]
        self.fx, self.fy = (float(v) for v in p["machine_front"])
        self.deck = float(p["deck_z"])
        self.gt = np.asarray(p["glass_target"], float)
        self.out_x = self.fx - 0.13          # TCP x with a plate fully out of the machine
        self.turn_x = self.fx - 0.17
        self.hub = np.array([self.fx - 0.15, 0.25, 0.20])


# ------------------------------------------------------------------ plates
def plate_out(env, L: Layout, i: int) -> None:
    name = L.plates[i]
    p0, _ = C.pose(env, name)
    tab = tab_point(p0, 0.0)
    log(f"{name} out: tab {np.round(tab, 3)}")
    mv(env, [L.out_x, tab[1], tab[2]], speed=0.15, label="pre")
    mv(env, tab, speed=0.05, tol=0.002, label="tab")
    f = squeeze(env, 0.010, PLATE_N, name)
    mv(env, tab + [0, 0, LIFT], speed=0.02, label="lift")
    mv(env, [L.out_x, tab[1], tab[2] + LIFT], speed=0.07, label="out")
    mv(env, [L.turn_x, tab[1], 0.20], speed=0.08, label="up")
    mv(env, L.hub, PARK_PSI / 2, speed=0.08, label="hub")
    a = axis(PARK_PSI)
    T = tab_point(np.r_[PARK[i], 0.0], PARK_PSI)
    mv(env, T - 0.06 * a + [0, 0, 0.12], PARK_PSI, speed=0.08, label="park pre")
    mv(env, T + [0, 0, LIFT], PARK_PSI, speed=0.05, label="park")
    mv(env, T + [0, 0, 0.001], PARK_PSI, speed=0.01, tol=0.002, label="park down")
    env.wait(0.2)
    env.grip(0.040, settle_s=0.3)
    mv(env, T - 0.08 * a + [0, 0, 0.03], PARK_PSI, speed=0.06, label="park back")
    p, q = C.pose(env, name)
    REC.setdefault(name, {}).update(out_grip_N=f, park=p.tolist(), park_tilt_deg=_tilt(q))
    log(f"  parked {name} at {np.round(p, 3)} tilt {_tilt(q):.2f}")
    mv(env, L.hub, PARK_PSI / 2, speed=0.12, label="hub")


def plate_back(env, L: Layout, i: int) -> None:
    name = L.plates[i]
    slot = L.slots[i]
    pc, _ = C.pose(env, name)
    psi = yaw_of(env, name)
    a = axis(psi)
    tab = tab_point(pc, psi)
    log(f"{name} back: parked at {np.round(pc, 3)} yaw {math.degrees(psi):.1f}")
    mv(env, L.hub, psi / 2, speed=0.12, label="hub")
    mv(env, tab - 0.08 * a + [0, 0, 0.03], psi, speed=0.10, label="pre")
    mv(env, tab - 0.08 * a, psi, speed=0.06, label="pre lo")
    mv(env, tab, psi, speed=0.04, tol=0.002, label="tab")
    f = squeeze(env, 0.010, PLATE_N, name)
    mv(env, tab + [0, 0, LIFT], psi, speed=0.02, label="lift")
    mv(env, tab - 0.06 * a + [0, 0, 0.12], psi, speed=0.06, label="up")
    mv(env, L.hub, psi / 2, speed=0.08, label="hub")
    tz = L.deck + TAB_Z
    mv(env, [L.turn_x, slot[1], 0.20], 0.0, speed=0.08, label="front")
    mv(env, [L.out_x, slot[1], tz + LIFT], 0.0, speed=0.06, label="in front")
    above = np.array([slot[0] - TAB_BACK, slot[1], tz + LIFT + 0.001])
    mv(env, above, 0.0, speed=0.06, tol=0.002, label="over slot")
    env.wait(0.2)
    off = held_offset(env, name)                     # plate origin - TCP
    goal = np.array([slot[0] - off[0], slot[1] - off[1], above[2]])
    mv(env, goal, 0.0, speed=0.02, tol=0.0015, label="correct")
    down = goal.copy()
    down[2] = L.deck - off[2] + 0.001                # plate foot 1 mm above the deck
    mv(env, down, 0.0, speed=0.01, tol=0.0015, label="down")
    env.wait(0.2)
    env.grip(0.040, settle_s=0.3)
    mv(env, [L.out_x, slot[1], down[2] + 0.01], 0.0, speed=0.06, label="back out")
    p, q = C.pose(env, name)
    REC.setdefault(name, {}).update(back_grip_N=f, err_xy_mm=float(np.linalg.norm(p[:2] - slot) * 1000),
                                    tilt_deg=_tilt(q), yaw_deg=math.degrees(C.yaw_of(q)))
    log(f"  {name} in slot: xy err {REC[name]['err_xy_mm']:.1f} mm tilt {_tilt(q):.2f} yaw {REC[name]['yaw_deg']:.2f}")


# ------------------------------------------------------------------ glass
def glass_pick(env) -> float:
    g, _ = C.pose(env, "Glass")
    a = axis(GLASS_PSI)
    mv(env, g - 0.12 * a + [0, 0, GLASS_GZ], GLASS_PSI, speed=0.15, label="glass pre")
    mv(env, g + [0, 0, GLASS_GZ], GLASS_PSI, speed=0.05, tol=0.002, label="glass")
    f = squeeze(env, 0.058, GLASS_N, "Glass")
    mv(env, g + [0, 0, GLASS_GZ + 0.025], GLASS_PSI, speed=0.02, label="glass up")
    mv(env, g - 0.12 * a + [0, 0, GLASS_GZ + 0.025], GLASS_PSI, speed=0.08, label="glass back")
    return f


def glass_in(env, L: Layout) -> None:
    d = axis(GLASS_IN_PSI)
    tz = L.gt[2] + GLASS_GZ + 0.006
    spot = np.array([L.gt[0], L.gt[1], tz])
    entry = spot - (L.gt[0] - L.fx + 0.10) / math.cos(GLASS_IN_PSI) * d
    mv(env, entry, GLASS_IN_PSI, speed=0.10, label="entry")
    mv(env, spot, GLASS_IN_PSI, speed=0.06, tol=0.002, label="spot")
    env.wait(0.2)
    off = held_offset(env, "Glass")
    goal = np.array([L.gt[0] - off[0], L.gt[1] - off[1], tz])
    mv(env, goal, GLASS_IN_PSI, speed=0.02, tol=0.0015, label="correct")
    down = goal.copy()
    down[2] = L.gt[2] - off[2] + 0.001
    mv(env, down, GLASS_IN_PSI, speed=0.01, tol=0.0015, label="down")
    env.wait(0.2)
    env.grip(0.075, settle_s=0.3)
    mv(env, entry + [0, 0, down[2] - tz], GLASS_IN_PSI, speed=0.08, label="back out")
    p, q = C.pose(env, "Glass")
    REC["Glass"] = {"err_xy_mm": float(np.linalg.norm(p[:2] - L.gt[:2]) * 1000), "tilt_deg": _tilt(q)}
    log(f"glass on the spot: xy err {REC['Glass']['err_xy_mm']:.1f} mm tilt {_tilt(q):.2f}")


def _tilt(q) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, C.quat_to_mat(q)[2, 2]))))


# ------------------------------------------------------------------ entry points
def solve(env):
    L = Layout(env)
    env.grip(0.08, settle_s=0.2)
    for i in range(len(L.plates)):                   # nearest first
        plate_out(env, L, i)
    fg = glass_pick(env)
    REC["glass_grip_N"] = fg
    glass_in(env, L)
    for i in reversed(range(len(L.plates))):         # deepest first
        plate_back(env, L, i)
    mv(env, [L.fx - 0.16, L.fy - 0.10, 0.25], 0.0, speed=0.12, label="away")
    env.wait(0.3)
    log(f"done at t = {env.time:.1f} s", REC)


def solve_direct(env):
    """The obvious plan: carry the glass standing straight through the lane beside the plates."""
    L = Layout(env)
    p = C.params(env)
    side = int(p["lane_side"])
    lane_y = L.fy + side * (p["cavity"][1] / 2 - 0.040)          # centre of the 80 mm lane
    env.grip(0.08, settle_s=0.2)
    glass_pick(env)
    tz = L.gt[2] + GLASS_GZ + 0.006
    mv(env, [L.fx - 0.12, lane_y, tz], 0.0, speed=0.10, label="lane entry")
    log(f"direct: into the lane at y = {lane_y:.3f}")
    env.move_ee([float(L.gt[0]), float(lane_y), float(tz)], FRONT.tolist(), speed=0.03, tol=0.003, timeout=15.0)
    log("direct: stopped with the TCP at", np.round(C.tcp(env)[0], 3), "glass at", np.round(C.pose(env, "Glass")[0], 3))
    env.wait(0.5)
