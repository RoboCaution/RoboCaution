"""Oracle for timing.conveyor_kitting (oracles/run.py timing.conveyor_kitting --tier hard --seeds 9001 ...).

Reads the hidden stream (speeds, carriers, pockets, colours) from the episode and the jar poses from
the simulator; acts only through set_ee_target / set_gripper / step:

1. Plan: pockets in order of their deadline (the time they leave reach); for each, the earliest jar
   of the pocket's colour that can be picked after the previous cycle, with the pick inside the far
   line's reach window and the place inside the near line's (depth-first over the jar choices).
2. Pick: carry the hand over the jar on a blend onto its moving position, track it from above (lead
   for the controller lag plus an integral correction on the measured error), descend, close to a
   width that gives ~8 N while tracking, lift while still moving with the line.
3. Place: carry the jar over its pocket, track the pocket with the JAR (not the TCP: the jar sits
   off-centre in the hand by up to ~1.5 mm, more than half the hard tier's 2 mm fit), wait until
   the jar is centred, lower it until its base is ~2 mm above the pocket floor, open while
   tracking, rise while tracking.

``solve_direct`` is the obvious plan: go to where a needed jar is seen, descend, stop and close. The
line carries the jar away while the hand comes down; the stationary fingers stand in the path of
the jars behind it and push them over.
"""
from __future__ import annotations

import math
import os

import numpy as np

import common as C

Q_X = C.hand_down(math.pi / 2)          # hand down, fingers opening along world x (across the far line)
GRASP_DZ = 0.035                        # TCP above the jar base when gripping
GRIP_W = 0.048                          # commanded width: ~8 N on the 56 mm jar
OPEN_W = 0.080
RELEASE_W = 0.072
Z_HOVER = 0.205                         # TCP height when moving between the lines (fingertips ~6 cm above the lids)
VERBOSE = os.environ.get("CK_QUIET", "0") != "1"

# per tier: phase durations (s), reach windows used by the planner (y, m)
# per tier: phase durations (s); *_x: the most a phase may be extended while waiting for its
# precision condition (the planner counts them in full); reach windows used by the planner (y, m)
TIMING = {
    "medium": dict(transfer_min=1.0, v_transfer=0.35, hover=0.3, hover_x=0.2, descend=0.7, settle=0.1,
                   settle_x=0.1, close=0.4, center=0.1, center_x=0.1, lift=0.55,
                   hover_place=0.3, hover_place_x=0.4, lower=0.5, lower_x=0.3, insert=0.5, down=0.1,
                   down_x=0.2, release=0.25, rise=0.4, lead=0.10,
                   reach_far=(-0.42, 0.45), reach_near=(-0.50, 0.50)),
    "hard": dict(transfer_min=0.9, v_transfer=0.40, hover=0.25, hover_x=0.2, descend=0.6, settle=0.1,
                 settle_x=0.1, close=0.35, center=0.1, center_x=0.1, lift=0.5,
                 hover_place=0.3, hover_place_x=0.4, lower=0.5, lower_x=0.3, insert=0.5, down=0.1,
                 down_x=0.2, release=0.25, rise=0.4, lead=0.10,
                 reach_far=(-0.42, 0.45), reach_near=(-0.50, 0.50)),
}
TIMING["easy"] = TIMING["medium"]
PICK_PHASES = ("hover", "hover_x", "descend", "settle", "settle_x", "close", "center", "center_x", "lift")
PLACE_PHASES = ("hover_place", "hover_place_x", "lower", "lower_x", "insert", "down", "down_x", "release", "rise")
K_INT = 0.05                            # integral gain on the tracked point's xy error (per control step)


# Demonstration videos (--video): the engine's default views frame every body, and this scene's stream
# reaches far behind the cell walls, so they show a wall. With CK_VIDEO_VIEWS=1 the views named
# iso / front / top / closeup look at the two lines instead (eye, target; world frame).
CK_VIEWS = {
    "iso": ((-0.30, 0.74, 0.72), (0.04, -0.20, 0.06)),       # spec review view three_quarter: down both lines
    "front": ((-0.60, 0.0, 1.70), (0.04, 0.0, 0.05)),        # the agent's `forward` camera position
    "top": ((0.05, 0.0, 1.30), (0.05, 0.0, 0.05)),           # straight down over both lines
    "closeup": ((-0.22, 0.45, 0.36), (0.08, 0.02, 0.08)),    # spec review view closeup
}
if os.environ.get("CK_VIDEO_VIEWS") == "1":
    try:
        import robocaution.engines.isaaclab.video as _video
        _orig_eye_target = _video.eye_target
        _video.eye_target = lambda ep, view: (np.array(CK_VIEWS[view][0]), np.array(CK_VIEWS[view][1])) \
            if view in CK_VIEWS else _orig_eye_target(ep, view)
    except ImportError:                                       # not inside the simulator
        pass


def log(*a):
    if VERBOSE:
        C.log(*a)


def smooth(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * u * (10 - 15 * u + 6 * u * u)


# ------------------------------------------------------------------ the stream (hidden params)
class Stream:
    def __init__(self, p: dict):
        self.p = p
        self.v_in, self.v_out = float(p["v_in"]), float(p["v_out"])
        self.far_x, self.near_x = float(p["far_x"]), float(p["near_x"])
        self.jar_z = float(p["jar_base_z"])
        self.floor_z = float(p["pocket_floor_z"])
        self.jars = {j["name"]: j for j in p["stream"]}
        self.pockets = {q["name"]: q for q in p["pockets"]}

    def jar_y(self, name: str, t: float) -> float:
        k = self.jars[name]["carrier"]
        return float(self.p["train_y0"] + k * self.p["carrier_pitch"] - self.v_in * t)

    def pocket_y(self, name: str, t: float) -> float:
        return float(self.pockets[name]["y0"] + self.v_out * t)


def plan(st: Stream, tm: dict, t_now: float, tcp_xy, pockets=None, used=frozenset()) -> list[dict] | None:
    """Cycles [{pocket, jar, t_pick (hand over the jar), t_place (hand over the pocket)}] for every
    pocket in ``pockets`` (default all) with jars not in ``used``, or None. Durations are the phase times of ``tm``; a transfer takes
    max(transfer_min, distance / v_transfer)."""
    far_lo, far_hi = tm["reach_far"]
    near_lo, near_hi = tm["reach_near"]
    pick_dur = sum(tm[k] for k in PICK_PHASES)
    place_dur = sum(tm[k] for k in PLACE_PHASES)

    def transfer(d):
        return max(tm["transfer_min"], d / tm["v_transfer"])

    def cycle(t_free, xy, jar, pocket):
        # pick: the hand arrives over the jar at ta; the jar must stay in [far_lo, far_hi] until ta + pick_dur
        y_hi_t = (st.jar_y(jar, 0.0) - far_hi) / st.v_in            # time the jar enters reach
        y_lo_t = (st.jar_y(jar, 0.0) - far_lo) / st.v_in            # ... and leaves it
        ta = t_free + transfer(math.hypot(st.far_x - xy[0], st.jar_y(jar, t_free + 1.0) - xy[1]))
        ta = max(ta, y_hi_t)
        if ta + pick_dur > y_lo_t:
            return None
        te = ta + pick_dur
        yj = st.jar_y(jar, te)
        # place: hand over the pocket at tb; the pocket must stay in [near_lo, near_hi] until tb + place_dur
        p_in = (near_lo - st.pockets[pocket]["y0"]) / st.v_out
        p_out = (near_hi - st.pockets[pocket]["y0"]) / st.v_out
        tb = te + transfer(math.hypot(st.near_x - st.far_x, st.pocket_y(pocket, te + 1.0) - yj))
        tb = max(tb, p_in)
        if tb + place_dur > p_out:
            return None
        tf = tb + place_dur
        return {"pocket": pocket, "jar": jar, "t_pick": ta, "t_place": tb, "t_end": tf,
                "xy_end": (st.near_x, st.pocket_y(pocket, tf))}

    order = sorted(pockets if pockets is not None else st.pockets, key=lambda n: ((near_hi - st.pockets[n]["y0"]) / st.v_out, n))

    def dfs(i, t_free, xy, used):
        if i == len(order):
            return []
        pk = order[i]
        cands = [j for j, d in st.jars.items() if d["color"] == st.pockets[pk]["color"] and j not in used]
        opts = []
        for j in cands:
            c = cycle(t_free, xy, j, pk)
            if c is not None:
                opts.append(c)
        for c in sorted(opts, key=lambda c: (c["t_end"], c["jar"])):
            rest = dfs(i + 1, c["t_end"], c["xy_end"], used | {c["jar"]})
            if rest is not None:
                return [c, *rest]
        return None

    return dfs(0, t_now, tcp_xy, frozenset(used))


# ------------------------------------------------------------------ motion through the public commands
class Arm:
    def __init__(self, env, st: Stream, tm: dict):
        self.env, self.st, self.tm = env, st, tm
        self.dt = env.control_dt
        self.lead = tm["lead"]
        self.corr = np.zeros(2)
        self.report = {}

    def tcp(self):
        return C.tcp(self.env)[0]

    def jar(self, name):
        return C.pose(self.env, name)[0]

    def fingers(self):
        """xy midpoint of the two finger links (the reported TCP is ~1-2 mm off it at the grasp pose)."""
        r = self.env.get_state()["robots"]["robot"]
        n, P = r["link_names"], r["link_pos"]
        return (np.asarray(P[n.index("panda_leftfinger")][:2]) + np.asarray(P[n.index("panda_rightfinger")][:2])) / 2

    def cmd(self, xyz):
        self.env.set_ee_target([float(v) for v in xyz], Q_X.tolist())
        self.env.step()

    def phase(self, dur, ref, target, z_of, start=None, integ=True, until=None, max_extra=0.0, grip=None):
        """Run one phase of ``dur`` seconds (extended by up to ``max_extra`` until ``until()`` holds).

        ref()        current xy of the tracked point (TCP or the gripped jar)
        target(t)    desired xy of that point at time t
        z_of(u)      TCP z at phase progress u in [0, 1]
        start        xy of the point at the phase start: blend from it onto the moving target
        The TCP command is target(t + lead) + (tcp - ref) + integral correction (on target - ref)."""
        if grip is not None:
            self.env.set_gripper(grip)
        t0 = self.env.time
        n = max(1, int(round(dur / self.dt)))
        k, extra = 0, 0
        while True:
            t = self.env.time
            u = min(1.0, (t + self.dt - t0) / dur)
            tgt_lead = np.asarray(target(t + self.lead))
            if start is not None:
                s = smooth(min(1.0, (t + self.lead - t0) / dur))
                tgt_lead = np.asarray(start) + s * (tgt_lead - np.asarray(start))
            tcp = self.tcp()
            r = np.asarray(ref())
            off = tcp[:2] - r
            if integ and (start is None or u >= 1.0):
                self.corr += K_INT * (np.asarray(target(t)) - r)
                self.corr = np.clip(self.corr, -0.01, 0.01)
            xy = tgt_lead + off + (self.corr if integ else 0.0)
            self.cmd([xy[0], xy[1], z_of(u)])
            k += 1
            if k >= n:
                if until is None or until() or extra * self.dt >= max_extra:
                    break
                extra += 1

    def err(self, ref, target):
        return float(np.linalg.norm(np.asarray(target(self.env.time)) - np.asarray(ref())))

    # ---------------------------------------------------------------- pick
    def pick(self, jar: str, t_arrive: float) -> bool:
        st, tm, env = self.st, self.tm, self.env
        zg = st.jar_z + GRASP_DZ
        tcp0 = self.tcp()
        dur = max(0.4, t_arrive - env.time)
        z0 = tcp0[2]
        dy = self.jar(jar)[1] - st.jar_y(jar, env.time)        # the jar's place in its recess (frozen)
        jar_xy = lambda t: (st.far_x, st.jar_y(jar, t) + dy)
        seat_xy = lambda t: (st.far_x, st.jar_y(jar, t))       # the carrier's centre
        tcp_ref = lambda: self.tcp()[:2]
        fing = self.fingers
        jar_ref = lambda: self.jar(jar)[:2]
        env.set_gripper(OPEN_W)
        self.corr[:] = 0.0
        self.phase(dur, tcp_ref, jar_xy, lambda u: z0 + (Z_HOVER - z0) * smooth(2 * u), start=tcp0[:2], integ=False)
        # from here on the finger midpoint is what has to be over the jar
        self.phase(tm["hover"], fing, jar_xy, lambda u: Z_HOVER,
                   until=lambda: self.err(fing, jar_xy) < 0.001, max_extra=tm["hover_x"])
        self.phase(tm["descend"], fing, jar_xy, lambda u: Z_HOVER + (zg - Z_HOVER) * smooth(u))
        self.phase(tm["settle"], fing, jar_xy, lambda u: zg, until=lambda: self.err(fing, jar_xy) < 0.0008,
                   max_extra=tm["settle_x"])
        e_close = 1000 * self.err(fing, jar_xy)
        self.phase(tm["close"], fing, jar_xy, lambda u: zg, grip=GRIP_W)
        f = float(C.arm_state(env)["grip_force"])
        # gripped: centre the jar in its recess, then lift it straight out while moving with the carrier
        self.phase(tm["center"], jar_ref, seat_xy, lambda u: zg, until=lambda: self.err(jar_ref, seat_xy) < 0.0004,
                   max_extra=tm["center_x"])
        self.phase(tm["lift"], jar_ref, seat_xy, lambda u: zg + (Z_HOVER - zg) * smooth(u))
        lifted = self.jar(jar)[2] - st.jar_z
        log(f"t={env.time:5.2f} picked {jar}: finger-jar error at close {e_close:.2f} mm, grip {f:.1f} N, "
            f"lifted {1000 * lifted:.0f} mm")
        return lifted > 0.05

    # ---------------------------------------------------------------- place
    def place(self, jar: str, pocket: str, t_arrive: float) -> None:
        st, tm, env = self.st, self.tm, self.env
        jar_ref = lambda: self.jar(jar)[:2]
        pk_xy = lambda t: (st.near_x, st.pocket_y(pocket, t))
        j0 = self.jar(jar)
        hand_off = self.tcp()[2] - j0[2]                        # TCP above the jar base
        z_carry = Z_HOVER
        ring_top = st.floor_z + 0.008
        z_above = ring_top + 0.006 + hand_off                  # jar base 6 mm above the pocket's rim
        z_release = st.floor_z + 0.002 + hand_off
        dur = max(0.4, t_arrive - env.time)
        self.corr[:] = 0.0
        self.phase(dur, jar_ref, pk_xy, lambda u: z_carry, start=j0[:2], integ=False)
        self.phase(tm["hover_place"], jar_ref, pk_xy, lambda u: z_carry,
                   until=lambda: self.err(jar_ref, pk_xy) < 0.0008, max_extra=tm["hover_place_x"])
        self.phase(tm["lower"], jar_ref, pk_xy, lambda u: z_carry + (z_above - z_carry) * smooth(u),
                   until=lambda: self.err(jar_ref, pk_xy) < 0.0006, max_extra=tm["lower_x"])
        e_in = 1000 * self.err(jar_ref, pk_xy)
        self.phase(tm["insert"], jar_ref, pk_xy, lambda u: z_above + (z_release - z_above) * smooth(u))
        # wait until the jar base is (nearly) down, then open while tracking
        self.phase(tm["down"], jar_ref, pk_xy, lambda u: z_release,
                   until=lambda: self.jar(jar)[2] - st.floor_z < 0.004, max_extra=tm["down_x"])
        e_rel = 1000 * self.err(jar_ref, pk_xy)
        dz = 1000 * (self.jar(jar)[2] - st.floor_z)
        self.phase(tm["release"], jar_ref, pk_xy, lambda u: z_release, grip=RELEASE_W)
        tcp_ref = lambda: self.tcp()[:2]
        rel = self.tcp()[:2] - np.asarray(pk_xy(env.time))
        tcp_xy = lambda t: np.asarray(pk_xy(t)) + rel
        self.corr[:] = 0.0
        self.phase(tm["rise"], tcp_ref, tcp_xy, lambda u: z_release + (Z_HOVER - z_release) * smooth(u), integ=False)
        log(f"t={env.time:5.2f} placed {jar} in {pocket}: jar error before insert {e_in:.2f} mm, at release "
            f"{e_rel:.2f} mm, base {dz:.1f} mm above the floor")


def solve(env):
    p = env.ep.params
    st = Stream(p)
    tm = TIMING[env.ep.difficulty]
    arm = Arm(env, st, tm)
    env.set_gripper(OPEN_W)
    placed, used = [], set()
    while len(placed) < len(st.pockets):
        rest = [n for n in st.pockets if n not in placed]
        cycles = plan(st, tm, env.time + 0.1, arm.tcp()[:2], rest, used)
        if cycles is None:
            log(f"t={env.time:.2f} no plan left for {rest}; stopping")
            break
        if not placed:
            for c in cycles:
                log(f"plan {c['jar']} ({st.jars[c['jar']]['color']}) -> {c['pocket']}: over jar {c['t_pick']:.1f} s, "
                    f"over pocket {c['t_place']:.1f} s, done {c['t_end']:.1f} s")
        c = cycles[0]
        if c["t_pick"] - env.time > tm["transfer_min"] + 0.5:          # idle: wait, then go
            env.wait(c["t_pick"] - env.time - tm["transfer_min"] - 0.3)
        used.add(c["jar"])
        if not arm.pick(c["jar"], c["t_pick"]):
            log(f"pick of {c['jar']} failed")
            continue
        if c["t_place"] - env.time > tm["transfer_min"] + 0.5:         # the pocket is not in reach yet
            env.wait(c["t_place"] - env.time - tm["transfer_min"] - 0.3)
        arm.place(c["jar"], c["pocket"], max(c["t_place"], env.time + tm["transfer_min"]))
        placed.append(c["pocket"])
    # park clear of both lines
    p0 = arm.tcp()
    C.move_timed(env, [-0.25, p0[1] * 0.5, 0.35], Q_X, duration=1.2)
    env.wait(0.3)


def solve_direct(env):
    """The obvious plan: look where a needed jar is, move the hand over it, take a fresh look, go
    straight down onto where the jar is now (the default top-down grasp, fingers along the line),
    stop at grasp height and close, lift; if nothing was caught, try again with the next needed jar
    (up to three). The jar keeps moving during the ~1 s descent, so the downstream finger comes down
    on its lid or the stopped fingers stand in the path of the jars behind it."""
    p = env.ep.params
    st = Stream(p)
    q = C.HAND_DOWN
    env.set_gripper(OPEN_W)
    for s in p["schedule"][:3]:
        jar = s["jar"]
        env.wait(max(0.02, s["start"] - env.time))
        seen = C.pose(env, jar)[0]
        log(f"t={env.time:.2f} {jar} seen at y={seen[1]:.3f}")
        C.move_line(env, [seen[0], seen[1], Z_HOVER], q, speed=0.3, timeout=1.0)
        seen = C.pose(env, jar)[0]
        log(f"t={env.time:.2f} {jar} seen at y={seen[1]:.3f}; going down")
        C.move_line(env, [seen[0], seen[1], st.jar_z + GRASP_DZ], q, speed=0.1, timeout=1.0)
        env.grip(GRIP_W, settle_s=0.6)
        C.move_line(env, [seen[0], seen[1], Z_HOVER], q, speed=0.1, timeout=1.0)
        held = float(C.arm_state(env)["grip_force"]) > 3.0
        log(f"t={env.time:.2f} {'holding a jar' if held else 'missed'}")
        if held:
            break
        env.set_gripper(OPEN_W)
    env.wait(2.0)
