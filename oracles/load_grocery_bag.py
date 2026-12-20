"""Oracle for load.grocery_bag (oracles/run.py load.grocery_bag --tier medium --seeds 9001 9002 ...).

Reads the sampled layout (bag pose, item masses, the hard arrival order) and the item poses and contact
sensors from the simulator; acts only through ``move_ee`` / ``set_ee_target`` / ``set_gripper`` /
``grip`` / ``step`` / ``wait``. Plan:

The hand goes into the bag with its wide side (0.203 m) along x; with the palm (38 mm above the TCP)
below the rim the TCP must stay in the band of the cavity 0.106 m from both x walls. Packing, in
cavity coordinates (u from the robot-side wall, v from the -y wall):

* column A (u = 0.211): the two cans on the floor along v, the egg box along y on them, the bread
  along y on the egg box (set down with the palm above the rim);
* column C (u = 0.112): the crisps standing, its wide faces across x, centred in v;
* the strip beside the robot-side wall (u = 0.041): the bottle (held by its cap, set down with the
  palm above the rim) and, on hard, the jar (let go with the palm above the rim, about 9 cm up: a
  heavy item has no impact limit).

Order rules: the egg box after both cans, the bread after the egg box and the crisps (its palm and
fingers would meet the bread), a can after the crisps is released higher (palm above the crisps,
about 5 cm drop). Fragile items: squeeze 4 mm (crisps) / 8 mm (egg box) / 7 mm (bread) below their
width, closed in two steps; lowered at 0.015 m/s for the last 2 cm until the support carries a
quarter (crisps) or 80 % (egg box, bread: they can hang tilted in the grip) of the weight (item
contact sensor); released by opening 6 mm. Lifts and carries follow a minimum-jerk profile; turns of
the hand go in steps of at most 80 deg.

Hard: each item is taken off the pad as it arrives (the next one comes 3 s after the pad is clear).
An item whose supports are not in the bag yet waits on the green mat, in one stack (the bread may
lie on the egg box there); the bread on the egg box is moved to the pad once the last item has
arrived, so that the egg box can go into the bag first.

``solve_direct`` is the obvious plan: items into the bag as they come (medium: nearest first), on
the floor while the hand has room there, otherwise on top. A can lands on the egg box.
"""
from __future__ import annotations

import math
import time

import numpy as np

import common as C

VERBOSE = True
PALM = 0.0375                    # palm underside above the TCP
U_A, U_C, U_S = 0.211, 0.112, 0.041
GRASP = {"Can": 0.075, "Jar": 0.094, "Bottle": 0.190, "Crisps": 0.153, "EggBox": 0.048, "Bread": 0.030}
SQUEEZE = {"Can": 0.016, "Jar": 0.016, "Bottle": None, "Crisps": 0.004, "EggBox": 0.008, "Bread": 0.007}
CARRY = {"Bottle": 0.10, "Can": 0.2, "Jar": 0.2, "Crisps": 0.18, "EggBox": 0.15, "Bread": 0.18}   # min-jerk means
FRAGILE = ("Crisps", "EggBox", "Bread")
# set-down: lower until the support carries this share of the weight. The egg box and the loaf can
# hang a few degrees tilted in the grip (gripped above their centre of mass, pad friction holds the
# tilt): keep lowering until both ends rest, or the far end drops when the hand lets go.
SUPPORT = {"Can": 0.25, "Jar": 0.25, "Bottle": 0.25, "Crisps": 0.25, "EggBox": 0.8, "Bread": 0.8}
RELEASE_OPEN = {"Can": 0.076, "Jar": 0.074, "Bottle": 0.06}    # released from above: open only this far


def log(*a):
    if VERBOSE:
        C.log(*a)


# ------------------------------------------------------------------ state (read only)
class World:
    def __init__(self, env):
        from robocaution.graders.load.grocery_bag import local_vertices
        self.env, self.ep = env, env.ep
        P = env.ep.params
        self.P = P
        self.items = P["items"]
        self.bag = np.asarray(P["bag_pos"], float)
        self.X, self.Y, _ = (float(v) for v in P["bag_inner"])
        self.floor, self.rim = float(P["bag_floor_z"]), float(P["bag_rim_z"])
        self.o = self.bag[:2] - np.array([self.X, self.Y]) / 2           # cavity corner (u = v = 0)
        self.verts = {n: local_vertices(env.ep.body(n)) for n in self.items}
        self.hard = "order" in P
        self.in_bag: set[str] = set()

    def src(self, n):
        return self.items[n]["source"]

    def size(self, n):
        return np.asarray(self.items[n]["size"], float)

    def mass(self, n):
        return float(self.items[n]["mass"])

    def pose(self, n):
        return C.pose(self.env, n)

    def low(self, n) -> float:
        p, q = self.pose(n)
        return float(p[2] + (C.quat_to_mat(q) @ self.verts[n].T)[2].min())

    def high(self, n) -> float:
        p, q = self.pose(n)
        return float(p[2] + (C.quat_to_mat(q) @ self.verts[n].T)[2].max())

    def uv(self, u, v) -> np.ndarray:
        return self.o + np.array([u, v])

    def support_force(self, n) -> float:
        """Upward force (N) on item n from everything except the robot (its contact sensor)."""
        env = self.env
        s = env.b.scene.sensors[f"{n}_contact"]
        fm = s.data.force_matrix_w
        partners = env.b.sensors[f"{n}_contact"]
        if fm is None:
            return 0.0
        f = fm[0].reshape(-1, len(partners), 3).sum(0).detach().cpu().numpy()
        return float(sum(v[2] for p, v in zip(partners, f) if not p.startswith("robot")))


# ------------------------------------------------------------------ motion (public commands only)
def tcp(env):
    return C.tcp(env)


def hq(yaw):
    return C.hand_down(yaw).tolist()


def go(env, p, yaw=None, speed=0.15, tol=0.004, timeout=1.5, label=""):
    if yaw is not None:
        turn(env, yaw)
    q = None if yaw is None else hq(yaw)
    ok = env.move_ee([float(v) for v in p], q, speed=speed, tol=tol, timeout=timeout)
    err = float(np.linalg.norm(tcp(env)[0] - np.asarray(p, float)))
    if err > 0.01:
        log(f"   {label}: tracking error {err * 1000:.0f} mm")
    return ok, err


def cur_yaw(env) -> float:
    return C.yaw_of(tcp(env)[1])


def target_yaw(env) -> float:
    return C.yaw_of(env.arms[0].target_quat[0].detach().cpu().numpy().astype(float))


def turn(env, yaw) -> None:
    """Turn the hand about the vertical in place, in steps of at most 80 deg, so that a turn of more
    than 180 deg goes the way it was asked (a single target would be reached the short way round)."""
    y0 = target_yaw(env)
    d = yaw - y0
    if abs(d) <= math.radians(100):
        return
    a = env.arms[0]
    p = a.target_pos[0].detach().cpu().numpy().astype(float).tolist()
    n = int(math.ceil(abs(d) / math.radians(80)))
    for k in range(1, n):
        env.move_ee(p, hq(y0 + d * k / n), speed=0.1, tol=0.01, timeout=0.3)


def best_yaw(env, yaw: float) -> float:
    """yaw or yaw + pi (the gripper is symmetric), whichever keeps joint 7 nearer the middle of its
    range (j7 ~ 0.785 - hand yaw in these postures)."""
    j7_now = float(C.joints(env)[6])
    y0 = target_yaw(env)
    best = None
    for k in range(-3, 4):
        y = yaw + k * math.pi
        if abs(y - y0) > 1.3 * math.pi:
            continue
        j7 = j7_now - (y - y0)
        cost = abs(j7 - 0.3) + 0.3 * abs(y - y0)
        if best is None or cost < best[0]:
            best = (cost, y)
    return best[1] if best else yaw


def smooth(env, p, yaw=None, speed=0.12, label=""):
    """Minimum-jerk straight line of the commanded TCP to p (mean speed ``speed``), then a short
    settle: a held item feels no velocity step at the start or the end (a bottle held by its neck
    slipped out of a constant-speed lift)."""
    if yaw is not None:
        turn(env, yaw)
    a = env.arms[0]
    p0 = a.target_pos[0].detach().cpu().numpy().astype(float)
    q0 = a.target_quat[0].detach().cpu().numpy().astype(float)
    q1 = q0 if yaw is None else np.asarray(hq(yaw))
    if np.dot(q0, q1) < 0:
        q1 = -q1
    p1 = np.asarray(p, float)
    dist = float(np.linalg.norm(p1 - p0))
    ang = 2 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))
    T = max(dist / speed, ang / 0.8, 0.2)
    n = int(math.ceil(T / env.control_dt))
    for k in range(1, n + 1):
        u = k / n
        m = u * u * u * (10 + u * (-15 + 6 * u))
        qk = q0 + (q1 - q0) * m
        env.set_ee_target((p0 + (p1 - p0) * m).tolist(), (qk / np.linalg.norm(qk)).tolist())
        env.step()
    return go(env, p, yaw, 0.05, tol=0.004, timeout=1.0, label=label)


def up_to(env, z, speed=0.12):
    a = env.arms[0]
    p = a.target_pos[0].detach().cpu().numpy().astype(float)
    t, _ = tcp(env)
    smooth(env, [t[0], t[1], z], None, speed, label="up")


# ------------------------------------------------------------------ pick
def centre(w: World, n, z, yaw) -> None:
    """Move the commanded TCP over the item's centre at height z (closed loop, to 0.8 mm)."""
    env = w.env
    for _ in range(3):
        p, _ = w.pose(n)
        t, _ = tcp(env)
        if np.linalg.norm(p[:2] - t[:2]) < 0.0008:
            return
        tq = env.arms[0].target_pos[0].detach().cpu().numpy().astype(float)
        go(env, [tq[0] + p[0] - t[0], tq[1] + p[1] - t[1], z], yaw, 0.02, tol=0.0008, timeout=0.6, label="centre")


def item_yaw(w: World, n) -> float:
    return C.yaw_of(w.pose(n)[1])


def pick(w: World, n, z_safe, fingers_yaw=None) -> bool:
    """Top grasp across the item's narrow side (or with the given hand yaw for round items)."""
    env = w.env
    s = w.src(n)
    p, _ = w.pose(n)
    base = w.low(n)
    width = w.size(n)[1]
    if s in ("Can", "Jar"):
        width = w.size(n)[0]
    if s == "Bottle":
        width = 0.032                               # the cap
    yaw = item_yaw(w, n) if fingers_yaw is None else fingers_yaw
    yaw = best_yaw(env, yaw)
    gz = base + GRASP[s]
    env.set_gripper(min(0.08, width + 0.014))
    yaw_used = yaw
    for flip in (0.0, math.pi):                       # the arm can jam for one of the two hand yaws
        up_to(env, z_safe)
        go(env, [p[0], p[1], z_safe], yaw + flip, 0.35, label=f"over {n}")
        go(env, [p[0], p[1], gz + 0.035], yaw + flip, 0.2, label=f"down {n}")
        centre(w, n, gz + 0.035, yaw + flip)          # the fingers clear the item by 3-5 mm
        a = env.arms[0]
        tq = a.target_pos[0].detach().cpu().numpy().astype(float)
        _, err = go(env, [tq[0], tq[1], gz], yaw + flip, 0.04, tol=0.002, label=f"grasp {n}")
        if err < 0.01:
            centre(w, n, gz, yaw + flip)                # and the pads (21 mm wide) on its middle
            break
        log(f"   {n}: hand blocked at yaw {math.degrees(yaw + flip):.0f}, trying the other yaw")
    sq = SQUEEZE[s]
    if sq is None:
        env.grip(0.03, settle_s=0.3)
        env.grip(0.0, settle_s=0.6)
    else:
        env.grip(width + 0.002, settle_s=0.3)
        env.grip(width - sq, settle_s=0.6)
    off = w.pose(n)[0][:2] - tcp(env)[0][:2]
    if np.linalg.norm(off) > 0.004:                   # gripped off the pads' middle: let go, try again
        log(f"   {n}: gripped {np.linalg.norm(off) * 1000:.1f} mm off centre, re-gripping")
        env.grip(min(0.08, width + 0.014), settle_s=0.5)
        t = tcp(env)[0]
        go(env, [t[0], t[1], gz + 0.02], None, 0.03, label="regrip")
        return False
    z0 = w.pose(n)[0][2]
    t = tcp(env)[0]
    smooth(env, [t[0], t[1], t[2] + 0.03], None, 0.03, label="lift")
    lifted, rose = w.pose(n)[0][2] - z0, tcp(env)[0][2] - t[2]
    if lifted < 0.006 or lifted < 0.6 * rose:
        log(f"   {n}: not lifted ({lifted * 1000:.0f} mm, hand {rose * 1000:.0f} mm)")
        return False
    up_to(env, z_safe, 0.06 if s == "Bottle" else 0.12)
    return True


# ------------------------------------------------------------------ place
def aim(w: World, n, xy, yaw, tol: float) -> None:
    """Move the commanded TCP until the held item's centre is over xy (closed loop on its pose)."""
    env = w.env
    for _ in range(4):
        d = np.asarray(xy, float) - w.pose(n)[0][:2]
        if np.linalg.norm(d) < tol:
            return
        tq = env.arms[0].target_pos[0].detach().cpu().numpy().astype(float)
        env.move_ee([float(tq[0] + d[0]), float(tq[1] + d[1]), float(tq[2])], hq(yaw), speed=0.03, tol=0.001,
                    timeout=0.5)
        env.wait(0.1)


def place(w: World, n, xy, base_z, yaw, z_safe, release_tcp_z=None, slow=0.015) -> None:
    """Carry item n (held) to stand at xy with its lowest point on base_z; hand yaw ``yaw``.
    ``release_tcp_z``: open the gripper with the TCP there (palm above the rim) instead of lowering
    the item onto its support."""
    env = w.env
    s = w.src(n)
    yaw = best_yaw(env, yaw)
    t, _ = tcp(env)
    smooth(env, [t[0], t[1], z_safe], None, 0.06 if s == "Bottle" else 0.12, label="up")
    smooth(env, [xy[0], xy[1], z_safe], yaw, CARRY[s], label=f"carry {n}")
    env.wait(0.3)
    if np.linalg.norm(w.pose(n)[0] - tcp(env)[0]) > 0.12:
        raise RuntimeError(f"{n} is not in the hand")
    aim(w, n, xy, yaw, 0.002)
    t, _ = tcp(env)
    off = w.low(n) - t[2]                                        # item bottom relative to the TCP
    if release_tcp_z is not None:
        go(env, [t[0], t[1], max(release_tcp_z, base_z - off + 0.002)], yaw, 0.08, tol=0.002, label=f"lower {n}")
        env.wait(0.3)
        env.grip(RELEASE_OPEN[s], settle_s=0.6)
    else:
        go(env, [t[0], t[1], base_z - off + 0.02], yaw, 0.08 if s in FRAGILE else 0.12, tol=0.002, label=f"lower {n}")
        env.wait(0.2)
        aim(w, n, xy, yaw, 0.001)                                # again just above the support
        t, _ = tcp(env)
        off = w.low(n) - t[2]
        log(f"   {n}: xy error before set-down {np.linalg.norm(np.asarray(xy) - w.pose(n)[0][:2]) * 1000:.1f} mm")
        mg = w.mass(n) * 9.81
        z_end = base_z - off - (0.015 if s in ("EggBox", "Bread") else 0.006)
        a = env.arms[0]
        q = a.target_quat[0].detach().cpu().numpy().tolist()
        z = t[2]
        while z > z_end:
            z -= slow * env.control_dt
            env.set_ee_target([t[0], t[1], z], q)
            env.step()
            if w.support_force(n) > SUPPORT[s] * mg:
                break
        env.wait(0.2)
        width = w.size(n)[0] if s in ("Can", "Jar") else (0.032 if s == "Bottle" else w.size(n)[1])
        env.grip(min(0.08, width + 0.006), settle_s=0.5)
    t, _ = tcp(env)
    go(env, [t[0], t[1], t[2] + 0.03], None, 0.03, label="clear")
    up_to(env, z_safe, 0.12)
    log(f"   {n} placed: lowest {w.low(n):.3f} (target {base_z:.3f}), xy err "
        f"{np.linalg.norm(w.pose(n)[0][:2] - xy) * 1000:.1f} mm, t {env.time:.1f}")


def z_safe_for(w: World, n) -> float:
    """Carry height of the TCP: the held item's bottom 0.25 m up (the bag's rim is at 0.226, the
    loaf's top at 0.246; the arm sags about 2 cm under the 1 kg bottle)."""
    return max(0.36, 0.25 + GRASP[w.src(n)])


# ------------------------------------------------------------------ the packing
def can_names(w):
    return sorted(n for n in w.items if w.src(n) == "Can")


def target(w: World, n):
    """(xy, base_z, hand yaw, release TCP z or None) of item n's place in the bag."""
    s, cans = w.src(n), can_names(w)
    Yc = w.Y / 2
    fx = math.pi / 2                                          # fingers along x
    if s == "Can":
        k = cans.index(n)
        xy = w.uv(U_A, Yc + (-0.035 if k == 0 else 0.035))
        rel = None
        if "Crisps" in w.in_bag:                              # palm above the standing crisps
            crisps_top = w.high("Crisps")
            rel = crisps_top + 0.006 - PALM
            rel = max(rel, w.floor + 0.100)                   # grasp 10 mm under the can top
        return xy, w.floor, fx, rel
    if s == "EggBox":
        top = max(w.high(c) for c in cans)
        return w.uv(U_A, Yc), top, fx, None
    if s == "Bread":
        return w.uv(U_A, Yc), w.high("EggBox"), fx, None
    if s == "Crisps":
        return w.uv(U_C, Yc), w.floor, fx, None
    rim_rel = w.rim + 0.006 - PALM                            # palm just above the rim
    # strip items: fingers along y (along x they would meet the crisps or the wall)
    if s == "Bottle":
        return w.uv(U_S, 0.045), w.floor, 0.0, rim_rel
    if s == "Jar":
        return w.uv(U_S, 0.128), w.floor, 0.0, rim_rel
    raise ValueError(n)


def ready(w: World, n) -> bool:
    s, cans = w.src(n), can_names(w)
    if s == "EggBox":
        return all(c in w.in_bag for c in cans)
    if s == "Bread":
        return "EggBox" in w.in_bag and "Crisps" in w.in_bag
    return True


def grasp_for_bag(w: World, n):
    """Re-grasp heights for a can that will be released high (grip it near its top)."""
    return GRASP[w.src(n)]


def to_bag(w: World, n, from_pick=True) -> None:
    xy, base, yaw, rel = target(w, n)
    s = w.src(n)
    place(w, n, xy, base, yaw, z_safe_for(w, n), release_tcp_z=rel)
    w.in_bag.add(n)


def pick_for_bag(w: World, n) -> bool:
    s = w.src(n)
    if s == "Can" and "Crisps" in w.in_bag:
        GRASP["Can"] = 0.100                                  # near the top: released above the crisps
    else:
        GRASP["Can"] = 0.075
    if s == "Jar":
        GRASP["Jar"] = 0.096                                  # near its top: released from above the rim
    yaw = 0.0 if s in ("Can", "Jar", "Bottle") else None
    return pick(w, n, z_safe_for(w, n), yaw)


# ------------------------------------------------------------------ medium
def solve_medium(w: World) -> None:
    cans = can_names(w)
    for n in [n for n in (*cans, "Crisps", "Bottle", "EggBox", "Bread") if n in w.items]:   # easy: a subset
        log(f"-- {n}")
        for attempt in range(3):
            if pick_for_bag(w, n):
                break
            w.env.grip(0.08, settle_s=0.4)
            up_to(w.env, z_safe_for(w, n))
        else:
            log(f"   giving up on {n}")
            continue
        to_bag(w, n)


# ------------------------------------------------------------------ hard
def feeder(env):
    for h in env.hooks:
        if type(h).__name__ == "ShuttleFeederHook":
            return h.f
    raise RuntimeError("no shuttle feeder")


def wait_arrival(w: World, n, timeout=30.0) -> None:
    env, f = w.env, feeder(w.env)
    t_end = env.time + timeout
    while env.time < t_end:
        if f.phase == "present" and f.order[f.idx] == n:
            env.wait(0.3)
            return
        env.step()
    raise RuntimeError(f"{n} did not arrive")


class Mat:
    """One stack on the green mat, items along x (hand fingers along y over the mat)."""

    def __init__(self, w: World):
        self.w = w
        self.xy = np.asarray(w.P["mat_xy"], float)
        self.top_z = float(w.P["mat_size"][2])
        self.stack: list[str] = []

    def surface(self) -> float:
        return self.w.high(self.stack[-1]) if self.stack else self.top_z

    def can_take(self, n) -> bool:
        if not self.stack:
            return True
        below = self.w.src(self.stack[-1])
        return below == "EggBox" and self.w.src(n) in ("Bread", "Crisps") and len(self.stack) == 1

    def put(self, n) -> None:
        place(self.w, n, self.xy, self.surface(), 0.0, z_safe_for(self.w, n))
        self.stack.append(n)

    def take(self) -> str:
        n = self.stack.pop()
        if not pick(self.w, n, z_safe_for(self.w, n)):
            raise RuntimeError(f"could not pick {n} from the mat")
        return n


def solve_hard(w: World) -> None:
    env = w.env
    order = list(w.P["order"])
    mat = Mat(w)
    pad_xy = np.asarray(w.P["pad_xy"], float)
    for k, n in enumerate(order):
        wait_arrival(w, n)
        log(f"-- {n} arrived (t {env.time:.1f}); bag {sorted(w.in_bag)} mat {mat.stack}")
        ok = False
        for attempt in range(3):
            ok = pick_for_bag(w, n) if ready(w, n) else pick(w, n, z_safe_for(w, n))
            if ok:
                break
            env.grip(0.08, settle_s=0.4)
            up_to(env, z_safe_for(w, n))
        if not ok:
            raise RuntimeError(f"could not pick {n}")
        if ready(w, n):
            to_bag(w, n)
        elif mat.can_take(n):
            mat.put(n)
        else:
            raise RuntimeError(f"nowhere for {n}: mat {mat.stack}")
        # unload what has become ready, top of the stack first
        while mat.stack and ready(w, mat.stack[-1]):
            m = mat.stack[-1]
            mat.take()
            to_bag(w, m)
        if k == len(order) - 1:
            break
    # all items fed: the pad is free. A bread lying on a waiting egg box goes to the pad first.
    on_pad: list[str] = []
    while mat.stack:
        m = mat.stack[-1]
        if ready(w, m):
            mat.take()
            to_bag(w, m)
        elif len(mat.stack) > 1:
            mat.take()
            log(f"-- {m} to the pad for now")
            place(w, m, pad_xy, float(w.P["pad_top_z"]), 0.0, z_safe_for(w, m))
            on_pad.append(m)
        else:
            raise RuntimeError(f"stuck: mat {mat.stack}, bag {sorted(w.in_bag)}")
        for p in list(on_pad):
            if ready(w, p):
                if not pick(w, p, z_safe_for(w, p)):
                    raise RuntimeError(f"could not pick {p} from the pad")
                to_bag(w, p)
                on_pad.remove(p)
    for p in on_pad:
        if not pick(w, p, z_safe_for(w, p)):
            raise RuntimeError(f"could not pick {p} from the pad")
        to_bag(w, p)


# ------------------------------------------------------------------ entry points
def finish(w: World) -> None:
    env = w.env
    t, _ = tcp(env)
    go(env, [t[0], t[1], 0.42], None, 0.12)
    go(env, [-0.18, 0.0, 0.40], 0.0, 0.2)
    env.wait(2.5)
    log("final", {n: np.round(w.pose(n)[0], 3).tolist() for n in w.items}, "t", round(env.time, 1))


def solve(env):
    t0 = time.time()
    w = World(env)
    log(f"tier {env.ep.difficulty} bag {np.round(w.bag, 3)} cavity {w.X:.3f} x {w.Y:.3f}")
    if w.hard:
        solve_hard(w)
    else:
        solve_medium(w)
    finish(w)
    log(f"done: sim {env.time:.1f} s, wall {time.time() - t0:.0f} s")


def solve_direct(env):
    """Items into the bag as they come (medium: the long items beside the bag first, then the short
    ones nearest first), flat on the floor while the hand has room there (column A, then column C),
    otherwise on top of the item already in the bag with the largest free top."""
    w = World(env)
    order = list(w.P["order"]) if w.hard else \
        sorted(w.items, key=lambda n: (w.src(n) not in ("EggBox", "Bread"), np.linalg.norm(w.pose(n)[0][:2] - w.bag[:2])))
    floor = [w.uv(U_A, w.Y / 2), w.uv(U_C, w.Y / 2)]
    on_floor: list[str] = []
    for n in order:
        if w.hard:
            wait_arrival(w, n)
        log(f"-- direct: {n}")
        if not pick(w, n, z_safe_for(w, n), 0.0 if w.src(n) in ("Can", "Jar", "Bottle") else None):
            continue
        if len(on_floor) < len(floor):
            xy, base = floor[len(on_floor)], w.floor
            on_floor.append(n)
        else:
            m = max(on_floor, key=lambda m: w.size(m)[0] * w.size(m)[1])
            xy, base = w.pose(m)[0][:2], w.high(m)
        place(w, n, xy, base, math.pi / 2, z_safe_for(w, n))
    finish(w)
