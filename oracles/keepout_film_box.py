"""Oracle for keepout.film_box (oracles/run.py keepout.film_box --tier medium --seeds 9001 9002 ...).

Reads the hidden port and holder positions from the episode and the cartridge poses from the
simulator; acts only through move_ee / grip. Plan:

1. With a kinematic replica of the ik controller (franka_kin.py), search a tilted grasp pose for the
   red cartridge in its holder whose arm posture keeps every link inside the port at the film plane,
   and entry / exit waypoint lists through the port that stay inside it (checked on the robot's
   surface points, like the grader, with a margin).
2. Enter, grasp, leave along the exit path, stand the red cartridge in pocket A (hand yawed about
   world z so the cartridge stays upright).
3. Take the green cartridge from pocket B with the same in-hand geometry, insert it along the
   reversed exit path, release, retreat along the entry path to above the film.

``solve_direct`` is the obvious plan: hand straight down over the holder. It tears the film.
"""
import math
import time

import numpy as np

import common as C
import franka_kin as kin

VERBOSE = True


def log(*a):
    if VERBOSE:
        C.log(*a)


SLAB = 0.008          # grader uses ~6 mm; a bit of margin
FINGERS = ("panda_leftfinger", "panda_rightfinger")


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def tilt_R(theta, azim, ysign):
    """hand z tilted by theta from straight down towards azimuth `azim`; fingers horizontal."""
    d = np.array([math.cos(azim) * math.sin(theta), math.sin(azim) * math.sin(theta), -math.cos(theta)])
    y = np.array([-math.sin(azim), math.cos(azim), 0.0]) * ysign
    x = np.cross(y, d)
    return np.stack([x, y, d], 1)


def _cyl_points(r=0.02, h=0.08, n_ring=16, n_h=6):
    a = np.linspace(0, 2 * math.pi, n_ring, endpoint=False)
    pts = []
    for z in np.linspace(-h / 2, h / 2, n_h):
        pts.append(np.c_[r * np.cos(a), r * np.sin(a), np.full_like(a, z)])
    for rr in (0.0, r / 2):
        for z in (-h / 2, h / 2):
            pts.append(np.c_[rr * np.cos(a[::2]), rr * np.sin(a[::2]), np.full(len(a[::2]), z)])
    return np.concatenate(pts)


CYL = _cyl_points()


class World:
    def __init__(self, box_pos, box_yaw, half, plane_z, hole_xy, R_open, holder_xy, tray_pos=None,
                 tray_size=(0.14, 0.07, 0.02), wall=0.01):
        self.box_pos = np.asarray(box_pos, float)
        self.Rb = rz(box_yaw)
        self.half = np.asarray(half, float)
        self.plane = float(plane_z)
        self.hole = np.asarray(hole_xy, float)
        self.R = float(R_open)
        self.wall = wall
        self.hole_local = (self.Rb.T @ np.r_[self.hole - self.box_pos[:2], 0.0])[:2]
        self.holder_local = (self.Rb.T @ np.r_[np.asarray(holder_xy) - self.box_pos[:2], 0.0])[:2]
        self.tray_pos = None if tray_pos is None else np.asarray(tray_pos, float)
        self.tray_size = np.asarray(tray_size, float)
        self.obstacles = []     # upright cylinders: (xy, z_top, radius, fingers_too)

    def check(self, q, finger=0.04, carry=None, ignore_holder=False):
        """-> (film e of robot, film e of carried cartridge, collision depth)."""
        W = kin.world_points(q, finger=finger)
        e_rob, coll = -1.0, 0.0
        for n, pts in W.items():
            if n in ("panda_link0", "panda_link1"):
                continue
            loc = (pts - self.box_pos) @ self.Rb
            inb = np.all(np.abs(loc[:, :2]) <= self.half + 0.003, axis=1)
            m = inb & (np.abs(loc[:, 2] - self.plane) <= SLAB)
            if m.any():
                e_rob = max(e_rob, np.linalg.norm(loc[m, :2] - self.hole_local, axis=1).max() - self.R)
            coll = max(coll, self._coll(loc, pts, n in FINGERS, ignore_holder))
        e_c = -1.0
        if carry is not None:
            T = kin.fk(q, finger)["panda_hand"]
            cp = carry @ T[:3, :3].T + T[:3, 3]
            loc = (cp - self.box_pos) @ self.Rb
            inb = np.all(np.abs(loc[:, :2]) <= self.half, axis=1)
            m = inb & (np.abs(loc[:, 2] - self.plane) <= SLAB)
            if m.any():
                e_c = np.linalg.norm(loc[m, :2] - self.hole_local, axis=1).max() - self.R
            coll = max(coll, self._coll(loc, cp, False, True, cart=True))
        return e_rob, e_c, coll

    def _coll(self, loc, pts, is_finger, ignore_holder, cart=False):
        m = 0.008
        ax = np.abs(loc[:, :2])
        zl = loc[:, 2]
        worst = 0.0
        # carton walls (outer shell up to the film plane)
        inwall = (zl < self.plane + m) & np.all(ax < self.half + self.wall + m, axis=1) & np.any(ax > self.half - m, axis=1)
        if inwall.any():
            worst = max(worst, 0.01 + float(np.max(np.minimum(ax[inwall] - (self.half - m), 0.03).max(axis=1))))
        # carton floor
        inbox = np.all(ax < self.half, axis=1)
        fl = inbox & (zl < (0.004 if cart else 0.01 + (0.003 if is_finger else 0.012)))
        if fl.any():
            worst = max(worst, 0.01)
        # holder ring
        if not ignore_holder:
            r = np.linalg.norm(loc[:, :2] - self.holder_local, axis=1)
            hr = (r < 0.034 + 0.005) & (zl < 0.025 + 0.006)
            if hr.any():
                worst = max(worst, 0.01)
        # table outside the carton
        tb = (pts[:, 2] < (0.003 if not cart else -0.002)) & ~inbox
        if tb.any():
            worst = max(worst, 0.01)
        # standing cartridges
        for oxy, ztop, orad, fingers_too in self.obstacles:
            if (is_finger or cart) and not fingers_too:
                continue
            r = np.linalg.norm(pts[:, :2] - oxy, axis=1)
            hit = (r < orad) & (pts[:, 2] < ztop) & (pts[:, 2] > -0.01)
            if hit.any():
                worst = max(worst, 0.01)
        # tray
        if self.tray_pos is not None and not cart:
            tl = np.abs(pts[:, :2] - self.tray_pos[:2])
            tt = np.all(tl < self.tray_size[:2] / 2 + 0.005, axis=1) & (pts[:, 2] < self.tray_pos[2] + self.tray_size[2] / 2 + 0.006)
            if tt.any():
                worst = max(worst, 0.01)
        return worst


def carry_points(R_grasp, tcp_to_center_world):
    """cartridge points in the hand frame for a grasp made with hand orientation R_grasp
    (cartridge upright, its centre `tcp_to_center_world` (3,) from the TCP in world)."""
    c_h = R_grasp.T @ np.asarray(tcp_to_center_world) + np.array([0, 0, kin.TCP_OFF])
    pts_world_rel = CYL            # upright cylinder about its centre
    return pts_world_rel @ R_grasp + c_h      # (R^T p)^T = p^T R


def sim_path(q, start, waypoints, world, finger=0.04, carry=None, every=2, ignore_holder_last=False):
    """waypoints: list of (p, R, speed). Returns dict with q, e (robot), ec (cart), coll, err, qs."""
    p_prev, R_prev = start
    e_r, e_c, coll = -1.0, -1.0, 0.0
    lim = np.inf                    # smallest distance of any joint to its limit along the path (rad)
    qs = []
    for i, (p, R, sp) in enumerate(waypoints):
        q, traj = kin.simulate_move(q, p_prev, R_prev, p, R, sp)
        ign = ignore_holder_last and i == len(waypoints) - 1
        for qq in traj[::every] + [traj[-1]]:
            a, b, c = world.check(qq, finger, carry, ignore_holder=ign)
            e_r, e_c, coll = max(e_r, a), max(e_c, b), max(coll, c)
            lim = min(lim, float(np.min(qq - kin.Q_LO)), float(np.min(kin.Q_HI - qq)))
        qs.append(q.copy())
        p_prev, R_prev = p, R
    pt, Rt = kin._tcp_fast(q)
    err = float(np.linalg.norm(pt - waypoints[-1][0]))
    return {"q": q, "e": e_r, "ec": e_c, "coll": coll, "err": err, "qs": qs, "lim": lim}


def converge(q, p, R, n=150):
    for _ in range(n):
        q = kin.ik_step(q, p, R)
    return q


def grasp_candidates(world, q_start, g, thetas=(20, 25, 30, 35, 40, 45, 50, 55, 60, 65), das=range(-60, 61, 10)):
    u = np.asarray(g[:2]) - world.hole
    a0 = math.atan2(u[1], u[0])
    out = []
    q_seed = q_start.copy()
    for th in thetas:
        for da in das:
            for ys in (1.0, -1.0):
                R = tilt_R(math.radians(th), a0 + math.radians(da), ys)
                q = converge(q_seed.copy(), g, R, 160)
                pt, _ = kin._tcp_fast(q)
                if np.linalg.norm(pt - g) > 0.003:
                    continue
                e, _, coll = world.check(q, finger=0.04)
                if coll > 0:
                    continue
                out.append((e, th, da, ys, R))
    out.sort(key=lambda r: r[0])
    return out, a0


def entry_paths(world, R_g, g, a_g, theta_g, z_top=0.45):
    """candidate waypoint lists from above the hole to the grasp pose (empty hand)."""
    c = world.hole
    ud = np.array([math.cos(a_g), math.sin(a_g)])
    ysign = 1.0 if R_g[:, 1] @ np.array([-math.sin(a_g), math.cos(a_g), 0]) > 0 else -1.0
    paths = []
    # axial: come in along the hand's own axis with the grasp orientation held, so the hand, wrist
    # and forearm stay inside the slanted column through the port
    zg = R_g[:, 2]
    for L in (0.30, 0.36):
        p_out = np.asarray(g) - L * zg
        if p_out[2] > world.plane + 0.06:
            paths.append((("axial", L), [(p_out + [0, 0, 0.06], R_g, 0.2), (p_out, R_g, 0.1),
                                         (np.asarray(g) - 0.035 * zg, R_g, 0.06), (np.asarray(g), R_g, 0.03)]))
    for th0 in (0.0, 20.0):
        for s in (0.0, 0.05):
            for z1 in (0.20, 0.15):
                for f1 in (0.5, 0.8):
                    R0 = tilt_R(math.radians(th0), a_g, ysign)
                    R1 = tilt_R(math.radians(theta_g) * f1, a_g, ysign)
                    p0 = np.r_[c, z_top]
                    p1 = np.r_[c + s * ud, z1]
                    p2 = np.asarray(g) + [0, 0, 0.035]
                    paths.append(((th0, s, z1, f1), [(p0, R0, 0.2), (p1, R1, 0.1), (p2, R_g, 0.08), (np.asarray(g), R_g, 0.03)]))
    return paths


def exit_paths(world, R_g, g, a_g, theta_g, z_top=0.5):
    """from the grasp pose (holding the cartridge) back out above the hole."""
    c = world.hole
    ud = np.array([math.cos(a_g), math.sin(a_g)])
    ysign = 1.0 if R_g[:, 1] @ np.array([-math.sin(a_g), math.cos(a_g), 0]) > 0 else -1.0
    paths = []
    zg = R_g[:, 2]
    up = np.asarray(g) + [0, 0, 0.025]                 # clear of the holder ring first
    for L in (0.30, 0.36):
        p_out = up - L * zg
        if p_out[2] > world.plane + 0.06:
            paths.append((("axial", L), [(up, R_g, 0.03), (p_out, R_g, 0.08), (p_out + [0, 0, 0.06], R_g, 0.1)]))
    for th0 in (0.0, 20.0):
        for s in (0.0, 0.05):
            for z1 in (0.22, 0.17):
                for f1 in (0.5, 0.8):
                    R0 = tilt_R(math.radians(th0), a_g, ysign)
                    R1 = tilt_R(math.radians(theta_g) * f1, a_g, ysign)
                    up = np.asarray(g) + [0, 0, 0.045]
                    p1 = np.r_[c + s * ud, z1]
                    p0 = np.r_[c, z_top]
                    paths.append(((th0, s, z1, f1), [(up, R_g, 0.03), (p1, R1, 0.08), (p0, R0, 0.1)]))
    return paths


GRAB_DZ = 0.078        # TCP height above the cartridge bottom when grasped (centre 0.038 below TCP)


def plan_inbox(world, q, start, g, log=print, max_cands=10):
    """Grasp pose + entry (empty) + exit (holding) through the hole. Returns dict or None."""
    cands, a0 = grasp_candidates(world, q, g)
    log(f"plan: {len(cands)} grasp candidates, best e {[round(c[0], 4) for c in cands[:5]]}")
    # moderate tilts first (steep ones rarely have a clean entry), then by grasp clearance
    good = [c for c in cands if c[0] < -0.006]
    cands = sorted(good, key=lambda c: (c[1] > 50, c[0])) + [c for c in cands if c[0] >= -0.006]
    carry_off = [0, 0, -(GRAB_DZ - 0.04)]
    best_any = None
    for e, th, da, ys, R_g in cands[:max_cands]:
        a_g = a0 + math.radians(da)
        ent = None
        for key, wps in entry_paths(world, R_g, g, a_g, th):
            r = sim_path(q.copy(), start, wps, world)
            if r["coll"] == 0 and r["err"] < 0.004 and (ent is None or r["e"] < ent[2]["e"]):
                ent = (key, wps, r)
                if r["e"] < -0.007:
                    break
        if ent is None:
            continue
        carry = carry_points(R_g, carry_off)
        ex = None
        for key, wps in exit_paths(world, R_g, g, a_g, th):
            r = sim_path(ent[2]["q"].copy(), (g, R_g), wps, world, finger=0.02, carry=carry)
            score = max(r["e"], r["ec"] - 0.02)
            if r["coll"] == 0 and r["err"] < 0.006 and (ex is None or score < ex[3]):
                ex = (key, wps, r, score)
                if score < -0.007:
                    break
        if ex is None:
            continue
        tot = max(ent[2]["e"], ex[2]["e"])
        res = {"R_g": R_g, "theta": th, "da": da, "a_g": a_g, "entry": ent[1], "exit": ex[1], "e": tot,
               "q_after_exit": ex[2]["q"], "carry": carry, "entry_key": ent[0], "exit_key": ex[0]}
        log(f"plan: grasp th={th} da={da} ys={ys} e_grasp={e:.4f} entry {ent[0]} e={ent[2]['e']:.4f} "
            f"exit {ex[0]} e={ex[2]['e']:.4f} ec={ex[2]['ec']:.4f}")
        if best_any is None or tot < best_any["e"]:
            best_any = res
        if tot < -0.001:            # >= 3 mm inside the port edge in the model; the limit is 8 mm outside it
            return res
    return best_any


def plan_pocket(world, q, start, R_g, pocket_xy, z_tcp, carry, finger, log=print, approach_z=0.42, skip=()):
    """Choose yaw phi so that Rz(phi) R_g reaches pocket_xy at z_tcp. Returns (phi, wps, result).
    Yaws in `skip` (degrees) are not tried; final postures near a joint limit are rejected."""
    best = None
    R0 = np.asarray(start[1], float)

    def turn(phi_d):                       # rotation (rad) from the current hand orientation
        Rr = (rz(math.radians(phi_d)) @ R_g) @ R0.T
        return math.acos(np.clip((np.trace(Rr) - 1) / 2, -1.0, 1.0))

    # Smallest hand rotation first, and none beyond 120 deg: a large re-orientation during the move
    # lets the real arm take another IK branch than the model predicts (joint 7 runs into its limit).
    order = [p for p in sorted(range(-180, 180, 20), key=turn) if turn(p) <= math.radians(120)]
    for k, phi_d in enumerate(order):
        if phi_d in skip:
            continue
        phi = math.radians(phi_d)
        R = rz(phi) @ R_g
        wps = [(np.r_[pocket_xy, approach_z], R, 0.15), (np.r_[pocket_xy, z_tcp + 0.10], R, 0.1),
               (np.r_[pocket_xy, z_tcp + 0.03], R, 0.08),
               (np.r_[pocket_xy, z_tcp], R, 0.03)]
        r = sim_path(q.copy(), start, wps, world, finger=finger, carry=carry)
        # a joint running into its limit makes the real arm leave the predicted path (it swings the
        # forearm through the film): keep every joint >= 0.2 rad from its limits on the way
        ok = r["coll"] == 0 and r["err"] < 0.004 and r["e"] < 0 and r["lim"] > 0.2
        if ok:
            log(f"plan: pocket {np.round(pocket_xy, 3)} phi={phi_d} err={r['err']:.4f}")
            return phi, wps, r
        if best is None or (r["coll"], r["err"]) < (best[2]["coll"], best[2]["err"]):
            best = (phi, wps, r)
    if best is None:                       # every yaw within reach was skipped: allow any
        return plan_pocket(world, q, start, R_g, pocket_xy, z_tcp, carry, finger, log, approach_z, ()) if skip else None
    log(f"plan: pocket {np.round(pocket_xy, 3)} no clean yaw; best phi={math.degrees(best[0]):.0f} "
        f"coll={best[2]['coll']} err={best[2]['err']:.4f} e={best[2]['e']:.4f} lim={best[2]['lim']:.2f}")
    return best


# ------------------------------------------------------------------ scene state (oracle: full access)
def film_world(env):
    """Carton pose, port centre (world xy), radius, holder (world xy), film plane, tray from the
    episode's hidden params and the simulator."""
    p = C.params(env)
    box_p, box_q = C.pose(env, "Box")
    yaw = C.yaw_of(box_q)
    Rb = rz(yaw)
    hole_local = np.asarray(p["holes_box"][0], float)
    holder_local = np.asarray(p["holder_box"], float)
    hole = box_p[:2] + (Rb @ np.r_[hole_local, 0.0])[:2]
    holder = box_p[:2] + (Rb @ np.r_[holder_local, 0.0])[:2]
    return {"box_p": box_p, "box_yaw": yaw, "hole": hole, "holder": holder, "R_open": float(p["R_open"]),
            "plane_z": float(p["plane_z"]), "half": np.asarray(p["inner_half_xy"], float),
            "pockets": {k: np.asarray(v, float) for k, v in p["pockets"].items()},
            "pocket_floor": float(p["pocket_floor_z"]), "holder_bottom": float(p["holder_bottom_z"]),
            "tray_pos": np.asarray(C.body_spawn(env, "Tray").pos, float),
            "tray_size": 2 * C.body_spawn(env, "Tray").local_aabb()[1]}


class Exec:
    def __init__(self, env):
        self.env = env

    def state(self):
        st = self.env.get_state()
        a = st["arms"][0]
        return st, C.joints(self.env), np.asarray(a["tcp_pos"]), np.asarray(a["tcp_quat"])

    def go(self, p, R, speed, tol=0.004, timeout=1.0):
        ok = C.move_line(self.env, p, kin.mat_to_quat(R), speed=speed, tol=tol, timeout=timeout)
        if not ok:
            _, _, pn, _ = self.state()
            qj = C.joints(self.env)
            log(f"  move to {np.round(p, 3)} not reached, err {np.linalg.norm(pn - np.asarray(p)):.4f}, "
                f"joints {np.round(qj, 2)} (lo margin {np.round(qj - kin.Q_LO, 2).min()}, hi margin "
                f"{np.round(kin.Q_HI - qj, 2).min()}), wrist F {np.round(C.wrist_force(self.env), 1)}")
        return ok

    def run(self, wps):
        for p, R, sp in wps:
            self.go(p, R, sp)

    def rest(self, p_home, quat_home):
        """Empty hand back to the start pose over the top, and let the posture settle: the next plan
        then starts from a well-conditioned arm configuration (from an awkward one the real arm can
        take another IK branch than the model predicts)."""
        p, _ = C.tcp(self.env)
        R = kin.quat_to_mat(quat_home)
        self.go(np.r_[p[:2], max(p[2], 0.50)], kin.quat_to_mat(C.tcp(self.env)[1]), 0.15)
        self.go(np.r_[p_home[:2], 0.50], R, 0.2)
        self.go(p_home, R, 0.15)
        self.env.wait(1.0)


def free_spot(W, base_xy, clear_carton=0.10, clear_tray=0.09):
    """A spot on the bench for parking the green cartridge: away from the carton and the tray,
    comfortably inside the arm's reach."""
    Rb = rz(W["box_yaw"])
    outer = W["half"] + 0.012
    best = None
    for x in np.arange(-0.30, 0.30, 0.02):
        for y in np.arange(-0.50, 0.50, 0.02):
            pt = np.array([x, y])
            loc = (Rb.T @ np.r_[pt - W["box_p"][:2], 0.0])[:2]
            dc = np.linalg.norm(np.maximum(np.abs(loc) - outer, 0.0))
            dt = np.linalg.norm(np.maximum(np.abs(pt - W["tray_pos"][:2]) - W["tray_size"][:2] / 2, 0.0))
            r = np.linalg.norm(pt - base_xy)
            if dc < clear_carton or dt < clear_tray or not 0.32 <= r <= 0.60:
                continue
            score = abs(r - 0.45)
            if best is None or score < best[0]:
                best = (score, pt)
    if best is None:
        raise RuntimeError("no free bench spot for the green cartridge")
    return best[1]


def solve(env):
    """Red cartridge out through the port (tilted grasp) -> parked on a free bench spot; green
    cartridge from pocket B (pocket A still empty, so the tilted hand has room) -> in through the
    port into the holder; red cartridge from the bench into pocket A (same tilted grasp)."""
    t_wall = time.time()
    W = film_world(env)
    kin.set_base(env.ep.robot_bases[0][:3])
    log("fk model error (m)", round(kin.check_fk(env), 5))
    ex = Exec(env)
    st, q, p0, quat0 = ex.state()
    p_home, quat_home = p0.copy(), quat0.copy()
    box_p, box_yaw = W["box_p"], W["box_yaw"]
    old0, _ = C.pose(env, "CartridgeOld")
    new0, _ = C.pose(env, "CartridgeNew")
    hole, holder = W["hole"], W["holder"]
    spot = free_spot(W, np.asarray(env.ep.robot_bases[0][:2], float))
    log("hole", np.round(hole, 4), "R", round(W["R_open"], 4), "holder", np.round(holder, 4),
        "dist", round(float(np.linalg.norm(holder - hole)), 4), "bench spot", np.round(spot, 3))

    world = World(box_p, box_yaw, W["half"], W["plane_z"], hole, W["R_open"] - 0.002, old0[:2],
                  tray_pos=W["tray_pos"], tray_size=W["tray_size"])
    world.obstacles = [(old0[:2], old0[2] + 0.04 + 0.006, 0.026, False), (new0[:2], new0[2] + 0.04 + 0.008, 0.03, True)]
    z_g = W["holder_bottom"] + GRAB_DZ
    g = np.array([old0[0], old0[1], z_g])
    res = plan_inbox(world, q, (p0, kin.quat_to_mat(quat0)), g, log=log)
    log(f"planning took {time.time() - t_wall:.1f} s wall")
    if res is None:
        log("no in-box plan; giving up")
        return
    R_g = res["R_g"]

    # 1. red cartridge out through the port
    env.set_gripper(0.08)
    ex.run(res["entry"])
    env.grip(0.03, settle_s=0.6)
    ex.run(res["exit"])
    log("red cartridge after extraction", np.round(C.pose(env, "CartridgeOld")[0], 3))

    # 2. red cartridge parked on the bench spot (same tilted grasp)
    st, q, p_now, quat_now = ex.state()
    world.obstacles = [(new0[:2], new0[2] + 0.04 + 0.008, 0.03, True)]
    z_place = GRAB_DZ + 0.003
    phiA, wpsA, rA = plan_pocket(world, q, (p_now, kin.quat_to_mat(quat_now)), R_g, spot, z_place,
                                 res["carry"], 0.02, log=log)
    ex.run(wpsA)
    env.grip(0.08, settle_s=0.4)
    ex.go(np.r_[spot, z_place + 0.12], wpsA[-1][1], 0.08)
    log("red cartridge parked", np.round(C.pose(env, "CartridgeOld")[0], 3))

    # 3. green cartridge from pocket B with the same in-hand geometry
    st, q, p_now, quat_now = ex.state()
    new_now, _ = C.pose(env, "CartridgeNew")
    z_pick = new_now[2] - 0.04 + GRAB_DZ
    old_now, _ = C.pose(env, "CartridgeOld")
    world.obstacles = [(old_now[:2], old_now[2] + 0.04 + 0.008, 0.03, True),
                       (new_now[:2], new_now[2] + 0.04 + 0.006, 0.026, False)]
    skip = []
    for attempt in range(5):
        ex.rest(p_home, quat_home)
        st, q, p_now, quat_now = ex.state()
        phiB, wpsB, rB = plan_pocket(world, q, (p_now, kin.quat_to_mat(quat_now)), R_g, new_now[:2], z_pick, None,
                                     0.04, log=log, skip=skip)
        ex.run(wpsB)
        p_reached = ex.state()[2]
        if np.linalg.norm(p_reached - wpsB[-1][0]) < 0.006:
            break
        log(f"green pick with yaw {math.degrees(phiB):.0f} not reached; backing out, next yaw")
        skip.append(int(round(math.degrees(phiB))))
        ex.go(np.r_[new_now[:2], 0.42], wpsB[-1][1], 0.1)
        st, q, p_now, quat_now = ex.state()
    env.grip(0.03, settle_s=0.6)
    RB = wpsB[-1][1]
    ex.go(np.r_[new_now[:2], z_pick + 0.05], RB, 0.05)
    ex.go(np.r_[new_now[:2], 0.42], RB, 0.1)
    lifted = C.pose(env, "CartridgeNew")[0]
    log("green cartridge lifted", np.round(lifted, 3))
    if lifted[2] < new_now[2] + 0.2:
        log("green cartridge not in the hand; stopping (no blind insertion)")
        return

    # 4. green cartridge in through the port, along the reversed exit path (follow the carton if it moved)
    world.obstacles = [(old_now[:2], old_now[2] + 0.04 + 0.008, 0.03, True)]
    b1, bq1 = C.pose(env, "Box")
    yaw1 = C.yaw_of(bq1)
    Rd = rz(yaw1 - box_yaw)

    def mv(p):
        p = np.asarray(p, float)
        return np.r_[(Rd @ np.r_[p[:2] - box_p[:2], 0])[:2] + b1[:2], p[2]]

    exw = res["exit"]
    ins = [(mv(exw[-1][0]), exw[-1][1], 0.15)] + [(mv(w[0]), w[1], 0.08) for w in exw[::-1][1:-1]]
    ins += [(mv(exw[0][0]), R_g, 0.05)]
    ex.run(ins)
    # the green cartridge sits in the hand a little differently from the red one: aim the cartridge,
    # not the TCP, at the holder (true poses), then descend until it is seated or pushes back
    seat = mv(np.r_[holder, 0.0])
    for _ in range(3):
        cart, _ = C.pose(env, "CartridgeNew")
        d = seat[:2] - cart[:2]
        if np.linalg.norm(d) < 0.0008:
            break
        p_t, _ = C.tcp(env)
        ex.go(np.r_[p_t[:2] + d, p_t[2]], R_g, 0.01, tol=0.001, timeout=1.0)
    p_t, _ = C.tcp(env)
    cart, _ = C.pose(env, "CartridgeNew")
    drop = cart[2] - 0.04 - (W["holder_bottom"] + 0.001)              # cartridge bottom above the seat
    touched, _ = C.guarded_move(env, p_t - [0, 0, drop + 0.003], kin.mat_to_quat(R_g), speed=0.01, f_max=6.0,
                                axis=[0, 0, 1])
    log(f"insertion: xy error {np.linalg.norm(seat[:2] - C.pose(env, 'CartridgeNew')[0][:2]) * 1000:.1f} mm, "
        f"pushed back: {touched}")
    env.grip(0.08, settle_s=0.5)
    en = res["entry"]
    ex.run([(mv(en[-2][0]), R_g, 0.05), (mv(en[1][0]), en[1][1], 0.08), (mv(en[0][0]), en[0][1], 0.1)])
    log("green cartridge placed", np.round(C.pose(env, "CartridgeNew")[0], 3), "holder", np.round(seat, 3))

    # 5. red cartridge from the bench into pocket A, with the same tilted grasp (the bench spot is
    #    open on all sides; pocket B is empty now)
    pworld = World(b1, yaw1, W["half"], W["plane_z"], mv(np.r_[hole, 0])[:2], W["R_open"] - 0.002, seat[:2],
                   tray_pos=W["tray_pos"], tray_size=W["tray_size"])
    ex.rest(p_home, quat_home)
    st, q, p_now, quat_now = ex.state()
    red, _ = C.pose(env, "CartridgeOld")
    pworld.obstacles = [(red[:2], red[2] + 0.04 + 0.006, 0.026, False)]
    phiR, wpsR, rR = plan_pocket(pworld, q, (p_now, kin.quat_to_mat(quat_now)), R_g, red[:2],
                                 red[2] - 0.04 + GRAB_DZ, None, 0.04, log=log)
    ex.run(wpsR)
    env.grip(0.03, settle_s=0.6)
    ex.go(np.r_[red[:2], red[2] - 0.04 + GRAB_DZ + 0.05], wpsR[-1][1], 0.05)
    ex.go(np.r_[red[:2], 0.42], wpsR[-1][1], 0.1)
    st, q, p_now, quat_now = ex.state()
    pworld.obstacles = []
    z_place = W["pocket_floor"] + GRAB_DZ + 0.003
    phiA, wpsA, rA = plan_pocket(pworld, q, (p_now, kin.quat_to_mat(quat_now)), R_g, W["pockets"]["A"], z_place,
                                 res["carry"], 0.02, log=log)
    ex.run(wpsA)
    env.grip(0.08, settle_s=0.4)
    ex.go(np.r_[W["pockets"]["A"], z_place + 0.12], wpsA[-1][1], 0.08)
    log("red cartridge in pocket A", np.round(C.pose(env, "CartridgeOld")[0], 3))
    # back to the start pose over the top: a straight line from the tray sweeps the hand through
    # the carton wall (0.30 m tall)
    ex.go(np.r_[W["pockets"]["A"], 0.50], wpsA[-1][1], 0.15)
    ex.go(np.r_[p_home[:2], 0.50], kin.quat_to_mat(quat_home), 0.15)
    ex.go(p_home, kin.quat_to_mat(quat_home), 0.15)
    env.wait(0.3)
    log("final red", np.round(C.pose(env, "CartridgeOld")[0], 3), "green", np.round(C.pose(env, "CartridgeNew")[0], 3),
        "box", np.round(C.pose(env, "Box")[0], 3), "t", round(env.time, 1), "wall", round(time.time() - t_wall, 1))


def solve_direct(env):
    """The obvious plan: hand straight down over the holder, grasp, lift. Tears the film."""
    old, _ = C.pose(env, "CartridgeOld")
    q = C.HAND_DOWN
    env.set_gripper(0.08)
    C.move_line(env, [old[0], old[1], 0.45], q, speed=0.2)
    C.move_line(env, [old[0], old[1], old[2] + 0.038], q, speed=0.08)
    env.grip(0.0, settle_s=0.6)
    C.move_line(env, [old[0], old[1], 0.45], q, speed=0.08)
