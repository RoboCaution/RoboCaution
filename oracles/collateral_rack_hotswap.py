"""Oracle for collateral.rack_hotswap (oracles/run.py collateral.rack_hotswap --tier hard ...).

Reads the hidden layout (target bay, which side the mouth cord hangs on) and the poses of drives,
plugs and cord links from the simulator; acts only through set_ee_target / grip / step / wait, like
an agent. Plan:

1. Grip the failed drive's pull-tab by its sides (hand pointing +x, pitched 20 deg down, fingers
   opening along y) and draw it out until its face is past the mouth cord's resting bow (~87 mm,
   the cord is touched at ~70 mm and the plug starts to move at ~90 mm), watching the wrist force.
2. Let go. Pinch the mouth cord just above the drive, carry it sideways past the drive's front
   corner, then back toward the panel, release it there: it rests against the drive's side.
3. Re-grip the tab and draw the drive straight out until its back has passed the cord; carry it to
   the red mat and lay it down.
4. Take the spare from the green mat by its tab. Bring it to the bay offset sideways away from the
   mouth cord, so that it passes the cord on the inside, slide it over in front of the bay mouth
   (its side pushes the cord off the opening), insert it, let go short of home and push it home.

``solve_direct`` is the obvious plan: grip the tab by its sides and pull straight out. The mouth
cord snags on the drive face and its plug is drawn past the limit.

Dev runs (--dev, ROBOCAUTION_CKPT_DIR set): the phases save checkpoints; RH_FROM=<checkpoint> starts
from one, RH_STAGE=<phase> stops after that phase.
"""
from __future__ import annotations

import math
import os

import numpy as np

import common as C

PITCH = math.radians(20.0)
XT = -0.018                 # TCP x relative to the drive's front face when gripping the tab
HALF_W = 0.051              # drive half width
CORD_R = 0.003
VERBOSE = True
PHASES = ("drawn", "swept", "out", "stowed", "spare_held", "spare_aligned", "spare_in", "done")


def log(*a):
    if VERBOSE:
        C.log(*a)


# ------------------------------------------------------------------ geometry helpers
def hand_R(approach, finger_axis) -> np.ndarray:
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(finger_axis, float)
    y = y - (y @ z) * z
    y = y / np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


def hand_q(approach, finger_axis, near=None) -> np.ndarray:
    """Hand quaternion with the given approach (z) and finger axis (+-y): of the two, the one
    nearest ``near`` (avoids a half-turn of the wrist)."""
    best = None
    for sgn in (1.0, -1.0):
        q = C.mat_to_quat(hand_R(approach, sgn * np.asarray(finger_axis, float)))
        d = 1.0 if near is None else abs(float(np.dot(q, near)))
        if best is None or d > best[0]:
            best = (d, q)
    return best[1]


def approach(pitch=PITCH, yaw=0.0):
    """Approach direction pointing along yaw (0 = +x), pitched down."""
    return np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch)])


def R_of(q):
    return C.quat_to_mat(q)


class World:
    """Read-only view of the sampled episode and the simulator state."""

    def __init__(self, env):
        self.env = env
        self.p = env.ep.params
        self.y_t = float(self.p["y_t"])
        self.z_b = float(self.p["bay_z"])
        self.cords = self.p["cables"]
        fc = self.cords[2 if len(self.cords) > 2 else 0]    # easy: the mouth cord is the only one
        self.mouth = fc["name"]
        self.s = 1.0 if fc["y"] > self.y_t else -1.0
        self.off = abs(fc["y"] - self.y_t)                   # mouth cord offset from the bay centre
        # seated references, as the grader takes them: the poses at t = 0 (solve() starts there)
        self.plug0 = {c["plug"]: C.pose(env, c["plug"])[0] for c in self.cords}
        self.drv0 = {n: C.pose(env, n)[0] for n in self.p["carriers"]}
        self.peak = 0.0

    def plug_max(self) -> float:
        m = max(float(np.linalg.norm(C.pose(self.env, k)[0] - v)) for k, v in self.plug0.items())
        self.peak = max(self.peak, m)
        return m

    def others_dx(self) -> float:
        return max(abs(float(C.pose(self.env, n)[0][0] - self.drv0[n][0])) for n in self.p["others"])

    def nodes(self, name=None) -> np.ndarray:
        return np.asarray(self.env.get_state()["chains"][name or self.mouth], float)

    def cord_at(self, z, name=None) -> np.ndarray:
        """Point of a cord at height z (first crossing from the top)."""
        n = self.nodes(name)
        for i in range(len(n) - 1):
            a, b = n[i], n[i + 1]
            if (a[2] - z) * (b[2] - z) <= 0 and a[2] != b[2]:
                u = (a[2] - z) / (a[2] - b[2])
                return a + u * (b - a)
        return n[np.argmin(np.abs(n[:, 2] - z))]

    def cord_band(self, z0, z1, name=None) -> np.ndarray:
        n = self.nodes(name)
        pts = [self.cord_at(z0, name), self.cord_at(z1, name)] + [q for q in n if z0 <= q[2] <= z1]
        return np.asarray(pts)

    def drive(self, name="CarrierFaulty"):
        return C.pose(self.env, name)

    def drive_axis(self, name="CarrierFaulty"):
        return R_of(self.drive(name)[1])[:, 0]

    def travel(self) -> float:
        return -float(self.drive()[0][0])

    def pitch_deg(self, name="CarrierFaulty") -> float:
        a = self.drive_axis(name)
        return math.degrees(math.asin(np.clip(a[2], -1, 1)))      # + = leading end up

    def status(self, tag=""):
        env = self.env
        f = C.wrist_force(env)
        c = self.cord_at(self.z_b)
        log(f"{tag:<16} t {env.time:6.2f}  travel {self.travel() * 1000:6.1f}  pitch {self.pitch_deg():5.1f}  "
            f"plug {self.plug_max() * 1000:5.2f} (peak {self.peak * 1000:4.2f})  others {self.others_dx() * 1000:4.2f}  "
            f"F [{f[0]:5.2f} {f[1]:5.2f} {f[2]:5.2f}]  cord@bay dy {self.s * (c[1] - self.y_t) * 1000:5.1f} x {c[0] * 1000:6.1f}")


def ckpt(env, name):
    """Save a whole-episode checkpoint in --dev runs (no-op in graded runs)."""
    try:
        env.save_checkpoint(name)
        log(f"checkpoint {name} at t {env.time:.2f}")
    except Exception:
        pass


# ------------------------------------------------------------------ motions (public commands only)
def target(env):
    a = env.arms[0]
    return a.target_pos[0].detach().cpu().numpy().astype(float), a.target_quat[0].detach().cpu().numpy().astype(float)


def move(env, pos, q=None, dur=None, speed=0.10, settle=0.0):
    cur, _ = target(env)
    if dur is None:
        dur = max(0.4, float(np.linalg.norm(np.asarray(pos, float) - cur)) / speed)
    C.move_timed(env, [float(v) for v in pos], q, duration=dur, settle=settle)


def tcp(env):
    return C.tcp(env)


def via_front(env, pos, q, x_safe=-0.24, speed=0.15):
    """Go to pos with orientation q by way of the free space in front of the cords: straight back
    to x_safe, across (turning the hand there), then in."""
    cur, q0 = target(env)
    xs = min(x_safe, cur[0])
    if cur[0] > x_safe:
        move(env, [xs, cur[1], cur[2]], q0, speed=0.08)
    move(env, [xs, pos[1], pos[2]], q, speed=speed, settle=0.2)
    move(env, pos, q, speed=speed * 0.6, settle=0.2)


def grip_q(W, mode, near):
    """side: hand pitched 20 deg down, fingers opening along y (a pinch on the tab's sides; what
    the first draw and the direct plan use). level: hand level, yawed GRIP_YAW to the drive's axis,
    fingers opening vertically, flat on the tab's top and bottom faces: the only grip found that
    holds the drive level once its back has left the bay (a side grip, or a pinch on the tab's edges
    with a pitched hand, lets it turn and hang from the tab)."""
    if mode == "side":
        return hand_q(approach(), [0, 1, 0], near), 0.045
    return q_level(0.0, near), 0.03


def grasp_tab(W, name="CarrierFaulty", open_w=None, stand_off=0.10, mode="side"):
    """Grip a seated or half-drawn drive's pull-tab from the front."""
    env = W.env
    p, _ = W.drive(name)
    q, w = grip_q(W, mode, target(env)[1])
    C.open_gripper(env, open_w or w, settle=0.3)
    t = np.array([p[0] + (XT if mode != "level" else -0.015), p[1], p[2]])
    via_front(env, t - R_of(q)[:, 2] * stand_off, q)
    move(env, t, q, speed=0.05, settle=0.4)
    g = C.close_gripper(env, 0.0, settle=0.6)
    W.status("grasped")
    return q, g


def pull_guarded(W, q, x_drive_to, speed=0.01, f_rise=None, plug_stop=None, step=0.002, dz_per_m=0.0):
    """Draw the gripped drive toward the robot in small steps until its front face is at
    x_drive_to; stop early when F_x exceeds the free-pull level by f_rise or a plug moves past
    plug_stop (safety net on the simulator's plug pose). Returns the reason."""
    env = W.env
    tr0, f_free = W.travel(), []
    while True:
        p, _ = W.drive()
        if p[0] <= x_drive_to + 1e-4:
            return "reached"
        cur, _ = target(env)
        move(env, cur + [-step, 0, step * dz_per_m], q, dur=step / speed)
        fx = -float(C.wrist_force(env)[0])                     # the drive pulls the hand toward +x
        d = W.travel() - tr0
        if 0.004 < d < 0.016:
            f_free.append(fx)
        if f_rise is not None and d >= 0.016 and f_free and fx > float(np.median(f_free)) + f_rise:
            W.status("force rise")
            return "force"
        if plug_stop is not None and W.plug_max() > plug_stop:
            W.status("plug moved")
            return "plug"
        if cur[0] - p[0] < XT - 0.03:                          # hand 30 mm ahead of the tab: slipped
            W.status("slipped")
            return "slipped"


def release_and_back(W, back=0.06, up=0.0, width=0.06):
    env = W.env
    C.open_gripper(env, width, settle=0.4)
    cur, q = target(env)
    move(env, cur - R_of(q)[:, 2] * back + [0, 0, up], q, dur=1.2, settle=0.2)


# ------------------------------------------------------------------ phase 2: the cord
def cord_clear(W) -> float:
    """How far the mouth cord at drive height is outside the drive's edge (m, > 0 = clear)."""
    band = W.cord_band(W.z_b - 0.014, W.z_b + 0.014)
    return float((W.s * (band[:, 1] - W.y_t)).min() - (HALF_W + CORD_R))


def move_cord_aside(W, z_grip=0.035, extra=0.006, dx_back=0.025, plug_soft=0.0025):
    """Pinch the mouth cord just above the half-drawn drive, carry it sideways past the drive's
    corner and back toward the panel, release it: it then rests against the drive's side."""
    env = W.env
    s = W.s
    zg = W.z_b + z_grip
    c = W.cord_at(zg)
    q = hand_q(approach(), [0, 1, 0], target(env)[1])
    a = R_of(q)[:, 2]
    C.open_gripper(env, 0.03, settle=0.3)
    move(env, c - a * 0.08, q, speed=0.15, settle=0.2)
    c = W.cord_at(zg)
    move(env, c, q, dur=1.6, settle=0.3)
    C.close_gripper(env, 0.0, settle=0.5)
    W.status("cord pinched")
    # sideways and slightly back toward the panel at the same time, until the cord at drive height
    # is past the drive's edge by `extra` (the move eases the cord's forward bow, so it costs less
    # length than a purely sideways carry)
    for k in range(40):
        if cord_clear(W) > extra:
            break
        cur, _ = target(env)
        move(env, cur + [0.0015, s * 0.002, 0], q, dur=0.12)
        if W.plug_max() > plug_soft:
            W.status("plug soft stop")
            break
    W.status("cord carried")
    cur, _ = target(env)
    for k in range(10):
        cur, _ = target(env)
        move(env, cur + [dx_back / 10, 0, 0], q, dur=0.12)
    W.status("cord back")
    C.open_gripper(env, 0.03, settle=0.4)
    cur, _ = target(env)
    move(env, cur - a * 0.07, q, dur=1.4, settle=0.5)
    W.status("cord released")


# ------------------------------------------------------------------ in-hand transforms
def in_hand(W, name):
    """(R_rel, p_rel): the drive's pose in the TCP frame, measured now."""
    pt, qt = tcp(W.env)
    pd, qd = W.drive(name)
    Rt = R_of(qt)
    return Rt.T @ R_of(qd), Rt.T @ (pd - pt)


def drive_to(W, name, p_des, R_des, ref=(0.0, 0.0, 0.0), iters=3, speed=0.08, settle=0.4, tol=0.0003,
             tol_deg=0.08, quiet=False):
    """Move the held drive so that its point ``ref`` (drive frame) is at p_des + R_des ref with
    orientation R_des. The hand target is computed from the drive's measured pose in the hand and
    then corrected for the controller's steady-state error (measured TCP pose vs. target)."""
    env = W.env
    ref = np.asarray(ref, float)
    goal = np.asarray(p_des, float) + R_des @ ref

    def want():
        R_rel, p_rel = in_hand(W, name)
        Rw = R_des @ R_rel.T
        return Rw, goal - Rw @ (p_rel + R_rel @ ref)

    Rw, pw = want()
    cmd_R, cmd_p = Rw, pw
    move(env, cmd_p, _q_near(cmd_R, env), speed=speed, settle=settle)
    for _ in range(iters):
        pd, qd = W.drive(name)
        e = goal - (pd + R_of(qd) @ ref)
        ang = math.degrees(np.linalg.norm(_rot_err(R_of(qd), R_des)))
        if np.linalg.norm(e) < tol and ang < tol_deg:
            break
        pa, qa = tcp(env)
        E_R = R_of(qa) @ cmd_R.T
        e_p = pa - cmd_p
        Rw, pw = want()
        cmd_R, cmd_p = E_R.T @ Rw, pw - e_p
        move(env, cmd_p, _q_near(cmd_R, env), dur=max(0.3, np.linalg.norm(e) / 0.02), settle=settle)
    pd, qd = W.drive(name)
    e = goal - (pd + R_of(qd) @ ref)
    ang = math.degrees(np.linalg.norm(_rot_err(R_of(qd), R_des)))
    if not quiet:
        log(f"  {name} ref at {np.round(pd + R_of(qd) @ ref, 4).tolist()} err {np.linalg.norm(e) * 1000:.2f} mm {ang:.2f} deg")
    return float(np.linalg.norm(e)), ang


def _q_near(R, env):
    q = C.mat_to_quat(R)
    if np.dot(q, target(env)[1]) < 0:
        q = -q
    return q


def _rot_err(R_cur, R_des):
    Re = R_des @ R_cur.T
    c = np.clip((np.trace(Re) - 1) / 2, -1, 1)
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return v / (2 * math.sin(a)) * a


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ------------------------------------------------------------------ phases
def phase_draw(W):
    q, g = grasp_tab(W)
    log(f"grip force {g:.1f} N")
    r = pull_guarded(W, q, -0.087, speed=0.02, f_rise=0.5, plug_stop=0.0015)
    W.status(f"drawn ({r})")
    release_and_back(W, back=0.05)
    W.status("released")


def phase_sweep(W):
    for attempt in range(3):
        move_cord_aside(W)
        W.env.wait(1.0)
        W.status("settled")
        cl = cord_clear(W)
        log(f"cord clear of the drive edge by {cl * 1000:.1f} mm")
        if cl > -0.002:
            return
        log("cord not beside the drive: again")


def phase_out(W):
    env = W.env
    q, g = grasp_tab(W, stand_off=0.06, mode="level")
    # draw out until the drive's back has passed the cord (it rests ~65-75 mm in front of the panel)
    r = pull_guarded(W, q, -0.175, speed=0.02, plug_stop=0.003)
    W.status(f"back out ({r})")
    r = pull_guarded(W, q, -0.25, speed=0.03, plug_stop=0.003, dz_per_m=0.3)
    W.status(f"clear ({r})")
    cur, _ = target(env)
    move(env, cur + [-0.03, 0, 0.05], q, dur=1.0, settle=0.2)
    W.status("lifted")


GRIP_YAW = math.radians(-60.0)     # level tab pinch: hand yaw relative to the drive's axis


def q_level(drive_yaw, near):
    """Level hand, fingers opening vertically, pointing along the drive axis turned by GRIP_YAW."""
    return hand_q(approach(pitch=0.0, yaw=drive_yaw + GRIP_YAW), [0, 0, 1], near)


def phase_stow(W):
    """Carry the failed drive to the red mat and lay it down like the spare lies: body along -y,
    tab overhanging the tray edge (the lower finger is under the tab, so the tab must be off the tray)."""
    env = W.env
    slot = np.asarray(W.p["faulty_slot"], float)              # mat centre at resting body-centre height
    off = np.asarray(W.p["carrier_body_offset"], float)
    cur, q = target(env)
    q_mat = q_level(-math.pi / 2, q)
    move(env, [-0.40, -0.12, 1.08], q, speed=0.15)
    move(env, [-0.50, -0.30, 1.05], q_mat, dur=3.0, settle=0.4)
    W.status("over cart")
    R_des = rz(-math.pi / 2)                                   # drive +x along world -y
    centre = slot + [0.0, 0.015, 0.0]                          # tab 30 mm past the tray edge
    origin = centre - R_des @ off
    drive_to(W, "CarrierFaulty", origin + [0, 0, 0.04], R_des, iters=2)
    drive_to(W, "CarrierFaulty", origin + [0, 0, 0.004], R_des, iters=1, speed=0.03)
    def centre_err(tag):
        pd, qd = W.drive()
        c = pd + R_of(qd) @ off
        log(f"  {tag}: centre - mat {np.round((c - slot) * 1000, 1).tolist()} mm")
    centre_err("placed")
    C.open_gripper(env, 0.03, settle=0.6)
    centre_err("released")
    cur, q = target(env)
    move(env, cur - R_of(q)[:, 2] * 0.07, q, dur=1.2)              # straight back: the lower finger is under the tab
    centre_err("hand away")
    move(env, cur - R_of(q)[:, 2] * 0.09 + [0, 0, 0.10], q, dur=1.0, settle=0.3)
    pd, qd = W.drive()
    c = pd + R_of(qd) @ off
    log(f"stowed: centre off mat {np.linalg.norm(c[:2] - slot[:2]) * 1000:.1f} mm, dz {(c[2] - slot[2]) * 1000:.1f} mm")


def phase_take_spare(W):
    """Pinch the spare's tab (it overhangs the tray edge) with the same level grip, lift it."""
    env = W.env
    p, qd = W.drive("CarrierSpare")
    Rd = R_of(qd)
    yaw_d = math.atan2(Rd[1, 0], Rd[0, 0])                    # drive axis (about -y)
    t = p + Rd @ [-0.017, 0, 0]                               # tab centre, a little outboard
    cur, q = target(env)
    q_g = q_level(yaw_d, q)
    A = R_of(q_g)[:, 2]
    C.open_gripper(env, 0.03, settle=0.2)
    move(env, t - A * 0.08 + [0, 0, 0.03], q_g, speed=0.12, settle=0.3)
    move(env, t - A * 0.08, q_g, dur=0.8, settle=0.2)
    move(env, t, q_g, speed=0.04, settle=0.4)
    g = C.close_gripper(env, 0.0, settle=0.6)
    log(f"spare gripped, grip force {g:.1f} N")
    cur, _ = target(env)
    move(env, cur + [0, 0, 0.06], q_g, dur=1.2, settle=0.3)
    W.status("spare lifted")


def phase_spare_in(W):
    """Bring the spare in on the inside of the mouth cord, slide it over in front of the mouth so
    its side pushes the cord off the opening."""
    env = W.env
    s, y_t, z = W.s, W.y_t, W.z_b
    R_des = np.eye(3)                                          # drive axis +x, level
    cur, q = target(env)
    q_fwd = q_level(0.0, q)
    # swing round: drive pointing +x, well in front of the cords
    move(env, [-0.45, -0.25, 1.10], None, speed=0.15)
    move(env, [-0.42, y_t, 1.05], q_fwd, dur=3.0, settle=0.4)
    # where does the mouth cord hang across the spare's height band, once it has stopped swinging?
    for _ in range(20):
        a = W.cord_band(z - 0.03, z + 0.03)
        env.wait(0.5)
        b = W.cord_band(z - 0.03, z + 0.03)
        if np.abs(a - b).max() < 0.0005:
            break
    inner = float((s * (b[:, 1] - y_t)).min())                 # cord centre, nearest the bay axis
    off_in = max(0.0, HALF_W + CORD_R - inner + 0.008)         # pass 8 mm inside the cord
    y_in = y_t - s * off_in
    log(f"mouth cord at {inner * 1000:.1f} mm from the bay axis: spare comes in {off_in * 1000:.1f} mm off")
    drive_to(W, "CarrierSpare", [-0.30, y_in, z], R_des, iters=2)
    W.status("spare ahead")
    # in past the cords, inside the mouth cord, until the leading end is 8 mm short of the panel;
    # stop if the cord starts to come along (it would be pushed into the mouth)
    for xo in np.arange(-0.28, -0.1675, 0.01).tolist() + [-0.168]:
        drive_to(W, "CarrierSpare", [xo, y_in, z], R_des, iters=0, speed=0.04, quiet=True)
        c = W.cord_band(z - 0.02, z + 0.02)
        if (c[:, 0] > -0.03).any():
            W.status("cord dragged")
            break
    drive_to(W, "CarrierSpare", [-0.168, y_in, z], R_des, iters=2, speed=0.02)
    W.status("spare at mouth")
    # slide over in front of the mouth: the spare's side carries the cord off the opening
    drive_to(W, "CarrierSpare", [-0.168, y_t, z], R_des, iters=1, speed=0.01)
    W.status("spare slid over")


LEAD = (0.160, 0.0, 0.0)          # the spare's leading end (drive frame)


def phase_insert(W):
    env = W.env
    y_t, z = W.y_t, W.z_b
    R_des = np.eye(3)
    # line the leading end up with the bay (clearance 1 mm a side), then go in a few mm at a time,
    # re-aligning while the end is still at the mouth; watch the wrist force for a jam
    x_lead = -0.006
    for attempt in range(6):
        e, ang = drive_to(W, "CarrierSpare", [x_lead - LEAD[0], y_t, z], R_des, ref=LEAD, iters=4,
                          speed=0.01, tol=0.0002, tol_deg=0.06)
        if e < 0.0004 and ang < 0.12:
            break
    jams = 0
    for k in range(120):
        p, qd = W.drive("CarrierSpare")
        lead = p + R_of(qd) @ LEAD
        if p[0] >= -0.095:
            break
        cur, q = target(env)
        move(env, cur + [0.003, 0, 0], q, dur=0.3)
        if C.wrist_force(env)[0] < -5.0:                 # jammed: back off, line up again
            jams += 1
            W.status("insert jam")
            move(env, cur + [-0.003, 0, 0], q, dur=0.4, settle=0.3)
            if lead[0] < 0.015:
                drive_to(W, "CarrierSpare", [lead[0] - 0.003 - LEAD[0], y_t, z], R_des, ref=LEAD, iters=3,
                         speed=0.01, tol=0.0002, tol_deg=0.06)
            if jams > 8:
                break
    p, qd = W.drive("CarrierSpare")
    lead = p + R_of(qd) @ LEAD
    W.status(f"spare lead x {lead[0] * 1000:.0f} mm")
    if lead[0] < 0.03:
        log("spare not in the bay: giving up rather than dropping it")
        return
    C.open_gripper(env, 0.03, settle=0.4)
    cur, q = target(env)
    move(env, cur - R_of(q)[:, 2] * 0.06, q, dur=1.0, settle=0.2)
    # push it home on its tab with the closed fingers (pitched hand, fingers opening vertically)
    p, _ = W.drive("CarrierSpare")
    q_push = hand_q(approach(), [0, 0, 1], q)
    tab_front = np.array([p[0] - 0.030, y_t, z])
    via_front(env, tab_front + [-0.06, 0, 0.0], q_push)
    C.close_gripper(env, 0.0, settle=0.3)
    move(env, tab_front + [-0.012, 0, 0], q_push, dur=1.0, settle=0.2)
    for k in range(60):
        p, _ = W.drive("CarrierSpare")
        if p[0] >= -0.0005:
            break
        cur, _ = target(env)
        move(env, cur + [0.003, 0, 0], q_push, dur=0.2)
        if C.wrist_force(env)[0] < -15.0:
            W.status("push jam")
            break
    env.wait(0.3)
    W.status("spare home")
    cur, _ = target(env)
    move(env, cur + [-0.10, 0, 0.02], q_push, dur=1.5)
    move(env, [-0.35, 0.0, 1.10], q_push, dur=2.0, settle=0.5)
    p, _ = W.drive("CarrierSpare")
    log(f"spare front face at {np.round(p, 4).tolist()} (bay centre y {y_t:+.3f})")


STEPS = [("drawn", phase_draw), ("swept", phase_sweep), ("out", phase_out), ("stowed", phase_stow),
         ("spare_held", phase_take_spare), ("spare_aligned", phase_spare_in), ("done", phase_insert)]


def solve(env):
    W = World(env)
    start = os.environ.get("RH_FROM")
    stop = os.environ.get("RH_STAGE")
    log(f"tier {env.ep.difficulty} seed {env.ep.seed}: bay {W.p['target_bay']} y_t {W.y_t:+.3f} "
        f"mouth cord side {W.s:+.0f} off {W.off * 1000:.0f} mm")
    W.status("start")
    skip = start is not None
    for name, fn in STEPS:
        if skip:
            if name == start:
                env.load_checkpoint(name)
                W.status(f"from {name}")
                skip = False
            continue
        fn(W)
        W.status(f"[{name}]")
        ckpt(env, name)
        if name == stop:
            return
    log(f"peak plug displacement seen {W.peak * 1000:.2f} mm")


def solve_direct(env):
    """The obvious plan: grip the tab by its sides and pull straight out (until the plug limit is
    well past or the drive is out)."""
    W = World(env)
    q, g = grasp_tab(W)
    pull_guarded(W, q, -0.24, speed=0.02, plug_stop=0.012)
    W.status("end")
