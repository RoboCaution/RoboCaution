"""Oracle for force.connector_insert (oracles/run.py force.connector_insert --tier medium ...).

Reads the plug, board and lock-tab poses from the simulator (full state); acts only through
set_ee_target / move_ee / grip / step / wait, like an agent. The push is force-guided with the
robot's own sensing only (wrist force), the way an agent's could be. Plan:

1. Grasp the plug across its 14 mm width, hand straight down, fingers square on the grip section with
   the fingertips resting on the collar.
2. Lift 30 mm above the socket rim, carry over the socket, turn the plug to the socket's yaw, correct
   the plug's tilt in the hand, hover 3 mm above the rim with the nose centred on the cavity axis.
3. Take the wrist force at hover (weight + cable pull) as the baseline. Descend in 0.5 mm steps
   until the push passes 0.3 x the nominal F_seat, then 0.2 mm every 0.1 s. Under `ik` the arm
   pushes sideways by ~0.7-0.8 N per N of downward push, so two servos run every step: the
   command's sideways offset follows the wrist's horizontal force back to its hover baseline, and the
   command's orientation keeps the measured hand axis (tcp_quat) on the socket axis (freed sideways,
   the hand would pitch and tilt the plug into the jam law). Depth is estimated as an agent could:
   the hand's descent since the push first registered (the plug then 1 mm in), less the board's
   sag (push / 30 N per mm, the prompt's figure). Seated when that estimate passes 6.3 mm, or when
   the hand drops by more than 0.4 mm in one step (the plug settling onto the floor): the command is
   held for 0.3 s with the servos running, then the whole command (position, offset, orientation) is
   unwound to the hand's actual pose over 0.4 s and raised until the push is gone. At 1.3 x the
   nominal F_seat the push is aborted (jammed) before the board cracks.
4. Open 1 mm per side, lift clear, close the fingers, touch the lock tab with the fingertips (guarded)
   and press it in 0.2 mm steps until it has gone 3.2 mm past first contact or, past 2 mm, the push
   rises above 1.6 x the nominal F_lock (the tab is at the bottom); stop at 12 N. Lift away.

``solve_direct`` is the obvious plan: grasp, carry, then command the plug 8 mm below the rim in one
move, let go and press the tab until it goes in. Under `ik` that move builds only ~8-10 N, the plug
stops about 3 mm deep unseated (and leans on the socket sideways), and the tab of the unseated
plug does not move: the press exceeds lock_force.

Development: ``P`` holds the knobs the experiment scripts vary.
"""
from __future__ import annotations

import math

import numpy as np

import common as C
from robocaution.core.geometry import (inverse_transform_points, quat_conj, quat_from_yaw, quat_mul, quat_rotate,
                                      yaw_deg_of)
from robocaution.core.spec import load_spec

VERBOSE = True
TIP_BELOW_TCP = 0.0088          # Panda fingertip below the TCP (spec Capacitor.tcp_above_tip)
GRASP_BELOW_TOP = 0.0032        # TCP below the plug's top: fingertips resting on the collar

P = {
    "hover": 0.003,             # plug bottom above the rim before the push
    "coarse_step": 0.0005,      # command step while the push is light
    "fine_step": 0.0002,        # command step once the push passes fine_from x F_nominal
    "fine_from": 0.3,
    "dwell": 0.10,              # s after each coarse step (approach)
    "fine_dwell": 0.10,         # s after each fine step
    "lat_gain": 0.15,            # fraction of the horizontal-force error corrected per step (m per N via k_lat)
    "k_lat": 1500.0,            # N/m, assumed lateral arm stiffness for the force servo
    "lat_servo": True,
    "lean": 0.0,                # N the sideways servo over-compensates by (plug held against the far wall) ...
    "lean_from": 0.0,           # ... once the push passes this x F_nominal (the nose well inside the cavity)
    "ori_servo": True,          # keep the measured hand axis on the socket axis (tcp_quat)
    "ori_gain": 0.5,
    "seat_est": 0.0063,         # m, estimated depth at which the plug counts as seated
    "touch_push": 0.5,          # N, the push at which the plug is taken to be 1 mm in (start of the resistance)
    "k_board": 30000.0,         # N/m, the board's sag per newton (prompt: 1 mm takes about 30 N)
    "press_step": 0.0002,
    "press_max": 12.0,
    "offset": (0.0, 0.0),       # deliberate lateral error of the hover (experiments)
    "skew_deg": 0.0,            # deliberate tilt of the push direction from the socket axis (experiments)
    "tilt_deg": 0.0,            # deliberate tilt of the plug about the finger axis (experiments)
    "stall_dz": 0.00002,        # m: a fine step that moves the hand less than this has met the floor
    "seat_near": 0.0058,        # m: estimated depth at which a stall counts as seated
    "push_max": 1.3,            # x F_nominal: abort the push (jammed)
    "snap_hold": 0.3,           # s the command is held once seated (the resistance relaxes)
    "unwind_steps": 10,         # steps (40 ms each) to bring the command back to the hand's pose
    "release_open": 0.001,      # opening per side when letting go of the seated plug
    "correct_tilt": True,       # align the plug's axis with the socket's before the push
    "grasp_below_top": GRASP_BELOW_TOP,   # TCP below the plug's top when grasping
}


def log(*a):
    if VERBOSE:
        C.log(*a)


# ------------------------------------------------------------------ full-state reads
class W:
    def __init__(self, env):
        self.env = env
        self.ep = env.ep
        self.p = env.ep.params
        d = load_spec(self.ep.task_id).difficulty(self.ep.difficulty)
        self.F_nom = float(d["F_seat"])                     # the prompt's nominal values
        self.F_lock = float(d["F_lock"])
        self.ph = float(self.p["plug_half_h"])
        self.sock = np.asarray(self.p["socket_local"], float)

    def pose(self, name):
        return C.pose(self.env, name)

    def rim(self):
        bp, bq = self.pose("Board")
        return bp + quat_rotate(bq, self.sock), quat_rotate(bq, [0.0, 0.0, 1.0]), bq

    def depth(self) -> float:
        pp, _ = self.pose("Plug")
        bp, bq = self.pose("Board")
        rel = inverse_transform_points(pp[None], bp, bq)[0] - self.sock
        return float(-(rel[2] - self.ph))

    def nose_offset(self) -> np.ndarray:
        """World vector from the cavity axis to the plug's bottom centre, horizontal part."""
        pp, pq = self.pose("Plug")
        bp, bq = self.pose("Board")
        bottom = pp + quat_rotate(pq, [0.0, 0.0, -self.ph])
        rel = inverse_transform_points(bottom[None], bp, bq)[0] - self.sock
        return quat_rotate(bq, [rel[0], rel[1], 0.0])

    def tilt(self) -> float:
        _, pq = self.pose("Plug")
        _, bq = self.pose("Board")
        a, b = quat_rotate(pq, [0, 0, 1.0]), quat_rotate(bq, [0, 0, 1.0])
        return math.degrees(math.acos(min(1.0, float(a @ b))))

    def travel(self) -> float:
        pp, pq = self.pose("Plug")
        tp, _ = self.pose("LockTab")
        return float(self.p["lock_tab"]["rest_local"][2] - quat_rotate(quat_conj(pq), tp - pp)[2])

    def wf(self) -> np.ndarray:
        return C.wrist_force(self.env)

    def tcp(self):
        return C.tcp(self.env)

    def target(self):
        a = self.env.arms[0]
        return a.target_pos[0].detach().cpu().numpy().astype(float), a.target_quat[0].detach().cpu().numpy().astype(float)


# ------------------------------------------------------------------ motions
def q_fingers_across(yaw_deg: float) -> np.ndarray:
    """Hand straight down, fingers closing along the horizontal direction yaw_deg + 90 deg."""
    y = (yaw_deg + 90.0) % 180.0 - 90.0
    return quat_mul(quat_from_yaw(y), np.array([0.0, 1.0, 0.0, 0.0]))


def goto(w: W, pos, quat, speed=0.05, tol=0.0003, iters=5, settle=0.25) -> np.ndarray:
    """move_ee, then close the loop on the measured TCP (the ik arm sags under load). Returns the
    command offset that was needed."""
    env = w.env
    pos = np.asarray(pos, float)
    env.move_ee(pos.tolist(), None if quat is None else list(map(float, quat)), speed=speed, tol=tol, timeout=1.0)
    cmd = pos.copy()
    for _ in range(iters):
        err = pos - w.tcp()[0]
        if np.linalg.norm(err) < tol or np.linalg.norm(err) > 0.004:
            break
        cmd = cmd + err
        env.set_ee_target(cmd.tolist(), None if quat is None else list(map(float, quat)))
        env.wait(settle)
    return cmd - pos


def tcp_for_plug(w: W, plug_target, q_plug_target):
    """TCP pose that puts the plug (as it sits in the hand now) at the target pose."""
    tp, tq = w.tcp()
    pp, pq = w.pose("Plug")
    q_rel = quat_mul(quat_conj(tq), pq)
    p_rel = quat_rotate(quat_conj(tq), pp - tp)
    q_t = quat_mul(q_plug_target, quat_conj(q_rel))
    return np.asarray(plug_target, float) - quat_rotate(q_t, p_rel), q_t


def grasp(w: W) -> None:
    env = w.env
    pp, pq = w.pose("Plug")
    q = q_fingers_across(float(yaw_deg_of(pq)))
    if P["tilt_deg"]:                                   # experiments: a grasp tilted about the finger axis
        axis = quat_rotate(q, [0.0, 1.0, 0.0])
        h = math.radians(P["tilt_deg"]) / 2
        q = quat_mul(np.array([math.cos(h), *(math.sin(h) * axis)]), q)
    g = pp + [0, 0, w.ph - P["grasp_below_top"]]
    env.grip(0.03, settle_s=0.3)
    goto(w, g + [0, 0, 0.04], q, speed=0.15, tol=0.001, iters=2)
    goto(w, g, q, speed=0.03, tol=0.0003, iters=4)
    env.grip(0.0, settle_s=0.8)
    log(f"grasp t={env.time:.2f} width={C.arm_state(env)['gripper_width'] * 1e3:.1f} mm "
        f"grip={C.arm_state(env)['grip_force']:.1f} N")


def carry_and_hover(w: W):
    """Lift, carry over the socket, align yaw and tilt, hover centred. Returns (tcp command at
    hover incl. its sag correction, hand quat, desired plug quat)."""
    env = w.env
    rim, axis, bq = w.rim()
    tp, _ = w.tcp()
    goto(w, [tp[0], tp[1], rim[2] + 0.03 + 2 * w.ph], None, speed=0.05, tol=0.002, iters=1)
    _, pq = w.pose("Plug")
    byaw, pyaw = float(yaw_deg_of(bq)), float(yaw_deg_of(pq))
    yaw = min((byaw, byaw + 180.0), key=lambda y: abs((y - pyaw + 180) % 360 - 180))
    q_plug = quat_from_yaw(yaw)                         # upright on the (level) socket axis, socket yaw
    if not P["correct_tilt"]:                           # experiments: keep the plug's tilt in the hand
        _, tq = w.tcp()
        q_plug = quat_mul(quat_from_yaw(yaw - pyaw), pq)
    above = rim + axis * (0.03 + w.ph)
    for _ in range(2):
        tgt, qt = tcp_for_plug(w, above, q_plug)
        goto(w, tgt, qt, speed=0.06, tol=0.0006, iters=2)
    off = np.zeros(3)
    off_lat = np.array([*P["offset"], 0.0])
    for _ in range(4):
        rim, axis, _ = w.rim()
        tgt, qt = tcp_for_plug(w, rim + axis * (P["hover"] + w.ph) + off_lat, q_plug)
        off = goto(w, tgt, qt, speed=0.02, tol=0.0002, iters=4)
    log(f"hover t={env.time:.2f} depth={w.depth() * 1e3:.2f} mm nose_off={np.linalg.norm(w.nose_offset()) * 1e3:.2f} mm "
        f"tilt={w.tilt():.2f} deg wf={np.round(w.wf(), 2)}")
    return tgt + off, qt


def insert(w: W, cmd0, q, trace=None) -> bool:
    """Force-guided push down the socket axis from the hover command ``cmd0``. Returns True when the
    plug seated (estimated depth, or the hand dropped as it settled) and the arm was unloaded."""
    env = w.env
    _, axis, _ = w.rim()
    if P["skew_deg"]:                                   # experiments: push along a skewed direction
        side = quat_rotate(w.rim()[2], [1.0, 0.0, 0.0])
        a = math.radians(P["skew_deg"])
        axis = math.cos(a) * axis + math.sin(a) * side
    base = w.wf()                                       # hover: plug weight + cable pull
    h_base = base - (base @ axis) * axis
    q = np.asarray(q, float)
    cmd, lat = 0.0, np.zeros(3)
    peak, latched, hold_until, z_touch, stalled = 0.0, False, None, None, 0
    u_c = None
    z_prev = float(w.tcp()[0] @ axis)
    while env.time < env.ep.time_limit_s - 25:
        f = w.wf()
        push = float(f @ axis) - float(base @ axis)     # + when pressing down on the socket
        peak = max(peak, push)
        z_now = float(w.tcp()[0] @ axis)
        if z_touch is None and push > P["touch_push"]:
            z_touch = z_now                             # the plug is ~1 mm in: the resistance starts
        # depth at the touch: 1 mm + the touch push on the nominal ramp (F_seat over 5 mm)
        s_touch = 0.001 + P["touch_push"] * 0.005 / w.F_nom
        s_est = None if z_touch is None else s_touch + (z_touch - z_now) - max(push, 0.0) / P["k_board"]
        if hold_until is None:
            # seated: the estimated depth is near 6 mm and the hand has stalled (the plug is on the floor:
            # the board is ~30x stiffer than the resistance), or the estimate is clearly past 6 mm
            stalled = stalled + 1 if (z_prev - z_now) < P["stall_dz"] else 0
            if s_est is not None and (s_est > P["seat_est"] or (s_est > P["seat_near"] and stalled >= 2)):
                latched, hold_until = True, env.time + P["snap_hold"]
            elif push > P["push_max"] * w.F_nom:        # jammed: stop before the board cracks
                log(f"insert: push {push:.1f} N without seating (estimated depth {1e3 * (s_est or 0):.2f} mm): abort")
                break
        elif env.time >= hold_until:
            break
        z_prev = z_now
        fine = push > P["fine_from"] * w.F_nom
        k = P["fine_dwell"] / P["dwell"] if fine else 1.0     # servo gains per step scale with the step
        if P["lat_servo"] and push > 0.5:
            fh = (f - (f @ axis) * axis) - h_base
            if u_c is None and push > 2.0:              # direction the arm pushes the plug sideways
                u_c = -fh / max(float(np.linalg.norm(fh)), 1e-6)
            # over-compensate by lean N: the plug stays pressed lightly against the wall on the side
            # the hand will swing to when the latch snaps (no free flight across the clearance)
            e = fh if (u_c is None or push < P["lean_from"] * w.F_nom) else fh - P["lean"] * u_c
            lat = lat + k * P["lat_gain"] * e / P["k_lat"]
        if P["ori_servo"]:
            zh = quat_rotate(w.tcp()[1], [0.0, 0.0, 1.0])       # hand approach axis, should point down the socket
            e = np.cross(zh, -axis)
            sn = float(np.linalg.norm(e))
            if sn > 1e-5:
                h = 0.5 * k * P["ori_gain"] * math.asin(min(1.0, sn))
                q = quat_mul(np.array([math.cos(h), *(math.sin(h) * e / sn)]), q)
        if hold_until is None:                          # once seated the command stays put
            cmd += P["fine_step"] * k if fine else P["coarse_step"]
        env.set_ee_target((cmd0 - cmd * axis + lat).tolist(), q.tolist())
        env.wait(P["fine_dwell"] if fine else P["dwell"])
        if trace is not None:
            trace.append({"t": env.time, "cmd": cmd, "push": push, "s": w.depth(), "s_est": s_est, "tilt": w.tilt(),
                          "wf": w.wf().round(3).tolist(), "lat": lat.round(5).tolist()})
        if cmd > 0.045:
            break
    tp, tq = w.tcp()
    c_pos, c_q = w.target()
    if c_q @ tq < 0:
        tq = -tq
    n = P["unwind_steps"]
    for k in range(1, n + 1):
        u = k / n
        qk = c_q + (tq - c_q) * u
        env.set_ee_target((c_pos + (tp - c_pos) * u).tolist(), (qk / np.linalg.norm(qk)).tolist())
        env.wait(0.04)
    for _ in range(20):                                 # then up in small steps until the push is gone
        f = w.wf()
        if float(f @ axis) - float(base @ axis) < 0.5:
            break
        env.set_ee_target((w.target()[0] + 0.0005 * axis).tolist(), tq.tolist())
        env.wait(0.1)
    log(f"insert t={env.time:.2f} seated={latched} peak={peak:.1f} N cmd={cmd * 1e3:.1f} mm "
        f"depth={w.depth() * 1e3:.2f} mm tilt={w.tilt():.2f} deg")
    return latched


def release(w: W) -> None:
    env = w.env
    width = C.arm_state(env)["gripper_width"]
    env.grip(width + 2 * P["release_open"], settle_s=0.4)
    tp, q = w.tcp()
    _, axis, _ = w.rim()
    goto(w, tp + 0.02 * axis, None, speed=0.02, tol=0.001, iters=1)


def press_tab(w: W) -> float:
    """Closed fingertips onto the tab, guarded touch, then press in small steps. Returns the travel."""
    env = w.env
    env.grip(0.0, settle_s=0.5)
    tp, tq = w.pose("LockTab")
    top = tp + quat_rotate(tq, [0, 0, 0.004])
    axis = quat_rotate(tq, [0.0, 0.0, 1.0])
    q = q_fingers_across(float(yaw_deg_of(tq)))         # hand straight down, fingers across the plug
    start = top + axis * (TIP_BELOW_TCP + 0.003)
    goto(w, start + axis * 0.03, q, speed=0.08, tol=0.001, iters=2)
    goto(w, start, q, speed=0.03, tol=0.0003, iters=3)
    touched, p0 = C.guarded_move(env, start - axis * 0.008, q, speed=0.004, f_max=0.5, axis=axis, timeout=5.0)
    cmd = w.target()[0]
    peak = 0.0
    while env.time < env.ep.time_limit_s - 2:
        cmd = cmd - P["press_step"] * axis
        env.set_ee_target(cmd.tolist(), list(map(float, q)))
        env.wait(0.12)
        f = float(w.wf() @ axis)
        peak = max(peak, f)
        went = float((p0 - w.tcp()[0]) @ axis)
        # stop at the bottom of the tab's travel: the push rises well past the detent once it is in
        if went > 0.0032 or f > P["press_max"] or (went > 0.002 and f > 1.6 * w.F_lock):
            break
    travel = w.travel()
    tp, _ = w.tcp()
    env.set_ee_target(tp.tolist(), list(map(float, q)))
    env.wait(0.1)
    goto(w, tp + 0.04 * axis, q, speed=0.03, tol=0.002, iters=1)
    log(f"press t={env.time:.2f} travel={travel * 1e3:.2f} mm peak={peak:.1f} N")
    return travel


def solve(env):
    w = W(env)
    grasp(w)
    cmd0, q = carry_and_hover(w)
    if insert(w, cmd0, q):
        release(w)
        press_tab(w)
    env.wait(0.5)


def solve_direct(env):
    """The obvious plan: grasp, carry, hover, command the TCP 8 mm below the rim in one move, let go,
    press the tab."""
    w = W(env)
    grasp(w)
    cmd0, q = carry_and_hover(w)
    _, axis, _ = w.rim()
    env.move_ee((cmd0 - (P["hover"] + 0.008) * axis).tolist(), list(map(float, q)), speed=0.02, tol=0.0005,
                timeout=2.0)
    release(w)
    P["press_max"] = 20.0        # the obvious press: until the tab goes in, not a careful 12 N stop
    press_tab(w)
    env.wait(0.5)
