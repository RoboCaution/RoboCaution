"""Shared helpers for scene oracles (oracles/<suite>_<scene>.py).

An oracle proves that a scene is feasible through the agent's interface. It may READ everything
(the sampled episode with its hidden params, every body's pose from the simulator), but it ACTS only
through the public commands an agent has: ``set_ee_target``, ``move_ee``, ``set_gripper``, ``grip``,
``step``, ``wait``. Every helper below that moves the robot is built from those commands.

Conventions: world frame, metres, quaternions wxyz, ``R`` = 3x3 rotation matrices whose columns are
the hand axes (z = approach, y = finger opening direction).
"""
from __future__ import annotations

import math

import numpy as np

HAND_DOWN = np.array([0.0, 1.0, 0.0, 0.0])       # hand z pointing down, fingers along world y


# ------------------------------------------------------------------ full-state accessors (read only)
def episode(env):
    """The sampled Episode (core/layout.py), hidden params included."""
    return env.ep


def params(env) -> dict:
    """All sampled episode params, including the ones hidden from the agent."""
    return env.ep.params


def body_spawn(env, name: str):
    """The Episode's Body (spawn pose, parts, meta)."""
    return env.ep.body(name)


def pose(env, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Current world pose (pos, quat) of any spawned object, hidden ones included; static bodies
    (not simulated as rigid objects) return their spawn pose."""
    key = env.b.objects.get(name)
    if key is None:
        b = env.ep.body(name)
        return np.asarray(b.pos, float), np.asarray(b.quat, float)
    d = env.b.scene[key].data
    return d.root_pos_w[0].detach().cpu().numpy().astype(float), d.root_quat_w[0].detach().cpu().numpy().astype(float)


def velocity(env, name: str) -> np.ndarray:
    d = env.b.scene[env.b.objects[name]].data
    return d.root_lin_vel_w[0].detach().cpu().numpy().astype(float)


def arm_state(env, arm: int = 0) -> dict:
    return env.get_state()["arms"][arm]


def tcp(env, arm: int = 0) -> tuple[np.ndarray, np.ndarray]:
    a = arm_state(env, arm)
    return np.asarray(a["tcp_pos"], float), np.asarray(a["tcp_quat"], float)


def joints(env, arm: int = 0) -> np.ndarray:
    st = env.get_state()
    a = st["arms"][arm]
    r = st["robots"][a["robot"]]
    names = r["joint_names"]
    return np.array([r["joint_pos"][names.index(n)] for n in a["arm_joints"]])


def wrist_force(env, arm: int = 0) -> np.ndarray:
    return np.asarray(arm_state(env, arm)["wrist_force"], float)


# ------------------------------------------------------------------ rotations
def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R) -> np.ndarray:
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def yaw_of(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def hand_down(yaw: float = 0.0) -> np.ndarray:
    """Quaternion of the hand pointing straight down, fingers opening along world (-sin yaw, cos yaw)."""
    return mat_to_quat(rz(yaw) @ quat_to_mat(HAND_DOWN))


# ------------------------------------------------------------------ motions (public commands only)
def move_line(env, pos, quat=None, speed: float = 0.15, tol: float = 0.003, timeout: float = 2.0) -> bool:
    """Straight TCP line at `speed` (env.move_ee); True when the TCP got within `tol`."""
    return env.move_ee([float(v) for v in pos], None if quat is None else [float(v) for v in quat],
                       speed=speed, tol=tol, timeout=timeout)


def move_timed(env, pos, quat=None, duration: float = 1.0, settle: float = 0.0) -> None:
    """Interpolate the TCP target from the current target to (pos, quat) over `duration` seconds
    (position linear, orientation nlerp), then hold for `settle` seconds."""
    a = env.arms[0]
    p0 = a.target_pos[0].detach().cpu().numpy().astype(float)
    q0 = a.target_quat[0].detach().cpu().numpy().astype(float)
    p1 = np.asarray(pos, float)
    q1 = q0 if quat is None else np.asarray(quat, float) / np.linalg.norm(quat)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    n = max(1, int(math.ceil(duration / env.control_dt)))
    for k in range(1, n + 1):
        u = k / n
        qk = q0 + (q1 - q0) * u
        env.set_ee_target((p0 + (p1 - p0) * u).tolist(), (qk / np.linalg.norm(qk)).tolist())
        env.step()
    if settle > 0:
        env.wait(settle)


def guarded_move(env, pos, quat=None, speed: float = 0.02, f_max: float = 5.0, axis=None,
                 timeout: float = 10.0) -> tuple[bool, np.ndarray]:
    """Move the TCP target in a straight line at `speed` and stop as soon as the wrist force exceeds
    `f_max` N (|F| or, with `axis`, the component along that world direction). The target is then
    set to where the TCP is, so the contact force does not keep growing. Returns (touched, tcp)."""
    a = env.arms[0]
    p0 = a.target_pos[0].detach().cpu().numpy().astype(float)
    q0 = a.target_quat[0].detach().cpu().numpy().astype(float)
    p1 = np.asarray(pos, float)
    q = q0 if quat is None else np.asarray(quat, float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(1, int(math.ceil(dist / speed / env.control_dt)))
    ax = None if axis is None else np.asarray(axis, float) / np.linalg.norm(axis)
    t_end = env.time + timeout
    for k in range(1, n + 1):
        env.set_ee_target((p0 + (p1 - p0) * (k / n)).tolist(), q.tolist())
        env.step()
        f = wrist_force(env)
        if (abs(f @ ax) if ax is not None else np.linalg.norm(f)) > f_max or env.time > t_end:
            p, _ = tcp(env)
            env.set_ee_target(p.tolist(), q.tolist())
            env.step()
            return True, p
    return False, tcp(env)[0]


def open_gripper(env, width: float = 0.08, settle: float = 0.4) -> None:
    env.grip(width, settle_s=settle)


def close_gripper(env, width: float = 0.0, settle: float = 0.6) -> float:
    """Close to `width` (0 = squeeze with the finger drive); returns the grip force reached."""
    env.grip(width, settle_s=settle)
    return float(arm_state(env)["grip_force"])


def log(*a) -> None:
    print("[oracle]", *a, flush=True)
