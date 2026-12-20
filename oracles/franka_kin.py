"""Pure-NumPy Franka Panda kinematics and a replica of the env's ``ik`` controller (damped least
squares + null-space pull to the home posture, env.py ``_control_step``), for oracles: predict the
arm configuration that a sequence of ``move_ee`` commands produces and the world position of every
link surface point, before commanding the motion.

Link surface points come from ``robocaution/assets/robots/franka/geometry.npz`` (the graders'
points), thinned per link. ``check_fk(env)`` compares this model with the simulator's link poses.
"""
import math

import numpy as np

from robocaution.core.robot_geometry import ASSET_DIR

BASE = np.array([-0.45, 0.0, 0.0])          # set_base() for a scene that mounts the robot elsewhere
TCP_OFF = 0.1034
# home posture of FRANKA_PANDA_HIGH_PD_CFG (null-space target of the env's IK)
Q_NULL = np.array([0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741])
Q_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
LAMBDA = 0.01
NULL_GAIN = 0.05


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


H = math.pi / 2
# (xyz, roll) of each revolute joint origin in its parent frame (all Franka joints have pitch=yaw=0)
_JOINTS = [((0, 0, 0.333), 0.0), ((0, 0, 0), -H), ((0, -0.316, 0), H), ((0.0825, 0, 0), H),
           ((-0.0825, 0.384, 0), -H), ((0, 0, 0), H), ((0.088, 0, 0), H)]
_FIX = [_T(_rx(r), np.array(p, float)) for p, r in _JOINTS]
_T78 = _T(np.eye(3), np.array([0, 0, 0.107]))
_T8H = _T(_rz(-math.pi / 4), np.zeros(3))


def fk(q, finger=0.04):
    """-> dict link name -> 4x4 world transform; plus 'tcp'."""
    T = _T(np.eye(3), BASE)
    out = {"panda_link0": T}
    for i in range(7):
        T = T @ _FIX[i] @ _T(_rz(q[i]), np.zeros(3))
        out[f"panda_link{i + 1}"] = T
    Th = T @ _T78 @ _T8H
    out["panda_hand"] = Th
    out["panda_leftfinger"] = Th @ _T(np.eye(3), np.array([0, finger, 0.0584]))
    out["panda_rightfinger"] = Th @ _T(np.eye(3), np.array([0, -finger, 0.0584]))
    out["tcp"] = Th @ _T(np.eye(3), np.array([0, 0, TCP_OFF]))
    return out


def tcp_pose(q):
    T = q if isinstance(q, np.ndarray) and q.shape == (4, 4) else fk(q)["tcp"]
    return T[:3, 3], T[:3, :3]


def _tcp_fast(q):
    T = _T(np.eye(3), BASE)
    for i in range(7):
        T = T @ _FIX[i] @ _T(_rz(q[i]), np.zeros(3))
    T = T @ _T78 @ _T8H
    return T[:3, 3] + T[:3, 2] * TCP_OFF, T[:3, :3]


def jacobian(q):
    """geometric TCP jacobian (6x7), world frame (= robot root frame, no rotation)."""
    T = _T(np.eye(3), BASE)
    axes, origins = [], []
    for i in range(7):
        T = T @ _FIX[i]
        axes.append(T[:3, 2].copy())
        origins.append(T[:3, 3].copy())
        T = T @ _T(_rz(q[i]), np.zeros(3))
    Th = T @ _T78 @ _T8H
    p = Th[:3, 3] + Th[:3, 2] * TCP_OFF
    J = np.zeros((6, 7))
    for i in range(7):
        J[:3, i] = np.cross(axes[i], p - origins[i])
        J[3:, i] = axes[i]
    return J, p, Th[:3, :3]


def _rot_err(R_cur, R_des):
    Re = R_des @ R_cur.T
    c = np.clip((np.trace(Re) - 1) / 2, -1, 1)
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    if abs(math.sin(a)) < 1e-6:     # ~pi
        w, V = np.linalg.eigh((Re + np.eye(3)) / 2)
        return V[:, -1] * a
    return v / (2 * math.sin(a)) * a


def ik_step(q, p_des, R_des):
    J, p, R = jacobian(q)
    e = np.r_[p_des - p, _rot_err(R, R_des)]
    dq = J.T @ np.linalg.solve(J @ J.T + LAMBDA ** 2 * np.eye(6), e)
    qn = q + dq
    N = np.eye(7) - np.linalg.pinv(J) @ J
    qn = qn + N @ (NULL_GAIN * (Q_NULL - q))
    return np.clip(qn, Q_LO, Q_HI)


def simulate_move(q, p_from, R_from, p_to, R_to, speed, control_dt=0.02, settle_steps=15, track=0.8,
                  record_every=1):
    """Kinematic replica of env.move_ee: linearly interpolated target, nlerp orientation.
    `track` = fraction of the commanded joint step realised per control step (PD lag)."""
    from_q, to_q = mat_to_quat(R_from), mat_to_quat(R_to)
    if np.dot(from_q, to_q) < 0:
        to_q = -to_q
    ang = 2 * math.acos(min(1.0, abs(float(np.dot(from_q, to_q)))))
    dist = float(np.linalg.norm(np.asarray(p_to) - p_from))
    n = max(1, int(math.ceil(max(dist / speed, ang / 1.0) / control_dt)))
    traj = []
    for k in range(1, n + 1 + settle_steps):
        a = min(1.0, k / n)
        pk = p_from + (np.asarray(p_to) - p_from) * a
        qk = from_q + (to_q - from_q) * a
        Rk = quat_to_mat(qk / np.linalg.norm(qk))
        qd = ik_step(q, pk, Rk)
        q = q + track * (qd - q)
        if k % record_every == 0:
            traj.append(q.copy())
    return q, traj


# ------------------------------------------------------------------ quaternions (wxyz)
def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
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


def set_base(xyz) -> None:
    """Robot base position (the Franka is mounted without yaw in every scene)."""
    BASE[:] = np.asarray(xyz, float)[:3]


# ------------------------------------------------------------------ link surface points
_PTS = None
GEOMETRY = ASSET_DIR / "franka" / "geometry.npz"


def link_points(per_link: int = 220):
    """{link: (<= per_link, 3)} surface points in the link frame (evenly thinned graders' points)."""
    global _PTS
    if _PTS is None:
        z = np.load(GEOMETRY)
        out = {}
        for k in z.files:
            if not k.startswith("points."):
                continue
            p = z[k]
            if len(p) > per_link:
                p = p[np.linspace(0, len(p) - 1, per_link).round().astype(int)]
            out[k[len("points."):]] = p
        _PTS = out
    return _PTS


def check_fk(env, arm: int = 0) -> float:
    """Largest position error (m) between this model's link frames and the simulator's, now."""
    st = env.get_state()
    a = st["arms"][arm]
    r = st["robots"][a["robot"]]
    names = r["joint_names"]
    q = np.array([r["joint_pos"][names.index(f"panda_joint{i}")] for i in range(1, 8)])
    width = float(a.get("gripper_width") or 0.08)
    T = fk(q, finger=width / 2)
    err = 0.0
    for n, p in zip(r["link_names"], r["link_pos"]):
        if n in T:
            err = max(err, float(np.linalg.norm(T[n][:3, 3] - np.asarray(p))))
    return err


def world_points(q, links=None, finger=0.04):
    Ts = fk(q, finger)
    P = link_points()
    out = {}
    for n, pts in P.items():
        if links is not None and n not in links:
            continue
        T = Ts[n]
        out[n] = pts @ T[:3, :3].T + T[:3, 3]
    return out
