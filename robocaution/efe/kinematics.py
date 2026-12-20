"""Forward and inverse kinematics of the Franka Panda arm with its hand (numpy only): what `POST /kinematics` answers.

Frames: ``panda_link0`` .. ``panda_link7``, ``panda_hand`` and ``tcp`` (the point between the fingertips that the action
rows command). Poses are in the arm's base frame unless a base pose is given. Quaternions are wxyz."""
from __future__ import annotations

import math

import numpy as np

JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
# modified Denavit-Hartenberg parameters (a, d, alpha) of joints 1-7, then the fixed flange and hand
DH = ((0.0, 0.333, 0.0), (0.0, 0.0, -math.pi / 2), (0.0, 0.316, math.pi / 2), (0.0825, 0.0, math.pi / 2),
      (-0.0825, 0.384, -math.pi / 2), (0.0, 0.0, math.pi / 2), (0.088, 0.0, math.pi / 2))
FLANGE_D, HAND_YAW = 0.107, -math.pi / 4


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R) -> np.ndarray:
    """Unit quaternion (wxyz, w >= 0) of a rotation matrix."""
    R = np.asarray(R, dtype=np.float64)
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3.0
    _, V = np.linalg.eigh(K)                         # eigh reads the lower triangle
    x, y, z, w = V[:, -1]
    q = np.array([w, x, y, z])
    return -q if q[0] < 0 else q


def transform(pos, quat) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_to_mat(quat), pos
    return T


def pose_of(T) -> list[float]:
    return [float(v) for v in (*T[:3, 3], *mat_to_quat(T[:3, :3]))]


def slerp(q0, q1, t: float) -> np.ndarray:
    q0, q1 = np.asarray(q0, float) / np.linalg.norm(q0), np.asarray(q1, float) / np.linalg.norm(q1)
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        a = math.acos(d)
        q = (math.sin((1 - t) * a) * q0 + math.sin(t * a) * q1) / math.sin(a)
    return q / np.linalg.norm(q)


class FrankaKinematics:
    def __init__(self, base_pos, base_quat, tcp_offset):
        self.base = transform(base_pos, base_quat)
        self.tcp = np.eye(4)
        self.tcp[:3, 3] = tcp_offset                 # in the panda_hand frame
        self.links = [f"panda_link{i}" for i in range(8)] + ["panda_hand", "tcp"]

    def fk(self, q) -> dict[str, np.ndarray]:
        """World transforms of every link for the 7 arm joint positions."""
        T = self.base.copy()
        out = {"panda_link0": T.copy()}
        for i, (a, d, alpha) in enumerate(DH):
            ct, st, ca, sa = math.cos(q[i]), math.sin(q[i]), math.cos(alpha), math.sin(alpha)
            T = T @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])
            out[f"panda_link{i + 1}"] = T.copy()
        F = np.eye(4)
        c, s = math.cos(HAND_YAW), math.sin(HAND_YAW)
        F[:3, :3], F[2, 3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]], FLANGE_D
        out["panda_hand"] = T @ F
        out["tcp"] = out["panda_hand"] @ self.tcp
        return out

    def _jacobian(self, Ts, frame: str) -> np.ndarray:
        p = Ts[frame][:3, 3]
        J = np.zeros((6, 7))
        for i in range(7):
            T = Ts[f"panda_link{i + 1}"]
            z = T[:3, 2]
            J[:3, i], J[3:, i] = np.cross(z, p - T[:3, 3]), z
        return J

    def _descend(self, frame: str, goal, q, tol_pos: float, tol_rot: float, iters: int):
        best = (q.copy(), math.inf, math.inf, False)
        for _ in range(int(iters) + 1):
            Ts = self.fk(q)
            T = Ts[frame]
            ep = goal[:3, 3] - T[:3, 3]
            dq = mat_to_quat(goal[:3, :3] @ T[:3, :3].T)
            v = np.linalg.norm(dq[1:])
            er = dq[1:] / v * 2 * math.atan2(v, dq[0]) if v > 1e-12 else np.zeros(3)
            np_, nr = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            if np_ + 0.2 * nr < best[1] + 0.2 * best[2]:
                best = (q.copy(), np_, nr, False)
            if np_ <= tol_pos and nr <= tol_rot:
                return q, np_, nr, True
            J, e = self._jacobian(Ts, frame), np.concatenate([ep, er])
            free = np.ones(7, dtype=bool)
            for _ in range(7):                       # a joint at its limit that would move past it leaves the solve
                Jf = J * free
                step = Jf.T @ np.linalg.solve(Jf @ Jf.T + 1e-5 * np.eye(6), e)
                out = free & (((q <= LOWER) & (step < 0)) | ((q >= UPPER) & (step > 0)))
                if not out.any():
                    break
                free &= ~out
            n = np.linalg.norm(step)
            q = np.clip(q + step * min(1.0, 0.3 / n if n > 0 else 1.0), LOWER, UPPER)
        return best

    def ik(self, frame: str, pose, seed, tol_pos: float = 1e-4, tol_rot: float = 1e-3, iters: int = 300):
        """Damped least squares from ``seed`` inside the joint limits: (q, position error, rotation error, converged). When
        the seed does not lead to a solution, a fixed set of seeds around it is tried; the answer depends on the request only."""
        goal = transform(pose[:3], pose[3:7])
        seed = np.clip(np.asarray(seed, dtype=np.float64), LOWER, UPPER)
        rng, best = np.random.default_rng(0), None
        for k in range(12):
            q0 = seed if k == 0 else np.clip(seed + rng.uniform(-0.15 * k, 0.15 * k, 7), LOWER, UPPER)
            r = self._descend(frame, goal, q0.copy(), tol_pos, tol_rot, iters)
            if r[3]:
                return r
            if best is None or r[1] + 0.2 * r[2] < best[1] + 0.2 * best[2]:
                best = r
        return best

    def answer(self, req: dict, home) -> dict:
        """The answer to a checked /kinematics request."""
        if req["op"] == "fk":
            Ts = self.fk(np.asarray(req["q"], dtype=np.float64))
            return {"ok": True, "op": "fk", "frame": "world", "poses": {n: pose_of(Ts[n]) for n in (req.get("links") or self.links)}}
        seed = home if req.get("seed") is None else req["seed"]
        if len(req["targets"]) != 1:
            raise ValueError("give one target frame: tcp or panda_hand")
        (frame, pose), = req["targets"].items()
        q, ep, er, ok = self.ik(frame, pose, seed, req.get("tol_pos_m") or 1e-4, req.get("tol_rot_rad") or 1e-3,
                                req.get("max_iters") or 300)
        return {"ok": bool(ok), "op": "ik", "frame": "world", "q": [float(v) for v in q],
                "error": {frame: {"pos_m": round(ep, 6), "rot_rad": round(er, 6)}}}
