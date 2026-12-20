"""Robot-side sensing, engine-free: wrist force / torque and grip force (what the
agent can feel). The engine records raw readings every physics step; these functions turn them into
the values the agent gets (``env.get_state()``) and the log records (``robot.wrist_force`` ...).

Wrist force / torque
--------------------
Source: the PhysX *link incoming joint force* of the gripper's root link (``panda_hand``): the 6D
wrench that the parent link (``panda_link7``) exerts on the hand through the hand's fixed joint,
expressed in that joint's child frame (``localPos1`` / ``localRot1`` of the joint, read from the USD).
The robot links have gravity disabled (FRANKA_PANDA_HIGH_PD_CFG), so at rest this wrench balances
exactly the external load on the hand, both fingers and whatever they hold; the external load is its
negative. Moving, it also contains the inertial term m_hand·a (hand + fingers ≈ 0.76 kg).

    F = -R_J f,     T_tcp = -(R_J tau + (p_J - p_tcp) x R_J f)

World frame, force in N ON the gripper (so a held mass m at rest gives (0, 0, -m g); pressing down
on a surface gives F_z > 0), torque in N·m about the TCP. Both are causal moving averages over
``grading.force_filter_s`` (20 ms = 2 physics steps at 100 Hz).

Grip force
----------
Mean over the gripper's finger joints of |projected joint force| (PhysX
``get_dof_projected_joint_forces``: the incoming joint force of each finger projected on its
prismatic axis, i.e. drive + limit force along the finger's travel). Squeezing a held object
statically, it equals the contact normal force of each finger on the object. Same 20 ms average.
"""
from __future__ import annotations

import numpy as np

from .geometry import quat_mul, quat_rotate
from .spec import load_common


def filter_steps(dt: float) -> int:
    return max(1, int(round(load_common()["grading"]["force_filter_s"] / dt)))


def causal_mean(x: np.ndarray, n: int) -> np.ndarray:
    """y[k] = mean(x[max(0, k-n+1) : k+1]) along axis 0."""
    x = np.asarray(x, dtype=np.float64)
    if n <= 1 or len(x) == 0:
        return x.copy()
    c = np.cumsum(x, axis=0)
    out = c.copy()
    out[n:] = c[n:] - c[:-n]
    cnt = np.minimum(np.arange(1, len(x) + 1), n).reshape((-1,) + (1,) * (x.ndim - 1))
    return out / cnt


def wrist_wrench(raw: np.ndarray, link_pos: np.ndarray, link_quat: np.ndarray, joint_pos_local, joint_quat_local,
                 tcp_local) -> tuple[np.ndarray, np.ndarray]:
    """Unfiltered external load on the gripper (F, T about the TCP), world frame, from the raw
    incoming joint wrench ``raw`` (..., 6) = [force, torque] in the joint child frame."""
    raw = np.asarray(raw, dtype=np.float64)
    link_pos, link_quat = np.asarray(link_pos, np.float64), np.asarray(link_quat, np.float64)
    qj = quat_mul(link_quat, np.broadcast_to(np.asarray(joint_quat_local, np.float64), link_quat.shape))
    pj = link_pos + quat_rotate(link_quat, np.broadcast_to(np.asarray(joint_pos_local, np.float64), link_pos.shape))
    ptcp = link_pos + quat_rotate(link_quat, np.broadcast_to(np.asarray(tcp_local, np.float64), link_pos.shape))
    f = quat_rotate(qj, raw[..., 0:3])
    tau = quat_rotate(qj, raw[..., 3:6])
    return -f, -(tau + np.cross(pj - ptcp, f))


def grip_force(finger_forces: np.ndarray) -> np.ndarray:
    """(..., n_fingers) projected finger joint forces -> (...) mean squeeze per finger, N."""
    return np.mean(np.abs(np.asarray(finger_forces, np.float64)), axis=-1)
