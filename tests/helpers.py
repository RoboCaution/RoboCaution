"""Test helpers: a log in which nothing moves (the do-nothing baseline at grader level)."""
from __future__ import annotations

import numpy as np

from robocaution.core.layout import Episode
from robocaution.core.log import EpisodeLog
from robocaution.core.robot_geometry import RobotGeometry


def static_log(ep: Episode, seconds: float = 3.0, robot_links=("panda_link0", "panda_link7")) -> tuple[EpisodeLog, RobotGeometry]:
    dt = float(ep.sim["dt"])
    T = int(round(seconds / dt))
    arrays = {"t": np.arange(T) * dt}
    for b in ep.bodies:
        if b.kind in ("rigid", "kinematic"):
            st = np.zeros((T, 13))
            st[:, 0:3], st[:, 3:7] = b.pos, b.quat
            arrays[f"obj.{b.name}"] = st
    for c in ep.chains:
        arrays[f"chain.{c.name}"] = np.repeat(np.asarray(c.nodes)[None], T, axis=0)
    prefixes = sorted({r.split("/")[0] for r in ep.robot_links["hand"]})
    names = [f"{p}/{ln}" for p in prefixes for ln in (*robot_links, *[r.split("/")[1] for r in ep.robot_links["hand"]],
                                                      *[r.split("/")[1] for r in ep.robot_links["fingers"]])]
    names = list(dict.fromkeys(names))
    B = len(names)
    base = np.asarray(ep.robot_bases[0][:3])
    arrays["robot.body_pos"] = np.tile(base, (T, B, 1))
    q = np.zeros((T, B, 4)); q[..., 0] = 1.0
    arrays["robot.body_quat"] = q
    arrays["robot.body_lin_vel"] = np.zeros((T, B, 3))
    arrays["robot.body_ang_vel"] = np.zeros((T, B, 3))
    n_arms = len(prefixes)
    arrays["robot.wrist_force"] = np.zeros((T, n_arms, 3))
    arrays["robot.wrist_torque"] = np.zeros((T, n_arms, 3))
    arrays["robot.grip_force"] = np.zeros((T, n_arms))
    sensors = {}
    for s in ep.sensors:
        partners = []
        for p in s.partners:
            if p.endswith("/*"):
                pre = p[:-2]
                partners += [n for n in names if n.startswith(pre + "/") and n not in s.partners]
            else:
                partners.append(p)
        sensors[s.name] = partners
        arrays[f"contact.{s.name}"] = np.zeros((T, len(partners), 3))
    meta = {"dt": dt, "robot_body_names": names, "sensors": sensors}
    pts = np.random.default_rng(0).uniform(-0.03, 0.03, (64, 3))
    obb = np.array([0, 0, 0, 1, 0, 0, 0, 0.03, 0.03, 0.03], float)
    geom = RobotGeometry({n.split("/")[1]: pts for n in names}, {n.split("/")[1]: obb for n in names})
    return EpisodeLog(arrays, meta), geom
