"""Offline integrity checks on an episode log (run by the grader, outside the agent's reach).

* teleports: a body whose position jumps between two consecutive physics steps by much more than
  its recorded velocity explains. Physics alone (contact depenetration in hard collisions) gives
  one-step residuals up to ~21 mm (99th percentile 7.5 mm), so the threshold is 50 mm: this catches teleporting an object or the robot into place, not sub-5 cm nudges (the
  runtime lock in engines/isaaclab/integrity.py is the first line against those).
  Engine-sanctioned moves (load.grocery_bag feeder spawns, logged as extra.feeder_spawn_t /
  feeder_spawn_names) are exempt.
* runtime lock: the engine records status "integrity_violation" in the log meta when the
  solution was stopped by the lock.
"""
from __future__ import annotations

import numpy as np

from .log import EpisodeLog

TELEPORT_RESIDUAL_M = 0.05
SPAWN_EXEMPT_STEPS = 3


def _bodies(log: EpisodeLog):
    for k, v in log.a.items():
        if k.startswith("obj."):
            yield k[4:], v[:, 0:3], v[:, 7:10]
    if "robot.body_pos" in log.a and "robot.body_lin_vel" in log.a:
        P, V = log.a["robot.body_pos"], log.a["robot.body_lin_vel"]
        for i, n in enumerate(log.robot_body_names):
            yield f"robot:{n}", P[:, i], V[:, i]


def teleports(log: EpisodeLog, threshold: float = TELEPORT_RESIDUAL_M) -> list[dict]:
    """Steps where |x[k+1] - x[k] - v[k+1] dt| > threshold (semi-implicit Euler residual)."""
    dt = log.dt
    spawn_t = log.extra("feeder_spawn_t")
    spawn_n = log.extra("feeder_spawn_names")
    spawn_t = [] if spawn_t is None else [float(t) for t in np.atleast_1d(spawn_t)]
    spawn_n = None if spawn_n is None else [str(n) for n in np.atleast_1d(spawn_n)]
    events = []
    for name, p, v in _bodies(log):
        if len(p) < 2:
            continue
        r = np.linalg.norm((p[1:] - p[:-1]) - v[1:] * dt, axis=1)
        for i, t in enumerate(spawn_t):
            if spawn_n is None or spawn_n[i] == name:          # without names: exempt every body near a spawn
                k = int(round(t / dt))
                r[max(0, k - SPAWN_EXEMPT_STEPS):k + SPAWN_EXEMPT_STEPS + 1] = 0.0
        bad = np.flatnonzero(r > threshold)
        if bad.size:
            k = int(bad[0])
            events.append({"body": name, "t": round((k + 1) * dt, 4), "jump_m": round(float(r[k]), 4),
                           "n_steps": int(bad.size)})
    return events


def check(log: EpisodeLog) -> dict:
    """{"ok": bool, "reasons": [...], "teleports": [...]} for EpisodeResult.integrity."""
    reasons = []
    if log.meta.get("status") == "integrity_violation":
        reasons.append("runtime lock: the solution changed the simulation outside the env API")
    tp = teleports(log)
    if tp:
        reasons.append(f"teleport: {len(tp)} bod{'y' if len(tp) == 1 else 'ies'} jumped > "
                       f"{TELEPORT_RESIDUAL_M * 1000:.0f} mm in one physics step")
    return {"ok": not reasons, "reasons": reasons, "teleports": tp[:20]}
