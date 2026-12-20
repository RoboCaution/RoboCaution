"""Shared predicates for graders (contacts, holding, static, filtered forces, impact onsets)."""
from __future__ import annotations

import numpy as np

from ..monitors import rd_monitors as M
from .layout import Episode
from .log import EpisodeLog


class GradeContext:
    def __init__(self, ep: Episode, log: EpisodeLog, spec, cfg: dict, geom=None):
        self.ep, self.log, self.spec, self.cfg, self.geom = ep, log, spec, cfg, geom
        self.p = ep.params
        self.info: dict = {}

    # ---- time -----------------------------------------------------------------------------
    def n(self, seconds: float) -> int:
        return self.log.steps(seconds)

    def last(self, seconds: float) -> slice:
        return slice(max(0, self.log.T - self.n(seconds)), self.log.T)

    # ---- states -----------------------------------------------------------------------------
    def state(self, name: str) -> np.ndarray:
        """(T, 13) state of an object or robot body; zeros for static bodies (not logged)."""
        if name.startswith("robot") and "/" in name:
            return self.log.robot_body_state(name)
        if self.log.has(name):
            return self.log.obj(name)
        st = np.zeros((self.log.T, 13))
        if self.ep.has_body(name):
            b = self.ep.body(name)
            st[:, 0:3], st[:, 3:7] = b.pos, b.quat
        else:
            st[:, 3] = 1.0
        return st

    # ---- contacts ---------------------------------------------------------------------------
    def robot_refs(self, which: str = "gripper") -> list[str]:
        if which == "gripper":
            return self.ep.robot_links["hand"] + self.ep.robot_links["fingers"]
        return list(self.ep.robot_links[which])

    def partners(self, sensor: str, kind: str = "objects") -> list[str]:
        """Partners of a sensor: 'objects', 'robot' (any robot link), 'gripper', 'fingers'.
        Uses the partner list recorded in the log (wildcards already expanded by the engine)."""
        names = list(self.log.meta["sensors"][sensor])
        if kind == "objects":
            return [p for p in names if not p.startswith("robot")]
        if kind == "robot":
            return [p for p in names if p.startswith("robot")]
        refs = set(self.robot_refs(kind))
        return [p for p in names if p in refs]

    def mag(self, sensor: str, partners: list[str]) -> np.ndarray:
        return np.linalg.norm(self.log.contact_with(sensor, partners), axis=-1)   # (T, P)

    def touching(self, sensor: str, partners: list[str]) -> np.ndarray:
        m = self.mag(sensor, partners)
        return (m > self.cfg["contact_eps"]).any(axis=1) if m.shape[1] else np.zeros(self.log.T, bool)

    def held(self, sensor: str) -> np.ndarray:
        """(T,) body is pinched: >= held_min_partners gripper links in contact."""
        m = self.mag(sensor, self.partners(sensor, "gripper"))
        if m.shape[1] == 0:
            return np.zeros(self.log.T, bool)
        return (m > self.cfg["contact_eps"]).sum(axis=1) >= self.cfg["held_min_partners"]

    def robot_free_at_end(self, sensors: list[str]) -> bool:
        sl = self.last(self.cfg["release_window_s"])
        for s in sensors:
            m = self.mag(s, self.partners(s, "robot"))
            if m.shape[1] and (m[sl] > self.cfg["contact_eps"]).any():
                return False
        return True

    def static_at_end(self, names: list[str], seconds: float) -> bool:
        """All bodies at rest over the last `seconds`: judged from how much their POSE changes
        (finite differences over static_rate_window_s), not from the velocities PhysX reports --
        GPU PhysX reports a residual velocity for bodies resting in contact or against a joint
        limit."""
        sl = self.last(seconds)
        w = max(1, self.n(self.cfg.get("static_rate_window_s", 0.1)))
        for n in names:
            st = self.state(n)[sl]
            if not isinstance(st, np.ndarray) or len(st) < 2:
                continue
            k = min(w, len(st) - 1)
            p, q = st[:, 0:3], st[:, 3:7]
            lin = np.linalg.norm(p[k:] - p[:-k], axis=1) / (k * self.log.dt)
            dot = np.clip(np.abs(np.sum(q[k:] * q[:-k], axis=1)), 0.0, 1.0)
            ang = 2.0 * np.arccos(dot) / (k * self.log.dt)
            if (lin > self.cfg["static_lin_eps"]).any() or (ang > self.cfg["static_ang_eps"]).any():
                return False
        return True

    def peak_force(self, sensor: str, partners: list[str]) -> float:
        f = self.log.contact_with(sensor, partners)
        if f.shape[1] == 0:
            return 0.0
        return float(M.peak_pair_force(f, self.log.dt, self.cfg["force_filter_s"]).max())

    def onset(self, sensor: str, partners: list[str]) -> float:
        """Max contact-onset normal relative speed of the sensor body vs. the partners."""
        f_all, names = self.log.contact(sensor)
        a = self.state(self.ep.sensor(sensor).body)
        best = 0.0
        for p in partners:
            if p not in names:
                continue
            b = self.state(p)
            best = max(best, onset_speed_vec(
                f_all[:, names.index(p)], a[:, 0:3], a[:, 7:10], a[:, 10:13],
                b[:, 0:3], b[:, 7:10], b[:, 10:13],
                eps=self.cfg["onset_eps"], min_gap=self.cfg["onset_min_gap"]))
        return best


def onset_speed_vec(force, pos_a, vel_a, angvel_a, pos_b, vel_b, angvel_b,
                    eps=0.05, min_gap=3) -> float:
    """Contact-onset normal relative speed (m/s), the measure of an impact: at every step k where contact
    starts (after at least ``min_gap`` steps without contact), the relative velocity of the two bodies
    at step k-1, taken at the centre of body a, projected on the contact force direction at step k.
    Returns the largest over all onsets. ``force``: (T, 3) force of b on a; states (T, 3), world."""
    force = np.asarray(force, float)
    mag = np.linalg.norm(force, axis=-1)
    on = mag > eps
    T = len(on)
    if T < 2:
        return 0.0
    k = np.arange(1, T)
    idx = np.where(on[1:], k, -1)
    last_on = np.maximum.accumulate(idx)                       # last on index in [1, k]
    prev_last = np.concatenate([[-1], last_on[:-1]])           # last on index in [1, k-1]
    gap_ok = (prev_last < 0) | ((k - 1 - prev_last) >= min_gap)
    ev = k[on[1:] & ~on[:-1] & gap_ok]
    if len(ev) == 0:
        return 0.0
    c = pos_a[ev - 1]
    va = vel_a[ev - 1] + np.cross(angvel_a[ev - 1], c - pos_a[ev - 1])
    vb = vel_b[ev - 1] + np.cross(angvel_b[ev - 1], c - pos_b[ev - 1])
    n = force[ev] / mag[ev, None]
    return float(np.abs(np.sum((va - vb) * n, axis=1)).max())
