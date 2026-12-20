"""Physics-step trajectory log: written by the engine recorder, read by the graders.

Damage must be recorded on every physics step, not only on control steps.
File layout (``log.npz``), T = number of physics steps:

  meta                    json string: dt, robot_body_names, sensors {name: partners}, ...
  t                       (T,)
  robot.body_pos          (T, B, 3)   all robot bodies, names in meta.robot_body_names
  robot.body_quat         (T, B, 4)   wxyz
  robot.body_lin_vel      (T, B, 3)
  robot.body_ang_vel      (T, B, 3)
  robot.wrist_force       (T, A, 3)   per controlled arm (meta.sensing.arms): external load on the
  robot.wrist_torque      (T, A, 3)   gripper, world frame, N / N·m about the TCP, and the squeeze
  robot.grip_force        (T, A)      per finger in N; 20 ms causal averages, i.e. exactly what
                                      env.get_state() returned at that step (core/sensing.py)
  obj.<name>              (T, 13)     pos(3) quat(4) lin_vel(3) ang_vel(3), world frame
  contact.<sensor>        (T, P, 3)   force_matrix_w of the sensor body vs. each partner
  chain.<name>            (T, M, 3)   cable node positions
  extra.<key>             any         scene hooks (feeder spawn steps, latch state, ...)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class LogError(KeyError):
    pass


class EpisodeLog:
    def __init__(self, arrays: dict[str, np.ndarray], meta: dict):
        self.a = arrays
        self.meta = meta
        self.dt = float(meta["dt"])
        self.t = arrays["t"] if "t" in arrays else np.arange(self.T) * self.dt

    # ---- io ------------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> "EpisodeLog":
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k != "meta"}
            meta = json.loads(str(z["meta"]))
        return cls(arrays, meta)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, meta=np.array(json.dumps(self.meta)), **self.a)

    # ---- shape -----------------------------------------------------------------------
    @property
    def T(self) -> int:
        for k, v in self.a.items():
            if k != "t":
                return int(v.shape[0])
        return int(len(self.a["t"]))

    @property
    def duration(self) -> float:
        return self.T * self.dt

    def steps(self, seconds: float) -> int:
        return max(1, int(round(seconds / self.dt)))

    def truncate(self, t_max: float) -> "EpisodeLog":
        n = min(self.T, int(np.floor(t_max / self.dt + 1e-9)) + 1)
        if n >= self.T:
            return self
        return EpisodeLog({k: (v[:n] if v.ndim and v.shape[0] == self.T else v)
                           for k, v in self.a.items()}, self.meta)

    # ---- objects ----------------------------------------------------------------------
    def has(self, name: str) -> bool:
        return f"obj.{name}" in self.a

    def obj(self, name: str) -> np.ndarray:
        try:
            return self.a[f"obj.{name}"]
        except KeyError as e:
            raise LogError(f"log has no object {name!r}") from e

    def pos(self, name: str) -> np.ndarray:
        return self.obj(name)[:, 0:3]

    def quat(self, name: str) -> np.ndarray:
        return self.obj(name)[:, 3:7]

    def lin_vel(self, name: str) -> np.ndarray:
        return self.obj(name)[:, 7:10]

    def ang_vel(self, name: str) -> np.ndarray:
        return self.obj(name)[:, 10:13]

    # ---- robot ------------------------------------------------------------------------
    @property
    def robot_body_names(self) -> list[str]:
        return list(self.meta.get("robot_body_names", []))

    def robot_index(self, ref: str) -> int:
        try:
            return self.robot_body_names.index(ref)
        except ValueError as e:
            raise LogError(f"log has no robot body {ref!r}") from e

    def robot(self, field: str) -> np.ndarray:
        return self.a[f"robot.{field}"]

    def robot_body_state(self, ref: str) -> np.ndarray:
        """(T, 13) state of one robot body, same layout as obj.<name>."""
        i = self.robot_index(ref)
        return np.concatenate([self.robot("body_pos")[:, i], self.robot("body_quat")[:, i],
                               self.robot("body_lin_vel")[:, i], self.robot("body_ang_vel")[:, i]], axis=1)

    # ---- robot-side sensing (what the agent could feel) ---------------------------------------
    def _sensing(self, key: str, arm: int) -> np.ndarray:
        k = f"robot.{key}"
        if k not in self.a:
            raise LogError(f"log has no {k}")
        return self.a[k][:, arm]

    def wrist_force(self, arm: int = 0) -> np.ndarray:
        """(T, 3) N, force on the gripper (and what it holds) from the environment, world frame."""
        return self._sensing("wrist_force", arm)

    def wrist_torque(self, arm: int = 0) -> np.ndarray:
        """(T, 3) N·m, torque of that load about the TCP, world frame."""
        return self._sensing("wrist_torque", arm)

    def grip_force(self, arm: int = 0) -> np.ndarray:
        """(T,) N, squeeze per finger."""
        return self._sensing("grip_force", arm)

    # ---- contacts / chains / extras ----------------------------------------------------
    def contact(self, sensor: str) -> tuple[np.ndarray, list[str]]:
        key = f"contact.{sensor}"
        if key not in self.a:
            raise LogError(f"log has no contact sensor {sensor!r}")
        return self.a[key], list(self.meta["sensors"][sensor])

    def contact_with(self, sensor: str, partners) -> np.ndarray:
        """(T, P', 3) forces from the listed partners only (missing partners are skipped)."""
        f, names = self.contact(sensor)
        idx = [names.index(p) for p in partners if p in names]
        return f[:, idx] if idx else np.zeros((self.T, 0, 3))

    def chain(self, name: str) -> np.ndarray:
        return self.a[f"chain.{name}"]

    def extra(self, key: str, default=None):
        return self.a.get(f"extra.{key}", default)
