"""The development environment of the privileged tasks: the frozen episode in this process, with every state readable,
whole-episode checkpoints, and the recorded trajectory that is the deliverable.

    from robot_env import make_env
    env = make_env()                    # builds the scene (about a minute; once per process)
    env.move_ee([0.4, 0.0, 0.3])        # every command is recorded, one action row per control step
    env.save("/app/output/trajectory.npz")
    print(env.check())                  # the verdict if the trajectory ended here

``env`` is the episode's own environment (robocaution/engines/isaaclab/env.py documents every method): commands
``set_ee_target``, ``move_ee``, ``set_gripper``, ``grip``, ``step``, ``wait``; state ``get_state``, ``get_camera``,
``get_observation``, ``camera_info``, ``robot_geometry``, ``time``, ``time_left``, ``ep`` (the complete layout); and
``save_checkpoint`` / ``load_checkpoint``. This module adds the recording, ``save``, ``check`` and ``reset``."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .episode import CONTROL_DT, ROW, Session, exit_process, launch

INSTANCE = "/app/instance.json"
OUTPUT = "/app/output/trajectory.npz"


def save_trajectory(path, rows, control_dt: float = CONTROL_DT) -> Path:
    """Write action rows as the deliverable: ``actions`` (T, 8), one row per control step."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, actions=np.asarray(rows, dtype=np.float64).reshape(-1, len(ROW)), control_dt=control_dt)
    return path


def _env_class():
    from robocaution.engines.isaaclab.env import RDEnv

    class RobotEnv(RDEnv):
        """RDEnv that records the action row of every control step (checkpoints rewind the record too)."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.rows: list[list[float]] = []
            self._width_cmd = float(self.arms[0].ctrl.width_open)
            self._recording = True

        def set_gripper(self, width, arm: int = 0) -> None:
            super().set_gripper(width, arm)
            self._width_cmd = float(width)

        def _control_step(self) -> None:
            if self._recording:
                a = self.arms[0]
                self.rows.append([*a.target_pos[0].tolist(), *a.target_quat[0].tolist(), self._width_cmd])
            super()._control_step()

        def _settle(self, seconds: float) -> None:          # the final window is the grader's, not part of the trajectory
            self._recording, was = False, self._recording
            try:
                super()._settle(seconds)
            finally:
                self._recording = was

        def _capture(self) -> dict:
            return {**super()._capture(), "rows": [list(r) for r in self.rows], "width_cmd": self._width_cmd}

        def _restore(self, st: dict) -> None:
            super()._restore(st)
            self.rows, self._width_cmd = [list(r) for r in st["rows"]], st["width_cmd"]

        def reset(self) -> None:
            """Back to the start state, with an empty record."""
            self.load_checkpoint("start")

        def save(self, path=OUTPUT) -> Path:
            """Write the recorded trajectory (the deliverable)."""
            return save_trajectory(path, self.rows, self.control_dt)

        def check(self) -> dict:
            """The verdict if the trajectory ended here: the final window is simulated with the last command held, the
            episode is graded, and the episode then goes on from where it was."""
            self.save_checkpoint("_check")
            try:
                self.session.settle()
                return self.session.verdict()
            finally:
                self.load_checkpoint("_check")

    return RobotEnv


def make_env(instance=INSTANCE, cameras: bool = True):
    """Build the frozen episode. One environment per process; ``cameras=False`` starts and steps faster."""
    launch()
    s = Session(instance, cameras=cameras, dev=True, env_cls=_env_class())
    chk = s.start_check()
    if chk["instance_mismatch"]:
        raise RuntimeError(f"the scene did not rebuild to its frozen start state: {chk}")
    s.env.session = s
    s.env.save_checkpoint("start")
    return s.env


__all__ = ["make_env", "save_trajectory", "exit_process", "INSTANCE", "OUTPUT", "ROW", "CONTROL_DT"]
