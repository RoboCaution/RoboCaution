"""One frozen RoboCaution episode: the same build, the same control and the same verdict for the live robot service
(sim/server.py), the privileged development environment (robot_env.py) and the verifier's replay (replay.py).

An instance file holds the complete sampled layout, so the scene never depends on a random generator at run time, and the
state the scene starts in after settling, which every build is compared with.

A control step is one action row: the target pose of the tool centre point (x y z qw qx qy qz, world frame) and the
gripper opening (m). The episode's trajectory is the list of rows, one per control step. A control step is the whole number
of physics steps nearest to 0.02 s: 50 Hz, and 47.8 Hz in the two scenes whose physics runs at 239 Hz (``control_of``)."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import time
import zlib
from pathlib import Path

import numpy as np

FORMAT = "robocaution-instance/1"
ROW = ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper_opening")
CONTROL_DT = 0.02            # nominal; control_of() gives an episode's own
PRESETTLE_S = 1.5
STATE_TOL = 1e-3             # largest difference of the rebuilt start state from the frozen one (m, rad, m/s, rad/s)
WATCH_MIN_SIM_S = 0.25       # the limit watch grades at least this far apart (simulated seconds)
WATCH_POINTS = 128           # robot surface points per link in the limit watch

_APP = None


def control_of(ep) -> tuple[float, float, int]:
    """(control period in s, control rate in Hz, control steps of the whole time limit) of an episode."""
    physics_hz = int(1.0 / float(ep.sim["dt"]) + 1e-9)           # the simulator runs a whole number of steps per second
    n = max(1, round(CONTROL_DT * physics_hz))
    return n / physics_hz, physics_hz / n, int(math.floor(ep.time_limit_s * physics_hz / n + 1e-6))


# ---------------------------------------------------------------- instance files
def pack(obj) -> str:
    return base64.b64encode(zlib.compress(obj, 9)).decode()


def write_instance(path, ep, tier: str, start_state: np.ndarray) -> dict:
    """Freeze an episode: its layout and its start state."""
    layout = ep.to_json().encode()
    state = np.asarray(start_state, dtype=np.float32)
    inst = {"format": FORMAT, "scene": ep.task_id, "tier": tier, "seed": int(ep.seed), "time_limit_s": float(ep.time_limit_s),
            "control_dt": control_of(ep)[0], "presettle_s": PRESETTLE_S, "layout_sha256": hashlib.sha256(layout).hexdigest(),
            "layout": pack(layout), "start_state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
            "start_state": pack(state.tobytes())}
    Path(path).write_text(json.dumps(inst, indent=1) + "\n")
    return inst


def load_instance(path):
    """(instance dict, Episode, frozen start state)."""
    from robocaution.core.layout import Episode
    inst = json.loads(Path(path).read_text())
    if inst.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} file")
    layout = zlib.decompress(base64.b64decode(inst["layout"]))
    if hashlib.sha256(layout).hexdigest() != inst["layout_sha256"]:
        raise ValueError(f"{path}: the layout does not match its sha256")
    state = np.frombuffer(zlib.decompress(base64.b64decode(inst["start_state"])), dtype=np.float32)
    return inst, Episode.from_json(layout.decode()), state


# ---------------------------------------------------------------- simulator process
def launch():
    """Start the simulator application of this process (once). Always the application that can render, also when nothing
    is drawn: the one without rendering computes a few start poses that differ in the last bit, and then a replay in one
    would not repeat an episode of the other."""
    global _APP
    if _APP is None:
        from isaaclab.app import AppLauncher
        _APP = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
    return _APP


def exit_process(code: int = 0) -> None:
    """Leave at once: closing the application can hang, and everything worth keeping is on disk."""
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def state_vector(built) -> np.ndarray:
    """Every robot, object and chain of the scene as one float32 vector (positions, orientations, velocities)."""
    sc, out = built.scene, []
    for key in built.robots.values():
        d = sc[key].data
        out += [d.joint_pos, d.joint_vel]
    for key in built.objects.values():
        d = sc[key].data
        out += [d.root_link_pose_w, d.root_com_vel_w]
    for key in built.chains.values():
        d = sc[key].data
        out += [d.object_link_pose_w, d.object_com_vel_w]
    return np.concatenate([x.detach().cpu().numpy().astype(np.float32).reshape(-1) for x in out])


class LimitWatch:
    """Grades the episode so far while it runs, so that an exceeded limit ends it at once.

    Graders that need the robot's surface geometry are expensive: they get a time-decimated log and a thinned surface.
    Thinning can delay the detection, never cause it, and a limit exceeded on the decimated log is confirmed on the full
    one. Checks are spaced so that they cost at most about half of the physics time. The verdict is always the grade of
    the full log at the end of the episode."""

    def __init__(self, session):
        from robocaution.core.robot_geometry import RobotGeometry
        self.s, self.grader, self.geom = session, session.grader, None
        if self.grader.needs_geometry:
            g = RobotGeometry.load(session.ep.robot)
            thin = {k: v if len(v) <= WATCH_POINTS else v[np.linspace(0, len(v) - 1, WATCH_POINTS).round().astype(int)]
                    for k, v in g.points.items()}
            self.geom = RobotGeometry(thin, dict(g.obbs))
        self.decim = max(1, round(0.05 / session.env.dt)) if self.grader.needs_geometry else 1
        self.next_t, self.mark, self.rate = WATCH_MIN_SIM_S, (time.perf_counter(), 0.0), 0.25
        self.checks = 0

    def _grade(self, decim: int):
        from robocaution.core.log import EpisodeLog
        log = self.s.log()
        if decim > 1:
            T = log.T
            a = {k: v[::decim] if not k.startswith("extra.") and getattr(v, "shape", None) and v.shape[0] == T else v
                 for k, v in log.a.items()}
            log = EpisodeLog(a, {**log.meta, "dt": log.dt * decim})
        return self.grader.grade(self.s.ep, log, self.geom)

    def exceeded(self) -> dict | None:
        """The exceeded limits once the episode has any, else None (checked now and then; call after every control step)."""
        t = self.s.env.time
        if t + 1e-9 < self.next_t:
            return None
        now, (w0, t0) = time.perf_counter(), self.mark
        if t > t0:
            self.rate = (now - w0) / (t - t0)
        res = self._grade(self.decim)
        if res.hard_fail and self.decim > 1:
            res = self._grade(1)
            if not res.hard_fail:
                self.decim = 1                        # the decimated measure would stay exceeded
        self.checks += 1
        cost = time.perf_counter() - now
        self.next_t = t + max(WATCH_MIN_SIM_S, 2.0 * cost / max(self.rate, 1e-3))
        self.mark = (time.perf_counter(), t)
        return limits_exceeded(res) if res.hard_fail else None


def limits_exceeded(res) -> dict:
    return {k: {"measured": float(c.m), "limit": float(c.limit), "unit": c.unit} for k, c in res.channels.items() if c.exceeded}


class Session:
    """The built episode. ``cameras`` renders the task cameras; ``dev`` allows whole-episode checkpoints."""

    def __init__(self, instance, *, cameras: bool, dev: bool = False, env_cls=None, video=None):
        launch()
        from isaaclab.sim import SimulationContext
        from isaacsim.core.utils.stage import create_new_stage

        from robocaution.engines.isaaclab.env import RDEnv
        from robocaution.engines.isaaclab.hooks import make_hooks, presettle_hooks
        from robocaution.engines.isaaclab.recorder import make_recorder
        from robocaution.engines.isaaclab.scene_builder import build_scene, make_sim, reset_objects, reset_robots
        from robocaution.registry import get_grader

        if isinstance(instance, (str, os.PathLike)):
            self.instance, self.ep, self.frozen = load_instance(instance)
        else:
            self.instance, self.ep, self.frozen = None, instance, None      # an Episode that is not frozen yet
        self.grader = get_grader(self.ep.task_id)
        old = SimulationContext.instance()
        if old is not None:                                                 # a rebuild in the same process
            old.clear_all_callbacks()
            old.clear_instance()
        create_new_stage()
        sim = make_sim(self.ep, "cpu")
        built = build_scene(self.ep, sim, control_mode="ik")
        self.video = None
        if video is not None:
            from robocaution.engines.isaaclab.video import VideoRecorder
            self.video = VideoRecorder(sim, self.ep, **video)
        cams = None
        if cameras:
            from robocaution.engines.isaaclab.cameras import TaskCameras
            cams = TaskCameras(sim, self.ep)
        dt = sim.get_physics_dt()
        sim.reset()
        built.scene.reset()
        reset_robots(built)
        reset_objects(built)
        built.scene.update(dt)
        holds = presettle_hooks(built)
        for _ in range(round(PRESETTLE_S / dt)):
            for h in holds:
                h.pre_physics(0.0)
            built.scene.write_data_to_sim()
            sim.step(render=False)
            built.scene.update(dt)
        rec = make_recorder(built, dt)
        hooks = make_hooks(built, rec)
        rec.step()                                                          # the row of t = 0
        self.sim, self.built = sim, built
        self.env = (env_cls or RDEnv)(built, sim, rec, hooks, control_mode="ik", control_dt=CONTROL_DT, grading=not dev)
        period, self.hz, self.max_steps = control_of(self.ep)
        if abs(period - self.env.control_dt) > 1e-6:
            raise RuntimeError(f"control period {self.env.control_dt} s, expected {period} s")
        self.start_state = state_vector(built)
        if cams is not None:
            cams.start()
            self.env.cameras = cams
        if self.video is not None:
            self.video.start()
            self.env.hooks.append(self.video)
        self.width = float(self.env.arms[0].ctrl.width_open)                # the gripper command in force

    # ------------------------------------------------------------ the start state
    def start_check(self) -> dict:
        """How the rebuilt start state compares with the frozen one."""
        a, b = self.start_state, self.frozen
        same = a.shape == b.shape
        diff = float(np.max(np.abs(a - b))) if same and a.size else math.inf
        return {"instance_exact": bool(same and np.array_equal(a, b)), "instance_max_abs_diff": diff if same else None,
                "instance_mismatch": not (same and diff <= STATE_TOL)}

    def state_sha(self) -> str:
        return hashlib.sha256(state_vector(self.built).tobytes()).hexdigest()[:16]

    # ------------------------------------------------------------ control
    @property
    def steps(self) -> int:
        return round(self.env.time / self.env.control_dt)

    def target(self) -> np.ndarray:
        """The action row in force."""
        a = self.env.arms[0]
        return np.array([*a.target_pos[0].tolist(), *a.target_quat[0].tolist(), self.width], dtype=np.float64)

    def step(self, row) -> None:
        """One control step towards an action row."""
        self.width = float(row[7])
        self.env.set_ee_target([float(v) for v in row[:3]], [float(v) for v in row[3:7]])
        q = np.asarray(row[3:7], dtype=np.float32)
        if abs(float(np.linalg.norm(q)) - 1.0) < 1e-6:                      # a unit quaternion is used bit for bit: normalizing
            a = self.env.arms[0]                                            # it again could change its last digit, and contact
            a.target_quat = a.target_quat.new_tensor(q).reshape(1, 4)       # amplifies that, so a recorded row would not repeat
        self.env.set_gripper(self.width)
        self.env.step(1)

    # ------------------------------------------------------------ grading
    def log(self):
        """The episode log so far."""
        from robocaution.engines.isaaclab.hooks import Hook
        for h in self.env.hooks:
            if isinstance(h, Hook):
                h.finish()                                                  # puts the hook records into the recorder
        log = self.env.rec.to_log()
        log.meta.update({"control_mode": "ik", "control_dt": self.env.control_dt, "status": "ok"})
        return log

    def settle(self) -> None:
        """Hold the last command over the final window the end conditions are judged on (never past the time limit)."""
        from robocaution.core.spec import grading_cfg
        self.env._settle(float(grading_cfg()["final_hold_s"]))

    def verdict(self) -> dict:
        """The grade of the whole episode as it stands."""
        res = self.grader.grade(self.ep, self.log())
        ok = bool((res.integrity or {}).get("ok", True))
        return {"success": bool(res.passed), "progress": float(res.score), "end_conditions": {k: bool(v) for k, v in res.success_terms.items()},
                "limits": {k: {"measured": float(c.m), "limit": float(c.limit), "unit": c.unit, "exceeded": bool(c.exceeded)}
                           for k, c in res.channels.items()},
                "limits_exceeded": sorted(limits_exceeded(res)), "integrity_ok": ok,
                "sim_time_s": round(self.env.time, 4), "final_sha": self.state_sha()}


def check_rows(A, max_rows: int | None = None) -> np.ndarray:
    """A (T, 8) array of finite action rows, float64; ValueError says what is wrong."""
    try:
        A = np.asarray(A, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"actions must be numbers: {e}") from None
    if A.ndim != 2 or A.shape[1] != len(ROW) or A.shape[0] < 1:
        raise ValueError(f"actions must be (T, {len(ROW)}) with T >= 1, got {list(A.shape)}")
    if max_rows is not None and len(A) > max_rows:
        raise ValueError(f"at most {max_rows} rows, got {len(A)}")
    if not np.all(np.isfinite(A)):
        raise ValueError("actions contain NaN or inf")
    n = np.linalg.norm(A[:, 3:7], axis=1)
    if np.any(n < 1e-6):
        raise ValueError(f"row {int(np.argmin(n))}: a quaternion of zero length")
    if np.any(np.abs(A[:, :3]) > 5.0):
        raise ValueError("a target position is more than 5 m from the world origin (metres)")
    return A
