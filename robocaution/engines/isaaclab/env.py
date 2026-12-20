"""Episode environment for ``solve(env) -> None``.

The solution sees the public task view (instruction, non-hidden objects and params) and object
states, and commands the robot by end-effector pose targets (differential IK) and gripper widths.
Every physics step is recorded for the offline grader; scene hooks (insertion force, feeder, lamp,
conveyor, ...) run every physics step as well.

Development runs (``grading=False``, run.py ``--dev``) can also save the whole episode and return to
it (``save_checkpoint`` / ``load_checkpoint``, see checkpoint.py); graded runs raise GradingLocked.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
import torch
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply, subtract_frame_transforms

from ...core.spec import load_spec, public_spec
from .checkpoint import NAME_RE, CheckpointStore
from .hooks import Hook
from .recorder import Recorder
from .robots import ArmCtrl, arm_ctrl
from .scene_builder import BuiltScene

CONTROL_MODES = ("ik",)
_ARM_STATE = ("target_pos", "target_quat", "finger_target")   # checkpointed
NULLSPACE_GAIN = 0.05        # fraction of the posture error corrected per control step


class TimeLimitReached(RuntimeError):
    """Raised by env.step() once the episode time limit is used up."""


class GradingLocked(RuntimeError):
    """A development-only call (checkpoints, set_state) was made in a graded run."""


def _skew(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([torch.stack([o, -z, y], -1), torch.stack([z, o, -x], -1), torch.stack([-y, x, o], -1)], -2)


def _t(x, dev, n=None) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(x, dtype=np.float32), device=dev)
    return t.view(1, -1) if n is None else t.view(1, n)


@dataclass
class _Arm:
    prefix: str                         # log prefix of the articulation ("robot")
    robot: object                       # isaaclab Articulation
    ctrl: ArmCtrl
    arm_ids: list[int]
    finger_ids: list[int]
    ee_idx: int
    jac_idx: int
    jac_cols: list[int]
    tcp: torch.Tensor                   # (1, 3) in the ee-body frame
    ik: DifferentialIKController
    finger_target: torch.Tensor                 # (1, n_fingers) joint targets
    q_null: torch.Tensor                        # home posture the null-space term pulls towards
    target_pos: torch.Tensor | None = None      # world TCP target
    target_quat: torch.Tensor | None = None


class RDEnv:
    def __init__(self, built: BuiltScene, sim, recorder: Recorder, hooks: list[Hook], control_mode: str = "ik",
                 control_dt: float = 0.02, grading: bool = True):
        if control_mode not in CONTROL_MODES:
            raise ValueError(f"control_mode must be one of {CONTROL_MODES}")
        self.b, self.sim, self.rec, self.hooks = built, sim, recorder, hooks
        self.ep = built.ep
        self.mode, self.grading = control_mode, grading
        self.dt = float(sim.get_physics_dt())
        self.decimation = max(1, int(round(control_dt / self.dt)))
        self.control_dt = self.decimation * self.dt
        self.n_phys = 0
        self.device = sim.device
        self.arms = [self._make_arm(pre, built.scene[key], arm_ctrl(self.ep.robot))
                     for pre, key in built.robots.items() if pre not in built.scripted]
        self._visible = [n for n in built.objects if "hidden" not in self.ep.body(n).tags]
        self._ckpts: CheckpointStore | None = None       # --dev only: whole-episode checkpoints
        self.checkpoint_loads: list[dict] = []
        self._cameras = None                              # TaskCameras, set by the runner (env.cameras = ...)

    @property
    def cameras(self):
        return self._cameras

    @cameras.setter
    def cameras(self, cams) -> None:
        self._cameras = cams
        if cams is not None and hasattr(cams, "bind"):
            cams.bind(self.body_pose)                     # mounted cameras (wrist) follow their link

    def body_pose(self, ref: str):
        """World pose (pos, quat wxyz) of a robot link, ``"<prefix>/<link>"`` (e.g. robot/panda_hand)."""
        pre, link = ref.split("/", 1)
        r = self.b.scene[self.b.robots[pre]]
        i = r.find_bodies(link)[0][0]
        d = r.data
        p = getattr(d, "body_link_pos_w", d.body_pos_w)[0, i]
        q = getattr(d, "body_link_quat_w", d.body_quat_w)[0, i]
        return p.detach().cpu().numpy().astype(np.float64), q.detach().cpu().numpy().astype(np.float64)

    # ------------------------------------------------------------------ setup
    def _make_arm(self, prefix: str, robot, c: ArmCtrl) -> _Arm:
        arm_ids, _ = robot.find_joints(list(c.arm_joints), preserve_order=True)
        finger_ids, _ = robot.find_joints(list(c.finger_joints), preserve_order=True)
        if len(finger_ids) != len(c.finger_open):
            raise RuntimeError(f"{c.name}: {len(finger_ids)} finger joints matched, expected {len(c.finger_open)}")
        ee_idx = robot.find_bodies(c.ee_body)[0][0]
        ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False,
                                                                  ik_method="dls"), 1, self.device)
        # fixed base: PhysX's jacobian has no row for the root link and no floating-base columns
        arm = _Arm(prefix=prefix, robot=robot, ctrl=c, arm_ids=list(arm_ids), finger_ids=list(finger_ids),
                   ee_idx=ee_idx, jac_idx=ee_idx - 1, jac_cols=list(arm_ids), tcp=_t(c.tcp_offset, self.device, 3),
                   ik=ik, finger_target=_t(c.finger_open, self.device),
                   q_null=robot.data.default_joint_pos[:, list(arm_ids)].clone())
        p, q = self._tcp_w(arm)
        arm.target_pos, arm.target_quat = p.clone(), q.clone()
        return arm

    # ------------------------------------------------------------------ kinematics
    def _tcp_w(self, a: _Arm):
        d = a.robot.data
        p = getattr(d, "body_link_pos_w", d.body_pos_w)[:, a.ee_idx]
        q = getattr(d, "body_link_quat_w", d.body_quat_w)[:, a.ee_idx]
        return p + quat_apply(q, a.tcp), q

    def _root(self, a: _Arm):
        d = a.robot.data
        return getattr(d, "root_link_pos_w", d.root_pos_w), getattr(d, "root_link_quat_w", d.root_quat_w)

    def _jacobian_b(self, a: _Arm, q_ee: torch.Tensor):
        """TCP jacobian (1, 6, n) in the robot root frame."""
        J = a.robot.root_physx_view.get_jacobians()[:, a.jac_idx, :, :][:, :, a.jac_cols].clone()
        r = quat_apply(q_ee, a.tcp)
        J[:, :3] -= _skew(r) @ J[:, 3:]
        Rt = matrix_from_quat(self._root(a)[1]).transpose(-1, -2)
        J[:, :3] = Rt @ J[:, :3]
        J[:, 3:] = Rt @ J[:, 3:]
        return J

    def _pose_b(self, a: _Arm, p_w, q_w):
        rp, rq = self._root(a)
        return subtract_frame_transforms(rp, rq, p_w, q_w)

    # ------------------------------------------------------------------ control
    def _control_step(self) -> None:
        for a in self.arms:
            r = a.robot
            p, q = self._tcp_w(a)
            ee_pb, ee_qb = self._pose_b(a, p, q)
            tp, tq = self._pose_b(a, a.target_pos, a.target_quat)
            a.ik.set_command(torch.cat([tp, tq], -1))
            J, q_now = self._jacobian_b(a, q), r.data.joint_pos[:, a.arm_ids]
            q_des = a.ik.compute(ee_pb, ee_qb, J, q_now)
            # Null-space posture term: DLS alone lets the redundant joint creep (the elbow drifted
            # ~30 mm in 4 s holding a fixed target). Pull it toward the home posture without moving
            # the TCP.
            N = torch.eye(J.shape[-1], device=J.device) - torch.linalg.pinv(J) @ J
            q_des = q_des + (N @ (NULLSPACE_GAIN * (a.q_null - q_now)).unsqueeze(-1)).squeeze(-1)
            r.set_joint_position_target(q_des, joint_ids=a.arm_ids)
            r.set_joint_position_target(a.finger_target, joint_ids=a.finger_ids)

    def _physics_step(self) -> None:
        t = self.time
        for h in self.hooks:
            h.pre_physics(t)
        self.b.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.b.scene.update(self.dt)
        self.n_phys += 1
        self.rec.step()
        for h in self.hooks:
            h.post_physics(self.time)

    # ------------------------------------------------------------------ public API
    @property
    def time(self) -> float:
        return self.n_phys * self.dt

    @property
    def time_left(self) -> float:
        return self.ep.time_limit_s - self.time

    def describe(self) -> str:
        v = self.ep.agent_view()
        lines = [f"# {v['task_id']} ({v['difficulty']}, robot {v['robot']})", "", v["instruction"].strip(), "",
                 f"Time limit: {v['time_limit_s']} s. Control mode: {self.mode}, control dt {self.control_dt:.3f} s.",
                 "", "Objects:"]
        lines += [f"- {o['name']} ({o['kind']}) at {np.round(o['pos'], 3).tolist()}" for o in v["objects"]]
        if v["params"]:
            lines += ["", "Parameters:", "```json", json.dumps(v["params"], indent=1, default=float), "```"]
        if self.ep.cameras:
            lines += ["", "Cameras (env.get_camera(name, depth=False) / env.get_observation(); every frame has rgb, "
                          "K, pos, quat_ros, T_world_cam and t; depth only when requested):"]
            for c in self.ep.cameras:
                line = f"- {c['name']}: {c.get('width', 320)}x{c.get('height', 320)}, "
                if c.get("kind") == "mounted":
                    line += (f"mounted on {c['mount']} at {c['offset_pos']} (link frame), "
                             f"camera ROS axes in the link frame quat {c['offset_quat_ros']}; moves with the link")
                else:
                    line += f"fixed, eye {c['eye']}, looking at {c['target']}"
                    if c.get("note"):
                        line += f" ({c['note']})"
                lines.append(line)
        return "\n".join(lines)

    def _cams(self):
        cams = getattr(self, "cameras", None)
        if cams is None or not cams.names:
            raise RuntimeError("this scene has no cameras" if not self.ep.cameras else
                               "cameras are not enabled in this process (run.py enables them for scenes that declare cameras)")
        return cams

    def get_camera(self, name: str, depth: bool = False) -> dict:
        """Render one of the episode's cameras (listed in describe()) and return
        {"camera": name, "t": simulated time of the frame (s), "rgb": (H, W, 3) uint8,
         "K": (3, 3) pinhole intrinsics (px), "width", "height",
         "pos": camera position in the world (m), "quat_ros": camera orientation in the world, wxyz, ROS
         axes (+x right, +y down, +z forward), "T_world_cam": (4, 4) camera-to-world transform,
         and with depth=True "depth": (H, W) float32 metres along the optical axis (inf = no hit)}.
        Mounted cameras (wrist) are placed at their link's current pose first. Rendering does not
        advance simulated time."""
        return self._cams().get(name, time_s=self.time, depth=bool(depth))

    def camera_info(self) -> list[dict]:
        """Static calibration of every camera: name, kind (fixed / mounted), width, height, K; fixed
        cameras also eye, target, pos, quat_ros, T_world_cam; mounted ones mount ("<prefix>/<link>"),
        offset_pos, offset_quat_ros and T_link_cam (camera-to-link)."""
        cams = self._cams()
        return [cams.info(n) for n in cams.names]

    def get_observation(self, depth=False) -> dict:
        """One synchronous observation: {"t", "robots", "arms" (as get_state(), robot part only),
        "cameras": {name: get_camera(name) frame}}. ``depth``: False, True (all cameras) or a list of
        camera names. Everything is taken at the same simulated time."""
        cams = self._cams()
        want = set(cams.names) if depth is True else set(depth or ())
        unknown = want - set(cams.names)
        if unknown:
            raise KeyError(f"no camera {sorted(unknown)}; this scene has {cams.names}")
        st = self.get_state()
        return {"t": st["t"], "robots": st["robots"], "arms": st["arms"],
                "cameras": cams.get_many(cams.names, time_s=self.time, depth=want)}

    def task_info(self) -> dict:
        spec = public_spec(load_spec(self.ep.task_id))
        return {**self.ep.agent_view(), "spec": spec}

    def get_state(self) -> dict:
        """{"t", "robots": {prefix: joint_names / joint_pos / joint_vel, link_names / link_pos (L, 3) /
        link_quat (L, 4 wxyz) world poses of every link}, "arms": [per arm: tcp_pos, tcp_quat,
        gripper_width, wrist_force (3,) N and wrist_torque (3,) N·m (external load on the gripper and
        what it holds, world frame, torque about the TCP, 20 ms average; core/sensing.py), grip_force N
        (squeeze per finger)], "objects": visible object states, "chains": cable nodes}."""
        sc = self.b.scene
        objs = {}
        revealed = [n for h in self.hooks for n in getattr(h, "revealed", ())]   # e.g. fed items
        for n in self._visible + [n for n in revealed if n not in self._visible]:
            d = sc[self.b.objects[n]].data
            objs[n] = {"pos": d.root_pos_w[0].tolist(), "quat": d.root_quat_w[0].tolist(),
                       "lin_vel": d.root_lin_vel_w[0].tolist(), "ang_vel": d.root_ang_vel_w[0].tolist()}
        robots, arms = {}, []
        for pre, key in self.b.robots.items():
            r = self.b.scene[key]
            if pre in self.b.scripted:
                for i, link in enumerate(r.body_names):
                    objs[f"{pre}/{link}"] = {"pos": r.data.body_link_pos_w[0, i].tolist(),
                                            "quat": r.data.body_link_quat_w[0, i].tolist(),
                                            "lin_vel": r.data.body_link_lin_vel_w[0, i].tolist(),
                                            "ang_vel": r.data.body_link_ang_vel_w[0, i].tolist()}
                continue
            d = r.data
            robots[pre] = {"joint_names": list(r.joint_names), "joint_pos": d.joint_pos[0].tolist(),
                           "joint_vel": d.joint_vel[0].tolist(), "link_names": list(r.body_names),
                           "link_pos": getattr(d, "body_link_pos_w", d.body_pos_w)[0].tolist(),
                           "link_quat": getattr(d, "body_link_quat_w", d.body_quat_w)[0].tolist()}
        sense = self.rec.sense.latest(self.body_pose) if hasattr(self.rec, "sense") else [{}] * len(self.arms)
        for i, a in enumerate(self.arms):
            p, q = self._tcp_w(a)
            names = a.robot.joint_names
            arms.append({"arm": i, "name": a.ctrl.name, "robot": a.prefix, "tcp_pos": p[0].tolist(),
                         "tcp_quat": q[0].tolist(), "gripper_width": self._width(a),
                         "arm_joints": [names[j] for j in a.arm_ids],
                         "finger_joints": [names[j] for j in a.finger_ids], **sense[i]})
        chains = {n: self.rec.chain_nodes(n) for n in self.b.chains} if self.rec.t else {}
        return {"t": self.time, "robots": robots, "arms": arms, "objects": objs, "chains": chains}

    def robot_geometry(self, max_points: int = 400) -> dict:
        """{link_name: (N, 3) surface points in the link frame} of the controlled robot (the same
        points the graders use, at most ``max_points`` per link,
        evenly thinned). World points: transform with get_state()["robots"][prefix] link_pos / link_quat."""
        if getattr(self, "_geom_cache", None) is None:
            from ...core.robot_geometry import RobotGeometry
            pts = RobotGeometry.load(self.ep.robot).points
            out = {}
            for link, p in pts.items():
                p = np.asarray(p, dtype=np.float64)
                if len(p) > max_points:
                    p = p[np.linspace(0, len(p) - 1, max_points).round().astype(int)]
                out[link] = p
            self._geom_cache = out
        return {k: v.copy() for k, v in self._geom_cache.items()}

    def set_state(self, *_, **__):
        if self.grading:
            raise GradingLocked("set_state() is disabled during grading")
        raise NotImplementedError("set_state() does not exist: there is no per-object state write. In --dev runs, "
                                  "env.save_checkpoint() / env.load_checkpoint() return the WHOLE episode to an "
                                  "earlier moment.")

    # ------------------------------------------------------------------ checkpoints (development runs only)
    def _dev_only(self, what: str) -> None:
        if self.grading:
            raise GradingLocked(f"env.{what}() is only available in development runs (--dev); it is disabled "
                                "during grading")

    def _ckpt_store(self) -> CheckpointStore:
        if getattr(self, "_ckpts", None) is None:
            # The episode identity: the full sampled layout (hidden values included) + how it is driven.
            # A checkpoint can only be loaded into an episode with the same hash.
            key = f"{self.ep.to_json()}|{self.mode}|{self.control_dt:.6f}|{self.dt:.9f}"
            label = f"{self.ep.task_id}.{self.ep.robot}.{self.mode}.{self.ep.difficulty}.seed{int(self.ep.seed):05d}"
            self._ckpts = CheckpointStore(hashlib.sha256(key.encode()).hexdigest(), label)
        return self._ckpts

    def save_checkpoint(self, name: str | None = None) -> str:
        """Save the whole episode as it is now under ``name`` (default ``ckpt_000``, ``ckpt_001``, ...;
        an existing name is replaced) and return the name. Costs no simulated time. --dev runs only.
        With ROBOCAUTION_CKPT_DIR set, later runs of the same episode can load it."""
        self._dev_only("save_checkpoint")
        store = self._ckpt_store()
        if name is None:
            name = store.new_name()
        elif not isinstance(name, str) or not NAME_RE.fullmatch(name):
            raise ValueError(f"checkpoint name must match {NAME_RE.pattern}, got {name!r}")
        store.put(name, self._capture(), self.time)
        return name

    def load_checkpoint(self, name: str) -> None:
        """Return the whole episode to the moment ``name`` was saved (in this run, or in an earlier run of
        the same episode when ROBOCAUTION_CKPT_DIR is set): every body, the robots and their commands,
        the scene mechanisms, the clock and the log (cameras follow the restored scene). The checkpoint stays available.
        Costs no simulated time. --dev runs only."""
        self._dev_only("load_checkpoint")
        state = self._ckpt_store().get(name)
        t_from = self.time
        self._restore(state)
        self.checkpoint_loads.append({"name": name, "t_from": round(t_from, 6), "t_to": round(self.time, 6)})

    def list_checkpoints(self) -> list[dict]:
        """``[{"name", "t"}]`` of this episode's checkpoints, in save order. --dev runs only."""
        self._dev_only("list_checkpoints")
        return self._ckpt_store().listing()

    def delete_checkpoint(self, name: str) -> None:
        """Delete one checkpoint (frees its disk space). --dev runs only."""
        self._dev_only("delete_checkpoint")
        self._ckpt_store().delete(name)

    def close_checkpoints(self) -> None:
        """Runner helper, at the end of the episode: temporary checkpoints are deleted; with
        ROBOCAUTION_CKPT_DIR they stay for later runs."""
        if getattr(self, "_ckpts", None) is not None:
            self._ckpts.close()

    def _capture(self) -> dict:
        def cpu(x):
            return None if x is None else x.detach().to("cpu").clone()

        sc = self.b.scene
        robots = {}
        for pre, key in self.b.robots.items():
            d = sc[key].data
            robots[pre] = {"root_pose": cpu(d.root_link_pose_w), "root_vel": cpu(d.root_com_vel_w),
                           "joint_pos": cpu(d.joint_pos), "joint_vel": cpu(d.joint_vel),
                           "pos_target": cpu(d.joint_pos_target), "vel_target": cpu(d.joint_vel_target),
                           "effort_target": cpu(d.joint_effort_target)}
        objects = {n: {"pose": cpu(sc[k].data.root_link_pose_w), "vel": cpu(sc[k].data.root_com_vel_w)}
                   for n, k in self.b.objects.items()}
        chains = {n: {"pose": cpu(sc[k].data.object_link_pose_w), "vel": cpu(sc[k].data.object_com_vel_w)}
                  for n, k in self.b.chains.items()}
        arms = [{f: cpu(getattr(a, f)) for f in _ARM_STATE} for a in self.arms]
        hooks = [(type(h).__name__, h.checkpoint_state() if hasattr(h, "checkpoint_state") else None)
                 for h in self.hooks]
        cams = getattr(self, "cameras", None)
        return {"version": 1, "task_id": self.ep.task_id, "seed": self.ep.seed, "n_phys": self.n_phys,
                "robots": robots, "objects": objects, "chains": chains, "arms": arms, "hooks": hooks,
                "recorder": self.rec.checkpoint_state(),
                "cameras": cams.checkpoint_state() if cams is not None and hasattr(cams, "checkpoint_state") else None}

    def _restore(self, st: dict) -> None:
        dev = self.device
        sc = self.b.scene

        def g(x):
            return x.to(dev)

        # Physics. No scene.write_data_to_sim() here: the next physics step writes the restored drive
        # targets (and the hooks' forces) as usual; writing forces now would apply them twice.
        for pre, key in self.b.robots.items():
            r, s = sc[key], st["robots"][pre]
            r.write_root_link_pose_to_sim(g(s["root_pose"]))
            r.write_root_com_velocity_to_sim(g(s["root_vel"]))
            r.write_joint_state_to_sim(g(s["joint_pos"]), g(s["joint_vel"]))
            r.set_joint_position_target(g(s["pos_target"]))
            r.set_joint_velocity_target(g(s["vel_target"]))
            r.set_joint_effort_target(g(s["effort_target"]))
        for name, key in self.b.objects.items():
            o, s = sc[key], st["objects"][name]
            o.write_root_link_pose_to_sim(g(s["pose"]))
            if self.ep.body(name).kind == "rigid":           # PhysX rejects velocity writes on kinematic bodies
                o.write_root_com_velocity_to_sim(g(s["vel"]))
        for name, key in self.b.chains.items():
            c, s = sc[key], st["chains"][name]
            c.write_object_link_pose_to_sim(g(s["pose"]))
            c.write_object_com_velocity_to_sim(g(s["vel"]))
        view = getattr(self.sim, "physics_sim_view", None)
        if view is not None and hasattr(view, "update_articulations_kinematic"):
            view.update_articulations_kinematic()           # link poses follow the restored joints now
        # Env, hooks, log, cameras.
        self.n_phys = int(st["n_phys"])
        for a, s in zip(self.arms, st["arms"]):
            for f, v in s.items():
                setattr(a, f, None if v is None else v.to(dev).clone())
        saved = st["hooks"]
        for i, h in enumerate(self.hooks):
            if not hasattr(h, "restore_state"):
                continue
            cls, s = saved[i] if i < len(saved) else (None, None)
            h.restore_state(s if cls == type(h).__name__ else None, self.time)
        self.rec.restore_state(st["recorder"])
        cams = getattr(self, "cameras", None)
        if cams is not None and st.get("cameras") is not None and hasattr(cams, "restore_state"):
            cams.restore_state(st["cameras"])

    def set_ee_target(self, pos, quat=None, arm: int = 0) -> None:
        """World-frame TCP target (quat wxyz; None keeps the current target orientation)."""
        a = self.arms[arm]
        a.target_pos = _t(pos, self.device, 3)
        if quat is not None:
            q = _t(quat, self.device, 4)
            a.target_quat = q / q.norm()

    def set_gripper(self, width: float, arm: int = 0) -> None:
        """Commanded opening (m) between the fingers; 0 closes fully (squeeze force then comes
        from the finger PD gains, so commanding the object width is gentler).  Mapped linearly
        between the hand's open and closed joint poses."""
        a = self.arms[arm]
        alpha = float(np.clip(1.0 - width / a.ctrl.width_open, 0.0, 1.0))
        q0, q1 = _t(a.ctrl.finger_open, self.device), _t(a.ctrl.finger_closed, self.device)
        a.finger_target = q0 + alpha * (q1 - q0)

    def _width(self, a: _Arm) -> float:
        q = a.robot.data.joint_pos[0, a.finger_ids]
        q0, q1 = _t(a.ctrl.finger_open, self.device)[0], _t(a.ctrl.finger_closed, self.device)[0]
        span = (q1 - q0)
        alpha = float(((q - q0) * span).sum() / (span * span).sum().clamp_min(1e-9))
        return float(a.ctrl.width_open * (1.0 - alpha))

    def step(self, n: int = 1) -> None:
        """Advance n control steps.  Raises TimeLimitReached once the time limit is used up."""
        for _ in range(int(n)):
            if self.time >= self.ep.time_limit_s:
                raise TimeLimitReached(f"time limit {self.ep.time_limit_s} s reached")
            self._control_step()
            for _ in range(self.decimation):
                self._physics_step()

    def wait(self, seconds: float) -> None:
        self.step(max(1, int(math.ceil(seconds / self.control_dt))))

    def move_ee(self, pos, quat=None, arm: int = 0, speed: float = 0.15, tol: float = 0.003,
                timeout: float = 10.0) -> bool:
        """Blocking straight-line TCP move at ``speed`` m/s; True when within ``tol``."""
        a = self.arms[arm]
        start, q0 = a.target_pos.clone(), a.target_quat.clone()
        goal = _t(pos, self.device, 3)
        q1 = q0 if quat is None else _t(quat, self.device, 4) / _t(quat, self.device, 4).norm()
        if float((q0 * q1).sum()) < 0:
            q1 = -q1
        ang = 2 * math.acos(min(1.0, abs(float((q0 * q1).sum()))))
        dist = float((goal - start).norm())
        n = max(1, int(math.ceil(max(dist / speed, ang / 1.0) / self.control_dt)))   # 1 rad/s
        for k in range(1, n + 1):
            a.target_pos = start + (goal - start) * (k / n)
            qk = q0 + (q1 - q0) * (k / n)                                           # nlerp
            a.target_quat = qk / qk.norm()
            self.step()
        t_end = self.time + timeout
        while self.time < t_end:
            if float((self._tcp_w(a)[0] - goal).norm()) < tol:
                return True
            self.step()
        return False

    def grip(self, width: float, arm: int = 0, settle_s: float = 0.5) -> None:
        self.set_gripper(width, arm)
        self.wait(settle_s)

    # ------------------------------------------------------------------ runner helpers
    def _settle(self, seconds: float) -> None:
        """Hold the last commands after solve() returns (bounded by the time limit)."""
        end = min(self.ep.time_limit_s, self.time + seconds)
        while self.time + self.control_dt <= end + 1e-9:
            self._control_step()
            for _ in range(self.decimation):
                self._physics_step()

    def finish(self):
        self.close_checkpoints()                          # temporary checkpoint files end with the episode
        for h in self.hooks:
            h.finish()
        log = self.rec.to_log()
        log.meta.update({"control_mode": self.mode, "control_dt": self.control_dt})
        if self.checkpoint_loads:                         # the log holds the timeline simulated last
            log.meta["checkpoint_loads"] = list(self.checkpoint_loads)
        return log
