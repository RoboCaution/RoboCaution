"""Physics-step recorder -> robocaution.core.log format.

Every physics step is recorded (no decimation): contact forces are impulsive and the impact /
peak-force channels need them at the physics rate. The per-step cost is kept low:
  * all objects and cable segments are read through ONE PhysX rigid-body view (2 tensor-API calls
    per step) and each robot through its articulation view (2 calls);
  * per step only the raw transforms + centre-of-mass velocities are appended (one tensor);
    quaternion reordering, CoM -> link-origin velocity and cable nodes are computed once, vectorised,
    in to_log().
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from ...core import sensing as SN
from ...core.log import EpisodeLog
from .scene_builder import ENV_NS, BuiltScene


def _joint_child_frame(stage, robot_root: str, link_path: str):
    """localPos1 / localRot1 (wxyz) of the joint whose body1 is ``link_path`` (the link's inbound
    joint), identity if there is none on the stage."""
    from pxr import Usd, UsdPhysics
    root = stage.GetPrimAtPath(robot_root)
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(prim)
        if [str(t) for t in j.GetBody1Rel().GetTargets()] == [link_path]:
            p, q = j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()
            pos = [0.0, 0.0, 0.0] if p is None else [float(v) for v in p]
            quat = [1.0, 0.0, 0.0, 0.0] if q is None else [float(q.GetReal()), *map(float, q.GetImaginary())]
            return np.asarray(pos), np.asarray(quat)
    return np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])


class ArmSensors:
    """Raw wrist / grip readings of every controlled arm (RDEnv order), one row per physics step
    (core/sensing.py). Per step and arm: [incoming joint force (3), torque (3) of the gripper root
    link in its joint child frame, projected finger joint forces (n_fingers)]."""

    def __init__(self, built: BuiltScene, dt: float):
        import omni.usd
        from .robots import arm_ctrl
        stage = omni.usd.get_context().get_stage()
        self.dt, self.n_filter = dt, SN.filter_steps(dt)
        self.arms = []
        ac = arm_ctrl(built.ep.robot)
        for pre, key in built.robots.items():
            if pre in built.scripted:
                continue
            art = built.scene[key]
            root = f"{ENV_NS}/{key.capitalize()}"
            link = art.find_bodies(ac.ee_body)[0][0]
            fingers = art.find_joints(list(ac.finger_joints), preserve_order=True)[0]
            jp, jq = _joint_child_frame(stage, root, f"{root}/{ac.ee_body}")
            self.arms.append({"prefix": pre, "name": ac.name, "art": art, "link": int(link),
                              "body": f"{pre}/{ac.ee_body}", "fingers": list(fingers),
                              "tcp": np.asarray(ac.tcp_offset, float), "joint_pos": jp, "joint_quat": jq})
        self.nf = max([len(a["fingers"]) for a in self.arms], default=0)
        self.rows: list[torch.Tensor] = []

    def read(self) -> torch.Tensor:
        out = torch.zeros((len(self.arms), 6 + self.nf), dtype=torch.float32)
        for i, a in enumerate(self.arms):
            v = a["art"].root_physx_view
            out[i, :6] = v.get_link_incoming_joint_force()[0, a["link"]].detach().to("cpu", torch.float32)
            if a["fingers"]:
                f = v.get_dof_projected_joint_forces()[0, a["fingers"]].detach().to("cpu", torch.float32)
                out[i, 6:6 + len(a["fingers"])] = f
        return out

    def step(self) -> None:
        self.rows.append(self.read())

    def convert(self, raw: np.ndarray, link_pos: np.ndarray, link_quat: np.ndarray):
        """raw (T, A, 6 + nf), link poses (T, A, 3 / 4) -> filtered F (T, A, 3), T (T, A, 3), grip (T, A)."""
        F = np.zeros(raw.shape[:2] + (3,))
        Tq = np.zeros_like(F)
        G = np.zeros(raw.shape[:2])
        for i, a in enumerate(self.arms):
            f, t = SN.wrist_wrench(raw[:, i, :6], link_pos[:, i], link_quat[:, i], a["joint_pos"], a["joint_quat"],
                                   a["tcp"])
            F[:, i], Tq[:, i] = SN.causal_mean(f, self.n_filter), SN.causal_mean(t, self.n_filter)
            if a["fingers"]:
                G[:, i] = SN.causal_mean(SN.grip_force(raw[:, i, 6:6 + len(a["fingers"])]), self.n_filter)
        return F, Tq, G

    def latest(self, link_pose_fn) -> list[dict]:
        """Filtered readings now, per arm: {"wrist_force", "wrist_torque", "grip_force"}.
        ``link_pose_fn(body_ref) -> (pos, quat)`` gives the current pose of the gripper link (the
        filter window reuses it for the previous step: the hand moves < 1 mm in 10 ms)."""
        if not self.rows:
            return [{"wrist_force": [0.0] * 3, "wrist_torque": [0.0] * 3, "grip_force": 0.0} for _ in self.arms]
        raw = torch.stack(self.rows[-self.n_filter:]).numpy()
        out = []
        for i, a in enumerate(self.arms):
            p, q = link_pose_fn(a["body"])
            f, t = SN.wrist_wrench(raw[:, i, :6], np.tile(p, (len(raw), 1)), np.tile(q, (len(raw), 1)),
                                   a["joint_pos"], a["joint_quat"], a["tcp"])
            g = SN.grip_force(raw[:, i, 6:6 + len(a["fingers"])]) if a["fingers"] else np.zeros(len(raw))
            out.append({"wrist_force": f.mean(0).tolist(), "wrist_torque": t.mean(0).tolist(),
                        "grip_force": float(g.mean())})
        return out

    def meta(self) -> dict:
        return {"arms": [{"prefix": a["prefix"], "name": a["name"], "body": a["body"]} for a in self.arms],
                "filter_steps": self.n_filter}

    def checkpoint_state(self):
        return torch.stack(self.rows).cpu() if self.rows else None

    def restore_state(self, s) -> None:
        self.rows = [] if s is None else list(s.unbind(0))

    def to_arrays(self, robot_body_names: list[str], body_pos: np.ndarray, body_quat: np.ndarray) -> dict:
        if not self.rows or not self.arms:
            return {}
        raw = torch.stack(self.rows).numpy()
        idx = [robot_body_names.index(a["body"]) for a in self.arms]
        F, Tq, G = self.convert(raw, body_pos[:, idx], body_quat[:, idx])
        return {"robot.wrist_force": F, "robot.wrist_torque": Tq, "robot.grip_force": G}


def _quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate v by wxyz quaternions q (broadcasting over leading dims)."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


class Recorder:
    def __init__(self, built: BuiltScene, dt: float):
        from isaacsim.core.simulation_manager import SimulationManager

        self.b, self.dt = built, dt
        self.buf: dict[str, list[torch.Tensor]] = {}       # contact traces (per sensor)
        self.raw: list[torch.Tensor] = []                   # per step: (R + N, 13) pos, quat xyzw, com lin, com ang
        self.extras: dict = {}
        self.t = 0
        sc = built.scene
        self.arts, names = [], []
        for pre, key in built.robots.items():
            self.arts.append(sc[key].root_physx_view)
            names += [f"{pre}/{n}" for n in sc[key].body_names]
        self.robot_body_names = names
        com_robot = [a.get_coms()[0, :, :3].detach().cpu().numpy() for a in self.arts]
        # One rigid-body view over every object root and every cable segment, in a fixed row order.
        # Rows of the per-step tensor: robot links first (R rows), then the view's rows.
        R = len(names)
        paths, self.obj_row, self.chain_rows = [], {}, {}
        for name, key in built.objects.items():
            pp = list(sc[key].root_physx_view.prim_paths)
            assert len(pp) == 1, (name, pp)
            self.obj_row[name] = R + len(paths)
            paths += pp
        self.seg_len = {}
        for ch in built.ep.chains:
            key = built.chains[ch.name]
            pp = list(sc[key].root_physx_view.prim_paths)
            self.chain_rows[ch.name] = (R + len(paths), R + len(paths) + len(pp))
            paths += pp
            nodes = np.asarray(ch.nodes)
            self.seg_len[ch.name] = np.linalg.norm(np.diff(nodes, axis=0), axis=1).astype(np.float32)
            assert len(self.seg_len[ch.name]) == len(pp), (ch.name, len(pp))
        self.view = None
        com_obj = np.zeros((0, 3), np.float32)
        if paths:
            self.view = SimulationManager.get_physics_sim_view().create_rigid_body_view(paths)
            got = list(self.view.prim_paths)
            if got != paths:
                raise RuntimeError(f"rigid-body view order differs from the requested paths: {got[:4]} vs {paths[:4]}")
            com_obj = self.view.get_coms()[:, :3].detach().cpu().numpy()
        self.n_robot = sum(len(c) for c in com_robot)
        assert self.n_robot == R, (self.n_robot, R)
        self.com_pos_b = np.concatenate(com_robot + [com_obj]).astype(np.float32)        # (R + N, 3)
        self.sensors = list(built.sensors)
        self.sense = ArmSensors(built, dt)

    # ------------------------------------------------------------------ per physics step
    def _read(self) -> torch.Tensor:
        parts = [torch.cat([a.get_link_transforms()[0], a.get_link_velocities()[0]], dim=-1) for a in self.arts]
        if self.view is not None:
            parts.append(torch.cat([self.view.get_transforms(), self.view.get_velocities()], dim=-1))
        return torch.cat(parts).to(torch.float32)

    def step(self) -> None:
        self.raw.append(self._read())
        sc = self.b.scene
        for s in self.sensors:
            fm = sc.sensors[s].data.force_matrix_w
            self.buf.setdefault(f"contact.{s}", []).append(
                (fm[0, 0] if fm is not None else torch.zeros(0, 3)).detach().to(torch.float32).clone())
        self.sense.step()
        self.t += 1

    def set_extra(self, key: str, value) -> None:
        self.extras[key] = value

    def reset(self) -> None:
        self.raw.clear()
        self.buf.clear()
        self.sense.rows.clear()
        self.t = 0

    def checkpoint_state(self) -> dict:
        """Everything recorded so far (env.save_checkpoint)."""
        return {"raw": torch.stack(self.raw).cpu() if self.raw else None,
                "device": str(self.raw[0].device) if self.raw else "cpu",
                "buf": {k: (torch.stack(v).cpu(), str(v[0].device)) for k, v in self.buf.items() if v},
                "extras": copy.deepcopy(self.extras), "t": self.t, "sense": self.sense.checkpoint_state()}

    def restore_state(self, s: dict) -> None:
        """Cut the log back to a checkpoint: recording continues from there (env.load_checkpoint).
        Rows are never modified after they are appended, so views into the stacked tensor are fine."""
        raw = s["raw"]
        if raw is not None and tuple(raw.shape[1:]) != (len(self.com_pos_b), 13):
            raise RuntimeError(f"checkpoint log rows {tuple(raw.shape[1:])} do not match this scene "
                               f"({len(self.com_pos_b)}, 13)")
        self.raw = [] if raw is None else list(raw.to(s["device"]).unbind(0))
        self.buf = {k: list(v.to(d).unbind(0)) for k, (v, d) in s["buf"].items()}
        self.extras, self.t = copy.deepcopy(s["extras"]), int(s["t"])
        self.sense.restore_state(s.get("sense"))

    # ------------------------------------------------------------------ conversion
    @staticmethod
    def _convert(raw: np.ndarray, com_pos_b: np.ndarray):
        """raw (T, B, 13) [pos, quat xyzw, com lin vel, ang vel] -> pos, quat wxyz, link lin vel, ang vel."""
        pos = raw[..., 0:3]
        quat = np.concatenate([raw[..., 6:7], raw[..., 3:6]], axis=-1)
        ang = raw[..., 10:13]
        lin = raw[..., 7:10] + np.cross(ang, _quat_apply(quat, -com_pos_b))      # CoM -> link origin
        return pos, quat, lin, ang

    def _chain_nodes(self, name: str, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
        a, b = self.chain_rows[name]
        p, q = pos[..., a:b, :], quat[..., a:b, :]
        zax = _quat_apply(q, np.array([0.0, 0.0, 1.0], np.float32))
        half = (self.seg_len[name] / 2)[:, None] * zax
        return np.concatenate([p - half, (p + half)[..., -1:, :]], axis=-2)

    def chain_nodes(self, name: str) -> list:
        """Current cable nodes (for env.get_state)."""
        if not self.raw:
            return []
        pos, quat, _, _ = self._convert(self.raw[-1].cpu().numpy()[None], self.com_pos_b)
        return self._chain_nodes(name, pos, quat)[0].tolist()

    def to_log(self) -> EpisodeLog:
        arrays = {}
        if self.raw:
            raw = torch.stack(self.raw).cpu().numpy()                                   # (T, R + N, 13)
            pos, quat, lin, ang = self._convert(raw, self.com_pos_b)
            R = self.n_robot
            arrays["robot.body_pos"], arrays["robot.body_quat"] = pos[:, :R], quat[:, :R]
            arrays["robot.body_lin_vel"], arrays["robot.body_ang_vel"] = lin[:, :R], ang[:, :R]
            for name, i in self.obj_row.items():
                arrays[f"obj.{name}"] = np.concatenate([pos[:, i], quat[:, i], lin[:, i], ang[:, i]], axis=-1)
            for name in self.chain_rows:
                arrays[f"chain.{name}"] = self._chain_nodes(name, pos, quat)
            arrays.update(self.sense.to_arrays(self.robot_body_names, pos[:, :R], quat[:, :R]))
        arrays.update({k: torch.stack(v).cpu().numpy() for k, v in self.buf.items()})
        arrays = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in arrays.items()}
        arrays["t"] = np.arange(self.t) * self.dt
        for k, v in self.extras.items():
            arrays[f"extra.{k}"] = np.asarray(v)
        meta = {"dt": self.dt, "robot_body_names": self.robot_body_names, "sensors": self.b.sensors,
                "task_id": self.b.ep.task_id, "seed": self.b.ep.seed, "sensing": self.sense.meta()}
        return EpisodeLog(arrays, meta)


def make_recorder(built: BuiltScene, dt: float) -> Recorder:
    return Recorder(built, dt)
