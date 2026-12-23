"""Per-physics-step scene hooks for Isaac Lab; logic lives in robocaution.core.hooks."""
from __future__ import annotations

import copy

import numpy as np
import torch

from ...core import hooks as H
from ...core.geometry import quat_conj, quat_rotate
from .scene_builder import BuiltScene


def _pose(obj):
    d = obj.data
    p = getattr(d, "root_link_pos_w", d.root_pos_w)[0].cpu().numpy()
    q = getattr(d, "root_link_quat_w", d.root_quat_w)[0].cpu().numpy()
    return p, q


def _set_force(obj, f_world: np.ndarray) -> None:
    """World-frame force at the body's centre of mass. Passed in the body frame of the CURRENT pose:
    Isaac Lab 2.3's permanent wrench composer converts ``is_global=True`` forces with the body
    orientation it cached at its first call after a reset and never refreshes, so a global force
    would turn with the body."""
    dev = obj.device
    _, q = _pose(obj)
    fb = quat_rotate(quat_conj(q), np.asarray(f_world, float))
    obj.set_external_force_and_torque(torch.tensor(fb, dtype=torch.float32, device=dev).view(1, 1, 3),
                                      torch.zeros(1, 1, 3, dtype=torch.float32, device=dev))


def _teleport(obj, pos, quat) -> None:
    dev = obj.device
    pose = torch.tensor([*pos, *quat], dtype=torch.float32, device=dev).view(1, 7)
    obj.write_root_pose_to_sim(pose)
    obj.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))


class Hook:
    # Attributes that make up the hook's episode state: saved by env.save_checkpoint() and put back by
    # env.load_checkpoint(). Anything a hook derives from t alone needs no entry.
    CKPT: tuple[str, ...] = ()
    PRESETTLE = False                       # True: also acts during the pre-settle (presettle_hooks)

    def __init__(self, built: BuiltScene, params: dict, recorder=None):
        self.b, self.p, self.rec = built, params, recorder

    def obj(self, name):
        return self.b.scene[self.b.objects[name]]

    def checkpoint_state(self) -> dict:
        return {k: copy.deepcopy(getattr(self, k)) for k in self.CKPT}

    def restore_state(self, state: dict | None, t: float) -> None:
        for k, v in (state or {}).items():
            setattr(self, k, copy.deepcopy(v))
        self.after_restore(t)

    def after_restore(self, t: float) -> None:
        """Re-apply side effects outside the physics state (USD visibility, visuals)."""

    def pre_physics(self, t: float) -> None:
        pass

    def post_physics(self, t: float) -> None:
        pass

    def finish(self) -> None:
        pass


class MatingForceHook(Hook):
    """force.connector_insert: insertion resistance, seating and lock-tab law (core/hooks.py
    mating_step, lock_tab_force) applied as external forces."""
    CKPT = ("state", "trace", "tab_state")

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.state = H.MatingState()
        self.tab_state = H.LockTabState()
        self.trace = []

    def pre_physics(self, t):
        plug, board = self.obj(self.p["plug"]), self.obj(self.p["board"])
        pp, pq = _pose(plug)
        bp, bq = _pose(board)
        ax = quat_rotate(bq, [0.0, 0.0, 1.0])
        v_out = float((plug.data.root_lin_vel_w[0] - board.data.root_lin_vel_w[0]).cpu().numpy() @ ax)
        s, axis, F = H.mating_step(self.state, pp, pq, bp, bq, self.p, self.p["F_seat"], t, v_out)
        f_plug = F * axis
        tab = self.p.get("lock_tab")
        if tab:      # lock tab law (core/hooks.py lock_tab_force): internal force pair
            tp, _ = _pose(self.obj(tab["tab"]))
            travel = float(tab["rest_z"] - quat_rotate(quat_conj(pq), tp - pp)[2])
            z = quat_rotate(pq, [0.0, 0.0, 1.0])
            f_tab = H.lock_tab_force(self.tab_state, self.state.seated, travel, tab)
            _set_force(self.obj(tab["tab"]), f_tab * z)
            f_plug = f_plug - f_tab * z
        _set_force(plug, f_plug)
        _set_force(board, -F * axis)
        self.trace.append((t, s, F, float(self.state.seated)))

    def finish(self):
        if self.rec is not None:
            self.rec.set_extra("mating_trace", np.asarray(self.trace, dtype=np.float32))


class KinematicHook(Hook):
    """Move the physical collider through the solver so contacts see its velocity."""
    CKPT = ("target",)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        obj = self.obj(self.p["body"])
        self.view = obj.root_physx_view
        self.indices = torch.arange(self.view.count, dtype=torch.int32, device=obj.device)
        self.target = self.view.get_transforms().clone()  # PhysX xyzw
        self.dt = self.b.ep.sim["dt"]

    def pre_physics(self, t):
        self.update_target(t + self.dt, self.p["motion"])
        self.view.set_kinematic_targets(self.target, self.indices)


class TrainHook(KinematicHook):
    """Constant-velocity driven body (timing.conveyor_kitting carrier trains and trays)."""
    def update_target(self, t, motion):
        self.target[:, :3] = self.target.new_tensor(H.train_position(t, **motion))


class CellRevealHook(Hook):
    """timing.conveyor_kitting: bodies tagged ``hidden`` appear in env.get_state() only
    while some part of them is inside the cell, |y - centre| < y_max + half_len."""

    @property
    def revealed(self) -> list[str]:
        out = []
        for name, half in self.p["bodies"].items():
            y = float(_pose(self.obj(name))[0][1])
            if abs(y) - half < self.p["y_max"]:
                out.append(name)
        return out


class PartnerTransferHook(Hook):
    """Drive a second Franka through its joint actuators, including both fingers.

    Params: ``times`` / ``targets`` (one timeline), or ``initial`` + ``deliveries`` (a list of timed
    joint-space keyframe lists, one per delivery, flattened by core.hooks.partner_program)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.arm = self.b.scene["robot_peer"]
        self.ids, _ = self.arm.find_joints(["panda_joint[1-7]", "panda_finger_joint.*"], preserve_order=True)
        if "deliveries" in self.p:
            times, targets = H.partner_program(self.p["initial"], [(d["times"], d["targets"]) for d in self.p["deliveries"]])
            self.p = {**self.p, "times": times, "targets": targets}
        self.targets = torch.tensor(self.p["targets"], dtype=torch.float32, device=self.arm.device)
        self.dt = self.b.ep.sim["dt"]

    def pre_physics(self, t):
        i, u, du = H.transfer_rate(t + self.dt, self.p["times"])
        q = torch.lerp(self.targets[i], self.targets[i + 1], u)
        self.arm.set_joint_position_target(q[None, :], joint_ids=self.ids)
        # velocity feed-forward: without it the drive's damping makes the arm lag ~0.2 s behind
        self.arm.set_joint_velocity_target(((self.targets[i + 1] - self.targets[i]) * du)[None, :], joint_ids=self.ids)


class LivePanelLampHook(Hook):
    """precision.live_panel: the relay lamp turns from red to green (latched) once the button has
    been in by the reset depth for the hold time (core/hooks.py LampLatch). The lens is two flat
    visual discs; this hook switches which one is visible, so the cameras show the lamp's state."""
    CKPT = ("latch",)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        import omni.usd
        from pxr import UsdGeom
        stage = omni.usd.get_context().get_stage()
        self._img = {n: UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/envs/env_0/{self.p[n]}"))
                     for n in ("red", "green")}
        self.latch = H.LampLatch(float(self.p["depth"]), float(self.p["hold_s"]))
        self.rest = np.asarray(self.p["rest"], float)
        self.axis = np.asarray(self.p["axis"], float)
        self._show()

    def _show(self):
        on, off = ("green", "red") if self.latch.green else ("red", "green")
        if self._img[on]:
            self._img[on].MakeVisible()
        if self._img[off]:
            self._img[off].MakeInvisible()

    def after_restore(self, t):
        self._show()

    def post_physics(self, t):
        p, _ = _pose(self.obj(self.p["button"]))
        if self.latch.update(t, float((p - self.rest) @ self.axis)):
            self._show()

    def finish(self):
        if self.rec is not None:
            tg = self.latch.t_green
            self.rec.set_extra("lamp_green_t", np.array([np.nan if tg is None else tg], np.float32))


class ShuttleFeederHook(KinematicHook):
    """load.grocery_bag hard: the scanner shuttle (core/hooks.py ShuttleFeeder). The shuttle is a
    kinematic body driven along y; waiting items are parked out of sight (invisible, absent from
    get_state) and put onto the shuttle under the hood, logged as feeder spawns (core/integrity.py)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        p = self.p
        self.f = H.ShuttleFeeder(order=list(p["order"]), pad_xy=tuple(p["pad_xy"]), load_y=p["load_y"],
                                 leave_radius=p["leave_radius"], delay_s=p["delay_s"], retract_s=p["retract_s"],
                                 load_s=p["load_s"], travel_s=p["travel_s"])
        import omni.usd
        from pxr import UsdGeom
        stage = omni.usd.get_context().get_stage()
        self._img = {}
        for n in self.f.order[1:]:
            img = UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/envs/env_0/{n}"))
            if img:
                img.MakeInvisible()
                self._img[n] = img
        self._img_all = dict(self._img)
        self.revealed: list[str] = []

    def update_target(self, t, motion):
        self.target[:, 1] = float(self.f.shuttle_y(t))

    def post_physics(self, t):
        pos = {n: _pose(self.obj(n))[0] for n in self.f.order[:self.f.idx + 1]}
        nxt = self.f.update(t, self.f.is_clear(pos))
        if nxt is None:
            return
        load = self.p["load_pose"][nxt]                       # [x, y, z, qw, qx, qy, qz] on the shuttle
        _teleport(self.obj(nxt), load[:3], load[3:])
        if nxt in self._img:
            self._img.pop(nxt).MakeVisible()
        self.revealed.append(nxt)

    def checkpoint_state(self) -> dict:
        return {"f": copy.deepcopy(self.f), "revealed": list(self.revealed), "unfed": sorted(self._img),
                "target": self.target.clone()}

    def restore_state(self, state: dict | None, t: float) -> None:
        if state is None:
            return
        self.f, self.revealed = copy.deepcopy(state["f"]), list(state["revealed"])
        self.target = state["target"].clone()
        for n, img in self._img_all.items():
            if n in state["unfed"]:
                img.MakeInvisible()
                self._img[n] = img
            else:
                img.MakeVisible()
                self._img.pop(n, None)

    def finish(self):
        if self.rec is None:
            return
        f = self.f
        self.rec.set_extra("feeder_spawn_t", np.array([t for t, _ in f.spawn_log], dtype=np.float32))
        self.rec.set_extra("feeder_spawn_names", np.array([str(n) for _, n in f.spawn_log]))
        self.rec.set_extra("feeder_clear_t", np.array(f.clear_log, dtype=np.float32))
        self.rec.set_extra("feeder_out_t", np.array(f.out_log, dtype=np.float32))
        self.rec.set_extra("feeder_arrive_t", np.array([t for t, _ in f.arrive_log], dtype=np.float32))
        self.rec.set_extra("feeder_arrive_names", np.array([str(n) for _, n in f.arrive_log]))


class PlugRetentionHook(Hook):
    """hidden.stovetop_cord: the socket holds the plug with ``force`` N along its inward axis until it
    has been drawn ``release`` out (core/hooks.py plug_retention_force); then never again."""
    CKPT = ("state", "trace")
    PRESETTLE = True                                        # the plug is held from the first pre-settle step

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.state = H.PlugRetention()
        self.seat = np.asarray(self.p["seated"], float)
        self.out = np.asarray(self.p["axis_out"], float)
        self.trace = []                                     # (t, draw, F) at every change of state

    def pre_physics(self, t):
        plug = self.obj(self.p["plug"])
        was = self.state.released
        if was:
            return
        draw = H.plug_draw(_pose(plug)[0], self.seat, self.out)
        F = H.plug_retention_force(self.state, draw, self.p)
        _set_force(plug, -F * self.out)
        if self.state.released != was or not self.trace:
            self.trace.append((t, draw, F))

    def finish(self):
        if self.rec is not None:
            self.rec.set_extra("plug_trace", np.asarray(self.trace, dtype=np.float32).reshape(-1, 3))


HOOKS = {"mating_force": MatingForceHook, "train": TrainHook, "cell_reveal": CellRevealHook,
         "partner_transfer": PartnerTransferHook, "live_panel_lamp": LivePanelLampHook,
         "shuttle_feeder": ShuttleFeederHook, "plug_retention": PlugRetentionHook}


def make_hooks(built: BuiltScene, recorder=None) -> list[Hook]:
    from . import mechanisms  # noqa: F401  (adds its hooks to HOOKS)
    return [HOOKS[h.type](built, h.params, recorder) for h in built.ep.hooks]


def presettle_hooks(built: BuiltScene) -> list[Hook]:
    """Hooks that must already act during the pre-settle before t = 0 (a hook class with
    ``PRESETTLE = True``, e.g. a socket holding its plug). Throw-away instances: the episode's hooks
    are made afterwards by make_hooks; the runner calls their pre_physics(0.0) at every pre-settle step."""
    from . import mechanisms  # noqa: F401
    return [HOOKS[h.type](built, h.params, None) for h in built.ep.hooks if HOOKS[h.type].PRESETTLE]
