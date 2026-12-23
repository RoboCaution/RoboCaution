"""Scene hooks for everyday mechanisms: doors joined by a belt, hinges with dry friction, drawers that stick in their
runners, magnets, fans and switches. The force laws are plain functions in core/mechanisms.py; the classes here read the bodies' poses and apply the forces
before every physics step.

Several of these hooks may act on one body: each one's share is kept in ``BuiltScene.wrenches`` and the sum applied."""
from __future__ import annotations

import numpy as np
import torch

from ...core import mechanisms as M
from ...core.geometry import quat_conj, quat_rotate
from .hooks import HOOKS, Hook, _pose


def _vel(obj):
    d = obj.data
    return d.root_com_lin_vel_w[0].cpu().numpy(), d.root_com_ang_vel_w[0].cpu().numpy()


def _set_wrench(obj, f_world, t_world) -> None:
    """World-frame force at the centre of mass and torque (passed in the body frame, see hooks._set_force)."""
    dev = obj.device
    _, q = _pose(obj)
    qi = quat_conj(q)
    f, t = quat_rotate(qi, np.asarray(f_world, float)), quat_rotate(qi, np.asarray(t_world, float))
    obj.set_external_force_and_torque(torch.tensor(f, dtype=torch.float32, device=dev).view(1, 1, 3),
                                      torch.tensor(t, dtype=torch.float32, device=dev).view(1, 1, 3))


class Mechanism(Hook):
    """A hook that applies forces to bodies; ``act`` replaces its own share and leaves the other hooks' alone."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.b.wrenches = {}                                # new hooks: drop what earlier ones (the pre-settle's) left

    def act(self, name: str, f_world, t_world=(0.0, 0.0, 0.0)) -> None:
        w = self.b.wrenches.setdefault(name, {})
        w[id(self)] = (np.asarray(f_world, float), np.asarray(t_world, float))
        _set_wrench(self.obj(name), sum(f for f, _ in w.values()), sum(q for _, q in w.values()))


class BeltHook(Mechanism):
    """Two sliders joined by a belt (core/mechanisms.py belt_force): slider ``a`` moves by s along ``axis``,
    slider ``b`` by ``ratio`` * s. Params: a, b, axis, ratio, stiffness, damping, friction (each), slack,
    stick_damping, play."""
    CKPT = ("anchor",)
    PRESETTLE = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.p = {"slack": 0.0005, "stick_damping": 60.0, **self.p}
        self.ax = np.asarray(self.p["axis"], float)
        self.p0 = {n: np.asarray(self.b.ep.body(self.p[n]).pos, float) for n in "ab"}
        self.anchor = {"a": None, "b": None}

    def pre_physics(self, t):
        s, v = {}, {}
        for n in "ab":
            o = self.obj(self.p[n])
            s[n] = float((_pose(o)[0] - self.p0[n]) @ self.ax)
            v[n] = float(_vel(o)[0] @ self.ax)
        pull = M.belt_force(s["a"], v["a"], s["b"], v["b"], self.p)
        F = {"a": -float(self.p.get("ratio", -1.0)) * pull, "b": pull}
        for n in "ab":
            f, self.anchor[n] = M.dry_friction(self.anchor[n], s[n], v[n], self.p)
            self.act(self.p[n], (F[n] + f) * self.ax)


class HingeHook(Mechanism):
    """A door on a hinge: dry friction and a closing torque (core/mechanisms.py hinge_torque). Params: body, axis (world;
    the door opens with a positive angle), shut (the body's orientation when shut, default the identity), friction,
    slack, stick_damping, closer."""
    CKPT = ("anchor",)
    PRESETTLE = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.p = {"slack": 0.003, "stick_damping": 2.5, **self.p}
        self.ax = np.asarray(self.p["axis"], float)
        self.q0 = np.asarray(self.p.get("shut", (1.0, 0.0, 0.0, 0.0)), float)
        self.anchor = None

    def pre_physics(self, t):
        o = self.obj(self.p["body"])
        ang = M.hinge_angle(_pose(o)[1], self.q0, self.ax)
        f, self.anchor = M.dry_friction(self.anchor, ang, float(_vel(o)[1] @ self.ax), self.p)
        self.act(self.p["body"], np.zeros(3), (M.hinge_torque(ang, self.p) + f) * self.ax)


class AttractHook(Mechanism):
    """A magnet that pulls pieces of steel from a distance (core/mechanisms.py magnet_pull). Params: magnet = {body, point (its
    frame), radius}, steel = [{body, z (lower and upper end of its axis, its frame), radius}, ...], force, fade, reach."""
    CKPT = ()
    PRESETTLE = False

    def pre_physics(self, t):
        m = self.p["magnet"]
        o = self.obj(m["body"])
        pos, q = _pose(o)
        x, com = pos + quat_rotate(q, np.asarray(m["point"], float)), o.data.root_com_pos_w[0].cpu().numpy()
        F, T = np.zeros(3), np.zeros(3)
        for s in self.p["steel"]:
            b = self.obj(s["body"])
            pb, qb = _pose(b)
            a, e = (pb + quat_rotate(qb, np.array([0.0, 0.0, z])) for z in s["z"])
            y = a + (e - a) * min(1.0, max(0.0, float((x - a) @ (e - a)) / float((e - a) @ (e - a))))
            d = x - y
            L = float(np.linalg.norm(d))
            f = M.magnet_pull(L - float(m["radius"]) - float(s["radius"]), self.p) * d / max(L, 1e-6)
            self.act(s["body"], f, np.cross(y - b.data.root_com_pos_w[0].cpu().numpy(), f))
            F, T = F - f, T + np.cross(x - com, -f)
        self.act(m["body"], F, T)


class RollHook(Mechanism):
    """Rolling resistance of a round body that stands or leans on its edge: dry friction against its turning about its own axis,
    which PhysX leaves free. Params: body, axis (body frame), friction (N m), slack (rad), stick_damping (N m s)."""
    CKPT = ("anchor", "angle", "t")
    PRESETTLE = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.anchor, self.angle, self.t = None, 0.0, None

    def pre_physics(self, t):
        o = self.obj(self.p["body"])
        ax = quat_rotate(_pose(o)[1], np.asarray(self.p["axis"], float))
        w = float(_vel(o)[1] @ ax)
        self.angle += w * (t - self.t if self.t is not None and t > self.t else 0.0)
        self.t = t
        f, self.anchor = M.dry_friction(self.anchor, self.angle, w, self.p)
        self.act(self.p["body"], np.zeros(3), f * ax)


class WindHook(Mechanism):
    """A fan's draught on a light thing. Params: fan (centre of the blades), dir (unit vector the air moves along), radius (of the
    stream), rotor {body, axis (world), omega (rad/s), gain (N m s)} (optional: the blades it keeps turning), body, points
    (samples on it, its frame), force (N, with all of them in the stream), shields [{body, center, half}, ...] (boxes, body frames): a point behind one of them feels nothing;
    blades {body, axis, omega} (optional: ``force`` belongs to that speed and goes with its square)."""
    CKPT = ()
    PRESETTLE = True

    def pre_physics(self, t):
        r = self.p.get("rotor")
        if r:
            ax = np.asarray(r["axis"], float)
            self.act(r["body"], np.zeros(3), r["gain"] * (r["omega"] - float(_vel(self.obj(r["body"]))[1] @ ax)) * ax)
        o, d, fan = self.obj(self.p["body"]), np.asarray(self.p["dir"], float), np.asarray(self.p["fan"], float)
        pos, q = _pose(o)
        com = o.data.root_com_pos_w[0].cpu().numpy()
        boxes = []
        for s in self.p["shields"]:
            ps, qs = _pose(self.obj(s["body"]))
            boxes.append((ps + quat_rotate(qs, np.asarray(s["center"], float)), qs, np.asarray(s["half"], float)))
        F, T = np.zeros(3), np.zeros(3)
        f = float(self.p["force"]) / len(self.p["points"]) * d
        k = self.p.get("blades")
        if k:
            f = f * min(1.0, max(0.0, float(_vel(self.obj(k["body"]))[1] @ np.asarray(k["axis"], float)) / k["omega"])) ** 2
        for c in self.p["points"]:
            x = pos + quat_rotate(q, np.asarray(c, float))
            along = float((x - fan) @ d)
            if along < 0.0 or np.linalg.norm(x - fan - along * d) > float(self.p["radius"]):
                continue
            if any(M.box_blocks(x, x - along * d, *b) for b in boxes):
                continue
            F, T = F + f, T + np.cross(x - com, f)
        self.act(self.p["body"], F, T)


class SwitchHook(Mechanism):
    """A push button that latches, and what it switches on. Params: button, rest (its place when up), axis (it comes up along it), depth
    (m, pushed in this far it latches), spring (N, up, until then), hold (N, down, afterwards), rotor {body, axis, omega (rad/s), gain
    (N m s)} (a motor that then turns), on, off (visual bodies: a light that shows the one or the other)."""
    CKPT = ("latched",)
    PRESETTLE = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        import omni.usd
        from pxr import UsdGeom
        stage = omni.usd.get_context().get_stage()
        self._img = {n: UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/envs/env_0/{self.p[n]}")) for n in ("on", "off")}
        self.ax, self.rest = np.asarray(self.p["axis"], float), np.asarray(self.p["rest"], float)
        self.latched = False
        self._show()

    def _show(self):
        for n, seen in (("on", self.latched), ("off", not self.latched)):
            if self._img[n]:
                self._img[n].MakeVisible() if seen else self._img[n].MakeInvisible()

    def after_restore(self, t):
        self._show()

    def pre_physics(self, t):
        if not self.latched and float((self.rest - _pose(self.obj(self.p["button"]))[0]) @ self.ax) >= self.p["depth"]:
            self.latched = True
            self._show()
        self.act(self.p["button"], (-self.p["hold"] if self.latched else self.p["spring"]) * self.ax)
        r = self.p["rotor"]
        ax = np.asarray(r["axis"], float)
        w = float(_vel(self.obj(r["body"]))[1] @ ax)
        self.act(r["body"], np.zeros(3), r["gain"] * ((r["omega"] if self.latched else 0.0) - w) * ax)


class RunnerHook(Mechanism):
    """A drawer in its runners: dry friction between the drawer ``body`` and the piece ``rail`` it runs in, equal and
    opposite on the two. Params: body, rail, axis_local (closing direction, rail frame), shut (the drawer's origin when
    shut, rail frame), friction (N once it sticks), easy (N before), sticks_from (m, the opening at which it starts to
    stick, over 4 mm), slack, stick_damping."""
    CKPT = ("anchor",)
    PRESETTLE = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.p = {"slack": 0.0005, "stick_damping": 60.0, **self.p}
        self.ax, self.shut = np.asarray(self.p["axis_local"], float), np.asarray(self.p["shut"], float)
        self.anchor = None

    def pre_physics(self, t):
        o, r = self.obj(self.p["body"]), self.obj(self.p["rail"])
        (pr, qr), (vr, wr), (vo, _) = _pose(r), _vel(r), _vel(o)
        po, ax = _pose(o)[0], quat_rotate(qr, self.ax)
        com_o, com_r = o.data.root_com_pos_w[0].cpu().numpy(), r.data.root_com_pos_w[0].cpu().numpy()
        x = float((po - pr - quat_rotate(qr, self.shut)) @ ax)                    # 0 = shut, negative = open
        v = float((vo - vr - np.cross(wr, com_o - com_r)) @ ax)
        s = min(1.0, max(0.0, (self.p["sticks_from"] + x) / 0.004 + 1.0))
        f, self.anchor = M.dry_friction(self.anchor, x, v, {**self.p, "friction": self.p["easy"] + s * (self.p["friction"] - self.p["easy"])})
        self.act(self.p["body"], f * ax)
        self.act(self.p["rail"], -f * ax, np.cross(com_o - com_r, -f * ax))


HOOKS.update({"belt": BeltHook, "hinge": HingeHook, "attract": AttractHook, "roll": RollHook, "wind": WindHook,
              "switch": SwitchHook, "runner": RunnerHook})
