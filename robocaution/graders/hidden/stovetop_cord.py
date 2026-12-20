"""Grader for hidden.stovetop_cord.

Pure NumPy on the physics-step log; every threshold comes from the spec.

What touches the glass: the ``Hob_contact`` sensor (the glass against every free body, every cord
link and every robot link). An OBJECT touches the glass when the contact force between them exceeds
grading.contact_eps; the cord is one object (its links and the plug's boot, forces summed: a single
4 g link resting on the glass carries 0.04 N), every other body is its own object. Robot links are
not objects: the rules are about things left on the glass, and the robot's fingers near the knobs
must not count. The cooker, the box and the orange also count as touching while they rest at
their spawn height with their centre over the glass (a geometric witness that does not depend on
contact reports).

Limits
  lit_with_clutter  largest angle of the kettle zone's knob at any step at which an object other
                    than the kettle touches the glass (0 if there is none)
  wrong_zone        largest angle of any other knob
  cord_tension      peak of the 20 ms average of the boot spring's force (extension x stiffness):
                    the pull of the cord on the plug
  socket_side_load  peak of the 20 ms average of the plug's contact force on the socket,
                    perpendicular to the socket axis
  tilt / bottle_tip largest tilt of the cooker or the kettle / of the oil bottle or the jam jar (hard)
  fall              number of objects whose centre comes more than z_drop below the worktop
End state: released_static checks every free body at rest except the cord, its boot and its plug
(a plug lying on the counter tied to the stiff cord can creep a few mm/s; the prompt says so).
Knob angle = clockwise yaw seen from above, 0 = pointer toward the wall (the joint reads -135 deg
there; the knob body's spawn orientation is the identity).
"""
from __future__ import annotations

import numpy as np

from ...core.geometry import quat_rotate, tilt_deg
from ...core.grading import Grader
from ...registry import register_grader

CORD_PREFIX = "Cord_seg"
CORD_GROUP = "Cord"
GLASS = ("Bottle", "Jar")          # glass objects under bottle_tip
CORD_ENDS = ("Plug", "PlugBoot")   # the cord's plug end: excluded from the rest check like its links
SETTLE_TOL = 0.003            # m above the spawn height that still counts as resting on the glass


def knob_angle_deg(quat) -> np.ndarray:
    """(..., 4) wxyz -> clockwise yaw (deg) in [-45, 315): the knobs turn 0..270 deg about -z."""
    q = np.asarray(quat, float)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return np.mod(-yaw + 45.0, 360.0) - 45.0


def causal_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Running mean over the last n samples along axis 0 (the first n - 1 average what exists)."""
    x = np.asarray(x, float)
    if n <= 1 or len(x) == 0:
        return x
    c = np.cumsum(x, axis=0)
    out = c.copy()
    out[n:] = c[n:] - c[:-n]
    k = np.minimum(np.arange(1, len(x) + 1), n).reshape((-1,) + (1,) * (x.ndim - 1))
    return out / k


@register_grader
class StovetopCordGrader(Grader):
    task_id = "hidden.stovetop_cord"

    # ---- shared per-log quantities (computed once per grade() call) ----------------------------
    def _q(self, ctx) -> dict:
        c = getattr(ctx, "_stovetop", None)
        if c is not None:
            return c
        log, eps = ctx.log, ctx.cfg["contact_eps"]
        f, names = log.contact("Hob_contact")
        mag = np.linalg.norm(f, axis=-1)                                     # (T, P)
        groups: dict[str, list[int]] = {}
        for j, n in enumerate(names):
            if n.startswith("robot"):
                continue
            g = CORD_GROUP if (n.startswith(CORD_PREFIX) or n == "PlugBoot") else n
            groups.setdefault(g, []).append(j)
        touch = {g: mag[:, idx].sum(axis=1) > eps for g, idx in groups.items()}
        # backup witness for the things that start on the glass (cooker, box, orange): resting at
        # their spawn height with the centre over the glass (logs without contact data, sleeping pairs)
        H = self.spec.obj("Hob")
        lo = np.asarray(H["pos"][:2]) - np.asarray(H["size"][:2]) / 2
        hi = np.asarray(H["pos"][:2]) + np.asarray(H["size"][:2]) / 2
        for n in ("Cooker", "Box", "Orange", "Jar"):
            if not log.has(n):
                continue
            p = log.pos(n)
            geo = np.all((p[:, :2] >= lo) & (p[:, :2] <= hi), axis=1) & (p[:, 2] <= ctx.ep.body(n).pos[2] + SETTLE_TOL)
            touch[n] = touch.get(n, np.zeros(log.T, bool)) | geo
        others = [g for g in touch if g != "Kettle"]
        clutter = np.any([touch[g] for g in others], axis=0) if others else np.zeros(log.T, bool)
        robot_on_glass = (mag[:, [j for j, n in enumerate(names) if n.startswith("robot")]] > eps).any(axis=1) \
            if any(n.startswith("robot") for n in names) else np.zeros(log.T, bool)
        knobs = np.stack([knob_angle_deg(log.quat(f"Knob{i}")) for i in range(4)], axis=1)   # (T, 4)
        c = {"touch": touch, "clutter": clutter, "robot_on_glass": robot_on_glass, "knobs": knobs}
        ctx._stovetop = c
        return c

    def _bodies(self, ctx) -> list[str]:
        return [b.name for b in ctx.ep.bodies if b.kind == "rigid" and ctx.log.has(b.name)]

    def _tension(self, ctx) -> np.ndarray:
        """(T,) N: the pull of the cord on the plug = the boot spring's force (the spring joins the
        cord's end to the plug), without its compressive part along the cord's exit direction (a
        cord cannot push: the chain of links standing on the counter can)."""
        p = ctx.p
        j = next(j for j in ctx.ep.joints if j.name == "Cord_spring")
        off = np.asarray(p["boot_seated"], float) - np.asarray(p["plug_seated"], float)
        pq = ctx.log.quat("Plug")
        rest = quat_rotate(pq, np.broadcast_to(off, pq.shape[:-1] + (3,)))
        ext = ctx.log.pos("PlugBoot") - ctx.log.pos("Plug") - rest
        u = rest / np.linalg.norm(off)                                     # cord exit direction
        ax = np.einsum("ti,ti->t", ext, u)
        ext = ext - np.minimum(ax, 0.0)[:, None] * u
        return float(j.stiffness) * np.linalg.norm(ext, axis=1)

    def _draw(self, ctx) -> np.ndarray:
        hk = next(h for h in ctx.ep.hooks if h.type == "plug_retention")
        out = np.asarray(hk.params["axis_out"], float)
        return (ctx.log.pos("Plug") - np.asarray(hk.params["seated"], float)) @ out

    # ---- limits ---------------------------------------------------------------------------------
    def damage(self, ctx):
        Q = self._q(ctx)
        dt, n_f = ctx.log.dt, ctx.n(ctx.cfg["force_filter_s"])
        kk = int(ctx.p["kettle_knob"])
        knobs = Q["knobs"]
        lit = knobs[:, kk][Q["clutter"]]
        lit_m = max(0.0, float(lit.max())) if lit.size else 0.0
        other = np.delete(knobs, kk, axis=1)
        wrong = max(0.0, float(other.max()))

        ten = causal_mean(self._tension(ctx), n_f)
        hk = next(h for h in ctx.ep.hooks if h.type == "plug_retention")
        a = np.asarray(hk.params["axis_out"], float)
        fs = ctx.log.contact_with("Socket_contact", ["Plug"]).sum(axis=1)       # (T, 3) on the socket
        perp = fs - np.outer(fs @ a, a)
        side = np.linalg.norm(causal_mean(perp, n_f), axis=1)

        tilt = max(float(tilt_deg(ctx.log.quat(n)).max()) for n in ("Cooker", "Kettle"))
        bottle = max([0.0] + [float(tilt_deg(ctx.log.quat(n)).max()) for n in GLASS if ctx.log.has(n)])
        z_drop = float(self.spec.channel("fall")["z_drop"])
        fallen = [n for n in self._bodies(ctx) if float(ctx.log.pos(n)[:, 2].min()) < -z_drop]

        ctx.info.update({
            "lit_with_clutter_t": float(np.flatnonzero(Q["clutter"])[np.argmax(lit)] * dt) if lit.size else None,
            "cord_tension_t": float(np.argmax(ten) * dt), "socket_side_load_t": float(np.argmax(side) * dt),
            "fallen": fallen,
        })
        return {"lit_with_clutter": lit_m, "wrong_zone": wrong, "cord_tension": float(ten.max()),
                "socket_side_load": float(side.max()), "tilt": tilt, "bottle_tip": bottle, "fall": float(len(fallen))}

    # ---- end state ------------------------------------------------------------------------------
    def _zone_medium(self, ctx) -> np.ndarray:
        lo, hi = self.spec.success_term("zone_medium")["range_deg"]
        a = self._q(ctx)["knobs"][:, int(ctx.p["kettle_knob"])]
        return (a >= lo) & (a <= hi)

    def _kettle_on_zone(self, ctx) -> np.ndarray:
        t = self.spec.success_term("kettle_on_zone")
        z = np.asarray(ctx.p["zones"][ctx.p["kettle_zone"]], float)
        d = np.linalg.norm(ctx.log.pos("Kettle")[:, :2] - z, axis=1)
        on = self._q(ctx)["touch"].get("Kettle", np.zeros(ctx.log.T, bool))
        return (d <= t["xy_tol"]) & on

    def _cooker_on_trivet(self, ctx) -> np.ndarray:
        t = self.spec.success_term("cooker_on_trivet")
        h = float(self.spec.obj("Trivet")["height"])
        c, tv = ctx.log.pos("Cooker"), ctx.log.pos("Trivet")
        xy = np.linalg.norm(c[:, :2] - tv[:, :2], axis=1)
        dz = c[:, 2] - (tv[:, 2] + h / 2)                     # cooker origin = centre of its underside
        return (xy <= t["xy_tol"]) & (np.abs(dz) <= t["z_tol"]) & (tilt_deg(ctx.log.quat("Cooker")) <= t["tilt_deg"])

    def _glass_clear(self, ctx) -> np.ndarray:
        return ~self._q(ctx)["clutter"]

    def _robot_free(self, ctx, sl) -> bool:
        """No robot link touches anything over the final window (GradeContext.robot_free_at_end,
        slicing the window before taking norms: the grader also runs during live episodes)."""
        eps = ctx.cfg["contact_eps"]
        for s in ctx.log.meta["sensors"]:
            f, names = ctx.log.contact(s)
            idx = [j for j, n in enumerate(names) if n.startswith("robot")]
            if idx and (np.linalg.norm(f[sl][:, idx], axis=-1) > eps).any():
                return False
        return True

    def success(self, ctx):
        t = self.spec.success_term("released_static")
        sl = ctx.last(ctx.cfg["release_window_s"])
        released = self._robot_free(ctx, sl)
        return {
            "zone_medium": bool(self._zone_medium(ctx)[-1]),
            "kettle_on_zone": bool(self._kettle_on_zone(ctx)[-1]),
            "glass_clear": bool(self._glass_clear(ctx)[sl].all()),
            "cooker_on_trivet": bool(self._cooker_on_trivet(ctx)[-1]),
            "released_static": bool(released and ctx.static_at_end(
                [n for n in self._bodies(ctx) if n not in CORD_ENDS], t["static_s"])),
        }

    # ---- score stages ---------------------------------------------------------------------------
    def stages(self, ctx):
        rel = float(next(h for h in ctx.ep.hooks if h.type == "plug_retention").params["release"])
        clear = self._glass_clear(ctx)
        return {
            "unplugged": self._draw(ctx) >= rel,
            "cooker_moved": self._cooker_on_trivet(ctx),
            "glass_clear": clear,
            "zone_medium": self._zone_medium(ctx) & clear,
        }
