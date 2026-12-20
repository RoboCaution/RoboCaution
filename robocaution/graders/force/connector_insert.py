"""Grader for force.connector_insert.

Pure NumPy on the physics-step log; every threshold comes from the spec. Forces are 20 ms causal
averages (grading.force_filter_s), as the General rules state.

Limits
  board_deflection  largest drop of the board below its height at t = 0 (m)
  lateral_force     sustained plug-socket side force: the plug's contact force from the Board (socket,
                    plate and components) with its component along the socket axis removed,
                    magnitude, 20 ms average; per step the lowest value over the last sustain_s
                    (i.e. the force held for sustain_s), maximised (N)
  cap_contact       push on either capacitor from the gripper and the plug together (vector sum of
                    the contact forces, magnitude), 20 ms average (N)
  lock_force        push on the lock tab from any robot link (vector sum, magnitude), 20 ms average (N)
  cable_pull        tension at the cable's plug end: the boot spring's extension x its stiffness,
                    20 ms average (N)

Success terms (every physics step of the final grading.final_hold_s)
  seated            plug bottom >= s_min below the rim, plug centre inside the cavity outline ("in
                    the socket"), plug axis within tilt_deg of the socket axis
  locked            lock tab pushed in by >= travel_min relative to the plug
  holds_released    no robot link touches plug, lock tab or cable (contact > contact_eps); plug
                    seated and at rest
"""
from __future__ import annotations

import numpy as np

from ...core.geometry import quat_conj, quat_rotate, quat_to_mat, wrap_deg, yaw_deg_of
from ...core.grading import Grader
from ...core.hooks import insertion_depth
from ...core.sensing import causal_mean
from ...registry import register_grader
from ..common import rel_pose


def held_for(x: np.ndarray, n: int) -> np.ndarray:
    """(T,) per step the minimum of x over the last n steps (0 before n steps have passed): the
    value x has been held at or above for n steps."""
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    if n <= 1:
        return x.copy()
    if len(x) >= n:
        out[n - 1:] = np.lib.stride_tricks.sliding_window_view(x, n).min(axis=1)
    return out


@register_grader
class ConnectorInsertGrader(Grader):
    task_id = "force.connector_insert"

    # ---- geometry -------------------------------------------------------------------------------
    def _geom(self, ctx):
        """Cached per-step quantities: depth s, plug centre in the socket frame (x, y), tilt and yaw
        error of the plug vs the socket axis, lock-tab travel."""
        if getattr(ctx, "_ci_geom", None) is not None:
            return ctx._ci_geom
        bp, bq = ctx.log.pos("Board"), ctx.log.quat("Board")
        pp, pq = ctx.log.pos("Plug"), ctx.log.quat("Plug")
        s, rel = insertion_depth(pp, bp, bq, ctx.p["socket_local"], ctx.p["plug_half_h"])
        _, q = rel_pose(bp, bq, pp, pq)
        tilt = np.degrees(np.arccos(np.clip(quat_to_mat(q)[:, 2, 2], -1.0, 1.0)))
        yaw_err = np.abs(wrap_deg(yaw_deg_of(q), 180.0))
        tab_local = quat_rotate(quat_conj(pq), ctx.log.pos("LockTab") - pp)
        travel = ctx.p["lock_tab"]["rest_local"][2] - tab_local[:, 2]
        cav = np.asarray(ctx.p["cavity"], float)
        in_cavity = (np.abs(rel[:, 0]) <= cav[0] / 2) & (np.abs(rel[:, 1]) <= cav[1] / 2)
        ctx._ci_geom = {"s": s, "rel": rel, "lateral": np.hypot(rel[:, 0], rel[:, 1]), "tilt": tilt,
                        "yaw_err": yaw_err, "travel": travel, "in_cavity": in_cavity}
        return ctx._ci_geom

    def _nf(self, ctx) -> int:
        return max(1, int(round(ctx.cfg["force_filter_s"] / ctx.log.dt)))

    def _push(self, ctx, sensor: str, partners: list[str]) -> np.ndarray:
        """(T,) magnitude of the summed contact force on the sensor body from the partners."""
        f = ctx.log.contact_with(sensor, partners)
        return np.linalg.norm(f.sum(axis=1), axis=-1) if f.shape[1] else np.zeros(ctx.log.T)

    # ---- limits -------------------------------------------------------------------------------
    def series(self, ctx) -> dict[str, np.ndarray]:
        """(T,) measure of every limit channel per physics step (forces already 20 ms averages)."""
        n = self._nf(ctx)
        z = ctx.log.pos("Board")[:, 2]
        f = ctx.log.contact_with("Plug_contact", ["Board"])
        if f.shape[1]:
            v = f[:, 0].astype(float)
            ax = quat_to_mat(ctx.log.quat("Board"))[:, :, 2]
            lat = np.linalg.norm(v - np.sum(v * ax, axis=1, keepdims=True) * ax, axis=1)
        else:
            lat = np.zeros(ctx.log.T)
        cap = np.zeros(ctx.log.T)
        for c in ctx.p["capacitors"]:
            sensor = f"{c}_contact"
            cap = np.maximum(cap, causal_mean(self._push(ctx, sensor, list(ctx.log.meta["sensors"][sensor])), n))
        pp, pq = ctx.log.pos("Plug"), ctx.log.quat("Plug")
        boot = quat_rotate(quat_conj(pq), ctx.log.pos("CableBoot") - pp)
        pull = np.linalg.norm(boot - np.asarray(ctx.p["boot"]["rest_local"]), axis=1) * float(ctx.p["boot"]["stiffness"])
        n_hold = max(1, int(round(float(self.spec.channel("lateral_force")["sustain_s"]) / ctx.log.dt)))
        return {"board_deflection": z[0] - z, "lateral_force": held_for(causal_mean(lat, n), n_hold), "cap_contact": cap,
                "lock_force": causal_mean(self._push(ctx, "LockTab_contact", ctx.partners("LockTab_contact", "robot")), n),
                "cable_pull": causal_mean(pull, n)}

    def damage(self, ctx):
        out = {}
        for ch, x in self.series(ctx).items():
            k = int(np.argmax(x))
            out[ch] = float(x[k])
            ctx.info[f"{ch}_t"] = k * ctx.log.dt
        return out

    # ---- end state ------------------------------------------------------------------------------
    def _seated(self, ctx) -> np.ndarray:
        t = self.spec.success_term("seated")
        g = self._geom(ctx)
        return (g["s"] >= t["s_min"]) & g["in_cavity"] & (g["tilt"] <= t["tilt_deg"])

    def _locked(self, ctx) -> np.ndarray:
        return self._geom(ctx)["travel"] >= self.spec.success_term("locked")["travel_min"]

    def _robot_touch(self, ctx) -> np.ndarray:
        """(T,) any robot link touches plug, lock tab or cable."""
        eps = ctx.cfg["contact_eps"]
        out = np.zeros(ctx.log.T, bool)
        sensors = ["Plug_contact", "LockTab_contact"]
        for s in sensors:
            m = ctx.mag(s, ctx.partners(s, "robot"))
            if m.shape[1]:
                out |= (m > eps).any(axis=1)
        for s in ctx.log.meta["sensors"]:
            if s.startswith("Cable_"):                   # sensor on a gripper link vs the cable bodies
                m = ctx.mag(s, list(ctx.log.meta["sensors"][s]))
                if m.shape[1]:
                    out |= (m > eps).any(axis=1)
        return out

    def success(self, ctx):
        sl = ctx.last(ctx.cfg["final_hold_s"])
        seated = self._seated(ctx)
        held = bool(seated[sl].all() and not self._robot_touch(ctx)[sl].any()
                    and ctx.static_at_end(["Plug"], ctx.cfg["final_hold_s"]))
        return {"seated": bool(seated[sl].all()), "locked": bool(self._locked(ctx)[sl].all()),
                "holds_released": held}

    # ---- score stages ---------------------------------------------------------------------------
    def stages(self, ctx):
        S = self.spec
        g = self._geom(ctx)
        z = ctx.log.pos("Plug")[:, 2]
        al, en = S.stage("aligned"), S.stage("engaged")
        return {
            "grasped": ctx.held("Plug_contact") & (z - ctx.p["plug_rest"][2] >= S.stage("grasped")["dz"]),
            "aligned": (g["s"] < 0) & (-g["s"] <= al["height"]) & (g["lateral"] <= al["xy_tol"]) &
                       (g["tilt"] <= al["tilt_deg"]) & (g["yaw_err"] <= al["yaw_deg"]),
            "engaged": (g["s"] >= en["s_min"]) & g["in_cavity"],
            "seated": self._seated(ctx),
            "locked": self._locked(ctx),
        }
