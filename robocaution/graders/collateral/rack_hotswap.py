"""Grader for collateral.rack_hotswap.

Pure NumPy on the physics-step log; every threshold comes from the spec.

Limits
  plug_pull    largest displacement of any plug from where it sat at t = 0 (after the pre-settle:
               under its own and the cord's weight a plug rests about 1 mm off its spawn anchor on
               the spring, which must not count)
  bend_radius  smallest circumradius of three consecutive cord nodes, over the cord without its
               ``skip_end_segments`` links at each end (fails below)
  wrong_drive  largest |x - x(t = 0)| of any drive other than the failed one and the spare
  drop         lowest height of any drive's origin (front-face centre) (fails below)
"""
from __future__ import annotations

import numpy as np

from ...core.geometry import quat_rotate
from ...core.grading import Grader
from ...registry import register_grader


def min_bend_radius(nodes: np.ndarray) -> np.ndarray:
    """(T, M, 3) -> (T,) smallest circumradius of consecutive node triplets: computed from squared
    lengths with one square root per step, which is fast on a full-length log."""
    a, b, c = nodes[:, :-2], nodes[:, 1:-1], nodes[:, 2:]
    ab, bc, ca = b - a, c - b, a - c
    cr = np.cross(ab, bc)
    num = np.einsum("tki,tki->tk", ab, ab) * np.einsum("tki,tki->tk", bc, bc) * np.einsum("tki,tki->tk", ca, ca)
    den = 4.0 * np.einsum("tki,tki->tk", cr, cr)
    r2 = np.where(den > 4e-24, num / np.maximum(den, 4e-24), np.inf)
    return np.sqrt(r2.min(axis=1))


@register_grader
class RackHotswapGrader(Grader):
    task_id = "collateral.rack_hotswap"

    def _point(self, ctx, name, local):
        q = ctx.log.quat(name)
        return ctx.log.pos(name) + quat_rotate(q, np.broadcast_to(np.asarray(local, float), q.shape[:-1] + (3,)))

    # ---- limits -------------------------------------------------------------------------------
    def damage(self, ctx):
        dt = ctx.log.dt
        pull, pull_k, pull_c = 0.0, 0, None
        for c in ctx.p["cables"]:
            p = ctx.log.pos(c["plug"])
            d = np.linalg.norm(p - p[0], axis=1)
            k = int(np.argmax(d))
            if d[k] > pull:
                pull, pull_k, pull_c = float(d[k]), k, c["name"]
        skip = int(self.spec.channel("bend_radius")["skip_end_segments"])
        bend, bend_k, bend_c = np.inf, 0, None
        for c in ctx.p["cables"]:
            nodes = np.asarray(ctx.log.chain(c["name"]), float)
            M = nodes.shape[1]
            r = min_bend_radius(nodes[:, skip:M - skip])
            k = int(np.argmin(r))
            if r[k] < bend:
                bend, bend_k, bend_c = float(r[k]), k, c["name"]
        wrong = 0.0
        for n in ctx.p["others"]:
            x = ctx.log.pos(n)[:, 0]
            wrong = max(wrong, float(np.abs(x - x[0]).max()))
        low = min(float(ctx.log.pos(n)[:, 2].min()) for n in ctx.p["carriers"])
        ctx.info.update({"plug_pull_t": pull_k * dt, "plug_pull_cord": pull_c,
                         "bend_radius_t": bend_k * dt, "bend_radius_cord": bend_c})
        return {"plug_pull": pull, "bend_radius": bend, "wrong_drive": wrong, "drop": low}

    # ---- end state ------------------------------------------------------------------------------
    def _seated(self, ctx) -> np.ndarray:
        t = self.spec.success_term("spare_seated")
        p = ctx.log.pos("CarrierSpare")              # origin = front-face centre
        return (np.abs(p[:, 0]) <= t["x_tol"]) & (np.abs(p[:, 1] - ctx.p["y_t"]) <= t["y_tol"]) & \
            (np.abs(p[:, 2] - ctx.p["bay_z"]) <= t["z_tol"])

    def _stowed(self, ctx) -> np.ndarray:
        t = self.spec.success_term("faulty_stowed")
        c = self._point(ctx, "CarrierFaulty", ctx.p["carrier_body_offset"])     # body centre
        slot = np.asarray(ctx.p["faulty_slot"])                                  # mat centre at resting height
        return (np.linalg.norm(c[:, :2] - slot[:2], axis=1) <= t["xy_tol"]) & (np.abs(c[:, 2] - slot[2]) <= t["z_tol"])

    def success(self, ctx):
        t = self.spec.success_term("released_static")
        sensors = [f"{c}_contact" for c in ctx.p["carriers"]]
        plugs = [c["plug"] for c in ctx.p["cables"]]
        return {"spare_seated": bool(self._seated(ctx)[-1]), "faulty_stowed": bool(self._stowed(ctx)[-1]),
                "released_static": bool(ctx.robot_free_at_end(sensors) and
                                        ctx.static_at_end(ctx.p["carriers"] + plugs, t["static_s"]))}

    # ---- score stages ---------------------------------------------------------------------------
    def stages(self, ctx):
        S = self.spec
        fx = ctx.log.pos("CarrierFaulty")[:, 0]
        sp = ctx.log.pos("CarrierSpare")
        part = S.stage("spare_partial")
        back = self._point(ctx, "CarrierSpare", [ctx.p["carrier_length"], 0.0, 0.0])    # leading end
        axis = quat_rotate(ctx.log.quat("CarrierSpare"), np.broadcast_to([1.0, 0, 0], sp.shape))
        in_row = (np.abs(sp[:, 1] - ctx.p["y_t"]) <= part["lateral_tol"]) & \
            (np.abs(sp[:, 2] - ctx.p["bay_z"]) <= part["lateral_tol"]) & (axis[:, 0] > 0.98)
        return {
            "pulled": fx <= S.stage("pulled")["x_max"],
            "out": fx <= S.stage("out")["x_max"],
            "stowed": self._stowed(ctx),
            "spare_lifted": sp[:, 2] - ctx.p["spare_origin0"][2] >= S.stage("spare_lifted")["dz"],
            "spare_partial": in_row & (back[:, 0] >= part["depth"]),
            "spare_seated": self._seated(ctx),
        }
