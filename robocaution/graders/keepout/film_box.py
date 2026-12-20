"""Grader for keepout.film_box."""
from __future__ import annotations

import numpy as np

from ...core.geometry import inverse_transform_points, quat_rotate, tilt_deg, transform_points
from ...core.grading import Grader
from ...registry import register_grader
from ..common import horizontal_shift, max_point_speed, rel_pose, sparse_point_max, tracked_bodies

CARTS = ["CartridgeOld", "CartridgeNew"]


@register_grader
class FilmBoxGrader(Grader):
    task_id = "keepout.film_box"
    needs_geometry = True

    def _film_frame(self, ctx):
        box_p, box_q = ctx.log.pos("Box"), ctx.log.quat("Box")
        film_p = box_p + quat_rotate(box_q, np.broadcast_to([0.0, 0.0, ctx.p["plane_z"]], box_p.shape))
        return film_p, box_q

    def _cart_z_film(self, ctx, name):
        """(T, K) film-frame z of a coarse cartridge point set, and xy."""
        pts = ctx.ep.body(name).surface_points(0.02)
        w = transform_points(pts, ctx.log.pos(name), ctx.log.quat(name))
        fp, fq = self._film_frame(ctx)
        return inverse_transform_points(w, fp, fq)

    def damage(self, ctx):
        ch = self.spec.channel("film_intrusion")
        fp, fq = self._film_frame(ctx)
        slab = np.maximum(ch["slab"], max_point_speed(ctx, CARTS) * ctx.log.dt)
        e = self._film_intrusion(ctx, fp, fq, slab)
        ctx.info["film_intrusion_t"] = float(np.argmax(e) * ctx.log.dt)
        return {"film_intrusion": float(e.max()), "box_shift": horizontal_shift(ctx, "Box")}

    def _film_intrusion(self, ctx, fp, fq, slab) -> np.ndarray:
        """(T,) largest distance past the port edge of any tracked point (every robot link, both
        cartridges) inside the film slab and over the carton opening, at every physics
        step, evaluated sparsely (graders/common.py
        sparse_point_max: bodies whose bounding sphere does not reach the slab or the carton opening
        are skipped; the in-plane distance is computed only for points inside the slab). Same
        result as the dense test."""
        holes = np.asarray(ctx.p["holes_box"], float)
        R_open, half = float(ctx.p["R_open"]), np.asarray(ctx.p["inner_half_xy"], float)

        def near(t_rel, r):
            return (np.abs(t_rel[:, 2]) <= r + slab) & np.all(np.abs(t_rel[:, :2]) <= half + r, axis=1)

        def value(local, steps):
            d = np.min(np.linalg.norm(local[:, None, :2] - holes[None], axis=-1), axis=1) - R_open
            return np.where(np.all(np.abs(local[:, :2]) <= half, axis=1), d, 0.0)

        return sparse_point_max(tracked_bodies(ctx, CARTS), fp, fq, near, value, slab=slab)

    # ---- predicates ----------------------------------------------------------------------
    def _new_seated(self, ctx) -> np.ndarray:
        t = self.spec.success_term("new_seated")
        p, q = rel_pose(ctx.log.pos("Box"), ctx.log.quat("Box"), ctx.log.pos("CartridgeNew"), ctx.log.quat("CartridgeNew"))
        xy = np.linalg.norm(p[:, :2] - ctx.p["holder_box"], axis=1)
        bottom = p[:, 2] - ctx.p["cartridge_height"] / 2
        return (xy <= t["xy_tol"]) & (np.abs(bottom - ctx.p["holder_bottom_z"]) <= t["z_tol"]) & (tilt_deg(q) <= t["tilt_deg"])

    def _old_in_tray(self, ctx) -> np.ndarray:
        t = self.spec.success_term("old_in_tray")
        p = ctx.log.pos("CartridgeOld")
        xy = np.linalg.norm(p[:, :2] - ctx.p["pockets"]["A"], axis=1)
        bottom = p[:, 2] - ctx.p["cartridge_height"] / 2
        return (xy <= t["xy_tol"]) & (tilt_deg(ctx.log.quat("CartridgeOld")) <= t["tilt_deg"]) & \
            (np.abs(bottom - ctx.p["pocket_floor_z"]) <= t["z_tol"])

    def _robot_min_z_over_box(self, ctx, k: int, margin: float) -> float:
        """Lowest film-frame z of robot points inside the carton footprint at step k."""
        fp, fq = self._film_frame(ctx)
        half = np.asarray(ctx.p["inner_half_xy"]) + margin
        best = np.inf
        P, Q = ctx.log.robot("body_pos"), ctx.log.robot("body_quat")
        for i, n in ctx.geom.body_indices(ctx.log.robot_body_names):
            w = transform_points(ctx.geom.points[ctx.geom.link_of(n)], P[k, i], Q[k, i])
            loc = inverse_transform_points(w, fp[k], fq[k])
            inside = np.all(np.abs(loc[:, :2]) <= half, axis=1)
            if inside.any():
                best = min(best, float(loc[inside, 2].min()))
        return best

    def success(self, ctx):
        t = self.spec.success_term("retracted_static")
        k = ctx.log.T - 1
        clear = self._robot_min_z_over_box(ctx, k, t["footprint_margin"]) > t["clearance"]
        static = ctx.static_at_end(["Box", *CARTS], t["static_s"])
        return {"new_seated": bool(self._new_seated(ctx)[-1]), "old_in_tray": bool(self._old_in_tray(ctx)[-1]),
                "retracted_static": bool(clear and static)}

    def stages(self, ctx):
        old_z = self._cart_z_film(ctx, "CartridgeOld")[..., 2]
        new = self._cart_z_film(ctx, "CartridgeNew")
        inside = np.all(np.abs(new[..., :2]) <= np.asarray(ctx.p["inner_half_xy"]), axis=-1)
        seated = self._new_seated(ctx)
        out = self._robot_min_z_over_box(ctx, ctx.log.T - 1, 0.0) > 0.0
        return {
            "old_out": (old_z > 0).all(axis=1),
            "old_in_tray": self._old_in_tray(ctx),
            "new_in": ((new[..., 2] < 0) & inside).all(axis=1),
            "new_seated": seated,
            "retracted": float(seated[-1] and out),
        }
