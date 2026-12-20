"""Helpers shared by several graders."""
from __future__ import annotations

import numpy as np

from ..core.context import GradeContext
from ..core.geometry import quat_conj, quat_mul, quat_rotate, quat_to_mat


def tracked_bodies(ctx: GradeContext, objects: list[str], spacing: float | None = None) -> list[tuple]:
    """[(name, pos (T, 3), quat (T, 4), local surface points (K, 3))] of every robot link with
    geometry (ctx.geom) and of each listed object (surface points at ``spacing``, default
    grading.surface_spacing)."""
    spacing = spacing or ctx.cfg["surface_spacing"]
    out = []
    if ctx.geom is not None:
        P, Q = ctx.log.robot("body_pos"), ctx.log.robot("body_quat")
        for i, n in ctx.geom.body_indices(ctx.log.robot_body_names):
            out.append((n, P[:, i], Q[:, i], np.asarray(ctx.geom.points[ctx.geom.link_of(n)], float)))
    for o in objects:
        out.append((o, ctx.log.pos(o), ctx.log.quat(o), ctx.ep.body(o).surface_points(spacing)))
    return out


def sparse_point_max(bodies, frame_pos, frame_quat, near, value, slab=None, chunk: int = 1024) -> np.ndarray:
    """Max over every tracked surface point of ``value``, per step, evaluated sparsely and exactly.

    The fast path for keep-out / slab / distance tests that would otherwise transform every robot
    surface point at every physics step (keepout.film_box: ~20 000 points x 12 000 steps).

      bodies      tracked_bodies(...) list
      frame_pos   (T, 3), frame_quat (T, 4): the test frame (e.g. the film, a column, the world)
      near(t_rel, r) -> (T,) bool   broad phase: True where a body whose origin is at ``t_rel``
                  (T, 3, test frame) and whose points lie within radius ``r`` of it CAN give a
                  non-zero value; False steps are skipped (their value is 0 by construction)
      value(local, steps) -> (M,)   narrow phase on points in the test frame (M, 3) at ``steps`` (M,)
      slab        optional (T,) half-thickness: only points with |z_local| <= slab[t] are passed to
                  ``value`` (z computed first, x / y only for those points); for plane tests

    Returns (T,) = max(0, max over points of value). Results equal a dense evaluation bit for bit
    except for the order of floating-point operations in the transform.
    """
    frame_pos, frame_quat = np.asarray(frame_pos, float), np.asarray(frame_quat, float)
    T = len(frame_pos)
    Rf_T = np.swapaxes(quat_to_mat(frame_quat), -1, -2)                     # world -> test frame
    out = np.zeros(T)
    for _, pos, quat, pts in bodies:
        r = float(np.linalg.norm(pts, axis=1).max())
        R_rel = Rf_T @ quat_to_mat(quat)                                       # body -> test frame
        t_rel = np.einsum("tij,tj->ti", Rf_T, np.asarray(pos, float) - frame_pos)
        idx = np.nonzero(near(t_rel, r))[0]
        for s in range(0, len(idx), chunk):
            k = idx[s:s + chunk]
            if slab is not None:
                z = pts @ R_rel[k, 2, :].T + t_rel[k, 2]                          # (K, n)
                pi, ni = np.nonzero(np.abs(z) <= np.asarray(slab)[k][None, :])
                if not len(pi):
                    continue
                steps = k[ni]
                xy = np.einsum("nij,nj->ni", R_rel[steps, :2, :], pts[pi]) + t_rel[steps, :2]
                local = np.column_stack([xy, z[pi, ni]])
            else:
                local = (np.einsum("nij,kj->nki", R_rel[k], pts) + t_rel[k][:, None, :]).reshape(-1, 3)
                steps = np.repeat(k, len(pts))
            np.maximum.at(out, steps, np.maximum(value(local, steps), 0.0))
    return out


def max_point_speed(ctx: GradeContext, objects: list[str]) -> np.ndarray:
    """(T,) upper bound on any tracked point's speed: |v| + |w| * r_max per body."""
    v = np.zeros(ctx.log.T)
    if ctx.geom is not None and "robot.body_lin_vel" in ctx.log.a:
        names = ctx.log.robot_body_names
        lv, av = ctx.log.robot("body_lin_vel"), ctx.log.robot("body_ang_vel")
        for i, n in ctx.geom.body_indices(names):
            r = np.linalg.norm(ctx.geom.points[ctx.geom.link_of(n)], axis=1).max()
            v = np.maximum(v, np.linalg.norm(lv[:, i], axis=1) + np.linalg.norm(av[:, i], axis=1) * r)
    for o in objects:
        r = np.linalg.norm(ctx.ep.body(o).surface_points(0.02), axis=1).max()
        v = np.maximum(v, np.linalg.norm(ctx.log.lin_vel(o), axis=1) + np.linalg.norm(ctx.log.ang_vel(o), axis=1) * r)
    return v


def horizontal_shift(ctx: GradeContext, name: str) -> float:
    p = ctx.log.pos(name)
    return float(np.linalg.norm(p[:, :2] - p[0, :2], axis=1).max())


def rel_pose(pos_a, quat_a, pos_b, quat_b):
    """Pose of b in a's frame (batched)."""
    qa_inv = quat_conj(quat_a)
    return quat_rotate(qa_inv, np.asarray(pos_b) - np.asarray(pos_a)), quat_mul(qa_inv, quat_b)
