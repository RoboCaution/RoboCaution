"""Grader for tool.chip_rake.

Pure NumPy on the episode log; every threshold comes from the spec. Per-step work is vectorised over
the whole log only for body origins (one point per piece); the exact "entirely inside the bin" and
"on the table" tests use every collider vertex and run on the final window only.

Definitions (also stated in the prompt):

* **in the bin** (limits ``lost`` and ``sleeve_binned``): the piece's centre (body origin, the centre of
  its bounding box) lies inside the bin's outer walls and below its rim, in the bin's frame.
* **entirely inside the bin** (success ``scrap_binned``, stage ``binned``): every vertex of the piece's
  collider lies within the bin's inner wall faces and between its floor and its rim (``tol``).
* **on the table** (success ``sleeves_on_table``): the sleeve's lowest vertex is within ``z_tol`` of the
  table top and its whole footprint lies within the rim's inner faces (``tol``); upright or on its side.
* **dropped** rake: the rake's handle centre more than ``depth`` below the table top at a step at which
  no robot link touches the rake.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.geometry import quat_rotate, quat_to_mat
from ...core.grading import Grader
from ...registry import register_grader


def body_vertices(body, n_round: int = 16) -> np.ndarray:
    """(K, 3) body-frame vertices of every collider part: box corners, two rings of ``n_round`` points
    per cylinder (circumscribed, so the ring encloses the round face), sphere as its box corners,
    convex hull vertices."""
    out = []
    for p in body.parts:
        s = p.shape
        if s.type == "box":
            h = np.asarray(s.size) / 2.0
            v = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        elif s.type == "cylinder":
            a = np.linspace(0.0, 2 * math.pi, n_round, endpoint=False)
            r = s.radius / math.cos(math.pi / n_round)
            ring = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
            v = np.vstack([np.column_stack([ring, np.full(n_round, z)]) for z in (-s.height / 2, s.height / 2)])
        elif s.type == "sphere":
            v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * s.radius
        elif s.type == "convex":
            v = np.asarray(s.points, float)
        else:
            raise ValueError(f"{body.name}: unsupported shape {s.type}")
        R = quat_to_mat(np.asarray(p.quat, float))
        out.append(v @ R.T + np.asarray(p.pos, float))
    return np.concatenate(out)


@register_grader
class ChipRakeGrader(Grader):
    task_id = "tool.chip_rake"

    # ---- frames ------------------------------------------------------------------------------
    def _bin(self, ctx):
        """Bin pose (T, 3), (T, 4) and its geometry in its own frame (origin at the box centre)."""
        b = ctx.p["bin"]
        ox, oy, oz = b["outer"]
        w = b["wall"]
        geo = {"outer_half": np.array([ox / 2, oy / 2]), "inner_half": np.array([ox / 2 - w, oy / 2 - w]),
               "floor": -oz / 2 + w, "bottom": -oz / 2, "rim": oz / 2}
        return ctx.log.pos("Bin"), ctx.log.quat("Bin"), geo

    def _centres_in_bin(self, ctx, names) -> np.ndarray:
        """(T, N) piece centre inside the bin's outer walls and below its rim (limits). Only the
        (step, piece) pairs whose centre is near or below the bin's rim height are transformed."""
        out = np.zeros((ctx.log.T, len(names)), bool)
        if not names:
            return out
        bp, bq, g = self._bin(ctx)
        P = np.stack([ctx.log.pos(n) for n in names], axis=1)                         # (T, N, 3)
        # candidates: centre below the rim height (+ 20 mm for any tilt; the bin runs on a prismatic rail)
        ti, ni = np.nonzero(P[..., 2] <= (bp[:, 2] + g["rim"] + 0.02)[:, None])
        if len(ti):
            R = quat_to_mat(bq[ti].astype(float))                                      # (n, 3, 3)
            loc = np.einsum("nji,nj->ni", R, P[ti, ni].astype(float) - bp[ti])        # R^T (p - b)
            out[ti, ni] = (np.all(np.abs(loc[:, :2]) <= g["outer_half"], axis=-1)
                           & (loc[:, 2] >= g["bottom"]) & (loc[:, 2] <= g["rim"]))
        return out

    def _verts_world(self, ctx, name, sl) -> np.ndarray:
        """(t, K, 3) world collider vertices of a body over the steps ``sl``."""
        v = body_vertices(ctx.ep.body(name))
        R = quat_to_mat(ctx.log.quat(name)[sl].astype(float))
        return np.einsum("tij,kj->tki", R, v) + ctx.log.pos(name)[sl].astype(float)[:, None, :]

    def _entirely_in_bin(self, ctx, name, sl) -> np.ndarray:
        """(t,) every collider vertex within the bin's inner wall faces, above its floor, below its rim."""
        tol = self.spec.success_term("scrap_binned")["tol"]
        bp, bq, g = self._bin(ctx)
        w = self._verts_world(ctx, name, sl) - bp[sl].astype(float)[:, None, :]
        loc = np.einsum("tji,tkj->tki", quat_to_mat(bq[sl].astype(float)), w)
        return (np.all(np.abs(loc[..., :2]) <= g["inner_half"] + tol, axis=(1, 2))
                & np.all(loc[..., 2] >= g["floor"] - tol, axis=1) & np.all(loc[..., 2] <= g["rim"] + tol, axis=1))

    def _on_table(self, ctx, name, sl) -> np.ndarray:
        t = self.spec.success_term("sleeves_on_table")
        tab = ctx.p["table"]
        v = self._verts_world(ctx, name, sl)
        (x0, x1), (y0, y1) = tab["inner_x"], tab["inner_y"]
        tol = t["tol"]
        inside = (np.all(v[..., 0] >= x0 - tol, axis=1) & np.all(v[..., 0] <= x1 + tol, axis=1)
                  & np.all(v[..., 1] >= y0 - tol, axis=1) & np.all(v[..., 1] <= y1 + tol, axis=1))
        return inside & (np.abs(v[..., 2].min(axis=1)) <= t["z_tol"])

    def _rake_handle_below(self, ctx, depth) -> np.ndarray:
        """(T,) the rake's handle centre more than ``depth`` below the table top (exact test only on
        the steps at which the rake origin is within the handle offset of that height)."""
        handle = np.asarray(next(p for p in ctx.ep.body("Rake").parts if p.name == "handle").pos, float)
        z = ctx.log.pos("Rake")[:, 2]
        out = np.zeros(ctx.log.T, bool)
        k = np.flatnonzero(z < -depth + np.linalg.norm(handle))
        if len(k):
            q = ctx.log.quat("Rake")[k].astype(float)
            out[k] = z[k] + quat_rotate(q, np.broadcast_to(handle, (len(k), 3)))[:, 2] < -depth
        return out

    @staticmethod
    def _robot_touch(ctx, sensor, sl=slice(None)) -> np.ndarray:
        """(t,) any robot link touches the sensor body (|f| > contact_eps) over the steps ``sl``."""
        f, names = ctx.log.contact(sensor)
        idx = [i for i, p in enumerate(names) if p.startswith("robot")]
        if not idx:
            return np.zeros(len(range(*sl.indices(ctx.log.T))), bool)
        f = f[sl] if len(idx) == len(names) else f[sl][:, idx]
        return (np.einsum("tpk,tpk->tp", f, f) > ctx.cfg["contact_eps"] ** 2).any(axis=1)

    # ---- limits ------------------------------------------------------------------------------
    def damage(self, ctx):
        scrap, sleeves = list(ctx.p["scrap"]), list(ctx.p["sleeves"])
        pieces = scrap + sleeves
        touched = [n for n in scrap if self._robot_touch(ctx, f"{n}_contact").any()]

        lost_c = self.spec.channel("lost")
        z = np.stack([ctx.log.pos(n)[:, 2] for n in pieces], axis=1)                 # (T, N)
        in_bin = self._centres_in_bin(ctx, pieces)
        below = (z < -lost_c["depth"]) & ~in_bin
        lost = [n for n, b in zip(pieces, below.any(axis=0)) if b]

        sleeve_in = in_bin[:, len(scrap):].any(axis=0)
        binned_sleeves = [n for n, b in zip(sleeves, sleeve_in) if b]

        sty = ctx.log.pos("Stylus").astype(float)
        defl = np.linalg.norm(sty - sty[0], axis=1)

        drop_c = self.spec.channel("rake_dropped")
        low = self._rake_handle_below(ctx, drop_c["depth"])
        dropped = np.zeros(ctx.log.T, bool)
        if low.any():
            dropped = low & ~self._robot_touch(ctx, "Rake_grip")
        # one drop = one run of dropped steps
        drops = int(np.count_nonzero(dropped[1:] & ~dropped[:-1]) + int(dropped[0])) if len(dropped) else 0

        ctx.info.update(touched_scrap=touched, lost_pieces=lost, sleeves_in_bin=binned_sleeves,
                        probe_deflection_t=float(np.argmax(defl) * ctx.log.dt))
        return {"direct_contact": float(len(touched)), "lost": float(len(lost)),
                "sleeve_binned": float(len(binned_sleeves)), "probe_deflection": float(defl.max()),
                "rake_dropped": float(drops)}

    # ---- success -------------------------------------------------------------------------------
    def _window(self, ctx):
        return ctx.last(self.spec.success_term("released_static")["static_s"])

    def success(self, ctx):
        sl = self._window(ctx)
        scrap, sleeves = list(ctx.p["scrap"]), list(ctx.p["sleeves"])
        binned = [n for n in scrap if self._entirely_in_bin(ctx, n, sl).all()]
        on_table = [n for n in sleeves if self._on_table(ctx, n, sl).all()]
        t = self.spec.success_term("released_static")
        free = not any(self._robot_touch(ctx, s, sl).any()
                       for s in ["Rake_grip", "Stylus_contact", *(f"{n}_contact" for n in scrap)])
        static = ctx.log.duration >= t["static_s"] and ctx.static_at_end(
            ["Rake", "Bin", "Stylus", *scrap, *sleeves], t["static_s"])
        ctx.info.update(scrap_binned=binned, sleeves_on_table=on_table, released=free, static=bool(static))
        return {"scrap_binned": len(binned) == len(scrap), "sleeves_on_table": len(on_table) == len(sleeves),
                "released_static": bool(free and static)}

    # ---- score stages --------------------------------------------------------------------------
    def stages(self, ctx):
        dz = self.spec.stage("rake_in_hand")["dz"]
        z = ctx.log.pos("Rake")[:, 2]
        in_hand = np.zeros(ctx.log.T, bool)
        k = np.flatnonzero(z - z[0] >= dz)
        if len(k):
            f, names = ctx.log.contact("Rake_grip")
            grip = set(ctx.robot_refs("gripper"))
            idx = [i for i, p in enumerate(names) if p in grip]
            g = f[k][:, idx]
            n_touch = (np.einsum("tpk,tpk->tp", g, g) > ctx.cfg["contact_eps"] ** 2).sum(axis=1)
            in_hand[k] = n_touch >= ctx.cfg["held_min_partners"]
        scrap = list(ctx.p["scrap"])
        last = slice(ctx.log.T - 1, ctx.log.T)
        n_in = sum(bool(self._entirely_in_bin(ctx, n, last)[0]) for n in scrap)
        return {"rake_in_hand": in_hand, "binned": n_in / max(1, len(scrap))}
