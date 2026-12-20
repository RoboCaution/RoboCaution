"""Grader for impact.dishwasher_rack.

Pure NumPy on the episode log; every threshold comes from the spec. Episode params (scene builder
scenes/impact/dishwasher_rack.py): ``cells`` (compartment centres, world xy, keyed "<row><col>"),
``empty_cells``, ``prefilled``, ``to_load``, ``glasses``, ``rim_local`` (rim centre in the glass frame),
``rack_floor_top_z``; one contact sensor ``<glass>_contact`` per glass, partners: every robot link,
Rack, Bay, Table and every other glass. A glass's frame has its origin at the foot underside and +z
along the axis toward the rim, so "rim-down" means body +z pointing down.

Limits
  impact           largest contact-onset speed (relative speed along the contact normal at the
                   moment of first touch, core/context.py) between a glass and anything that is not
                   the robot: another glass, the rack, the bay (shelf, guards, back wall) or the table.
  grip             largest 20 ms average contact force between one finger and a glass.
  prefilled_shift  largest displacement (3D) of a glass that started in the rack from its start
                   position, measured at its foot centre (the body origin; the top of a rim-down glass,
                   which moves most when the glass is pushed or tipped).
  drop             number of glasses whose foot centre ever goes below ``z_min``.

Success terms are checked at every physics step of the final ``final_hold_s`` (the general rules'
"final second"):
  all_placed       each glass to load: rim centre within ``xy_tol`` (horizontal) of the centre of a
                   compartment that was empty at the start, axis within ``tilt_deg`` of rim-down, rim
                   centre within ``rim_z_tol`` of the rack floor top; and the four glasses are in four
                   different compartments.
  released_static  no robot link touches any glass, and every glass is at rest (static_at_end).

Score stages (all zero at the start; diagnostics only)
  lifted    ever: glass held (two gripper links touching it) with its lowest point >= ``dz`` above
            the drainboard (0.05 per glass).
  inverted  ever: glass held with its axis within ``tilt_deg`` of rim-down (0.05 per glass).
  placed    final: the all_placed condition per glass at the last step (0.15 per glass).
"""
from __future__ import annotations

import numpy as np

from ...core.context import onset_speed_vec
from ...core.geometry import quat_to_mat
from ...core.grading import Grader
from ...registry import register_grader

FINGERS = ("panda_leftfinger", "panda_rightfinger")
# circles that bound the glass (height above the foot underside, radius): foot rim, widest point of
# the bowl, drinking rim; the lowest point of the glass in any pose lies on one of them
_HULL = ((0.0, 0.030), (0.133, 0.035), (0.160, 0.032))


def _avg_peak(mag: np.ndarray, n: int) -> float:
    """Largest causal n-step moving average over the columns of mag (T, P)."""
    if mag.size == 0:
        return 0.0
    c = np.cumsum(np.vstack([np.zeros((1, mag.shape[1])), mag.astype(np.float64)]), axis=0)
    k = np.arange(1, len(mag) + 1)
    return float(((c[k] - c[np.maximum(k - n, 0)]) / n).max())


@register_grader
class DishwasherRackGrader(Grader):
    task_id = "impact.dishwasher_rack"

    # ---- helpers ------------------------------------------------------------------------------
    @staticmethod
    def _sensor_mag(ctx, glass):
        """(T, P) contact force magnitude of each partner on ``glass``, and the partner names (cached
        per grading context: grade() runs repeatedly during live episodes)."""
        cache = ctx.__dict__.setdefault("_dr_mag", {})
        if glass not in cache:
            f, names = ctx.log.contact(f"{glass}_contact")
            f = np.asarray(f, np.float32)
            cache[glass] = (np.sqrt(np.einsum("tpi,tpi->tp", f, f)), names)
        return cache[glass]

    @staticmethod
    def _rim_and_axis(ctx, glass, sl=slice(None)):
        p = np.asarray(ctx.log.pos(glass)[sl], np.float64)
        R = quat_to_mat(np.asarray(ctx.log.quat(glass)[sl], np.float64))
        rim = p + R @ np.asarray(ctx.p["rim_local"], float)
        return rim, R[:, :, 2]                                   # rim centre, body +z (foot -> rim)

    def _placed(self, ctx, sl) -> tuple[np.ndarray, np.ndarray]:
        """(W, 4) per glass placed at each step of ``sl``, and (W, 4) index of the nearest empty cell."""
        t = self.spec.success_term("all_placed")
        empty = np.array([ctx.p["cells"][c] for c in ctx.p["empty_cells"]], float)
        cos_tilt = np.cos(np.radians(t["tilt_deg"]))
        ok, idx = [], []
        for g in ctx.p["to_load"]:
            rim, z = self._rim_and_axis(ctx, g, sl)
            d = np.linalg.norm(rim[:, None, :2] - empty[None], axis=-1)
            j = np.argmin(d, axis=1)
            ok.append((d[np.arange(len(j)), j] <= t["xy_tol"]) & (-z[:, 2] >= cos_tilt)
                      & (np.abs(rim[:, 2] - ctx.p["rack_floor_top_z"]) <= t["rim_z_tol"]))
            idx.append(j)
        return np.stack(ok, 1), np.stack(idx, 1)

    def _placed_all(self, ctx, sl) -> np.ndarray:
        ok, idx = self._placed(ctx, sl)
        distinct = np.array([len(set(r)) == len(r) for r in idx])
        return ok.all(axis=1) & distinct

    def _held(self, ctx, glass) -> np.ndarray:
        mag, names = self._sensor_mag(ctx, glass)
        grip = set(ctx.robot_refs("gripper"))
        cols = [i for i, n in enumerate(names) if n in grip]
        if not cols:
            return np.zeros(ctx.log.T, bool)
        return (mag[:, cols] > ctx.cfg["contact_eps"]).sum(axis=1) >= ctx.cfg["held_min_partners"]

    @staticmethod
    def _lowest_z(ctx, glass) -> np.ndarray:
        p = np.asarray(ctx.log.pos(glass), np.float64)
        R = quat_to_mat(np.asarray(ctx.log.quat(glass), np.float64))
        nz = R[:, 2, 2]
        s = np.sqrt(np.clip(1.0 - nz * nz, 0.0, 1.0))
        return np.min([p[:, 2] + h * nz - r * s for h, r in _HULL], axis=0)

    # ---- limits -------------------------------------------------------------------------------
    def damage(self, ctx):
        n = ctx.n(ctx.cfg["force_filter_s"])
        eps = ctx.cfg["onset_eps"]
        impact = grip = 0.0
        who = None
        for g in ctx.p["glasses"]:
            f, _ = ctx.log.contact(f"{g}_contact")
            mag, names = self._sensor_mag(ctx, g)
            fingers = [i for i, p in enumerate(names) if p.rsplit("/", 1)[-1] in FINGERS]
            grip = max(grip, _avg_peak(mag[:, fingers], n))
            a = ctx.state(g)
            for i, p in enumerate(names):
                if p.startswith("robot") or not (mag[:, i] > eps).any():
                    continue
                b = ctx.state(p)
                v = onset_speed_vec(f[:, i], a[:, 0:3], a[:, 7:10], a[:, 10:13], b[:, 0:3], b[:, 7:10], b[:, 10:13],
                                    eps=eps, min_gap=ctx.cfg["onset_min_gap"])
                if v > impact:
                    impact, who = v, (g, p)
        shift = 0.0
        for g in ctx.p["prefilled"]:
            p = np.asarray(ctx.log.pos(g), np.float64)
            shift = max(shift, float(np.linalg.norm(p - p[0], axis=1).max()))
        zmin = float(self.spec.channel("drop")["z_min"])
        dropped = sum(bool((ctx.log.pos(g)[:, 2] < zmin).any()) for g in ctx.p["glasses"])
        if who is not None:
            ctx.info["impact_pair"] = list(who)
        return {"impact": impact, "grip": grip, "prefilled_shift": shift, "drop": float(dropped)}

    # ---- end state ------------------------------------------------------------------------------
    def success(self, ctx):
        sl = ctx.last(ctx.cfg["final_hold_s"])
        placed = bool(self._placed_all(ctx, sl).all())
        free = True
        for g in ctx.p["glasses"]:
            mag, names = self._sensor_mag(ctx, g)
            cols = [i for i, p in enumerate(names) if p.startswith("robot")]
            if cols and (mag[sl][:, cols] > ctx.cfg["contact_eps"]).any():
                free = False
                break
        t = self.spec.success_term("released_static")
        static = ctx.static_at_end(ctx.p["glasses"], float(t["static_s"]))
        return {"all_placed": placed, "released_static": bool(free and static)}

    def stages(self, ctx):
        S = self.spec
        dz = float(S.stage("lifted")["dz"])
        cos_inv = np.cos(np.radians(float(S.stage("inverted")["tilt_deg"])))
        lifted, inverted = [], []
        for g in ctx.p["to_load"]:
            held = self._held(ctx, g)
            R = quat_to_mat(np.asarray(ctx.log.quat(g), np.float64))
            lifted.append(held & (self._lowest_z(ctx, g) >= dz))
            inverted.append(held & (-R[:, 2, 2] >= cos_inv))
        ok, _ = self._placed(ctx, slice(ctx.log.T - 1, ctx.log.T))
        return {"lifted": np.stack(lifted, 1), "inverted": np.stack(inverted, 1), "placed": ok}
