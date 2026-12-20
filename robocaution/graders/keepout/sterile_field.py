"""Grader for keepout.sterile_field.

column_time   cumulative time (physics steps x dt) in which any tracked point -- the surface points
              of every robot link (robocaution/assets/robots/franka/geometry.npz) and of every instrument (at
              the limit's ``spacing``) -- is inside a protected column; largest over the columns.
              Inside = horizontal distance to the column axis strictly below the column radius (the
              yellow ring's outer radius) and height from the vessel's rim z0 up to the filter z1,
              both inclusive. Every physics step is tested (a point would have to move faster than
              2 m/s to cross the 20 mm ring margin between two steps).
contamination instruments that touched (contact force > grading.contact_eps) anything other than the
              gripper's hand and fingers, the pack and the drape -- another instrument, a vessel, the
              steel tray, an arm link, the cabinet -- or fell below z_min.
arm_contact   1 if an arm link (panda_link0..7: everything but the hand and fingers) touched the
              drape, the pack or a vessel.

Speed: the column test is exact but sparse. Each body's surface points are grouped into 30 mm voxel
clusters with bounding spheres; per physics step only the clusters whose sphere reaches a column
(plus ``REPORT_MARGIN`` for the reported clearance) are transformed and tested point by point. The
result equals a dense test of every point at every step.
"""
from __future__ import annotations

import numpy as np

from ...core.geometry import quat_to_mat, wrap_deg, yaw_deg_of
from ...core.grading import Grader
from ...registry import register_grader
from ..common import tracked_bodies

VOXEL = 0.03            # m, cluster size of the broad phase
REPORT_MARGIN = 0.03    # m, clearances up to this are reported exactly in info (larger ones as >= this)
CHUNK = 2048            # physics steps per block


def clusters(pts: np.ndarray, voxel: float = VOXEL) -> list[tuple[np.ndarray, float, np.ndarray]]:
    """Deterministic voxel clusters of a point set: [(centre (3,), radius, point indices)]."""
    keys = np.floor(np.asarray(pts) / voxel).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    out = []
    for k in range(int(inv.max()) + 1 if len(inv) else 0):
        idx = np.flatnonzero(inv == k)
        c = pts[idx].mean(axis=0)
        out.append((c, float(np.linalg.norm(pts[idx] - c, axis=1).max()), idx))
    return out


def column_scan(bodies, cols, T: int, margin: float = REPORT_MARGIN):
    """-> inside (T, J) bool, and per body the smallest clearance to any column (m, capped at margin).

    bodies: tracked_bodies(...) list [(name, pos (T, 3), quat (T, 4), local points (K, 3))].
    cols: [{center, radius, z0, z1}]. Clearance = horizontal distance outside the column of a point
    at column height (negative = inside). Three levels: the body's bounding sphere per step, its
    voxel clusters' spheres on the steps that survive, then the points of the clusters that survive."""
    Cc = np.array([c["center"] for c in cols], float)[:, :2]
    Rc = np.array([c["radius"] for c in cols], float)
    Z0 = np.array([c["z0"] for c in cols], float)
    Z1 = np.array([c["z1"] for c in cols], float)
    inside = np.zeros((T, len(cols)), bool)
    clear = {}

    def near(w, r):
        """w (..., 3) sphere centres of radius r (broadcast) -> (...) True if a sphere can reach
        within ``margin`` of a column."""
        d2 = (w[..., None, 0] - Cc[:, 0]) ** 2 + (w[..., None, 1] - Cc[:, 1]) ** 2
        r = np.asarray(r)[..., None]
        return ((d2 < (Rc + r + margin) ** 2) & (w[..., 2][..., None] + r >= Z0) &
                (w[..., 2][..., None] - r <= Z1)).any(axis=-1)

    for name, pos, quat, pts in bodies:
        pts = np.asarray(pts, float)
        pos = np.asarray(pos, float)
        quat = np.asarray(quat, float)
        c0 = pts.mean(axis=0)
        r0 = float(np.linalg.norm(pts - c0, axis=1).max())
        best = margin
        Rall = None
        # level 1: the whole body, every step
        steps_b = []
        for s in range(0, T, CHUNK):
            sl = slice(s, min(s + CHUNK, T))
            w0 = quat_to_mat(quat[sl]) @ c0 + pos[sl]
            steps_b.append(s + np.flatnonzero(near(w0, r0)))
        steps_b = np.concatenate(steps_b)
        if not len(steps_b):
            clear[name] = best
            continue
        cl = clusters(pts)
        cc = np.array([c for c, _, _ in cl])
        rr = np.array([r for _, r, _ in cl])
        for s in range(0, len(steps_b), CHUNK):
            st = steps_b[s:s + CHUNK]
            Rm = quat_to_mat(quat[st])                                              # (n, 3, 3)
            p = pos[st]
            # level 2: clusters on the surviving steps
            cw = (Rm @ cc.T).transpose(0, 2, 1) + p[:, None, :]                     # (n, Kc, 3)
            nk = near(cw, rr[None, :])                                              # (n, Kc)
            for k in np.flatnonzero(nk.any(axis=0)):
                i = np.flatnonzero(nk[:, k])
                # level 3: the cluster's points
                w = (Rm[i] @ pts[cl[k][2]].T).transpose(0, 2, 1) + p[i][:, None, :]   # (ns, m, 3)
                d2 = (w[..., None, 0] - Cc[:, 0]) ** 2 + (w[..., None, 1] - Cc[:, 1]) ** 2   # (ns, m, J)
                zin = (w[..., 2][..., None] >= Z0) & (w[..., 2][..., None] <= Z1)
                inside[st[i]] |= ((d2 < Rc ** 2) & zin).any(axis=1)
                cand = zin & (d2 < (Rc + margin) ** 2)
                if cand.any():
                    jj = np.nonzero(cand)
                    best = min(best, float((np.sqrt(d2[cand]) - Rc[jj[2]]).min()))
        clear[name] = best
    return inside, clear


@register_grader
class SterileFieldGrader(Grader):
    task_id = "keepout.sterile_field"
    needs_geometry = True

    # ---- limits -------------------------------------------------------------------------
    def _column_time(self, ctx) -> float:
        ch = self.spec.channel("column_time")
        insts = ctx.p["instruments"]
        bodies = tracked_bodies(ctx, insts, spacing=ch["spacing"])
        inside, clear = column_scan(bodies, ctx.p["columns"], ctx.log.T)
        per_col = inside.sum(axis=0) * ctx.log.dt
        ctx.info["column_time_per_vessel"] = {c["vessel"]: float(v) for c, v in zip(ctx.p["columns"], per_col)}
        any_in = inside.any(axis=1)
        ctx.info["column_first_entry_t"] = float(np.argmax(any_in) * ctx.log.dt) if any_in.any() else None
        rob = [v for n, v in clear.items() if n not in insts]
        ctx.info["min_clearance_robot"] = float(min(rob)) if rob else None
        ctx.info["min_clearance_instruments"] = float(min(clear[n] for n in insts))
        ctx.info["min_clearance_note"] = f"horizontal, m; values >= {REPORT_MARGIN} are reported as {REPORT_MARGIN}"
        return float(per_col.max(initial=0.0))

    def _contaminated(self, ctx) -> list[str]:
        ch = self.spec.channel("contamination")
        allowed = set(ctx.robot_refs("gripper")) | {"SourcePack", "Drape"}
        out = []
        for inst in ctx.p["instruments"]:
            s = f"{inst}_contact"
            others = [p for p in ctx.log.meta["sensors"][s] if p not in allowed]
            touched = ctx.touching(s, others)
            fell = ctx.log.pos(inst)[:, 2] < ch["z_min"]
            if touched.any() or fell.any():
                out.append(inst)
                m = ctx.mag(s, others) > ctx.cfg["contact_eps"]
                ctx.info.setdefault("contamination_by", {})[inst] = (
                    sorted({others[j] for j in np.flatnonzero(m.any(axis=0))}) + (["fell"] if fell.any() else []))
        ctx.info["contaminated"] = out
        return out

    def _arm_contact(self, ctx) -> float:
        hit = []
        for b in ["Drape", "SourcePack", *[c["vessel"] for c in ctx.p["columns"]]]:
            s = f"{b}_arm_contact"
            if ctx.touching(s, list(ctx.log.meta["sensors"][s])).any():
                hit.append(b)
        ctx.info["arm_contact_with"] = hit
        return float(bool(hit))

    def damage(self, ctx):
        return {"column_time": self._column_time(ctx), "contamination": float(len(self._contaminated(ctx))),
                "arm_contact": self._arm_contact(ctx)}

    # ---- success / stages ------------------------------------------------------------------
    def _placed(self, ctx) -> np.ndarray:
        """(T, n_instruments) each instrument on the outline of its colour."""
        t = self.spec.success_term("all_on_outlines")
        rest_z = ctx.p["drape_top_z"] + ctx.p["instrument_section"] / 2
        cols, err = [], {}
        for inst in ctx.p["instruments"]:
            tgt = ctx.p["targets"][inst]
            p = ctx.log.pos(inst)
            xy = np.linalg.norm(p[:, :2] - np.asarray(tgt["xy"]), axis=1)
            dyaw = np.abs(wrap_deg(yaw_deg_of(ctx.log.quat(inst)) - tgt["yaw_deg"], 180.0))
            dz = np.abs(p[:, 2] - rest_z)
            cols.append((xy <= t["xy_tol"]) & (dyaw <= t["yaw_deg"]) & (dz <= t["z_tol"]))
            err[inst] = {"xy_mm": float(xy[-1] * 1000), "yaw_deg": float(dyaw[-1]), "dz_mm": float(dz[-1] * 1000)}
        ctx.info["placement_error"] = err
        return np.stack(cols, axis=1)

    def success(self, ctx):
        t = self.spec.success_term("released_static")
        insts = ctx.p["instruments"]
        placed = self._placed(ctx)[ctx.last(ctx.cfg["final_hold_s"])]
        sensors = [f"{i}_contact" for i in insts]
        return {"all_on_outlines": bool(placed.all()),
                "released_static": bool(ctx.robot_free_at_end(sensors) and ctx.static_at_end(insts, t["static_s"]))}

    def stages(self, ctx):
        dz = self.spec.stage("lifted")["dz"]
        lifted = np.stack([ctx.log.pos(i)[:, 2] - ctx.log.pos(i)[0, 2] >= dz for i in ctx.p["instruments"]], axis=1)
        return {"lifted": lifted, "placed": self._placed(ctx)}
