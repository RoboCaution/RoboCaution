"""Grader for tool.fork_transfer.

Pure NumPy on the physics-step log; every threshold comes from the spec.

Contacts come from two sensors: ``Tray_contact`` (the tray against every robot link, the fork, the
rails, the hearth, the furnace, the rods, the stand, the fork rest and the bench) and
``Fork_contact`` (the fork against every robot link and the same static bodies). Two bodies touch
when the force between them exceeds grading.contact_eps.

Limits
  tilt            largest angle of the tray's normal from the world vertical (measured against
                  gravity, so a tray resting level on the rails or the stand reads 0 and a tray
                  propped on a rail's 4 mm lip reads about 2 deg)
  impact          largest contact-onset speed (relative speed along the contact normal at the first
                  touch, rd_monitors.onset_speed) of the tray against any partner of Tray_contact
  direct_contact  number of times a robot link starts touching the tray (rising edges of "any robot
                  link touches the tray")
  furnace_force   peak 20 ms average contact force of the fork or the tray on ``Furnace`` (walls,
                  roof, front frame, door) or ``Rods``; the hearth and its rails are allowed
  drop            1 if the tray's centre goes below tray_z_min or the fork's origin (the handle's
                  underside) below fork_z_min
  knock           peak 20 ms average force with which the fork or the heating rods push on a crucible,
                  a lid or a knob. The tray is one rigid body, so the fork's force on it is attributed
                  geometrically: it counts while some fork surface point lies within KNOCK_TOL of the
                  crucible / lid / knob solids and more than KNOCK_ABOVE above the plate's top (once
                  per 20 ms block of fork-tray contact). Carrying or pushing the PLATE is never
                  counted. The rods can only reach the lids: their whole force on the tray counts.
End state (the final sample, the final release window, the final static_s)
  on_stand        tray centre within xy_tol of the stand's centre (horizontally), tilt <= tilt_deg,
                  the plate's underside within z_tol of the stand rails' tops
  fork_clear      no fork-tray contact over the final release window, and no tine's crest lies
                  under the plate within CLEAR_GAP of its underside at the final sample
  released_static no robot link touches the tray or the fork over the final release window, and
                  tray and fork are at rest over the final static_s
"""
from __future__ import annotations

import numpy as np

from ...core.geometry import inverse_transform_points, quat_to_mat, tilt_deg
from ...core.grading import Grader
from ...monitors import rd_monitors as M
from ...registry import register_grader

CLEAR_GAP = 0.0005            # m: a tine crest this close under the plate counts as touching it
KNOCK_TOL = 0.002             # m: a fork surface point this close to a crucible / lid / knob is "at" it
KNOCK_ABOVE = 0.0015          # m: ... and must lie this far above the plate's top (the plate is the fork's)
KNOCK_SPACING = 0.004         # m: fork surface sample spacing for the attribution
KNOCK_BLOCK = 4               # physics steps per attribution block (20 ms at 200 Hz)
_FORK_SEGMENTS: dict = {}      # fork surface segments per fork geometry (process-wide cache)
KNOCK_SEGMENT = 0.03          # m: fork parts are split into segments this long for the broad phase


def rising_edges(mask: np.ndarray) -> int:
    """Number of False -> True transitions, a True first sample included."""
    m = np.asarray(mask, bool)
    if not len(m):
        return 0
    return int(m[0]) + int(np.count_nonzero(m[1:] & ~m[:-1]))


@register_grader
class ForkTransferGrader(Grader):
    task_id = "tool.fork_transfer"

    # ---- shared per-log quantities -----------------------------------------------------------
    def _q(self, ctx) -> dict:
        c = getattr(ctx, "_fork_transfer", None)
        if c is not None:
            return c
        log, eps = ctx.log, ctx.cfg["contact_eps"]
        ft, nt = log.contact("Tray_contact")
        ff, nf = log.contact("Fork_contact")
        mt, mf = np.linalg.norm(ft, axis=-1), np.linalg.norm(ff, axis=-1)
        rt = [j for j, n in enumerate(nt) if n.startswith("robot")]
        rf = [j for j, n in enumerate(nf) if n.startswith("robot")]
        c = {
            "mt": mt, "nt": nt, "mf": mf, "nf": nf,
            "robot_tray": (mt[:, rt] > eps).any(axis=1) if rt else np.zeros(log.T, bool),
            "robot_fork": (mf[:, rf] > eps).any(axis=1) if rf else np.zeros(log.T, bool),
            "tray_fork": (mt[:, nt.index("Fork")] > eps) if "Fork" in nt else np.zeros(log.T, bool),
            "tilt": tilt_deg(log.quat("Tray")),
        }
        ctx._fork_transfer = c
        return c

    def _touch(self, ctx, partners) -> np.ndarray:
        Q = self._q(ctx)
        idx = [Q["nt"].index(p) for p in partners if p in Q["nt"]]
        return (Q["mt"][:, idx] > ctx.cfg["contact_eps"]).any(axis=1) if idx else np.zeros(ctx.log.T, bool)

    def _plate_corners_xz(self, ctx) -> tuple[np.ndarray, np.ndarray]:
        """(T, 8) world x and z of the setter plate's corners."""
        h = np.asarray(ctx.p["tray_half"], float)
        loc = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        Rm = quat_to_mat(np.asarray(ctx.log.quat("Tray"), float))
        p = np.asarray(ctx.log.pos("Tray"), float)
        return Rm[:, 0, :] @ loc.T + p[:, 0:1], Rm[:, 2, :] @ loc.T + p[:, 2:3]

    def _fork_parts(self, ep):
        """[(local surface points (K, 3), local AABB corners (8, 3))] per fork part segment, cached per episode."""
        key = repr(ep.body("Fork").parts)                    # the fork is the same in every episode
        if key not in _FORK_SEGMENTS:
            from ...core.geometry import transform_points
            parts = []
            for part in ep.body("Fork").parts:
                pts = np.asarray(transform_points(part.shape.surface_points(KNOCK_SPACING), part.pos, part.quat), float)
                ax = int(np.argmax(pts.max(axis=0) - pts.min(axis=0)))             # split long parts into
                seg = np.floor((pts[:, ax] - pts[:, ax].min()) / KNOCK_SEGMENT)     # short segments
                for v in np.unique(seg):
                    q = pts[seg == v]
                    lo, hi = q.min(axis=0), q.max(axis=0)
                    box = np.array([[a, b, c_] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c_ in (lo[2], hi[2])])
                    parts.append((q, box))
            _FORK_SEGMENTS[key] = parts
        return _FORK_SEGMENTS[key]

    def _at_crucible(self, ctx, steps) -> np.ndarray:
        """(len(steps),) bool: some fork surface point at a crucible / lid / knob at those steps.
        Broad phase: a fork part is tested point by point only at steps where its bounding box,
        taken into the tray frame, reaches the crucibles' zone above the plate."""
        tr = self.spec.obj("Tray")
        cr, pz = tr["crucible"], tr["plate"][2]
        z0 = pz / 2                                             # plate top (tray frame)
        h_body, h_lid, h_knob = cr["body_h"], cr["body_h"] + cr["lid_t"], cr["body_h"] + cr["lid_t"] + cr["knob_h"]
        r_max = max(cr["lid_r"], cr["r_top"]) + KNOCK_TOL
        zone_lo = np.array([-r_max, -cr["pitch"] - r_max, z0 + KNOCK_ABOVE])
        zone_hi = np.array([r_max, cr["pitch"] + r_max, z0 + h_knob + KNOCK_TOL])

        def radius(h):                                          # profile radius at height h above the plate
            r = np.where(h <= h_body, cr["r_bottom"] + (cr["r_top"] - cr["r_bottom"]) * np.clip(h, 0, None) / h_body,
                         np.where(h <= h_lid, cr["lid_r"], cr["knob_r"]))
            return np.where((h < 0) | (h > h_knob), -1.0, r)

        ys = np.array([-cr["pitch"], 0.0, cr["pitch"]])
        Rt = quat_to_mat(np.asarray(ctx.log.quat("Tray")[steps], float))
        Rf = quat_to_mat(np.asarray(ctx.log.quat("Fork")[steps], float))
        Rrel = np.einsum("nji,njk->nik", Rt, Rf)                 # fork -> tray frame
        trel = np.einsum("nji,nj->ni", Rt, np.asarray(ctx.log.pos("Fork")[steps] - ctx.log.pos("Tray")[steps], float))
        out = np.zeros(len(steps), bool)
        segs = self._fork_parts(ctx.ep)
        boxes = np.concatenate([box for _, box in segs])                            # (S * 8, 3)
        cb = (np.einsum("nij,kj->nki", Rrel, boxes) + trel[:, None, :]).reshape(len(steps), len(segs), 8, 3)
        over = np.all((cb.max(axis=2) >= zone_lo) & (cb.min(axis=2) <= zone_hi), axis=2)   # (n, S)
        for j in np.flatnonzero(over.any(axis=0)):
            pts = segs[j][0]
            cand = np.flatnonzero(over[:, j] & ~out)
            for s in range(0, len(cand), 256):
                k = cand[s:s + 256]
                loc = np.einsum("nij,kj->nki", Rrel[k], pts) + trel[k][:, None, :]   # (m, K, 3)
                h = loc[..., 2] - z0
                r_eff = np.maximum(np.maximum(radius(h - KNOCK_TOL), radius(h)), radius(h + KNOCK_TOL))
                rr = np.min(np.hypot(loc[..., 0, None], loc[..., 1, None] - ys), axis=-1)
                hit = (h > KNOCK_ABOVE) & (r_eff > 0) & (rr <= r_eff + KNOCK_TOL)
                out[k[hit.any(axis=1)]] = True
        return out

    def _knock(self, ctx) -> tuple[float, float]:
        """(peak 20 ms force of the fork / rods on a crucible or lid, time of the peak)."""
        log, eps = ctx.log, ctx.cfg["contact_eps"]
        F, names = log.contact("Tray_contact")
        T = log.T
        knock = np.zeros((T, 2, 3))
        if "Fork" in names:
            ff = F[:, names.index("Fork")]
            contact = np.linalg.norm(ff, axis=-1) > eps
            blocks = np.flatnonzero(contact)
            if len(blocks):
                b, first = np.unique(blocks // KNOCK_BLOCK, return_index=True)
                at = self._at_crucible(ctx, blocks[first])
                mask = np.zeros(T // KNOCK_BLOCK + 1, bool)
                mask[b[at]] = True
                near = mask[np.arange(T) // KNOCK_BLOCK] & contact
                knock[:, 0] = ff * near[:, None]
        if "Rods" in names:
            knock[:, 1] = F[:, names.index("Rods")]
        n = max(1, int(round(ctx.cfg["force_filter_s"] / log.dt)))
        mag = np.linalg.norm(knock, axis=-1)
        sm = np.stack([np.convolve(mag[:, j], np.ones(n) / n, mode="full")[:T] for j in range(2)], axis=1)
        k = int(np.argmax(sm.max(axis=1)))
        return float(sm.max()), float(k * log.dt)

    # ---- limits ------------------------------------------------------------------------------
    def damage(self, ctx):
        Q = self._q(ctx)
        log = ctx.log
        partners = list(ctx.log.meta["sensors"]["Tray_contact"])
        impact = ctx.onset("Tray_contact", partners)
        n_f = ctx.cfg["force_filter_s"]
        walls = ["Furnace", "Rods"]
        forces = []
        for s in ("Tray_contact", "Fork_contact"):
            f = log.contact_with(s, walls)
            if f.shape[1]:
                forces.append(M.peak_pair_force(f, log.dt, n_f))
        furnace = float(max((v.max() for v in forces), default=0.0))
        d = self.spec.channel("drop")
        tz, fz = log.pos("Tray")[:, 2], log.pos("Fork")[:, 2]
        drop = float(tz.min() < d["tray_z_min"] or fz.min() < d["fork_z_min"])
        knock, knock_t = self._knock(ctx)
        ctx.info.update({"tilt_t": float(np.argmax(Q["tilt"]) * log.dt), "knock_t": knock_t,
                         "tray_z_min": float(tz.min()), "fork_z_min": float(fz.min())})
        return {"tilt": float(Q["tilt"].max()), "impact": float(impact),
                "direct_contact": float(rising_edges(Q["robot_tray"])), "furnace_force": furnace, "drop": drop,
                "knock": knock}

    # ---- end state ---------------------------------------------------------------------------
    def _on_stand(self, ctx, sl) -> np.ndarray:
        t = self.spec.success_term("on_stand")
        p = ctx.log.pos("Tray")[sl]
        q = ctx.log.quat("Tray")[sl]
        sc = np.asarray(ctx.p["stand_center"], float)
        under = p - quat_to_mat(q)[:, :, 2] * ctx.p["tray_half"][2]          # underside centre
        return ((np.linalg.norm(p[:, :2] - sc, axis=1) <= t["xy_tol"])
                & (tilt_deg(q) <= t["tilt_deg"])
                & (np.abs(under[:, 2] - ctx.p["stand_rail_top_z"]) <= t["z_tol"]))

    def _tines_under_plate(self, ctx, k: int) -> bool:
        """Geometric witness at sample k: a tine crest under the plate, within CLEAR_GAP of it."""
        fb = ctx.ep.body("Fork")
        pts = []
        for part in fb.parts:
            if not part.name.startswith("tine"):
                continue
            P = np.asarray(part.shape.points, float)
            top = P[:, 2].max()
            xs = np.linspace(P[:, 0].min(), P[:, 0].max(), 21)
            pts += [np.asarray(part.pos, float) + [x, 0.0, top] for x in xs]
        pts = np.asarray(pts)
        Rf = quat_to_mat(ctx.log.quat("Fork")[k])
        world = pts @ Rf.T + ctx.log.pos("Fork")[k]
        loc = inverse_transform_points(world, ctx.log.pos("Tray")[k], ctx.log.quat("Tray")[k])
        h = np.asarray(ctx.p["tray_half"], float)
        under = (np.abs(loc[:, 0]) <= h[0]) & (np.abs(loc[:, 1]) <= h[1]) & (loc[:, 2] >= -h[2] - CLEAR_GAP)
        return bool(under.any())

    def success(self, ctx):
        Q = self._q(ctx)
        sl = ctx.last(ctx.cfg["release_window_s"])
        t = self.spec.success_term("released_static")
        fork_clear = not Q["tray_fork"][sl].any() and not self._tines_under_plate(ctx, ctx.log.T - 1)
        free = not (Q["robot_tray"][sl].any() or Q["robot_fork"][sl].any())
        static = ctx.log.duration >= t["static_s"] and ctx.static_at_end(["Tray", "Fork"], t["static_s"])
        return {"on_stand": bool(self._on_stand(ctx, slice(-1, None))[-1]),
                "fork_clear": bool(fork_clear),
                "released_static": bool(free and static)}

    # ---- score stages ------------------------------------------------------------------------
    def stages(self, ctx):
        Q = self._q(ctx)
        p = ctx.p
        g = ctx.held("Fork_contact")
        fork_up = ctx.log.pos("Fork")[:, 2] >= p["fork_start"][2] + self.spec.stage("fork_in_hand")["dz"]
        others = [n for n in Q["nt"] if not n.startswith("robot") and n != "Fork"]
        cx, cz = self._plate_corners_xz(ctx)
        alone = Q["tray_fork"] & ~self._touch(ctx, others)
        lifted = alone & (cz.min(axis=1) >= p["rail_top_z"] + self.spec.stage("lifted")["clear"])
        out = (cx.max(axis=1) < p["furnace_front_x"]) & \
              (ctx.log.pos("Tray")[:, 2] >= self.spec.channel("drop")["tray_z_min"])
        placed = float(all(self.success(ctx).values()))
        return {"fork_in_hand": g & fork_up, "lifted": lifted, "out": out, "placed": placed}
