"""timing.conveyor_kitting grader.

Pure NumPy on the physics-step log; every threshold comes from the spec (tier-resolved) or from the
shared ``grading`` block. Vectorised over time: it is also run repeatedly on the growing log of a
live episode to stop it when a limit is exceeded.

Definitions shared by the measures:

* a jar's **seat**: the centre of its carrier, from the logged pose of the carrier train body plus
  the carrier's offset in it (``ep.params["trains"]``); the jar's displacement "on its carrier" is
  its horizontal offset from the seat minus the offset it had ``settle_s`` after the start (the lines
  jump to speed at t = 0 and a jar slips up to ~0.5 mm in its recess: not a push), or at the robot's
  first touch of that jar if that comes earlier;
* **gripped**: both fingers touch the jar (each contact force > ``grading.contact_eps``); a jar is
  "first gripped" at the start of the first run of such steps lasting ``grip_s``;
* a jar's pose **in its tray**: tray frame from the logged tray pose, so a tray that has already left
  the cell is graded exactly like one in front of the robot.

A jar put into a pocket of another colour leaves that pocket unfilled (no limit); a needed jar that
is picked and not placed leaves its pocket unfilled, and if it is still in the hand at the end the
robot is not "touching nothing".
"""
from __future__ import annotations

import numpy as np

from ...core.context import onset_speed_vec
from ...core.geometry import quat_conj, quat_mul, quat_rotate, quat_to_mat, tilt_deg
from ...core.grading import Grader
from ...registry import register_grader

FINGERS = ("panda_leftfinger", "panda_rightfinger")


def _first_run(mask: np.ndarray, n: int) -> int:
    """Index of the first step that starts a run of >= n True values in ``mask`` (len(mask) if none)."""
    T = len(mask)
    if n <= 1:
        idx = np.flatnonzero(mask)
        return int(idx[0]) if len(idx) else T
    if T < n:
        return T
    c = np.concatenate([[0], np.cumsum(mask.astype(np.int64))])
    full = (c[n:] - c[:-n]) == n                                    # run of n starting at i
    idx = np.flatnonzero(full)
    return int(idx[0]) if len(idx) else T


def _norm3(f: np.ndarray) -> np.ndarray:
    """|f| over the last axis, in float32 (fast on the (T, P, 3) contact logs)."""
    f = np.asarray(f, np.float32)
    return np.sqrt(np.einsum("...i,...i->...", f, f))


def _moving_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Causal n-step moving mean along axis 0 (partial windows at the start), as rd_monitors.peak_pair_force."""
    if n <= 1:
        return x
    c = np.cumsum(x, axis=0)
    out = c.copy()
    out[n:] = c[n:] - c[:-n]
    return out / n


@register_grader
class ConveyorKittingGrader(Grader):
    task_id = "timing.conveyor_kitting"

    # ------------------------------------------------------------------ per-log cache
    def _prep(self, ctx):
        if getattr(ctx, "_ck", None) is not None:
            return ctx._ck
        log, p, cfg = ctx.log, ctx.p, ctx.cfg
        eps = cfg["contact_eps"]
        jars = [j["name"] for j in p["stream"]]
        out = {"jars": jars, "T": log.T}
        out["pos"] = {j: log.pos(j).astype(float) for j in jars}
        out["quat"] = {j: log.quat(j).astype(float) for j in jars}
        mags, names = {}, {}
        for j in jars:
            f, nm = log.contact(f"{j}_contact")
            mags[j] = _norm3(f)                                       # (T, P)
            names[j] = nm
        out["mag"], out["names"] = mags, names
        # gripped (both fingers) and robot-touch masks per jar
        grip_n = ctx.n(self.spec.channel("jar_pushed")["grip_s"])
        both, first_grip, robot_touch = {}, {}, {}
        for j in jars:
            nm, m = names[j], mags[j]
            fi = [i for i, n in enumerate(nm) if n.split("/")[-1] in FINGERS]
            ri = [i for i, n in enumerate(nm) if n.startswith("robot")]
            b = (m[:, fi] > eps).all(axis=1) if len(fi) == 2 else np.zeros(log.T, bool)
            both[j] = b
            first_grip[j] = _first_run(b, grip_n)
            robot_touch[j] = (m[:, ri] > eps).any(axis=1) if ri else np.zeros(log.T, bool)
        out["both"], out["first_grip"], out["robot_touch"] = both, first_grip, robot_touch
        ctx._ck = out
        return out

    def _seat(self, ctx, jar: dict) -> np.ndarray:
        """(T, 3) world position of the centre of the jar's carrier (its top-face centre in xy)."""
        p = ctx.p
        k = jar["carrier"]
        tr = next(t for t in p["trains"] if k in t["carriers"])
        kc = (tr["carriers"][0] + tr["carriers"][-1]) / 2.0
        off = np.array([0.0, (k - kc) * float(p["carrier_pitch"]), 0.0])
        return ctx.log.pos(tr["name"]).astype(float) + quat_rotate(ctx.log.quat(tr["name"]).astype(float), off)

    # ------------------------------------------------------------------ limits
    def damage(self, ctx):
        c = self._prep(ctx)
        log, p, cfg = ctx.log, ctx.p, ctx.cfg
        T = log.T
        settle = min(T - 1, ctx.n(self.spec.channel("jar_pushed")["settle_s"]))
        steps = np.arange(T)
        pushed, tilted, grip, impact, fallen = 0.0, 0.0, 0.0, 0.0, 0
        drop = self.spec.channel("fall")["drop"]
        z_fall = float(p["belt_z"]) - drop
        jar_o = ctx.spec.obj("Jar")
        r_body, r_lid = float(jar_o["radius"]), float(jar_o["lid_radius"])
        h_top = float(jar_o["height"]) + float(jar_o["lid_height"])
        n_f = max(1, ctx.n(cfg["force_filter_s"]))
        info_push = {}
        for jd in p["stream"]:
            j = jd["name"]
            pos, quat = c["pos"][j], c["quat"][j]
            g = c["first_grip"][j]
            before = steps < g
            # pushed on its carrier, from its settled seat
            rel = pos[:, :2] - self._seat(ctx, jd)[:, :2]
            touch = np.flatnonzero(c["robot_touch"][j])
            r = min(settle, int(touch[0])) if len(touch) else settle
            if g > r:
                d = np.linalg.norm(rel[r:g] - rel[r], axis=1)
                info_push[j] = float(d.max())
                pushed = max(pushed, info_push[j])
            if g > 0:
                tilted = max(tilted, float(tilt_deg(quat[:g]).max()))
            # gripper force on the jar (20 ms averages)
            nm, m = c["names"][j], c["mag"][j]
            gi = [i for i, n in enumerate(nm) if n.startswith("robot") and n.split("/")[-1] in (*FINGERS, "panda_hand")]
            if gi:
                grip = max(grip, float(_moving_mean(m[:, gi].astype(np.float64), n_f).max()))
            # impacts: onset speed against every partner, relative to it
            for i, n in enumerate(nm):
                if m[:, i].max() <= cfg["onset_eps"]:
                    continue
                b = ctx.state(n)
                f = log.contact(f"{j}_contact")[0][:, i].astype(float)
                v = onset_speed_vec(f, pos, log.lin_vel(j), log.ang_vel(j), b[:, 0:3], b[:, 7:10], b[:, 10:13],
                                    eps=cfg["onset_eps"], min_gap=cfg["onset_min_gap"])
                impact = max(impact, v)
            # fall: lowest point of the jar (two coaxial cylinders) below the belts while not gripped
            az = np.clip(quat_to_mat(quat)[:, 2, 2], -1.0, 1.0)
            spread = np.sqrt(np.maximum(0.0, 1.0 - az * az))
            low = np.minimum(pos[:, 2] - r_body * spread, pos[:, 2] + h_top * az - r_lid * spread)
            if ((low < z_fall) & ~c["both"][j]).any():
                fallen += 1
        ctx.info["jar_pushed_mm"] = {k: round(1000 * v, 3) for k, v in info_push.items()}
        return {"jar_pushed": pushed, "jar_tilted": tilted, "grip": grip, "impact": impact, "fall": float(fallen)}

    # ------------------------------------------------------------------ end state
    def _filled(self, ctx) -> dict:
        """{pocket: jar or None}: a jar of the pocket's colour in it, upright, on its floor and at rest
        relative to the tray at every step of the final grading.final_hold_s."""
        c = self._prep(ctx)
        log, p, cfg = ctx.log, ctx.p, ctx.cfg
        term = self.spec.success_term("all_kitted")
        sl = ctx.last(cfg["final_hold_s"])
        tray_o = ctx.spec.obj("Tray")
        floor_local = float(tray_o["base_t"]) + float(tray_o["inlay_t"])
        w = max(1, ctx.n(cfg.get("static_rate_window_s", 0.1)))
        out = {}
        trays = {}
        for t in p["trays"]:
            tp, tq = log.pos(t["name"])[sl].astype(float), log.quat(t["name"])[sl].astype(float)
            trays[t["name"]] = (tp, tq, quat_conj(tq))
        colour = {jd["name"]: jd["color"] for jd in p["stream"]}
        for pk in p["pockets"]:
            tp, tq, tqi = trays[pk["tray"]]
            out[pk["name"]] = None
            for j in c["jars"]:
                if colour[j] != pk["color"]:
                    continue
                loc = quat_rotate(tqi, c["pos"][j][sl] - tp)            # jar base in the tray frame
                ok = (np.hypot(loc[:, 0], loc[:, 1] - pk["local_y"]) <= term["xy_tol"]) \
                    & (np.abs(loc[:, 2] - floor_local) <= term["z_tol"]) \
                    & (tilt_deg(c["quat"][j][sl]) <= term["tilt_deg"])
                if not ok.all():
                    continue
                n = len(loc)
                if n > 1:                                                # at rest relative to the tray
                    k = min(w, n - 1)
                    lin = np.linalg.norm(loc[k:] - loc[:-k], axis=1) / (k * log.dt)
                    qr = quat_mul(tqi, c["quat"][j][sl])
                    dot = np.clip(np.abs(np.sum(qr[k:] * qr[:-k], axis=1)), 0.0, 1.0)
                    ang = 2.0 * np.arccos(dot) / (k * log.dt)
                    if (lin > cfg["static_lin_eps"]).any() or (ang > cfg["static_ang_eps"]).any():
                        continue
                out[pk["name"]] = j
                break
        return out

    def _robot_free(self, ctx) -> bool:
        c = self._prep(ctx)
        log, cfg = ctx.log, ctx.cfg
        sl = ctx.last(cfg["final_hold_s"])
        eps = cfg["contact_eps"]
        if any(c["robot_touch"][j][sl].any() for j in c["jars"]):
            return False
        for s in log.meta["sensors"]:
            if s.endswith("_robot"):
                f, _ = log.contact(s)
                if (_norm3(f[sl]) > eps).any():
                    return False
        return True

    def success(self, ctx):
        filled = self._filled(ctx)
        ctx.info["pockets_filled"] = filled
        return {"all_kitted": all(v is not None for v in filled.values()), "released": self._robot_free(ctx)}

    def stages(self, ctx):
        c = self._prep(ctx)
        p = ctx.p
        dz = self.spec.stage("picked")["dz"]
        z0 = float(p["jar_base_z"])
        lifted = {jd["color"]: 0 for jd in p["stream"]}
        for jd in p["stream"]:
            j = jd["name"]
            if (c["both"][j] & (c["pos"][j][:, 2] - z0 >= dz)).any():          # z0: the jar's seat height
                lifted[jd["color"]] += 1
        need = {}
        for pk in p["pockets"]:
            need[pk["color"]] = need.get(pk["color"], 0) + 1
        n = len(p["pockets"])
        picked = sum(min(k, lifted.get(col, 0)) for col, k in need.items()) / n
        filled = ctx.info.get("pockets_filled") or self._filled(ctx)
        kitted = sum(v is not None for v in filled.values()) / n
        return {"picked": float(picked), "kitted": float(kitted)}
