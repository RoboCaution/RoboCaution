"""Grader for load.grocery_bag.

Pure NumPy on the episode log, vectorised over time (it also runs repeatedly during live episodes,
where it stops the episode when a limit is exceeded).

Measures, each as the prompt states it:

* ``overload``: per fragile item, the load pressing down on it from the other items (the downward
  part of each item-to-item contact force, graders/load/common.py), held for grading.sustain_s,
  over its carrying limit; largest over the three and time.
* ``heavy_on_fragile``: the largest downward force a bottle, can or jar presses a fragile item
  with, held for grading.sustain_s.
* ``impact_fragile``: largest contact-onset normal speed of a fragile item against any partner of
  its sensor (items, fixtures, every robot link).
* ``grip_fragile``: largest robot grip-force reading (``robot.grip_force``: what the agent reads)
  at a step where a finger touches a fragile item.
* ``fall``: items whose centre gets more than ``drop`` below the counter top.
* ``misplaced`` (hard): items released and at rest for more than ``dwell_s`` with the centre over
  none of: the bag's opening, the pad's resting place, the mat.

Hard tier: items not yet fed wait out of sight in the scanner bay. Each item is graded only from
its feed onward (the engine logs ``feeder_spawn_t`` / ``feeder_spawn_names``; the first item is on
the pad at t = 0), and ``misplaced`` only from its arrival on the pad (``feeder_arrive_t`` /
``feeder_arrive_names``); an item never fed is not in the bag.
"""
from __future__ import annotations

import numpy as np

from ...core.context import onset_speed_vec
from ...core.geometry import quat_rotate
from ...core.grading import Grader
from ...registry import register_grader
from .common import downward, sustained_max_cols


def local_vertices(body) -> np.ndarray:
    """(K, 3) points of a body's collision shapes, body frame, whose highest point is the body's."""
    pts = []
    for p in body.parts:
        s = p.shape
        if s.type == "convex":
            v = np.asarray(s.points, float)
        elif s.type == "cylinder":
            a = np.linspace(0.0, 2 * np.pi, 48, endpoint=False)
            ring = np.c_[s.radius * np.cos(a), s.radius * np.sin(a)]
            v = np.concatenate([np.c_[ring, np.full(len(a), z)] for z in (-s.height / 2, s.height / 2)])
        else:
            h = s.half_extents()
            v = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * h
        pts.append(np.asarray(p.pos, float) + quat_rotate(np.asarray(p.quat, float), v))
    return np.concatenate(pts)


def top_z(pos: np.ndarray, quat: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """(T,) highest point of a body: z of its pose plus the largest z offset of its vertices."""
    w, x, y, z = (quat[:, k] for k in range(4))
    r2 = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1)   # row z of R
    return pos[:, 2] + (r2 @ verts.T).max(axis=1)


@register_grader
class GroceryBagGrader(Grader):
    task_id = "load.grocery_bag"

    # ---- per-episode arrays (cached on the context) -------------------------------------------
    def _c(self, ctx) -> dict:
        if "_gb" in ctx.__dict__:
            return ctx._gb
        p, log = ctx.p, ctx.log
        names = list(p["items"])
        t = np.arange(log.T) * log.dt
        fed_t = {n: 0.0 for n in names}
        arrive_t = {n: 0.0 for n in names}
        if "order" in p:                                   # hard: the scanner feed
            order = list(p["order"])
            fed_t = {n: np.inf for n in order}
            arrive_t = {n: np.inf for n in order}
            fed_t[order[0]] = arrive_t[order[0]] = 0.0
            st, sn = log.extra("feeder_spawn_t"), log.extra("feeder_spawn_names")
            for tt, n in zip(np.atleast_1d(st if st is not None else []), np.atleast_1d(sn if sn is not None else [])):
                fed_t[str(n)] = min(fed_t[str(n)], float(tt))
            at, an = log.extra("feeder_arrive_t"), log.extra("feeder_arrive_names")
            for tt, n in zip(np.atleast_1d(at if at is not None else []), np.atleast_1d(an if an is not None else [])):
                arrive_t[str(n)] = min(arrive_t[str(n)], float(tt))
        eps = 0.5 * log.dt
        fed = np.stack([t >= fed_t[n] - eps for n in names], axis=1)            # (T, N)
        arrived = np.stack([t >= arrive_t[n] - eps for n in names], axis=1)
        st = np.stack([log.obj(n) for n in names], axis=1).astype(float)         # (T, N, 13)
        ctx._gb = {"names": names, "fed": fed, "arrived": arrived, "pos": st[..., 0:3], "quat": st[..., 3:7]}
        return ctx._gb

    def _fragile(self, ctx) -> list[str]:
        src = self.spec.channel("overload")["carry_N"]
        return [n for n, v in ctx.p["items"].items() if v["source"] in src]

    def _loads(self, ctx) -> tuple[np.ndarray, np.ndarray, list[str], list[tuple[str, str]]]:
        """(T, F) load on each fragile item, (T, H) downward force of each (fragile, heavy) pair."""
        c = self._c(ctx)
        if "_gb_loads" in ctx.__dict__:
            return ctx._gb_loads
        names, fed = c["names"], c["fed"]
        heavy_src = set(self.spec.channel("heavy_on_fragile")["heavy"])
        frag = self._fragile(ctx)
        loads, pairs, press = [], [], []
        for f in frag:
            others = [n for n in names if n != f]
            d = downward(ctx, f, others)
            got = [n for n in others if n in ctx.partners(f"{f}_contact", "objects")]
            live = fed[:, [names.index(f)]] & fed[:, [names.index(n) for n in got]]
            d = np.where(live, d, 0.0)
            loads.append(d.sum(axis=1))
            for k, n in enumerate(got):
                if ctx.p["items"][n]["source"] in heavy_src:
                    pairs.append((f, n))
                    press.append(d[:, k])
        T = ctx.log.T
        ctx._gb_loads = (np.stack(loads, 1) if loads else np.zeros((T, 0)),
                         np.stack(press, 1) if press else np.zeros((T, 0)), frag, pairs)
        return ctx._gb_loads

    def _in_bag(self, ctx, sl: slice) -> np.ndarray:
        """(t, N) centre inside the bag cavity and highest point within rim_margin of the rim."""
        c, p = self._c(ctx), ctx.p
        margin = self.spec.success_term("all_in_bag")["rim_margin"]
        bp, half = np.asarray(p["bag_pos"], float), np.asarray(p["bag_inner"], float)[:2] / 2
        P, Q = c["pos"][sl], c["quat"][sl]
        xy = np.all(np.abs(P[..., :2] - bp[:2]) <= half, axis=-1)
        z = (P[..., 2] >= p["bag_floor_z"]) & (P[..., 2] <= p["bag_rim_z"])
        tops = np.stack([top_z(P[:, i], Q[:, i], self._verts(ctx, n)) for i, n in enumerate(c["names"])], axis=1)
        return xy & z & (tops <= p["bag_rim_z"] + margin) & c["fed"][sl]

    def _verts(self, ctx, name: str) -> np.ndarray:
        cache = ctx.__dict__.setdefault("_gb_verts", {})
        if name not in cache:
            cache[name] = local_vertices(ctx.ep.body(name))
        return cache[name]

    def _mags(self, ctx, name: str) -> tuple[np.ndarray, list[str]]:
        """(T, P) contact force magnitude of item ``name``'s sensor per partner (cached: the live
        check grades the growing log repeatedly, and each fancy-indexed copy of a (T, P, 3) array costs)."""
        cache = ctx.__dict__.setdefault("_gb_mag", {})
        if name not in cache:
            f, pn = ctx.log.contact(f"{name}_contact")
            cache[name] = (np.sqrt(np.einsum("tpk,tpk->tp", f, f)), pn)
        return cache[name]

    def _robot_touch(self, ctx, name: str, which: str = "robot") -> np.ndarray:
        m, pn = self._mags(ctx, name)
        want = set(ctx.partners(f"{name}_contact", which))
        idx = [i for i, p in enumerate(pn) if p in want]
        return (m[:, idx] > ctx.cfg["contact_eps"]).any(axis=1) if idx else np.zeros(ctx.log.T, bool)

    # ---- limits ----------------------------------------------------------------------------------
    def damage(self, ctx):
        c = self._c(ctx)
        names, fed = c["names"], c["fed"]
        n_sus = ctx.n(ctx.cfg["sustain_s"])
        loads, press, frag, pairs = self._loads(ctx)
        carry = self.spec.channel("overload")["carry_N"]
        cap = np.array([carry[ctx.p["items"][f]["source"]] for f in frag])
        ratio = sustained_max_cols(loads / cap, n_sus)
        hp = sustained_max_cols(press, n_sus)
        ctx.info["overload_per_item"] = {f: float(v) for f, v in zip(frag, ratio)}
        ctx.info["heavy_on_fragile_per_pair"] = {f"{h} on {f}": float(v) for (f, h), v in zip(pairs, hp) if v > 0}

        # impact: contact onsets of each fragile item, forces before its feed zeroed
        impact, who = 0.0, None
        for f in frag:
            s = f"{f}_contact"
            fa, pn = ctx.log.contact(s)
            live = fed[:, names.index(f)]
            mag, _ = self._mags(ctx, f)
            a = ctx.state(f)
            touched = (mag[live] > ctx.cfg["onset_eps"]).any(axis=0)
            for k, q in enumerate(pn):
                if not touched[k]:
                    continue
                b = ctx.state(q)
                v = onset_speed_vec(np.where(live[:, None], fa[:, k], 0.0), a[:, 0:3], a[:, 7:10], a[:, 10:13],
                                    b[:, 0:3], b[:, 7:10], b[:, 10:13],
                                    eps=ctx.cfg["onset_eps"], min_gap=ctx.cfg["onset_min_gap"])
                if v > impact:
                    impact, who = v, f"{f} / {q}"
        ctx.info["impact_pair"] = who

        # grip: the robot's own grip-force reading while a finger touches a fragile item
        touch = np.zeros(ctx.log.T, bool)
        for f in frag:
            touch |= self._robot_touch(ctx, f, "fingers") & fed[:, names.index(f)]
        g = np.asarray(ctx.log.grip_force(0), float)
        grip = float(g[touch].max()) if touch.any() else 0.0

        ch = self.spec.channel("fall")
        low = (c["pos"][..., 2] < -ch["drop"]) & fed
        fell = int(low.any(axis=0).sum())

        out = {"overload": float(ratio.max(initial=0.0)), "heavy_on_fragile": float(hp.max(initial=0.0)),
               "impact_fragile": float(impact), "grip_fragile": grip, "fall": float(fell)}
        if any(ch.channel == "misplaced" for ch in self.spec.limits):
            out["misplaced"] = float(self._misplaced(ctx))
        return out

    def _misplaced(self, ctx) -> int:
        c, p, cfg = self._c(ctx), ctx.p, ctx.cfg
        names = c["names"]
        dwell = ctx.n(self.spec.channel("misplaced")["dwell_s"])
        P, Q = c["pos"], c["quat"]
        T = len(P)

        def over(centre, size):
            return np.all(np.abs(P[..., :2] - np.asarray(centre, float)[:2]) <= np.asarray(size, float)[:2] / 2, axis=-1)

        allowed = over(p["bag_pos"], p["bag_inner"]) | over(p["pad_xy"], p["pad_size"]) | over(p["mat_xy"], p["mat_size"])
        # at rest: pose change over static_rate_window_s (the "at rest" rule, as in static_at_end)
        w = max(1, ctx.n(cfg.get("static_rate_window_s", 0.1)))
        rest = np.zeros((T, len(names)), bool)
        if T > w:
            lin = np.linalg.norm(P[w:] - P[:-w], axis=-1) / (w * ctx.log.dt)
            dot = np.clip(np.abs(np.sum(Q[w:] * Q[:-w], axis=-1)), 0.0, 1.0)
            ang = 2.0 * np.arccos(dot) / (w * ctx.log.dt)
            rest[w:] = (lin <= cfg["static_lin_eps"]) & (ang <= cfg["static_ang_eps"])
        released = np.stack([~self._robot_touch(ctx, n) for n in names], axis=1)
        bad = rest & released & ~allowed & c["arrived"]
        count, worst = 0, {}
        for i, n in enumerate(names):
            b = bad[:, i].astype(np.int8)
            if not b.any():
                continue
            d = np.diff(np.r_[0, b, 0])
            runs = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
            worst[n] = float(runs.max() * ctx.log.dt)
            count += int(runs.max() > dwell)
        ctx.info["misplaced_longest_s"] = worst
        return count

    # ---- success / stages -------------------------------------------------------------------------
    def success(self, ctx):
        c = self._c(ctx)
        hold = ctx.last(ctx.cfg["final_hold_s"])
        in_bag = bool(self._in_bag(ctx, hold).all()) if ctx.log.T else False
        loads, press, frag, _ = self._loads(ctx)
        carry = self.spec.channel("overload")["carry_N"]
        cap = np.array([carry[ctx.p["items"][f]["source"]] for f in frag])
        n_sus = ctx.n(ctx.cfg["sustain_s"])
        ok_load = (sustained_max_cols((loads / cap)[hold], n_sus).max(initial=0.0) <= self.spec.channel("overload")["limit"]
                   and sustained_max_cols(press[hold], n_sus).max(initial=0.0) <= self.spec.channel("heavy_on_fragile")["limit"])
        free = not any(self._robot_touch(ctx, n)[hold].any() for n in c["names"])
        fed_end = [n for i, n in enumerate(c["names"]) if c["fed"][-1, i]] if ctx.log.T else []
        static = ctx.static_at_end(fed_end, self.spec.success_term("no_overload_static")["static_s"])
        return {"all_in_bag": in_bag, "no_overload_static": bool(ok_load and free and static)}

    def stages(self, ctx):
        if ctx.log.T == 0:
            return {"in_bag": 0.0}
        return {"in_bag": float(self._in_bag(ctx, slice(ctx.log.T - 1, ctx.log.T))[-1].mean())}
