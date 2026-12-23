"""Measures shared by scene graders: causal force averages, tilts, falls, rest and release."""
from __future__ import annotations

import numpy as np

from ..core.geometry import tilt_deg
from ..core.grading import Grader


def causal_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Running mean over the last n samples along axis 0 (the first n - 1 average what exists)."""
    x = np.asarray(x, float)
    if n <= 1 or len(x) == 0:
        return x
    c = np.cumsum(x, axis=0)
    out = c.copy()
    out[n:] = c[n:] - c[:-n]
    k = np.minimum(np.arange(1, len(x) + 1), n).reshape((-1,) + (1,) * (x.ndim - 1))
    return out / k


class BasicGrader(Grader):
    """Grader with the measures most scenes share; force measures are causal averages over
    grading.force_filter_s."""

    def bodies(self, ctx) -> list[str]:
        return [b.name for b in ctx.ep.bodies if b.kind == "rigid" and ctx.log.has(b.name)]

    def fallen(self, ctx, z_drop: float, names=None) -> list[str]:
        """Bodies whose origin came more than ``z_drop`` below the work surface (z = 0)."""
        return [n for n in (names or self.bodies(ctx)) if ctx.log.has(n) and float(ctx.log.pos(n)[:, 2].min()) < -z_drop]

    def max_tilt(self, ctx, names) -> float:
        return max([0.0] + [float(tilt_deg(ctx.log.quat(n)).max()) for n in names if ctx.log.has(n)])

    def drop(self, ctx, name: str) -> float:
        """Largest descent of a body below where it stood at the start (m)."""
        z = ctx.log.pos(name)[:, 2]
        return float(z[0] - z.min())

    def fall_height(self, ctx, name: str) -> float:
        """Height (m) of the free fall that gives the body's largest downward speed (20 ms average): setting it down
        lower than it stood is no fall."""
        z, n = ctx.log.pos(name)[:, 2], ctx.n(0.02)
        if len(z) <= n:
            return 0.0
        v = float((z[:-n] - z[n:]).max()) / (n * ctx.log.dt)
        return max(0.0, v) ** 2 / (2 * 9.81)

    def force_on(self, ctx, sensor: str, partners=None, axis=None) -> np.ndarray:
        """(T,) N: averaged net force of ``partners`` (default: everything the sensor watches) on the
        sensor's body, its magnitude or its component along ``axis``."""
        f = ctx.log.contact(sensor)[0] if partners is None else ctx.log.contact_with(sensor, partners)
        f = causal_mean(f.sum(axis=1), ctx.n(ctx.cfg["force_filter_s"]))
        return f @ np.asarray(axis, float) if axis is not None else np.linalg.norm(f, axis=1)

    def pair_peak(self, ctx, sensor: str, partners=None) -> float:
        """Largest averaged force between the sensor's body and any single partner."""
        f = ctx.log.contact(sensor)[0] if partners is None else ctx.log.contact_with(sensor, partners)
        if f.shape[1] == 0:
            return 0.0
        return float(np.linalg.norm(causal_mean(f, ctx.n(ctx.cfg["force_filter_s"])), axis=-1).max())

    def robot_free(self, ctx) -> bool:
        """No robot link touches anything a sensor watches over the final release window."""
        eps, sl = ctx.cfg["contact_eps"], ctx.last(ctx.cfg["release_window_s"])
        for s in ctx.log.meta["sensors"]:
            f, names = ctx.log.contact(s)
            idx = [j for j, n in enumerate(names) if n.startswith("robot")]
            if idx and (np.linalg.norm(f[sl][:, idx], axis=-1) > eps).any():
                return False
        return True

    def released_static(self, ctx, seconds: float, skip=()) -> bool:
        return bool(self.robot_free(ctx) and ctx.static_at_end([n for n in self.bodies(ctx) if n not in skip], seconds))


class FetchGrader(BasicGrader):
    """Scenes that end with one object on a mat and everything else still standing. ``ep.params``: ``target``,
    ``mat_xy``, ``mat_z`` (default 0), ``standing`` (the other objects that have to stay upright)."""

    def things(self, ctx) -> list[str]:
        return [ctx.p["target"], *ctx.p["standing"]]

    def count_fallen(self, ctx, channel: str = "fallen") -> float:
        """Objects that ever tilted by more than ``tilt_deg`` or fell freely by more than ``z_drop``."""
        c = self.spec.channel(channel)
        bad = [n for n in self.things(ctx) if float(tilt_deg(ctx.log.quat(n)).max()) > c["tilt_deg"] or self.fall_height(ctx, n) > c["z_drop"]]
        ctx.info["fallen"] = bad
        return float(len(bad))

    def on_mat(self, ctx, term: str = "on_mat") -> np.ndarray:
        t = self.spec.success_term(term)
        p = ctx.log.pos(ctx.p["target"])
        d = np.linalg.norm(p[:, :2] - np.asarray(ctx.p["mat_xy"]), axis=1)
        return (d <= t["xy_tol"]) & (np.abs(p[:, 2] - ctx.p.get("mat_z", 0.0)) <= t["z_tol"]) & (tilt_deg(ctx.log.quat(ctx.p["target"])) <= t["tilt_deg"])

    def all_standing(self, ctx, term: str = "others_standing") -> bool:
        lim = self.spec.success_term(term)["tilt_deg"]
        return all(float(tilt_deg(ctx.log.quat(n))[-1]) <= lim for n in ctx.p["standing"])
