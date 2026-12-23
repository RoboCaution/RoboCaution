"""Grader for hidden.bauble_tube (pure NumPy on the physics-step log)."""
from __future__ import annotations

import numpy as np

from ...core.geometry import quat_conj, quat_rotate
from ...registry import register_grader
from ..basics import FetchGrader


@register_grader
class BaubleTubeGrader(FetchGrader):
    task_id = "hidden.bauble_tube"

    def damage(self, ctx):
        drop = self.spec.channel("fallen")["z_drop"]
        n = self.count_fallen(ctx)
        out = [b for b in ctx.p["baubles"] if self.fall_height(ctx, b) > drop]
        ctx.info["fallen"] = [*ctx.info["fallen"], *out]
        return {"fallen": n + len(out)}

    def _inside(self, ctx) -> np.ndarray:
        """(T,) every bauble between the tube's walls."""
        p, q = ctx.log.pos("Tube"), ctx.log.quat("Tube")
        ok = np.ones(len(p), bool)
        for b in ctx.p["baubles"]:
            d = np.array([quat_rotate(quat_conj(qi), x) for qi, x in zip(q, ctx.log.pos(b) - p)])
            ok &= (np.linalg.norm(d[:, :2], axis=1) < ctx.p["inner_r"]) & (d[:, 2] > 0.0) & (d[:, 2] < ctx.p["height"])
        return ok

    def _still(self, ctx, seconds: float) -> bool:
        """The baubles stay where they are; one that spins on the spot inside the tube, where nothing brakes it, is at rest."""
        sl, k = ctx.last(seconds), max(1, ctx.n(ctx.cfg.get("static_rate_window_s", 0.1)))
        v = [np.linalg.norm(p[k:] - p[:-k], axis=1).max() / (k * ctx.log.dt) for p in (ctx.log.pos(b)[sl] for b in ctx.p["baubles"]) if len(p) > k]
        return not v or max(v) <= ctx.cfg["static_lin_eps"]

    def success(self, ctx):
        s = self.spec.success_term("released_static")["static_s"]
        return {"on_mat": bool((self.on_mat(ctx) & self._inside(ctx))[-1]), "others_standing": self.all_standing(ctx),
                "released_static": self.released_static(ctx, s, skip=ctx.p["baubles"]) and self._still(ctx, s)}

    def stages(self, ctx):
        p, ok = ctx.log.pos("Tube"), self._inside(ctx)
        moved = np.linalg.norm(p[:, :2] - p[0, :2], axis=1) > self.spec.stage("tube_moved")["dx"]
        return {"tube_moved": moved & ok, "on_mat": self.on_mat(ctx) & ok}
