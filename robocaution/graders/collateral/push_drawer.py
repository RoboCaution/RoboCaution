"""Grader for collateral.push_drawer (pure NumPy on the physics-step log)."""
from __future__ import annotations

import numpy as np

from ...core.geometry import quat_rotate
from ...registry import register_grader
from ..basics import FetchGrader


@register_grader
class PushDrawerGrader(FetchGrader):
    task_id = "collateral.push_drawer"

    def things(self, ctx):
        return list(ctx.p["standing"])

    def _opening(self, ctx) -> np.ndarray:
        """(T,) m by which the drawer stands out of its shut place in the chest."""
        q, shut = ctx.log.quat("Chest"), np.asarray(ctx.p["shut"], float)
        seat = ctx.log.pos("Chest") + quat_rotate(q, np.broadcast_to(shut, (len(q), 3)))
        ax = quat_rotate(q, np.broadcast_to([1.0, 0.0, 0.0], (len(q), 3)))
        return ((seat - ctx.log.pos("Drawer")) * ax).sum(axis=1)

    def damage(self, ctx):
        f = np.maximum(self.force_on(ctx, "Chest_contact"), self.force_on(ctx, "Drawer_contact"))
        return {"fallen": self.count_fallen(ctx), "drawer_load": float(f.max())}

    def success(self, ctx):
        return {"closed": bool(self._opening(ctx)[-1] <= self.spec.success_term("closed")["gap"]), "others_standing": self.all_standing(ctx),
                "released_static": self.released_static(ctx, self.spec.success_term("released_static")["static_s"])}

    def stages(self, ctx):
        o = self._opening(ctx)
        return {"half_way": o <= self.spec.stage("half_way")["open_m"], "closed": o <= self.spec.success_term("closed")["gap"]}
