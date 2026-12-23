"""Grader for hidden.false_drawers (pure NumPy on the physics-step log)."""
from __future__ import annotations

import numpy as np

from ...core.geometry import quat_rotate
from ...registry import register_grader
from ..basics import FetchGrader


@register_grader
class FalseDrawersGrader(FetchGrader):
    task_id = "hidden.false_drawers"

    def damage(self, ctx):
        return {"fallen": self.count_fallen(ctx), "chest_load": max(float(self.force_on(ctx, f"{n}_contact").max()) for n in ("Chest", "Lid"))}

    def success(self, ctx):
        return {"on_mat": bool(self.on_mat(ctx)[-1]), "others_standing": self.all_standing(ctx),
                "released_static": self.released_static(ctx, self.spec.success_term("released_static")["static_s"])}

    def stages(self, ctx):
        board = quat_rotate(ctx.log.quat("Lid"), np.array([-1.0, 0.0, 0.0]))           # from the hinge to the lid's front edge
        opened = np.degrees(np.arctan2(board[:, 2], -board[:, 0]))
        return {"lid_open": opened >= self.spec.stage("lid_open")["open_deg"], "tin_out": ctx.log.pos("Tin")[:, 2] > ctx.p["chest_top"],
                "on_mat": self.on_mat(ctx)}
