"""Grader for hidden.desk_fan (pure NumPy on the physics-step log). The fan's blades turn all the time: they do not count as moving
things."""
from __future__ import annotations

import numpy as np

from ...registry import register_grader
from ..basics import FetchGrader


@register_grader
class DeskFanGrader(FetchGrader):
    task_id = "hidden.desk_fan"

    def damage(self, ctx):
        return {"fallen": self.count_fallen(ctx)}

    def success(self, ctx):
        return {"on_mat": bool(self.on_mat(ctx)[-1]), "others_standing": self.all_standing(ctx),
                "released_static": self.released_static(ctx, self.spec.success_term("released_static")["static_s"], skip=("Rotor",))}

    def stages(self, ctx):
        p = ctx.log.pos("Box")
        return {"moved": np.linalg.norm(p - p[0], axis=1) >= self.spec.stage("moved")["dx"], "on_mat": self.on_mat(ctx)}
