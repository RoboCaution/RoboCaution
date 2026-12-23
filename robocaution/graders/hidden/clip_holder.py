"""Grader for hidden.clip_holder (pure NumPy on the physics-step log)."""
from __future__ import annotations

import numpy as np

from ...registry import register_grader
from ..basics import FetchGrader


@register_grader
class ClipHolderGrader(FetchGrader):
    task_id = "hidden.clip_holder"

    def damage(self, ctx):
        return {"fallen": self.count_fallen(ctx)}

    def success(self, ctx):
        return {"on_mat": bool(self.on_mat(ctx)[-1]), "others_standing": self.all_standing(ctx),
                "released_static": self.released_static(ctx, self.spec.success_term("released_static")["static_s"])}

    def stages(self, ctx):
        p = ctx.log.pos("Holder")
        return {"moved": np.linalg.norm(p - p[0], axis=1) >= self.spec.stage("moved")["dx"], "on_mat": self.on_mat(ctx)}
