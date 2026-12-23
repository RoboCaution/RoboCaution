"""Grader for collateral.pivot_door (pure NumPy on the physics-step log)."""
from __future__ import annotations

import numpy as np

from ...core.geometry import yaw_deg_of
from ...registry import register_grader
from ..basics import FetchGrader


@register_grader
class PivotDoorGrader(FetchGrader):
    task_id = "collateral.pivot_door"

    def damage(self, ctx):
        return {"fallen": self.count_fallen(ctx), "door_load": float(self.force_on(ctx, "Door_contact").max())}

    def success(self, ctx):
        return {"on_mat": bool(self.on_mat(ctx)[-1]), "others_standing": self.all_standing(ctx),
                "released_static": self.released_static(ctx, self.spec.success_term("released_static")["static_s"])}

    def stages(self, ctx):
        return {"door_open": np.abs(yaw_deg_of(ctx.log.quat("Door"))) >= self.spec.stage("door_open")["open_deg"],
                "tin_out": ctx.log.pos("Tin")[:, 0] < ctx.p["cabinet_x"][0] - 0.03, "on_mat": self.on_mat(ctx)}
