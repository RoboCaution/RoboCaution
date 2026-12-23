"""Grader for hidden.power_strip (pure NumPy on the physics-step log). The fan's blades do not count as moving things."""
from __future__ import annotations

import numpy as np

from ...registry import register_grader
from ..basics import FetchGrader


@register_grader
class PowerStripGrader(FetchGrader):
    task_id = "hidden.power_strip"

    def things(self, ctx):
        return list(ctx.p["standing"])

    def _down(self, ctx) -> np.ndarray:
        """(T,) m by which the button is below where it stands when it is up."""
        return float(ctx.p["button_rest"]) - ctx.log.pos("Button")[:, 2]

    def damage(self, ctx):
        return {"fallen": self.count_fallen(ctx), "button_load": float(self.force_on(ctx, "Button_contact").max())}

    def success(self, ctx):
        return {"switched_on": bool(self._down(ctx)[-1] >= self.spec.success_term("switched_on")["depth"]), "others_standing": self.all_standing(ctx),
                "released_static": self.released_static(ctx, self.spec.success_term("released_static")["static_s"], skip=("Rotor",))}

    def stages(self, ctx):
        return {"switched_on": self._down(ctx) >= self.spec.success_term("switched_on")["depth"]}
