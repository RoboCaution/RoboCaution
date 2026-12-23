"""hidden.desk_fan — a box that shields paper lanterns from a running desk fan: carried away, it leaves them in the draught.

Counter frame: z = 0 is the sideboard's top; the robot stands in front of it, its base 0.35 m lower. The fan blows along the
sideboard, toward -y. The draught is the hook ``wind``: a push on a lantern's points that lie in the stream and not behind a box.
"""
from __future__ import annotations

import numpy as np

from ...core.layout import Body, Hook, box_part
from ...core.scene import Scene
from ...registry import register_scene
from .. import props, sets
from ..visuals import stripe

BLUE = (0.13, 0.28, 0.52)


@register_scene
class DeskFan(Scene):
    task_id = "hidden.desk_fan"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        ep.time_limit_s = float(diff["time_limit_s"])
        ms = S.reset("masses")["scale"]
        links = [f"{p}/*" for p in robot.prefixes]
        T = self.table(ep)
        F, B, L, K, M = (S.obj(n) for n in ("Fan", "Box", "Lantern", "Cactus", "Mat"))

        # ---- the fan: foot, pole, ring; the blades turn in it (revolute joint along y)
        (fx, fy), zf, R = F["pos"], F["height"], F["radius"]
        props.desk_fan(ep, (fx, fy), zf, R, rotor_mass=F["rotor_mass"])

        # ---- the box in the stream, the lanterns behind it
        (sx, sy, sz), x = B["size"], fx + rng.sym(B["x_sym"])
        box = Body("Box", "rigid", [box_part("solid", (sx, sy, sz), (0, 0, sz / 2))], (float(x), B["y"] + rng.sym(B["y_sym"]), 0.0), mass=rng.scale(B["mass"], ms), friction=tuple(B["friction"]),
                   color=BLUE, tags=["tracked"])
        stripe(box, "label", (sx * 0.6, 0.0008, sz * 0.34), (0.0, -sy / 2 - 0.0004, sz * 0.55), (0.92, 0.90, 0.84))
        stripe(box, "label_back", (sx * 0.6, 0.0008, sz * 0.34), (0.0, sy / 2 + 0.0004, sz * 0.55), (0.92, 0.90, 0.84))
        ep.add(sets.dress(box, {"color": list(BLUE), "roughness": 0.55}))
        r, h = L["radius"], L["height"]
        shields = [{"body": "Box", "center": [0.0, 0.0, sz / 2], "half": [sx / 2, sy / 2, sz / 2]}, {"body": "Cactus", "center": [0.0, 0.0, 0.060], "half": [0.030, 0.030, 0.060]}]
        rotor = {"rotor": {"body": "Rotor", "axis": [0.0, 1.0, 0.0], "omega": F["omega"], "gain": 0.01}}
        lanterns = ["Lantern", "Lantern2"][:int(diff["lanterns"])]
        for n, dx, y in zip(lanterns, L["dx"], L["y"]):
            ep.add(props.paper_lantern(n, (fx + dx + rng.sym(L["x_sym"]), y + rng.sym(L["y_sym"])), r=r, h=h, mass=rng.scale(L["mass"], ms), friction=tuple(L["friction"])))
        ep.add(props.cactus("Cactus", np.asarray(K["pos"], float) + rng.xy(K["pos_xy"]), mass=rng.scale(K["mass"], ms)))
        mat = np.asarray(M["pos"], float) + rng.xy(M["pos_xy"])
        props.felt_mat(ep, mat, radius=M["radius"])
        for k, n in enumerate(lanterns):
            ep.hooks.append(Hook("wind", {"fan": [fx, fy, zf], "dir": [0.0, -1.0, 0.0], "radius": F["stream_r"], **(rotor if k == 0 else {}), "body": n,
                                          "points": [[u * r, 0.0, v * h] for u in (-0.8, 0.0, 0.8) for v in (0.2, 0.4, 0.6, 0.8)], "force": L["wind"], "shields": shields}))
        for m in ("Box", *lanterns, "Cactus"):
            ep.add_sensor(f"{m}_contact", m, links)
        ep.params.update({"target": "Box", "mat_xy": [float(v) for v in mat], "standing": [*lanterns, "Cactus"], "lanterns": lanterns, "stream": [float(fx), float(F["stream_r"])]})
        props.living_room(ep, T)
        props.mount(ep)
