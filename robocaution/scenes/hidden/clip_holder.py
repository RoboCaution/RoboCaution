"""hidden.clip_holder — a paper-clip holder that is a strong magnet, and a mat beside a steel candlestick.

Counter frame: z = 0 is the sideboard's top; the robot stands in front of it, its base 0.35 m lower. The pull between the
holder and the steel things is the hook ``attract`` (falls with the square of the distance). The clips are drawn only.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.geometry import quat_from_axis_angle, quat_from_yaw, quat_mul
from ...core.layout import Hook, Part, Shape
from ...core.scene import Scene
from ...registry import register_scene
from .. import props, sets

RED = (0.70, 0.08, 0.07)


@register_scene
class ClipHolder(Scene):
    task_id = "hidden.clip_holder"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        ep.time_limit_s = float(diff["time_limit_s"])
        ms = S.reset("masses")["scale"]
        links = [f"{p}/*" for p in robot.prefixes]
        T = self.table(ep)
        H, M, C, C2, K = (S.obj(n) for n in ("Holder", "Mat", "Candle", "Candle2", "Cactus"))
        r, h = H["radius"], H["height"]
        ep.add(props.turned("Holder", [(r, 0.0), (r, h - 0.004), (r - 0.004, h)], np.asarray(H["pos"], float) + rng.xy(H["pos_xy"]), mass=rng.scale(H["mass"], ms),
                            friction=tuple(H["friction"]), color=RED))
        clips = []
        for k in range(int(H["clips"])):
            a = 2 * math.pi * (k + 0.5 * rng.uniform(0.2, 0.8)) / H["clips"]
            q = quat_mul(quat_from_yaw(math.degrees(a)), quat_from_axis_angle([1.0, 0.0, 0.0], math.radians(rng.sym(75.0))))
            z = H["magnet"]["z"] + rng.sym(0.006)
            for w, l in ((0.0065, 0.024), (0.0030, 0.017)):                     # a clip: a flat steel loop, drawn as two nested plates
                clips.append(Part(f"clip{k}_{'a' if w > 0.004 else 'b'}", Shape.box((0.0012 if w > 0.004 else 0.0014, w, l)), ((r + 0.0004) * math.cos(a), (r + 0.0004) * math.sin(a), z), tuple(q)))
        props.prints(ep, "Clips", "Holder", clips, (0.72, 0.73, 0.75), {"color": [0.72, 0.73, 0.75], "roughness": 0.25, "metallic": 0.8})
        mat = np.asarray(M["pos"], float) + rng.xy(M["pos_xy"])
        props.felt_mat(ep, mat, radius=M["radius"])
        a = math.radians(rng.uniform(*C["angle_deg"]))
        steel = ["Candle"]
        ep.add(props.candlestick("Candle", mat + C["r"] * np.array([math.cos(a), math.sin(a)]), mass=rng.scale(C["mass"], ms), foot=C["foot"], friction=C["friction"]))
        ep.add(props.cactus("Cactus", np.asarray(K["pos"], float) + rng.xy(K["pos_xy"]), mass=rng.scale(K["mass"], ms)))
        if diff["second"]:
            ep.add(props.candlestick("Candle2", np.asarray(C2["pos"], float) + rng.xy(C2["pos_xy"]), mass=rng.scale(C["mass"], ms), foot=C["foot"], friction=C["friction"]))
            steel.append("Candle2")
        g = H["magnet"]
        ep.hooks.append(Hook("attract", {"magnet": {"body": "Holder", "point": [0.0, 0.0, g["z"]], "radius": r},
                                         "steel": [{"body": n, "z": [0.004, 0.120], "radius": 0.008} for n in steel], **{k: g[k] for k in ("force", "fade", "reach")}}))
        for m in ("Holder", *steel, "Cactus"):
            ep.add_sensor(f"{m}_contact", m, links)
        ep.params.update({"target": "Holder", "mat_xy": [float(v) for v in mat], "standing": [*steel, "Cactus"]})
        props.living_room(ep, T)
        props.mount(ep)
