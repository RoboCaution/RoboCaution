"""hidden.leaning_bottle — a wall cupboard whose contents slid about: a bottle leans against the inside of the
door that has to be opened and falls out with it.

Counter frame: z = 0 is the counter's top; the robot stands in front of it, its base 0.35 m lower. The doors
turn about their outer edges (revolute joints, hook ``hinge``: dry friction).
"""
from __future__ import annotations

import math

from ...core.layout import Hook
from ...core.scene import Scene
from ...registry import register_scene
from .. import props


@register_scene
class LeaningBottle(Scene):
    task_id = "hidden.leaning_bottle"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        ep.time_limit_s = float(diff["time_limit_s"])
        ms = S.reset("masses")["scale"]
        links = [f"{p}/*" for p in robot.prefixes]
        T = self.table(ep)
        C, D, B, Ti, V, M = (S.obj(n) for n in ("Cupboard", "Door", "Bottle", "Tin", "Vase", "Mat"))
        x0, hw = C["x"][0], C["half_width"]
        floor = props.cupboard(ep, "Cupboard", x=C["x"], half_width=hw, z=C["z"], shelves=[C["shelf_z"]])
        zc = sum(C["z"]) / 2
        for n, s in (("DoorL", 1), ("DoorR", -1)):
            props.hinged_door(ep, n, hinge=(x0 - 0.002, s * (hw - 0.001), zc), side=s, size=D["size"], handle=D["handle"], mass=D["mass"],
                              friction=D["friction"], damping=D["damping"], hinge_friction=D["hinge_friction"])

        # ---- the bottle, its cap against the left door's inner face
        y = rng.uniform(*B["y"])
        t = math.radians(B["lean_deg"])
        reach = B["height"] * math.sin(t) - (B["radius"] - 0.014) * math.cos(t)
        bt = props.bottle("Bottle", (x0 - 0.002 + reach + B["radius"] + 0.0005, y), floor, r=B["radius"], h=B["height"], mass=rng.scale(B["mass"], ms), friction=B["friction"])
        ep.add(props.lean(bt, B["radius"], (-1.0, 0.0), B["lean_deg"]))
        ep.hooks.append(Hook("roll", {"body": "Bottle", "axis": [0.0, 0.0, 1.0], **B["roll"]}))        # else it wanders along the door by itself
        bottles = ["Bottle"]
        if diff["second"]:
            B1 = S.obj("Bottle1")
            ep.add(props.bottle("Bottle1", (rng.uniform(*B1["x"]), rng.uniform(*B1["y"])), floor, r=B["radius"], h=B["height"], mass=rng.scale(B["mass"], ms),
                                friction=B["friction"], color=(0.34, 0.10, 0.08), cap=(0.12, 0.12, 0.12)))
            bottles.append("Bottle1")

        ep.add(props.tin("Tin", (rng.uniform(*Ti["x"]), rng.uniform(*Ti["y"])), floor, size=Ti["size"], mass=rng.scale(Ti["mass"], ms), yaw=rng.uniform(*Ti["yaw_deg"])))
        ep.add(props.flower_vase("Vase", (rng.uniform(*V["x"]), rng.uniform(*V["y"])), mass=rng.scale(V["mass"], ms), scale=V["scale"], tags=("glass",)))
        props.felt_mat(ep, M["pos"], radius=M["radius"])

        names = ["Tin", *bottles, "Vase"]
        doors = ["DoorL", "DoorR"]
        for n in doors:
            ep.add_sensor(f"{n}_contact", n, [*links, *names])
        for n in names:
            ep.add_sensor(f"{n}_contact", n, links)
        ep.params.update({"target": "Tin", "mat_xy": list(M["pos"]), "standing": [*bottles, "Vase"], "doors": doors, "cupboard_x": list(C["x"]),
                          "floor_z": floor})
        props.kitchen(ep, T)
        props.mount(ep)
