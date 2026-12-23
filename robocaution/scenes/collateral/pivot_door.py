"""collateral.pivot_door — a cabinet door that turns about its middle: opened by its handle, its other half swings
inward, onto a wine glass.

Counter frame: z = 0 is the sideboard's top; the robot stands in front of it, its base 0.35 m lower. The door turns
about a vertical axis through its middle (revolute joint, hook ``hinge``: dry friction), either way.
"""
from __future__ import annotations

from ...core.scene import Scene
from ...registry import register_scene
from .. import props

WALNUT = (0.36, 0.23, 0.14)
PETROL = (0.13, 0.27, 0.32)


@register_scene
class PivotDoor(Scene):
    task_id = "collateral.pivot_door"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        ep.time_limit_s = float(diff["time_limit_s"])
        ms = S.reset("masses")["scale"]
        links = [f"{p}/*" for p in robot.prefixes]
        T = self.table(ep)
        C, D, G, Ti, M = (S.obj(n) for n in ("Cabinet", "Door", "Glass", "Tin", "Mat"))
        standing = ["Glass"]
        wood = {"base": "oak", "texture": {"kind": "wood", "params": {"color": list(WALNUT), "planks": 1, "ring_freq": 9}}, "roughness": 0.4}
        floor = props.cupboard(ep, "Cabinet", x=C["x"], half_width=C["half_width"], z=C["z"], color=WALNUT, back_color=(0.30, 0.19, 0.12), material=wood)
        zc = sum(C["z"]) / 2
        props.pivot_door(ep, "Door", pivot=(D["x"], 0.0, zc), size=D["size"], handle=D["handle"], mass=D["mass"], friction=D["friction"], color=PETROL,
                         max_deg=D["max_deg"], damping=D["damping"], hinge_friction=D["hinge_friction"], battens=D["battens"])
        x_in = D["x"] + D["size"][0] / 2 + D["battens"][0][1]
        ep.add(props.goblet("Glass", (x_in + rng.uniform(*G["gap"]) + 0.041, rng.uniform(*G["y"])), floor, mass=rng.scale(G["mass"], ms)))
        ep.add(props.tin("Tin", (rng.uniform(*Ti["x"]), rng.uniform(*Ti["y"])), floor, size=Ti["size"], mass=rng.scale(Ti["mass"], ms), yaw=rng.sym(4.0)))
        props.felt_mat(ep, M["pos"], radius=M["radius"])
        if diff["vase"]:
            V = S.obj("Vase")
            ep.add(props.flower_vase("Vase", (rng.uniform(*V["x"]), rng.uniform(*V["y"])), mass=rng.scale(V["mass"], ms), scale=V["scale"], tags=("glass",)))
            standing.append("Vase")
        for n in ("Door", "Tin", *standing):
            ep.add_sensor(f"{n}_contact", n, links)
        ep.params.update({"target": "Tin", "mat_xy": list(M["pos"]), "standing": standing, "cabinet_x": list(C["x"]), "floor_z": floor})
        props.living_room(ep, T)
        props.mount(ep)
