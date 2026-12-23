"""collateral.push_drawer — a drawer that sticks: pushed on, it slides the whole chest back, onto what stands behind it, under
the chest's overhanging top.

Counter frame: z = 0 is the sideboard's top; the robot stands in front of it, its base 0.35 m lower. The chest stands
free on felt pads. The drawer runs in it (prismatic joint between the two) with dry friction that grows over the last
part of its way (hook ``runner``): there it takes more to move the drawer in the chest than the chest on the board.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.geometry import quat_from_yaw, quat_rotate
from ...core.layout import Body, Hook, Joint, Part, Shape, box_part
from ...core.scene import Scene
from ...registry import register_scene
from .. import props, sets

WALNUT = (0.36, 0.22, 0.13)
FRONT = (0.44, 0.28, 0.17)
BRASS = (0.70, 0.56, 0.26)


@register_scene
class PushDrawer(Scene):
    task_id = "collateral.push_drawer"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        ep.time_limit_s = float(diff["time_limit_s"])
        ms = S.reset("masses")["scale"]
        links = [f"{p}/*" for p in robot.prefixes]
        T = self.table(ep)
        C, D, V = (S.obj(n) for n in ("Chest", "Drawer", "Vase"))
        yaw = math.radians(rng.sym(C["yaw_deg"]))
        q = tuple(quat_from_yaw(yaw))
        c = np.asarray([*(np.asarray(C["pos"], float) + rng.xy(C["pos_xy"])), 0.0])
        at = lambda p: tuple(map(float, c + quat_rotate(q, np.asarray(p, float))))  # noqa: E731  chest frame -> world
        wood = {"texture": {"kind": "wood", "params": {"color": list(WALNUT), "planks": 1, "ring_freq": 9}}, "tile_m": [0.6, 0.3], "roughness": 0.45}
        front = {"texture": {"kind": "wood", "params": {"color": list(FRONT), "planks": 1, "ring_freq": 11}}, "tile_m": [0.5, 0.2], "roughness": 0.40}
        brass = {"color": list(BRASS), "roughness": 0.3, "metallic": 0.4}

        # ---- chest: a carcass, open in front for its one drawer
        (sx, sy, H), w, f = C["size"], C["wall"], C["feet"]
        (ft, fy, fz), zd = D["front"], D["z"]
        z0 = f["h"]
        kr, kl = D["knob"]["radius"], D["knob"]["length"]
        parts = [box_part("top", (sx + 0.005 + C["overhang"], sy + 0.010, w), ((C["overhang"] - 0.005) / 2, 0, H - w / 2)), box_part("bottom", (sx, sy, w), (0, 0, z0 + w / 2)),
                 box_part("back", (w, sy - 2 * w, H - z0 - 2 * w), (sx / 2 - w / 2, 0, (H + z0) / 2)), box_part("shelf", (sx - w, sy - 2 * w, 0.006), (-w / 2, 0, zd - 0.007)),
                 box_part("plinth", (ft, sy - 2 * w, zd - 0.012 - z0 - w), (-sx / 2 + ft / 2, 0, (z0 + w + zd - 0.012) / 2))]
        parts += [box_part(f"side{i}", (sx, w, H - z0 - 2 * w), (0, s * (sy - w) / 2, (H + z0) / 2)) for i, s in enumerate((1, -1))]
        parts += [box_part(f"foot{i}", (f["size"], f["size"], z0), (a * (sx / 2 - 0.018), b * (sy / 2 - 0.020), z0 / 2)) for i, (a, b) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))]
        m_chest = rng.scale(C["mass"], ms)
        chest = Body("Chest", "rigid", parts, tuple(map(float, c)), q, mass=m_chest, friction=tuple(C["friction"]), color=WALNUT, tags=["tracked"],
                     meta={"part_colors": {"foot": (0.16, 0.16, 0.17)}, "friction_combine": "min"})
        ep.add(sets.dress(chest, wood, part_materials={"foot": {"color": [0.16, 0.16, 0.17], "roughness": 0.95}}))

        # ---- drawer: origin at the middle of its front's inner face, at the front's underside
        L, t, zb = D["depth"], 0.006, 0.010
        by, bz = sy - 2 * w - 0.012, fz - 0.026
        opened = float(D["open"])
        dp = [box_part("front", (ft, fy, fz), (-ft / 2, 0, fz / 2)), box_part("floor", (L, by, t), (L / 2, 0, zb + t / 2)), box_part("rear", (t, by, bz), (L - t / 2, 0, zb + bz / 2)),
              Part("knob", Shape.cylinder(kr, kl), (-ft - kl / 2, 0, fz / 2), props.Q_X)]
        dp += [box_part(f"wall{i}", (L, t, bz), (L / 2, s * (by - t) / 2, zb + bz / 2)) for i, s in enumerate((1, -1))]
        drawer = Body("Drawer", "rigid", dp, at((-sx / 2 - opened, 0.0, zd)), q, mass=rng.scale(D["mass"], ms), friction=tuple(D["friction"]), color=FRONT, tags=["tracked"],
                      meta={"part_colors": {"knob": BRASS, "floor": (0.72, 0.60, 0.42), "rear": (0.72, 0.60, 0.42), "wall": (0.72, 0.60, 0.42)}})
        inside = {"color": [0.72, 0.60, 0.42], "roughness": 0.6}
        ep.add(sets.dress(drawer, front, part_materials={"knob": brass, "floor": inside, "rear": inside, "wall": inside}))
        ax = tuple(map(float, quat_rotate(q, np.asarray([1.0, 0.0, 0.0]))))
        ep.joints.append(Joint("Drawer_slide", "prismatic", "Chest", "Drawer", anchor=drawer.pos, axis=ax, stiffness=0.0, damping=1.0, limits=(-0.010, opened)))
        ep.hooks.append(Hook("runner", {"body": "Drawer", "rail": "Chest", "axis_local": [1.0, 0.0, 0.0], "shut": [-sx / 2, 0.0, zd], "friction": float(diff["stick_n"]),
                                        "easy": D["slide_n"], "sticks_from": D["sticks_from"]}))

        # ---- the vase behind the chest, under its top (widest at its shoulder)
        ep.add(props.bud_vase("Vase", at((sx / 2 + 0.005 + rng.uniform(*V["gap"]) + 0.036 * V["scale"], rng.uniform(*V["y"]), 0.0))[:2], 0.0, mass=rng.scale(V["mass"], ms), friction=V["friction"], scale=V["scale"]))
        ep.add(props.cactus("Cactus", (0.10 + rng.sym(0.01), 0.40 + rng.sym(0.01)), 0.0))
        standing = ["Vase", "Cactus", "Chest"]
        if diff["jar"]:
            J = S.obj("Jar")
            ep.add(props.jar("Jar", at((-sx / 2 - opened + rng.uniform(*J["x"]), rng.uniform(*J["y"]), 0.0))[:2], zd + zb + t, r=J["radius"], h=J["height"], mass=rng.scale(J["mass"], ms)))
            standing.append("Jar")
        for n in ("Drawer", *standing):
            ep.add_sensor(f"{n}_contact", n, links)
        ep.params.update({"drawer": "Drawer", "chest": "Chest", "shut": [-sx / 2, 0.0, zd], "knob": [-ft - kl / 2, 0.0, fz / 2], "standing": standing})
        props.living_room(ep, T)
        props.mount(ep)
