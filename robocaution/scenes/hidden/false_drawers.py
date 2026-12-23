"""hidden.false_drawers — a little chest whose drawer fronts are glued on; it opens at the top.

Counter frame: z = 0 is the sideboard's top; the robot stands in front of it, its base 0.35 m lower. The chest
stands free and is light: a pull on a drawer handle tips it, with the vase on it. The lid turns about the rear
edge (revolute joint on the chest).
"""
from __future__ import annotations

import numpy as np

from ...core.layout import Body, Joint, Part, Shape, box_part
from ...core.scene import Scene
from ...registry import register_scene
from .. import props, sets
from ..visuals import stripe

WALNUT = (0.36, 0.22, 0.13)
FRONT = (0.44, 0.28, 0.17)
BRASS = (0.70, 0.56, 0.26)


@register_scene
class FalseDrawers(Scene):
    task_id = "hidden.false_drawers"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        ep.time_limit_s = float(diff["time_limit_s"])
        ms = S.reset("masses")["scale"]
        links = [f"{p}/*" for p in robot.prefixes]
        T = self.table(ep)
        C, L, Ti, V, M = (S.obj(n) for n in ("Chest", "Lid", "Tin", "Vase", "Mat"))
        c = np.asarray(C["pos"], float) + rng.xy(C["pos_xy"])
        ep.add(self._chest(C, c, rng.scale(C["mass"], ms)))

        # ---- lid, hinged at the rear edge: its body origin is the hinge line
        sx, sy, sz = L["size"]
        H = C["size"][2]
        hinge = (float(c[0] + C["size"][0] / 2), float(c[1]), H + 0.001)
        lid = Body("Lid", "rigid", [box_part("board", (sx, sy, sz), (-sx / 2 + 0.002, 0.0, sz / 2))], hinge, mass=L["mass"], friction=(0.6, 0.5), color=WALNUT)
        ep.add(sets.dress(lid, {"base": "oak", "texture": {"kind": "wood", "params": {"color": list(WALNUT), "planks": 1, "ring_freq": 9}}, "roughness": 0.4}))
        ep.joints.append(Joint("Lid_hinge", "revolute", "Chest", "Lid", anchor=hinge, axis=(0.0, 1.0, 0.0), stiffness=0.0, damping=L["damping"],
                               limits=(0.0, L["max_deg"])))
        top = H + 0.001 + sz

        dx, dy, standing = rng.sym(0.012), rng.sym(0.050), ["Vase", "Chest"]
        if diff["glass"]:
            G = S.obj("Glass")
            s = 1.0 if dy > 0 else -1.0
            dy = s * rng.uniform(*G["tin_dy"])
            ep.add(props.bud_vase("Glass", c + [rng.sym(0.010), -s * rng.uniform(*G["dy"])], C["floor_z"], mass=rng.scale(G["mass"], ms), scale=G["scale"]))
            standing.insert(0, "Glass")
        ep.add(props.tin("Tin", c + [dx, dy], C["floor_z"], size=Ti["size"], mass=rng.scale(Ti["mass"], ms), yaw=rng.sym(4.0)))
        ep.add(props.flower_vase("Vase", c + [-0.030 + rng.sym(0.008), rng.sym(0.050)], top, mass=rng.scale(V["mass"], ms), scale=V["scale"], stem=V["stem"],
                                 tags=("glass",)))
        props.felt_mat(ep, M["pos"], radius=M["radius"])
        for n in ("Lid", "Tin", *standing):
            ep.add_sensor(f"{n}_contact", n, links)
        ep.params.update({"target": "Tin", "mat_xy": list(M["pos"]), "standing": standing, "chest_top": top})
        props.living_room(ep, T)
        props.mount(ep)

    def _chest(self, C, c, mass) -> Body:
        sx, sy, H = C["size"]
        w, f, fr, h = C["wall"], C["feet"], C["front"], C["handle"]
        z0, zf = f["h"], C["floor_z"]
        zm, dz = (z0 + H) / 2, H - z0
        parts = [box_part("floor", (sx - 2 * w, sy - 2 * w, 0.010), (0, 0, zf - 0.005)), box_part("bottom", (sx - 2 * w, sy - 2 * w, 0.010), (0, 0, z0 + 0.005)),
                 box_part("back", (w, sy, dz), (sx / 2 - w / 2, 0, zm)), box_part("face", (w, sy, dz), (-sx / 2 + w / 2, 0, zm))]
        parts += [box_part(f"side{i}", (sx - 2 * w, w, dz), (0, s * (sy - w) / 2, zm)) for i, s in enumerate((1, -1))]
        for i, (a, b) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
            parts.append(box_part(f"foot{i}", (f["size"], f["size"], z0), (a * (sx / 2 - f["setback"] - f["size"] / 2), b * (sy / 2 - 0.022), z0 / 2)))
        n = 3
        hz = (dz - (n + 1) * fr["gap"]) / n
        hx, hy, hh = h["size"]
        xf = -sx / 2 - fr["t"]
        for k in range(n):
            zc = z0 + fr["gap"] + hz / 2 + k * (hz + fr["gap"])
            parts.append(box_part(f"drawer{k}", (fr["t"], sy - 0.024, hz), (-sx / 2 - fr["t"] / 2, 0, zc)))
            parts.append(box_part(f"grip{k}", (0.008, hy, hh), (xf - hx + 0.004, 0, zc)))
            parts += [box_part(f"post{k}{j}", (hx - 0.008, 0.010, hh), (xf - (hx - 0.008) / 2, s * (hy / 2 - 0.005), zc)) for j, s in enumerate((1, -1))]
        b = Body("Chest", "rigid", parts, (*map(float, c), 0.0), mass=mass, friction=tuple(C["friction"]), color=WALNUT, tags=["tracked"],
                 meta={"part_colors": {"drawer": FRONT, "grip": BRASS, "post": BRASS}})
        wood = {"texture": {"kind": "wood", "params": {"color": list(WALNUT), "planks": 1, "ring_freq": 9}}, "tile_m": [0.6, 0.3], "roughness": 0.45}
        front = {"texture": {"kind": "wood", "params": {"color": list(FRONT), "planks": 1, "ring_freq": 11}}, "tile_m": [0.5, 0.2], "roughness": 0.40}
        brass = {"color": list(BRASS), "roughness": 0.3, "metallic": 0.4}
        return sets.dress(b, wood, part_materials={"drawer": front, "grip": brass, "post": brass})
