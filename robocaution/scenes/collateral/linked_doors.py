"""collateral.linked_doors — a tin behind one of two sliding doors that a belt opens together.

Counter frame: z = 0 is the top of a sideboard; the robot stands in front of it, its base 0.35 m lower. The
cabinet stands against the wall. Its doors hang from one rail (prismatic joints along y) and are joined by the belt in it (hook
``belt``): the right door moves outward as far as the left one does. A flower vase stands in its way.
"""
from __future__ import annotations

from ...core.layout import Body, Hook, Joint, Part, Shape, box_part
from ...core.scene import Scene
from ...registry import register_scene
from .. import props, sets
from ..visuals import stripe

WHITE = (0.88, 0.87, 0.83)
DARK = (0.16, 0.17, 0.18)


@register_scene
class LinkedDoors(Scene):
    task_id = "collateral.linked_doors"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        ep.time_limit_s = float(diff["time_limit_s"])
        ms = S.reset("masses")["scale"]
        links = [f"{p}/*" for p in robot.prefixes]
        T = self.table(ep)
        C, D, Ti, V, K, M = (S.obj(n) for n in ("Cabinet", "Door", "Tin", "Vase", "Cactus", "Mat"))
        floor = self._cabinet(ep, C)
        doors = [self._door(ep, D, s) for s in (1, -1)]
        belt = D["belt"]
        ep.hooks.append(Hook("belt", {"a": "DoorL", "b": "DoorR", "axis": [0.0, 1.0, 0.0], "ratio": -1.0, "stiffness": belt["stiffness"],
                                      "damping": belt["damping"], "friction": D["slide_friction"], "play": float(diff["play"])}))

        ep.add(props.tin("Tin", (rng.uniform(*Ti["x"]), rng.uniform(*Ti["y"])), floor, size=Ti["size"], mass=rng.scale(Ti["mass"], ms),
                         yaw=rng.sym(4.0)))
        edge = D["size"][1] + 0.001
        ep.add(props.flower_vase("Vase", (rng.uniform(*V["x"]), -(edge + float(diff["vase_gap"]) + rng.uniform(*V["gap"]) + 0.038 * V["scale"])), mass=rng.scale(V["mass"], ms),
                                 scale=V["scale"], tags=("glass",)))
        ep.add(props.cactus("Cactus", (rng.uniform(*K["x"]), edge + rng.uniform(*K["gap"]) + 0.035), mass=rng.scale(K["mass"], ms)))
        props.felt_mat(ep, M["pos"], radius=M["radius"])

        names = ["Tin", "Vase", "Cactus"]
        for n in doors:
            ep.add_sensor(f"{n}_contact", n, [*links, *names])
        for n in names:
            ep.add_sensor(f"{n}_contact", n, links)
        ep.params.update({"target": "Tin", "mat_xy": list(M["pos"]), "standing": ["Vase", "Cactus"], "doors": doors, "cabinet_x": list(C["x"]),
                          "floor_z": floor})
        self._dressing(ep, C, floor)
        props.living_room(ep, T)
        props.mount(ep)

    def _cabinet(self, ep, C) -> float:
        x0, x1 = C["x"]
        hw, H, pl, t = C["half_width"], C["height"], C["plinth"], C["board"]
        cx, dx, zm, dz = (x0 + x1) / 2, x1 - x0, (pl + t + H - t) / 2, H - pl - 2 * t
        parts = [box_part("plinth", (dx - 0.02, 2 * hw - 0.04, pl), (cx + 0.01, 0, pl / 2)), box_part("floor", (dx, 2 * hw, t), (cx, 0, pl + t / 2)),
                 box_part("top", (dx, 2 * hw, t), (cx, 0, H - t / 2)), box_part("back", (0.010, 2 * hw - 2 * t, dz), (x1 - 0.005, 0, zm))]
        for i, y in enumerate((-hw + t / 2, -hw / 2, 0.0, hw / 2, hw - t / 2)):
            parts.append(box_part(f"side{i}", (dx - 0.010, t, dz), (cx - 0.005, y, zm)))
        b = Body("Cabinet", "static", parts, (0.0, 0.0, 0.0), friction=(0.6, 0.5), color=WHITE,
                 meta={"part_colors": {"back": (0.80, 0.79, 0.75), "plinth": (0.30, 0.29, 0.28)}})
        ep.add(sets.dress(b, {"color": list(WHITE), "roughness": 0.5}, part_materials={"top": "oak", "plinth": {"color": [0.30, 0.29, 0.28], "roughness": 0.6}}))
        # rail with the belt: two black runs in its front face, a round cover over the wheel at each end
        (rx0, rx1), (rz0, rz1) = C["rail"]["x"], C["rail"]["z"]
        rail = Body("Rail", "static", [box_part("rail", (rx1 - rx0, 2 * hw, rz1 - rz0), ((rx0 + rx1) / 2, 0, (rz0 + rz1) / 2)),
                                       *[box_part(f"arm{i}", (x0 - rx1, 0.03, 0.012), ((x0 + rx1) / 2, y, H - 0.006)) for i, y in enumerate((-hw + 0.05, 0.0, hw - 0.05))]],
                    (0.0, 0.0, 0.0), friction=(0.4, 0.35), color=(0.70, 0.71, 0.72))
        for i, z in enumerate((rz0 + 0.009, rz1 - 0.009)):
            stripe(rail, f"belt{i}", (0.0008, 2 * hw - 0.05, 0.004), (rx0 - 0.0004, 0.0, z), (0.05, 0.05, 0.05))
        ep.add(sets.dress(rail, "aluminium"))
        return pl + t

    def _door(self, ep, D, s: int) -> str:
        n = "DoorL" if s > 0 else "DoorR"
        sx, sy, sz = D["size"]
        h = D["handle"]
        pos = (D["x"], s * (sy / 2 + 0.001), D["z0"] + sz / 2)
        hx, hy, hz = h["size"]
        gx = -(sx + hx) / 2
        yh, zh = s * h["y"] - pos[1], h["z"] - pos[2]
        parts = [box_part("panel", (sx, sy, sz), (0, 0, 0)), box_part("grip", (0.010, hy, hz), (-(sx / 2 + hx - 0.005), yh, zh))]
        parts += [box_part(f"post{i}", (hx - 0.010, hy, 0.012), (-(sx / 2 + (hx - 0.010) / 2), yh, zh + k * (hz / 2 - 0.006))) for i, k in enumerate((1, -1))]
        b = Body(n, "rigid", parts, pos, mass=D["mass"], friction=tuple(D["friction"]), color=(0.60, 0.66, 0.62), tags=[],
                 meta={"part_colors": {"grip": DARK, "post": DARK}})
        for i, z in enumerate((sz / 2 - 0.010, -sz / 2 + 0.010)):
            stripe(b, f"line{i}", (0.0008, sy - 0.02, 0.002), (-sx / 2 - 0.0004, 0.0, z), (0.42, 0.47, 0.44))
        sets.dress(b, {"color": [0.60, 0.66, 0.62], "roughness": 0.45}, part_materials={"grip": "powder_black", "post": "powder_black"})
        ep.add(b)
        ep.joints.append(Joint(f"{n}_rail", "prismatic", None, n, anchor=pos, axis=(0.0, 1.0, 0.0), stiffness=0.0, damping=D["damping"],
                               limits=(-0.002, D["travel"]) if s > 0 else (-D["travel"], 0.002)))
        return n

    def _dressing(self, ep, C, z) -> None:
        rng = sets.set_rng(ep, "bays")
        hw = C["half_width"]
        props.books(ep, "BooksL", C["x"][0] + 0.03, hw / 2 + 0.012, hw - 0.12, z, rng)
        props.books(ep, "BooksR", C["x"][0] + 0.03, -hw + 0.06, -hw / 2 - 0.06, z, rng)
        props.books(ep, "Boxes", C["x"][0] + 0.05, -hw / 2 + 0.03, -0.10, z, rng, height=(0.12, 0.20))
