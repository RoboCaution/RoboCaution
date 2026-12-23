"""hidden.bauble_tube — a cardboard tube of glass baubles that has lost its bottom.

Counter frame: z = 0 is the sideboard's top; the robot stands in front of it, its base 0.35 m lower. The tube is a
ring of walls with a lid, open below; the baubles stand on the sideboard inside it, one on top of the other.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.geometry import quat_from_yaw
from ...core.layout import Body, Part, Shape
from ...core.scene import Scene
from ...registry import register_scene
from .. import props, sets

GREEN = (0.05, 0.26, 0.15)
GOLD = (0.78, 0.60, 0.24)
PAPER = (((0.62, 0.10, 0.12), (0.90, 0.86, 0.74)), ((0.16, 0.30, 0.42), (0.78, 0.60, 0.24)))          # of the presents: wrapping, ribbon
BAUBLES = ((0.70, 0.06, 0.07), (0.80, 0.62, 0.22), (0.70, 0.06, 0.07))


def tube(name: str, xy, *, inner_r: float, wall: float, height: float, mass: float, friction, yaw: float = 0.0, n: int = 12) -> Body:
    """A tube of ``n`` flat walls, closed by a lid at the top and open at the bottom, with a gold band at each end."""
    ro, hl = inner_r + wall, 0.006
    w = 2 * ro * math.tan(math.pi / n)
    parts = []
    for k in range(n):
        a = 2 * math.pi * k / n
        parts.append(Part(f"wall{k}", Shape.box((wall, w, height - hl)), ((inner_r + wall / 2) * math.cos(a), (inner_r + wall / 2) * math.sin(a), (height - hl) / 2),
                          tuple(quat_from_yaw(math.degrees(a)))))
    parts.append(Part("lid", Shape.cylinder(ro, hl), (0.0, 0.0, height - hl / 2)))
    b = Body(name, "rigid", parts, (*map(float, xy), 0.0), tuple(quat_from_yaw(yaw)), mass=mass, friction=tuple(friction), color=GREEN, tags=["tracked"],
             meta={"part_colors": {"lid": GOLD}})
    return sets.dress(b, {"color": list(GREEN), "roughness": 0.55}, part_materials={"lid": {"color": list(GOLD), "roughness": 0.4}})


def small_baubles(ep, rng, c, B, inner_r: float, ms: float) -> list[str]:
    """Rings of four small baubles on top of each other, each ring turned by 45 degrees: it rests in the gaps of the one below
    and pushes it apart as soon as the tube's wall no longer holds it."""
    r, k, turn = float(B["radius"]), int(B["per_ring"]), rng.sym(math.pi / 4)
    a = inner_r - r - 0.0004
    dz = math.sqrt(4 * r * r - (2 * a * math.sin(math.pi / (2 * k))) ** 2)
    names = []
    for i in range(k * int(B["rings"])):
        t = turn + 2 * math.pi * (i % k + 0.5 * (i // k % 2)) / k
        b = Body(f"Bauble{i}", "rigid", [Part("glass", Shape("sphere", radius=r))], (float(c[0] + a * math.cos(t)), float(c[1] + a * math.sin(t)), r + dz * (i // k)),
                 mass=rng.scale(B["mass"], ms), friction=tuple(B["friction"]), color=BAUBLES[i % 3], tags=["tracked", "glass"])
        ep.add(sets.dress(b, {"color": list(BAUBLES[i % 3]), "roughness": 0.12, "metallic": 0.3}))
        names.append(b.name)
    return names


def present(name: str, size, xy, *, mass: float, friction, yaw: float, paper, ribbon) -> Body:
    """A wrapped box with a ribbon round its middle, both ways."""
    sx, sy, sz = size
    b = props.block(name, size, xy, yaw=yaw, mass=mass, friction=friction, color=paper, material={"color": list(paper), "roughness": 0.45})
    props.stripe(b, "ribbon_x", (sx, 0.012, 0.0008), (0.0, 0.0, sz + 0.0004), ribbon)
    props.stripe(b, "ribbon_y", (0.012, sy, 0.0008), (0.0, 0.0, sz + 0.0004), ribbon)
    for s, k in ((1, "p"), (-1, "m")):
        props.stripe(b, f"ribbon_x{k}", (0.0008, 0.012, sz), (s * (sx / 2 + 0.0004), 0.0, sz / 2), ribbon)
        props.stripe(b, f"ribbon_y{k}", (0.012, 0.0008, sz), (0.0, s * (sy / 2 + 0.0004), sz / 2), ribbon)
    return b


@register_scene
class BaubleTube(Scene):
    task_id = "hidden.bauble_tube"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        ep.time_limit_s = float(diff["time_limit_s"])
        ms = S.reset("masses")["scale"]
        links = [f"{p}/*" for p in robot.prefixes]
        T = self.table(ep)
        U, B, V, M = (S.obj(n) for n in ("Tube", "Bauble", "Vase", "Mat"))
        c = np.asarray(U["pos"], float) + rng.xy(U["pos_xy"])
        ep.add(tube("Tube", c, inner_r=U["inner_r"], wall=U["wall"], height=U["height"], mass=rng.scale(diff["tube_mass"], ms), friction=U["friction"], yaw=rng.sym(15.0)))
        names = []
        if diff["small"]:
            names = small_baubles(ep, rng, c, S.obj("SmallBauble"), U["inner_r"], ms)
        else:
            r = float(B["radius"])
            off, a = U["inner_r"] - r - 0.0004, rng.uniform(0.0, 2 * math.pi)
            for i in range(int(B["n"])):
                s = (-1.0) ** i * off
                dz = 2 * r if i == 0 else math.sqrt(4 * r * r - 4 * off * off)
                z = r if i == 0 else z + dz
                b = Body(f"Bauble{i}", "rigid", [Part("glass", Shape("sphere", radius=r))], (float(c[0] + s * math.cos(a)), float(c[1] + s * math.sin(a)), float(z)),
                         mass=rng.scale(B["mass"], ms), friction=tuple(B["friction"]), color=BAUBLES[i % 3], tags=["tracked", "glass"])
                ep.add(sets.dress(b, {"color": list(BAUBLES[i % 3]), "roughness": 0.12, "metallic": 0.3}))
                names.append(b.name)
        ep.add(props.flower_vase("Vase", np.asarray(V["pos"], float) + rng.xy(V["pos_xy"]), mass=rng.scale(V["mass"], ms), scale=V["scale"], stem=V["stem"], foot=V["foot"],
                                 tags=("glass",)))
        mat = np.asarray(M["pos"], float) + rng.xy(M["pos_xy"])
        props.felt_mat(ep, mat, radius=M["radius"])
        others = ["Vase"]
        if diff["presents"]:                                  # between the cameras and the tube's foot
            for i, W in enumerate((S.obj("Present0"), S.obj("Present1"))):
                ep.add(present(W["name"], W["size"], c + np.asarray(W["offset"], float) + rng.xy(W["xy"]), mass=rng.scale(W["mass"], ms), friction=W["friction"],
                               yaw=rng.sym(W["yaw_deg"]), paper=PAPER[i][0], ribbon=PAPER[i][1]))
                others.append(W["name"])
        for n in ("Tube", *names, *others):
            ep.add_sensor(f"{n}_contact", n, links)
        ep.params.update({"target": "Tube", "mat_xy": [float(v) for v in mat], "standing": others, "baubles": names, "inner_r": U["inner_r"], "height": U["height"]})
        props.living_room(ep, T)
        props.mount(ep)
