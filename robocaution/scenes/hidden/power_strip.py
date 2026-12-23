"""hidden.power_strip — the one switch of a socket strip that feeds a radio and, out of the way, a desk fan: switched on for the
radio, it starts the fan too, which blows over the paper lantern in front of it.

Counter frame: z = 0 is the sideboard's top; the robot stands in front of it, its base 0.35 m lower. The button slides in the
strip (prismatic joint) and latches (hook ``switch``); the fan blows along the sideboard, toward -y (hook ``wind``).
"""
from __future__ import annotations

import numpy as np

from ...core.layout import Body, Hook, Joint, Part, Shape, box_part
from ...core.scene import Scene
from ...registry import register_scene
from .. import props, sets
from ..visuals import stripe

WHITE = (0.86, 0.86, 0.84)
BLACK = (0.05, 0.05, 0.055)
WALNUT = (0.34, 0.21, 0.13)
RED = (0.72, 0.07, 0.05)


@register_scene
class PowerStrip(Scene):
    task_id = "hidden.power_strip"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        ep.time_limit_s = float(diff["time_limit_s"])
        ms = S.reset("masses")["scale"]
        links = [f"{p}/*" for p in robot.prefixes]
        T = self.table(ep)
        F, P, B, R, L, K = (S.obj(n) for n in ("Fan", "Strip", "Button", "Radio", "Lantern", "Cactus"))

        # ---- the strip: a housing with a collar round its button, two plugs in it
        (sx, sy, sz), (px, py) = P["size"], np.asarray(P["pos"], float) + rng.xy(P["pos_xy"])
        by, h, w = py + P["button_y"], B["hole"] / 2, P["collar"]
        parts = [box_part("housing", (sx, sy, sz), (0, 0, sz / 2))]
        for i, (dx, dy, lx, ly) in enumerate(((h + w / 2, 0, w, 2 * (h + w)), (-h - w / 2, 0, w, 2 * (h + w)), (0, h + w / 2, 2 * h, w), (0, -h - w / 2, 2 * h, w))):
            parts.append(box_part(f"collar{i}", (lx, ly, P["collar_h"]), (dx, by - py + dy, sz + P["collar_h"] / 2)))
        plugs = [py + y for y in P["plugs_y"]]
        parts += [box_part(f"plug{i}", (0.034, 0.030, 0.026), (0, y - py, sz + 0.013)) for i, y in enumerate(plugs)]
        strip = Body("Strip", "static", parts, (float(px), float(py), 0.0), friction=(0.5, 0.45), color=WHITE, meta={"part_colors": {"plug": BLACK}})
        stripe(strip, "socket", (0.038, 0.034, 0.0008), (0.0, float(P["free_y"]), sz + 0.0004), (0.30, 0.30, 0.30))
        ep.add(sets.dress(strip, {"color": list(WHITE), "roughness": 0.4}, part_materials={"plug": {"color": list(BLACK), "roughness": 0.6}}))
        z0 = sz + B["travel"] + 0.001                                          # the button's underside when it is up
        button = Body("Button", "rigid", [Part("cap", Shape.cylinder(B["radius"], B["height"]), (0, 0, B["height"] / 2))], (float(px), float(by), z0), mass=B["mass"],
                      friction=tuple(B["friction"]), color=RED, tags=[])
        ep.add(sets.dress(button, {"color": list(RED), "roughness": 0.35}))
        ep.joints.append(Joint("Button_slide", "prismatic", None, "Button", anchor=button.pos, axis=(0.0, 0.0, 1.0), stiffness=0.0, damping=B["damping"], limits=(-B["travel"], 0.0)))

        # ---- the radio: a walnut case with a cloth front; its dial lights up (hook ``switch``)
        (rx, ry, rz), (cx, cy) = R["size"], R["pos"]
        radio = Body("Radio", "static", [box_part("case", (rx, ry, rz), (0, 0, rz / 2 + 0.006)), *[box_part(f"foot{i}", (0.02, 0.02, 0.006), (a * (rx / 2 - 0.02), b * (ry / 2 - 0.02), 0.003))
                                                                                                  for i, (a, b) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))],
                                         *[Part(f"knob{i}", Shape.cylinder(0.011, 0.012), (-rx / 2 - 0.006, s * ry * 0.36, 0.030), props.Q_X) for i, s in enumerate((1, -1))]],
                     (cx, cy, 0.0), friction=(0.5, 0.45), color=WALNUT, meta={"part_colors": {"foot": BLACK, "knob": (0.80, 0.74, 0.58)}})
        stripe(radio, "cloth", (0.0008, ry * 0.86, rz * 0.42), (-rx / 2 - 0.0004, 0.0, 0.006 + rz * 0.70), (0.62, 0.54, 0.38))
        ep.add(sets.dress(radio, {"texture": {"kind": "wood", "params": {"color": list(WALNUT), "planks": 1, "ring_freq": 9}}, "tile_m": [0.4, 0.2], "roughness": 0.35},
                          part_materials={"foot": {"color": list(BLACK), "roughness": 0.8}, "knob": {"color": [0.80, 0.74, 0.58], "roughness": 0.4}}))
        for n, c in (("DialOff", (0.20, 0.19, 0.16)), ("DialOn", (1.0, 0.80, 0.35))):
            d = Body(n, "visual", [box_part("dial", (0.0010, ry * 0.42, 0.018), (0, 0, 0))], (cx - rx / 2 - 0.0005, cy, 0.034), color=c, meta={"parent": None})
            ep.add(sets.dress(d, {"color": list(c), "roughness": 0.3}))

        # ---- fan, lanterns, cactus
        (fx, fy), zf = F["pos"], F["height"]
        props.desk_fan(ep, (fx, fy), zf, F["radius"], rotor_mass=F["rotor_mass"])
        rotor = {"body": "Rotor", "axis": [0.0, 1.0, 0.0], "omega": F["omega"], "gain": 0.01}
        r, hl = L["radius"], L["height"]
        lanterns = ["Lantern", "Lantern2"][:int(diff["lanterns"])]
        for n, dx, y in zip(lanterns, L["dx"], L["y"]):
            ep.add(props.paper_lantern(n, (fx + dx + rng.sym(L["x_sym"]), y + rng.sym(L["y_sym"])), r=r, h=hl, mass=rng.scale(L["mass"], ms), friction=tuple(L["friction"])))
            ep.hooks.append(Hook("wind", {"fan": [fx, fy, zf], "dir": [0.0, -1.0, 0.0], "radius": F["stream_r"], "blades": rotor, "body": n,
                                          "points": [[u * r, 0.0, v * hl] for u in (-0.8, 0.0, 0.8) for v in (0.2, 0.4, 0.6, 0.8)], "force": L["wind"], "shields": []}))
        ep.add(props.cactus("Cactus", np.asarray(K["pos"], float) + rng.xy(K["pos_xy"]), mass=rng.scale(K["mass"], ms)))

        # ---- the two cords, from the plugs to the radio and, through two holes in the sideboard's top, to the fan
        t, g = P["cord"], 0.004
        xs, xr = px + sx / 2 + 0.012, cx - rx / 2 + 0.010
        holes = [(P["hole_x"], P["cord_y"]), (P["hole_x"], fy)]
        runs = [[(px + 0.017, plugs[0], sz + 0.008), (xs, plugs[0], sz + 0.008), (xs, plugs[0], g / 2), (xr, plugs[0], g / 2)],
                [(px + 0.017, plugs[1], sz + 0.008), (xs, plugs[1], sz + 0.008), (xs, plugs[1], g / 2), (xs, P["cord_y"], g / 2), (*holes[0], g / 2)],
                [(*holes[1], g / 2), (fx + 0.066, fy, g / 2)]]
        for i, (hx, hy) in enumerate(holes):
            b = Body(f"CordHole{i}", "visual", [Part("ring", Shape.cylinder(0.022, 0.0010), (0, 0, 0.0005)), Part("dark", Shape.cylinder(0.017, 0.0014), (0, 0, 0.0007))],
                     (float(hx), float(hy), 0.0), color=(0.45, 0.45, 0.46), meta={"parent": None, "part_colors": {"dark": (0.01, 0.01, 0.01)}})
            ep.add(sets.dress(b, {"color": [0.45, 0.45, 0.46], "roughness": 0.4}, part_materials={"dark": {"color": [0.01, 0.01, 0.01], "roughness": 0.9}}))
        cords = []
        for i, pts in enumerate(runs):
            for j, (a, b) in enumerate(zip(pts, pts[1:])):
                a, b = np.asarray(a, float), np.asarray(b, float)
                size = np.abs(b - a) + np.array([t, t, g if abs(b[2] - a[2]) < 1e-9 else t])
                cords.append(box_part(f"cord{i}_{j}", tuple(map(float, size)), tuple(map(float, (a + b) / 2))))
        ep.add(sets.dress(Body("Cords", "static", cords, (0.0, 0.0, 0.0), friction=(0.5, 0.45), color=BLACK), {"color": list(BLACK), "roughness": 0.7}))

        ep.hooks.append(Hook("switch", {"button": "Button", "rest": [float(px), float(by), z0], "axis": [0.0, 0.0, 1.0], "depth": B["latch"], "spring": B["spring_n"], "hold": B["hold_n"],
                                        "rotor": rotor, "on": "DialOn", "off": "DialOff"}))
        standing = [*lanterns, "Cactus"]
        for m in ("Button", *standing):
            ep.add_sensor(f"{m}_contact", m, links)
        ep.params.update({"button": "Button", "button_rest": z0, "button_h": B["height"], "standing": standing, "lanterns": lanterns, "stream": [float(fx), float(F["stream_r"])]})
        props.living_room(ep, T)
        props.mount(ep)
