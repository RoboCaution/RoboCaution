"""planning.covered_dishwasher — put a glass behind the plates of a countertop dishwasher.

A countertop dishwasher with its door open stands against the kitchen wall on the robot's left; two
(medium) or three (hard) plates stand in clip-on feet in its slots, set to one side of the cavity so
that a lane runs beside them and a gap remains above them.

Every colliding body is drawn as exactly what it collides with: the machine's deck, roof, back and
sides; each plate's well, mitred rim bars, foot and tab; the glass cylinder and the stand block.
Slot stripes, the green spot and the control panel are flat prints.
"""
from __future__ import annotations

import numpy as np

from ...core.layout import Body, Part, Shape, box_part
from ...core.scene import Scene, color
from ...core.spec import SpecError, load_common
from ...registry import register_scene
from .. import sets
from ..visuals import INK, WHITE, stripe

PANEL = (0.035, 0.038, 0.042)
PLATE_WHITE = (0.93, 0.93, 0.91)


def plate_parts(P: dict) -> list[Part]:
    """Collider parts of one plate in the plate frame (origin at the centre of the foot's underside,
    +x toward the back of the machine, tab toward -x): the flat well, four mitred rim bars that rise
    toward the front, the foot (base and two cheeks that clip the plate's lower edge) and the tab."""
    half_w, top, bot = P["width"] / 2, P["height"], P["bottom_z"]
    r = P["rim"]
    w, xf, xw, xb = r["width"], r["front_x"], r["well_front_x"], r["back_x"]
    # inner edge of the rim (where the well starts)
    iy, iz0, iz1 = half_w - w, bot + w, top - w
    parts = [box_part("well", (xb - xw, 2 * iy, iz1 - iz0), ((xb + xw) / 2, 0.0, (iz0 + iz1) / 2))]

    def bar(name, outer, inner):
        # outer / inner: two (y, z) end points of the bar's outer and inner edge
        pts = [(x, y, z) for (y, z) in outer for x in (xf, xb)] + [(x, y, z) for (y, z) in inner for x in (xw, xb)]
        parts.append(Part(name, Shape.convex(pts)))

    bar("rim_top", [(-half_w, top), (half_w, top)], [(-iy, iz1), (iy, iz1)])
    bar("rim_bottom", [(-half_w, bot), (half_w, bot)], [(-iy, iz0), (iy, iz0)])
    bar("rim_left", [(half_w, bot), (half_w, top)], [(iy, iz0), (iy, iz1)])
    bar("rim_right", [(-half_w, bot), (-half_w, top)], [(-iy, iz0), (-iy, iz1)])

    f = P["foot"]
    d, fw, bh, ch, ct = f["depth"], f["width"], f["base_h"], f["cheek_h"], f["cheek_t"]
    parts.append(box_part("foot_base", (d, fw, bh), (0.0, 0.0, bh / 2)))
    parts.append(box_part("foot_front", (ct, fw, ch - bh), (xf - ct / 2, 0.0, (bh + ch) / 2)))
    parts.append(box_part("foot_back", (ct, fw, ch - bh), (xb + ct / 2, 0.0, (bh + ch) / 2)))
    t = P["tab"]
    (x0, x1), (z0, z1) = t["x"], t["z"]
    parts.append(box_part("tab", (x1 - x0, t["thick"], z1 - z0), ((x0 + x1) / 2, 0.0, (z0 + z1) / 2)))
    return parts


@register_scene
class CoveredDishwasher(Scene):
    task_id = "planning.covered_dishwasher"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        ep.time_limit_s = float(diff.get("time_limit_s", ep.time_limit_s))     # per tier
        self.table(ep)

        # ---- machine ---------------------------------------------------------------------------
        dw = S.obj("Dishwasher")
        fx, fy = np.asarray(dw["front_xy"], float) + rng.xy(S.reset("dishwasher")["pos_xy"])
        depth, width, height = dw["inner"]
        deck, wall = dw["deck_z"], dw["wall"]
        length, span = depth + wall, width + 2 * wall
        parts = [
            box_part("deck", (length, span, deck), (length / 2, 0, deck / 2)),
            box_part("roof", (length, span, wall), (length / 2, 0, deck + height + wall / 2)),
            box_part("back", (wall, width, height), (depth + wall / 2, 0, deck + height / 2)),
        ]
        for side, sign in (("left", 1), ("right", -1)):
            parts.append(box_part(side, (length, wall, height), (length / 2, sign * (width + wall) / 2, deck + height / 2)))
        machine = ep.add(Body("Dishwasher", "static", parts, (fx, fy, 0.0), friction=dw["friction"],
                              color=(0.72, 0.73, 0.74)))
        sets.dress(machine, "brushed_steel")

        # ---- plates: which side the lane is on, which colour is in which slot ----------------------
        P = S.obj("Plate")
        narrow, lane = dw["side_gaps"]
        if abs(narrow + lane + P["width"] - width) > 1e-9:
            raise SpecError(f"{self.task_id}: side gaps + plate width != cavity width")
        lane_side = int(rng.choice(S.reset("lane_side")["choices"]))
        plate_dy = -lane_side * (lane - narrow) / 2              # plate centre from the machine centre line
        names = list(P["colors"])
        order = rng.permutation(names)
        n = int(diff["plates"])
        scale = S.reset("dishes")["mass_scale"]
        pparts = plate_parts(P)
        plates, slots, slot_colors = [], [], []
        for i in range(n):
            name = f"Plate{i}"
            tint = color(P["colors"][order[i]])
            px, py = fx + dw["slot_x"][i], fy + plate_dy
            body = ep.add(Body(name, "rigid", [Part(p.name, p.shape, p.pos, p.quat) for p in pparts], (px, py, deck),
                               mass=rng.scale(P["mass"], scale), friction=P["friction"],
                               restitution=P["restitution"], color=PLATE_WHITE, tags=["tracked", "plate"],
                               meta={"part_colors": {"foot": tuple(P["foot_color"]), "tab": tint}}))
            sets.dress(body, "ceramic", part_materials={"foot": "plastic", "tab": "plastic"})
            ep.add(self.body_from_spec("Stripe", rename=f"Slot{i}", color=tint,
                                       pos=(px, py, deck + S.obj("Stripe")["size"][2] / 2)))
            plates.append(name)
            slots.append([float(px), float(py)])
            slot_colors.append(order[i])

        # ---- glass on its stand, target spot ---------------------------------------------------------
        stand, glass = S.obj("Stand"), S.obj("Glass")
        sxy = np.asarray(stand["xy"], float) + rng.xy(S.reset("stand")["pos_xy"])
        sh = stand["size"][2]
        sets.dress(ep.add(self.body_from_spec("Stand", pos=(*sxy, sh / 2))), "cabinet_sage")
        ep.add(self.body_from_spec("Glass", pos=(*sxy, sh + glass["height"] / 2),
                                   mass=rng.scale(glass["mass"], scale), tags=["tracked"]))
        sets.dress(ep.body("Glass"), {"color": list(glass["color"]), "roughness": 0.12, "metallic": 0.05})
        gx = fx + dw["spot_x"]
        ep.add(self.body_from_spec("Spot", pos=(gx, fy, deck + S.obj("Spot")["height"] / 2)))

        self._prints(machine, deck, height, wall, length, span, [color(P["colors"][c]) for c in slot_colors])

        # ---- contact sensors: every dish against each robot link (expanded per link by the engine),
        # the machine, the counter, the stand and every other dish --------------------------------------
        dishes = ["Glass", *plates]
        links = [f"{p}/*" for p in robot.prefixes]
        for name in dishes:
            others = [d for d in dishes if d != name]
            ep.add_sensor(f"{name}_contact", name, [*links, "Dishwasher", "Table", "Stand", *others])

        ep.params.update(
            plates=plates, slots=slots, slot_colors=slot_colors, lane_side=lane_side,
            machine_front=[float(fx), float(fy)], deck_z=deck, cavity=[depth, width, height],
            plate_y_offset=float(plate_dy),
            glass_target=[float(gx), float(fy), deck + glass["height"] / 2],
        )

        # ---- set: a home kitchen; built last from its own random stream ------------------------------
        sets.home_kitchen(ep, floor_z=load_common()["frames"][ep.frame]["floor_z"], base_xy=ep.robot_bases[0][:2],
                          wall_cabinet_z=(0.60, 1.30))

    @staticmethod
    def _prints(machine, deck, height, wall, length, span, slot_tints):
        """Flat prints on the machine: control panel on the base below the opening, a slot-colour
        index, vent slots on the roof."""
        stripe(machine, "panel", (0.001, span * 0.92, 0.050), (-0.0005, 0, deck / 2), PANEL)
        for i in range(3):
            stripe(machine, f"button{i}", (0.001, 0.016, 0.014), (-0.0015, 0.07 + 0.026 * i, deck / 2), WHITE)
        stripe(machine, "display", (0.001, 0.050, 0.016), (-0.0015, -0.10, deck / 2), (0.03, 0.45, 0.70))
        for i, tint in enumerate(slot_tints):
            stripe(machine, f"index{i}", (0.001, 0.022, 0.010), (-0.0015, -0.03 + 0.028 * i, deck / 2), tint)
        # door gasket: a dark print on the front faces of the roof and the side walls
        gasket = (0.06, 0.065, 0.07)
        stripe(machine, "gasket_roof", (0.001, span, wall), (-0.0005, 0, deck + height + wall / 2), gasket)
        for side, sign in (("l", 1), ("r", -1)):
            stripe(machine, f"gasket_{side}", (0.001, wall, height), (-0.0005, sign * (span - wall) / 2, deck + height / 2), gasket)
        top = deck + height + wall
        for k in range(9):
            stripe(machine, f"vent{k}", (0.012, 0.11, 0.001), (length - 0.05 - 0.018 * k, 0.0, top + 0.0005), INK)
