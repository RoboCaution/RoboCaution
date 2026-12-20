"""collateral.rack_hotswap — hot-swap a drive past hanging fibre patch cords."""
from __future__ import annotations

import math

import numpy as np

from ...core.geometry import quat_from_yaw, quat_rotate
from ...core.layout import Body, Chain, Joint, Part, Shape, box_part
from ...core.scene import COLORS, Scene, color
from ...registry import register_scene
from .. import sets
from ..visuals import GREEN, INK, STEEL, WHITE, stripe


def arc_nodes(top, bottom, n_seg: int, seg_len: float, bow_dir) -> np.ndarray:
    """Nodes of a planar polygonal arc with n_seg equal segments hanging from top to bottom,
    bowed toward ``bow_dir`` (the slack shape the cable starts in before settling)."""
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    chord = np.linalg.norm(top - bottom)
    if n_seg * seg_len <= chord + 1e-9:
        return np.linspace(top, bottom, n_seg + 1)

    def span(R):     # chord spanned by n_seg segments inscribed in a circle of radius R
        phi = 2 * math.asin(min(1.0, seg_len / (2 * R)))
        total = n_seg * phi
        return 2 * R * math.sin(total / 2) if total < 2 * math.pi else - 1.0

    lo, hi = seg_len / 2 + 1e-9, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if span(mid) < chord else (lo, mid)
    R = (lo + hi) / 2
    phi = 2 * math.asin(seg_len / (2 * R))
    total = n_seg * phi
    u = (bottom - top) / chord                       # along chord
    b = np.asarray(bow_dir, float)
    b = b - (b @ u) * u
    b /= np.linalg.norm(b)
    mid = (top + bottom) / 2
    sag = R * (1 - math.cos(total / 2))
    center = mid + b * (sag - R)                     # circle center, opposite the bow
    angles = -total / 2 + phi * np.arange(n_seg + 1)
    # parametrise from the top node: rotate in the (u, b) plane around the center
    return np.array([center + R * (math.sin(a) * u + math.cos(a) * b) for a in angles])


BEZEL = (.064, .078, .091)
SLOT = (.004, .006, .008)
PRINT = 0.001           # thickness of a printed detail (flat: no collision)


def print_drive(body: Body, parts: list, led=None) -> None:
    """Flat prints on a drive carrier (body frame: origin = front-face centre, +x into the bay):
    vented bezel either side of the pull-tab, grip ribs on the tab, an activity LED, the label on
    the top face. Nothing stands more than 1.5 mm proud of the colliders."""
    body.meta["part_colors"] = {"tab": STEEL}
    (lx, wy, hz), (tx, ty, tz) = parts[0]["size"], parts[1]["size"]
    tab_x = parts[1]["pos"][0] - tx / 2                     # tab front face
    for s in (-1, 1):
        side = "r" if s < 0 else "l"                        # USD prim names: letters, digits, _
        yb = s * (ty / 2 + (wy - ty) / 4)                   # bezel centre between tab and edge
        wb = (wy - ty) / 2 - 0.004
        stripe(body, f"bezel_{side}", (PRINT, wb, hz - 0.006), (-PRINT / 2, yb, 0.0), BEZEL)
        for j in range(4):
            stripe(body, f"slot_{side}{j}", (0.0004, wb - 0.006, 0.0022),
                   (-PRINT - 0.0002, yb, (j - 1.5) * 0.0042), SLOT)
    for j in (-1, 0, 1):
        stripe(body, f"rib{j + 1}", (PRINT, 0.002, tz - 0.004), (tab_x - PRINT / 2, 0.006 * j, 0.0), INK)
    if led is not None:
        stripe(body, "led", (0.0004, 0.004, 0.0025), (-PRINT - 0.0002, wy / 2 - 0.009, 0.0095), led)
    stripe(body, "label", (0.094, 0.066, PRINT), (lx / 2, 0.0, hz / 2 + PRINT / 2), (.67, .72, .73))
    for i in range(5):
        stripe(body, f"barcode{i}", (0.003, 0.034, 0.0004), (lx / 2 - 0.03 + 0.006 * i, -0.01, hz / 2 + PRINT + 0.0002), INK)


def print_patch_panel(body: Body, size, cord_ys=()) -> None:
    """Flat port prints on the patch panel's front face (x = -size_x / 2 in its frame): an LC port
    above every cord's plug, empty ports on a 25 mm grid between them, a white label strip above."""
    fx = -size[0] / 2
    n = int(size[1] / 0.025) - 1
    grid = [(i - (n - 1) / 2) * 0.025 for i in range(n)]
    ys = sorted([*cord_ys, *(y for y in grid if all(abs(y - c) >= 0.02 for c in cord_ys))])
    for i, y in enumerate(ys):
        y = y - body.pos[1]
        stripe(body, f"port{i}", (PRINT, 0.017, 0.013), (fx - PRINT / 2, y, -0.010), STEEL)
        stripe(body, f"socket{i}", (0.0004, 0.011, 0.007), (fx - PRINT - 0.0002, y, -0.010), SLOT)
    stripe(body, "label", (PRINT, size[1] - 0.04, 0.008), (fx - PRINT / 2, 0.0, 0.015), WHITE)


@register_scene
class RackHotswap(Scene):
    task_id = "collateral.rack_hotswap"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        self.pedestal(ep)

        # ---- chassis --------------------------------------------------------------------
        ch = S.obj("Chassis")
        parts = [box_part(p["name"], p["size"], p["pos"]) for p in ch["parts"]]
        dv = ch["dividers"]
        x0, x1 = dv["x"]
        z0, z1 = dv["z"]
        for i, y in enumerate(dv["y"]):
            parts.append(box_part(f"divider{i}", (x1 - x0, dv["thickness"], z1 - z0),
                                  ((x0 + x1) / 2, y, (z0 + z1) / 2)))
        ep.add(Body("Chassis", "static", parts, (0, 0, 0), color=STEEL,
                    meta={"part_colors": {"top": (.055, .073, .09)}}))
        # The rack around the server, the cart under the tray and the robot's mount are set
        # dressing (sets.data_center_aisle at the end of build()).
        chassis = ep.body("Chassis")
        for n in ("PatchPanel", "CableManager"):
            ep.add(self.body_from_spec(n, kind="static", color=INK))

        # ---- carriers -----------------------------------------------------------------------
        co = S.obj("Carrier")
        cparts = [box_part(p["name"], p["size"], p["pos"]) for p in co["parts"]]
        fr = S.reset("carrier_friction")["range"]
        bays = ch["bay_centers_y"]
        target = rng.integers(0, len(bays))
        y_t = bays[target]
        carriers = []
        for i, y in enumerate(bays):
            name = "CarrierFaulty" if i == target else f"Carrier{i}"
            ep.add(Body(name, "rigid", cparts, (co["seated_origin_x"], y, ch["bay_center_z"]),
                        mass=co["mass"], friction=rng.friction(co["friction"], fr),
                        color=COLORS["black"], tags=["carrier"], meta={"bay": i}))
            carriers.append(name)

        tr = S.obj("Tray")
        toff = rng.xy(S.reset("tray")["pos_xy"])
        tray_pos = np.asarray(tr["pos"]) + [*toff, 0.0]
        ep.add(self.body_from_spec("Tray", pos=tray_pos, kind="static", color=INK))
        sp, fs = S.obj("SpareSlot"), S.obj("FaultySlot")
        sq = quat_from_yaw(sp["yaw_deg"])
        spare_center = np.asarray(sp["center"]) + [*toff, 0.0]
        spare_origin = spare_center - quat_rotate(sq, co["parts"][0]["pos"])
        ep.add(Body("CarrierSpare", "rigid", cparts, spare_origin, sq, mass=co["mass"],
                    friction=rng.friction(co["friction"], fr), color=COLORS["black"], tags=["carrier"]))
        carriers.append("CarrierSpare")
        # Drives and the patch panel are drawn as their colliders plus flat prints.
        for name in carriers:
            led = None if name == "CarrierSpare" else ((.95, .02, .01) if name == "CarrierFaulty" else (.05, .85, .2))
            print_drive(ep.body(name), co["parts"], led)
        faulty_center = (np.asarray(fs["center"]) + [*toff, 0.0]).tolist()
        for slot, c, label in ((sp, spare_center, "SPARE"), (fs, faulty_center, "FAULTY")):
            ep.add(Body(f"{label.title()}SlotMark", "visual",
                        [Part("geom", Shape.box((0.168, 0.124, 0.001)))],
                        (c[0], c[1], tray_pos[2] + tr["size"][2] / 2 + 0.0005), quat_from_yaw(slot["yaw_deg"]),
                        color=GREEN if label == "SPARE" else (.77, .015, .008), meta={"label": label}))

        led = S.obj("Led")
        ep.add(Body("Led", "visual", [Part("geom", Shape.box(led["size"]))],
                    np.array([0.0, y_t, ch["bay_center_z"]]) + led["offset"], color=color(led["color"]),
                    meta={"emissive": True}))

        # Repeat the front indicator on the top flange so it also reads in the oblique view.
        top = next(p for p in parts if p.name == "top")
        print_z = top.pos[2] + top.shape.size[2] / 2 + .0005
        stripe(chassis, "fault", (.040, .065, .001), (.021, y_t, print_z),
               color(led["color"]))
        for i, y in enumerate(bays):
            for j in range(5):
                stripe(ep.body("Chassis"), f"vent{i}_{j}", (.052, .007, .001),
                       (.084, y + (j - 2) * .016, print_z), INK)

        # ---- patch cords ----------------------------------------------------------------------
        rc = S.reset("cables")
        ys = []
        if diff["g_side"] is not None:                 # easy: no flanking cords
            flank = rc["flank"] + diff["g_side"]
            ys = [y_t - flank, y_t + flank]
        if diff["front_cable"]:
            ys.append(y_t + rng.choice([-1.0, 1.0]) * diff["front_cable"])
        cands = rng.permutation([y for y in dv["y"] if abs(y - y_t) > 0.06])
        for y in cands:
            if len(ys) >= diff["n_cables"]:
                break
            if all(abs(y - z) >= rc["min_spacing"] for z in ys):
                ys.append(y)
        pl, cb = S.obj("Plug"), S.obj("Cable")
        jt = pl["joint_to_panel"]
        k_scale = S.reset("plug_stiffness")["scale"]
        slack_rng = diff["slack"]
        cables = []
        for i, yc in enumerate(ys):
            plug_pos = np.array([pl["x"], yc, pl["z"]])
            ep.add(Body(f"Plug{i}", "rigid", [Part("geom", Shape.box(pl["size"]))], plug_pos,
                        mass=pl["mass"], friction=(0.6, 0.5), color=COLORS["blue"], tags=["plug"]))
            k = rng.scale(jt["linear_stiffness"], k_scale)
            ep.joints.append(Joint(f"Plug{i}_spring", "d6_spring", None, f"Plug{i}", anchor=plug_pos,
                                   stiffness=k, damping=jt["linear_damping"], meta={"rotation": "locked"}))
            top = plug_pos - [0, 0, pl["size"][2] / 2]
            bottom = np.array([cb["bottom_anchor"]["x"], yc, cb["bottom_anchor"]["z"]])
            ratio = rng.uniform(*slack_rng)
            seg = ratio * np.linalg.norm(top - bottom) / cb["segments"]
            nodes = arc_nodes(top, bottom, cb["segments"], seg, cb["bow_dir"])
            ep.chains.append(Chain(f"Cable{i}", nodes.tolist(), cb["radius"], cb["segment_mass"],
                                   cb["joint"]["stiffness"], cb["joint"]["damping"],
                                   top_attach=f"Plug{i}", bottom_attach=None,
                                   meta={"slack_ratio": ratio, "segment_length": seg}))
            cables.append({"name": f"Cable{i}", "plug": f"Plug{i}", "y": float(yc),
                           "anchor": plug_pos.tolist(), "stiffness": k})

        print_patch_panel(ep.body("PatchPanel"), S.obj("PatchPanel")["size"], [c["y"] for c in cables])

        robot_all = [*ep.robot_links["hand"], *ep.robot_links["fingers"], *[f"{p}/*" for p in robot.prefixes]]
        for c in carriers:
            ep.add_sensor(f"{c}_contact", c, robot_all)

        if any(abs(c["y"]) > S.obj("PatchPanel")["size"][1] / 2 for c in cables):
            ep.params["spec_warning"] = "a cord lies outside the patch-panel span"
        ep.params.update({
            "target_bay": int(target), "y_t": float(y_t), "bay_z": ch["bay_center_z"],
            "carriers": carriers, "others": [c for c in carriers if c not in ("CarrierFaulty", "CarrierSpare")],
            "cables": cables, "faulty_slot": faulty_center, "spare_origin0": spare_origin.tolist(),
            "carrier_body_offset": co["parts"][0]["pos"], "carrier_length": co["parts"][0]["size"][0],
        })

        # ---- set: the cold aisle of a data hall (scenes/sets.py), built last from its own random
        # stream. Rack equipment fills the rack above and below the server; its fronts are colliders
        # in the plane x = 0, behind the hanging cords and the patch panel / cable manager.
        lid, floor = (next(p for p in parts if p.name == n) for n in ("top", "bottom"))
        z_lo = floor.pos[2] - floor.shape.size[2] / 2 - 0.002
        z_hi = lid.pos[2] + lid.shape.size[2] / 2 + 0.002
        pp, cm = S.obj("PatchPanel"), S.obj("CableManager")
        pp_lo, pp_hi = pp["pos"][2] - pp["size"][2] / 2, pp["pos"][2] + pp["size"][2] / 2
        cm_lo, cm_hi = cm["pos"][2] - cm["size"][2] / 2, cm["pos"][2] + cm["size"][2] / 2
        sets.data_center_aisle(ep, rack_front_x=0.0, rack_y=(-0.40, 0.40), tray="Tray",
                               fill=((0.10, cm_lo - 0.02), (cm_hi + 0.005, z_lo), (z_hi, pp_lo - 0.005),
                                     (pp_hi + 0.005, 1.96)))
