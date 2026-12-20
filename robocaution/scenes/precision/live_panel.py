"""precision.live_panel — press a reset button behind live busbars with a hot stick.

Floor frame; the cabinet's open front is the plane x = 0, the back plate's front face x = 0.26.
Three layers of bare conductors stand between the front and the relay's reset button: horizontal
busbars (layer 1), vertical droppers (layer 2) and, on hard, slanted jumpers (layer 3). The sampler
picks the button, then an oblique straight line from it, and places one gap of each layer on that
line (sample_layout). An earthed steel inner cover with a cut-out frames the exposed section, so every route to
the button runs through the conductor gaps.

Every body is drawn as what it collides with: conductors, supports, cover, relay with its
octagonal bore, button, rod (shaft + square handle, one rigid body), cradle forks. Flat prints
(labels, signs, the wiring diagram) have no collision. The lamp lens is two identical static
cylinders (red, green); the ``live_panel_lamp`` hook shows the green one once the button has
been in by the success depth for the hold time.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.geometry import quat_from_axis_angle, quat_from_yaw
from ...core.layout import Body, Hook, Joint, Part, Shape, box_part
from ...core.scene import Scene
from ...registry import register_scene
from .. import sets
from ..visuals import INK, WHITE, stripe

COPPER = {"color": [0.96, 0.50, 0.26], "roughness": 0.32, "metallic": 0.15}
CABINET_GREY = (0.78, 0.79, 0.77)          # RAL 7035 light grey
CABINET_MAT = {"base": "painted_steel", "color": list(CABINET_GREY)}
COVER_GREY = (0.60, 0.62, 0.63)
INSULATOR_RED = (0.16, 0.16, 0.17)          # glass-polyester busbar supports (dark grey)
INSULATOR = {"color": [0.16, 0.16, 0.17], "roughness": 0.55}
RELAY_GREY = (0.30, 0.32, 0.34)
BUTTON_BLACK = (0.025, 0.025, 0.028)
STEEL_ROD = (0.74, 0.75, 0.77)
HANDLE_ORANGE = (0.96, 0.42, 0.04)
CRADLE_YELLOW = (0.93, 0.74, 0.08)
SIGN_YELLOW = (0.97, 0.80, 0.05)
LAMP_RED = (1.0, 0.02, 0.01)
LAMP_GREEN = (0.02, 1.0, 0.08)


def _rot_x(angle_rad: float) -> tuple:
    return tuple(float(v) for v in quat_from_axis_angle([1.0, 0.0, 0.0], angle_rad))


# the cabinet's LED luminaire: two strips under the roof, one each side of the cable entry (x, y size)
LUM_SIZE = (0.05, 0.13)
LUM_INTENSITY = 52000.0         # per strip; the single 0.05 x 0.40 strip it replaced had 25000


def _luminaires(cab) -> list[tuple]:
    """(x, y) centres of the luminaire strips: at x = 0.07 (behind the inner cover, as the single strip
    before the roof was opened), in y against the side walls, clear of the roof opening."""
    w, t = cab["size"][1], cab["wall"]
    yc = w / 2 - t - 0.003 - LUM_SIZE[1] / 2
    assert yc - LUM_SIZE[1] / 2 > max(abs(v) for v in cab["top_opening"]["y"])
    return [(0.07, yc), (0.07, -yc)]


def _frame_parts(prefix: str, xs, ys, hole: dict, t: float, zc: float) -> list:
    """A horizontal sheet x = xs, y = ys, t thick at height zc, with the rectangular opening
    hole = {x: [..], y: [..]}: up to four box parts (front, back, left, right strips)."""
    (x0, x1), (y0, y1) = xs, ys
    (hx0, hx1), (hy0, hy1) = hole["x"], hole["y"]
    hx0, hx1 = max(hx0, x0), min(hx1, x1)
    out = []
    for name, (a, b), (c, d) in ((f"{prefix}_f", (x0, hx0), (y0, y1)), (f"{prefix}_b", (hx1, x1), (y0, y1)),
                                 (f"{prefix}_l", (hx0, hx1), (hy1, y1)), (f"{prefix}_r", (hx0, hx1), (y0, hy0))):
        if b - a > 1e-6 and d - c > 1e-6:
            out.append(box_part(name, (b - a, d - c, t), ((a + b) / 2, (c + d) / 2, zc)))
    return out


# ---------------------------------------------------------------- sampling (pure)
def line_point(button, yaw_deg, pitch_deg, s_yaw, s_pitch, x) -> np.ndarray:
    """Point of the sampled line at depth x. The line leaves the button face centre toward the front
    (-x) with yaw psi sideways (sign s_yaw) and pitch theta up / down (sign s_pitch)."""
    bx, by, bz = button
    psi, th = math.radians(yaw_deg), math.radians(pitch_deg)
    dx = bx - x
    return np.array([x, by + s_yaw * dx * math.tan(psi), bz + s_pitch * dx * math.tan(th) / math.cos(psi)])


def line_dir(yaw_deg, pitch_deg, s_yaw, s_pitch) -> np.ndarray:
    """Unit direction of the line from the button toward the front."""
    psi, th = math.radians(yaw_deg), math.radians(pitch_deg)
    return np.array([-math.cos(th) * math.cos(psi), s_yaw * math.cos(th) * math.sin(psi), s_pitch * math.sin(th)])


def _array_index_start(rng, n: int, s: int) -> int:
    """First index k0 of an array of n conductors at (k + 0.5) pitches from the gap centre, k = k0 ..
    k0 + n - 1. The gap lies between k = -1 and k = 0; the conductor on the button's side (k = -1 if
    the line moves to +s from the button, else k = 0) needs one more conductor beyond it."""
    ks = [k0 for k0 in range(-n + 1, 0) if (k0 <= -2 if s > 0 else k0 + n - 1 >= 1)]
    return int(rng.choice(ks))


def sample_layout(spec, diff: dict, rng) -> dict:
    """One episode's conductor layout (world frame). ``spec``: tier-resolved Spec; ``rng``: core Rng."""
    cab, bus, drp, jmp = (spec.obj(n) for n in ("Cabinet", "Busbar", "Dropper", "Jumper"))
    btn, cov = spec.obj("Button"), spec.obj("InnerCover")
    rs = spec.reset("button")
    yc = 0.5 * sum(cab["window"]["y"])
    zc = 0.5 * sum(cab["window"]["z"])
    button = np.array([btn["face_x"], yc + rng.sym(rs["pos_yz"]), zc + rng.sym(rs["pos_yz"])])
    yaw = rng.uniform(*diff["yaw_deg"])
    pitch = rng.uniform(*diff["pitch_deg"])
    s_yaw = float(rng.choice([-1.0, 1.0]))
    s_pitch = float(rng.choice([-1.0, 1.0]))
    g, margin = diff["gap"], diff["margin"]
    q = spec.reset("gap_offset")["frac"] * margin

    # layer 1: horizontal busbars, the gap in z
    p1 = line_point(button, yaw, pitch, s_yaw, s_pitch, bus["x"])
    off1 = rng.sym(q)
    zg = p1[2] + off1
    pitch1 = bus["height"] + g
    n1 = int(rng.choice(list(range(bus["count"][0], bus["count"][1] + 1))))
    k1 = _array_index_start(rng, n1, int(s_pitch))
    bars = [float(zg + (k + 0.5) * pitch1) for k in range(k1, k1 + n1)]

    # layer 2: vertical droppers, the gap in y
    p2 = line_point(button, yaw, pitch, s_yaw, s_pitch, drp["x"])
    off2 = rng.sym(q)
    yg = p2[1] + off2
    pitch2 = drp["diameter"] + g
    n2 = int(rng.choice(list(range(drp["count"][0], drp["count"][1] + 1))))
    k2 = _array_index_start(rng, n2, int(s_yaw))
    droppers = [float(yg + (k + 0.5) * pitch2) for k in range(k2, k2 + n2)]

    gaps = [{"layer": 1, "x": bus["x"], "axis": "z", "center": float(zg), "width": g, "offset": off1},
            {"layer": 2, "x": drp["x"], "axis": "y", "center": float(yg), "width": g, "offset": off2}]

    # layer 3 (hard): slanted jumpers in the plane x = jmp.x, the gap measured across them
    jumpers = []
    slant = None
    if diff["layers"] >= 3:
        g3 = diff["gap3"]
        slant = rng.uniform(*jmp["slant_deg"]) * float(rng.choice([-1.0, 1.0]))
        a = math.radians(slant)
        jdir = np.array([0.0, math.cos(a), math.sin(a)])
        mdir = np.array([0.0, -math.sin(a), math.cos(a)])
        p3 = line_point(button, yaw, pitch, s_yaw, s_pitch, jmp["x"])
        q3 = spec.reset("gap_offset")["frac"] * ((g3 - 2 * 0.004) / 2 - 0.002)
        off3 = rng.sym(q3)
        c3 = p3 + off3 * mdir
        pitch3 = jmp["diameter"] + g3
        shift = rng.sym(0.015)
        half = jmp["length"] / 2
        for k in range(-2, 2):
            c = c3 + (k + 0.5) * pitch3 * mdir + shift * jdir
            jumpers.append({"a": (c - half * jdir).tolist(), "b": (c + half * jdir).tolist()})
        gaps.append({"layer": 3, "x": jmp["x"], "axis": [0.0, float(mdir[1]), float(mdir[2])],
                     "center": c3.tolist(), "width": g3, "offset": off3})

    # cut-out of the inner cover: the bar stack and the dropper row plus a margin, grown where the
    # sampled line needs room at the cover
    r = 0.5 * spec.obj("Rod")["shaft"]["diameter"]
    m = cov["cutout_margin"]
    pc = line_point(button, yaw, pitch, s_yaw, s_pitch, cov["x"][0])
    lc = cov["line_clearance"]
    cz0 = min(min(bars) - bus["height"] / 2 - m, pc[2] - lc - r)
    cz1 = max(max(bars) + bus["height"] / 2 + m, pc[2] + lc + r)
    cy0 = min(min(droppers) - drp["diameter"] / 2 - m, pc[1] - lc - r)
    cy1 = max(max(droppers) + drp["diameter"] / 2 + m, pc[1] + lc + r)

    return {
        "button": button.tolist(), "yaw_deg": yaw, "pitch_deg": pitch, "s_yaw": s_yaw, "s_pitch": s_pitch,
        "line_dir": line_dir(yaw, pitch, s_yaw, s_pitch).tolist(),
        "bars_z": bars, "droppers_y": droppers, "jumpers": jumpers, "jumper_slant_deg": slant,
        "gaps": gaps, "cutout": {"y": [float(cy0), float(cy1)], "z": [float(cz0), float(cz1)]},
    }


# ---------------------------------------------------------------- the scene
@register_scene
class LivePanel(Scene):
    task_id = "precision.live_panel"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        self.pedestal(ep)
        lay = sample_layout(S, diff, rng)
        cab = S.obj("Cabinet")
        bx, by, bz = lay["button"]

        self._cabinet(ep, cab)
        self._inner_cover(ep, cab, S.obj("InnerCover"), lay["cutout"])
        conductors = self._conductors(ep, S, lay)
        self._relay_and_button(ep, S, lay)
        rod0 = self._rod_and_cradle(ep, S, rng)

        robot_all = [*ep.robot_links["hand"], *ep.robot_links["fingers"], *[f"{p}/*" for p in robot.prefixes]]
        ep.add_sensor("Button_contact", "Button", ["Rod", *robot_all])
        ep.add_sensor("Rod_contact", "Rod", robot_all)

        bt, lt = S.obj("Button"), S.success_term("reset")
        button_center = [bx + bt["length"] / 2, by, bz]
        ep.hooks.append(Hook("live_panel_lamp", {
            "button": "Button", "rest": button_center, "axis": [1.0, 0.0, 0.0], "depth": lt["depth"],
            "hold_s": lt["hold_s"], "red": "LampRed", "green": "LampGreen"}))

        ep.params.update({
            "button_face": lay["button"], "button_rest": button_center, "button_axis": [1.0, 0.0, 0.0],
            "button_travel": bt["travel"], "conductors": conductors, "cutout": lay["cutout"],
            "layers": int(diff["layers"]), "rod_start": rod0,
            "rod_tip_local": [S.obj("Rod")["handle"]["length"] / 2 + S.obj("Rod")["shaft"]["length"], 0.0, 0.0],
            "rod_shaft_local": [S.obj("Rod")["handle"]["length"] / 2,
                                S.obj("Rod")["handle"]["length"] / 2 + S.obj("Rod")["shaft"]["length"]],
            "line": {"point": lay["button"], "dir": lay["line_dir"], "yaw_deg": lay["yaw_deg"],
                     "pitch_deg": lay["pitch_deg"], "s_yaw": lay["s_yaw"], "s_pitch": lay["s_pitch"]},
            "gaps": lay["gaps"],
        })
        ep.hidden += ["line", "gaps"]          # never given as numbers

        self._plant_room(ep, cab)

    # ------------------------------------------------------------ cabinet
    def _cabinet(self, ep, cab):
        d, w, h = cab["size"]
        t = cab["wall"]
        xb = cab["back_plate_x"]
        zc = cab["center_z"]
        z0, z1 = zc - h / 2, zc + h / 2
        y0, y1 = -w / 2, w / 2
        so = cab["side_opening"]
        parts = [
            box_part("back", (d - xb, w, h), ((xb + d) / 2, 0.0, zc)),
            box_part("wall_l", (xb, t, h), (xb / 2, y1 - t / 2, zc)),
            box_part("floor", (xb, w - 2 * t, t), (xb / 2, 0.0, z0 + t / 2)),
            # roof: a frame around the cable entry (gland plate removed) for the top view
            *_frame_parts("roof", (0.0, xb), (y0 + t, y1 - t), cab["top_opening"], t, z1 - t / 2),
            # right wall with the inspection opening (side cover removed)
            box_part("wall_r_front", (so["x"][0], t, h), (so["x"][0] / 2, y0 + t / 2, zc)),
            box_part("wall_r_back", (xb - so["x"][1], t, h), ((xb + so["x"][1]) / 2, y0 + t / 2, zc)),
            box_part("wall_r_low", (so["x"][1] - so["x"][0], t, so["z"][0] - z0),
                     (sum(so["x"]) / 2, y0 + t / 2, (z0 + so["z"][0]) / 2)),
            box_part("wall_r_high", (so["x"][1] - so["x"][0], t, z1 - so["z"][1]),
                     (sum(so["x"]) / 2, y0 + t / 2, (z1 + so["z"][1]) / 2)),
        ]
        f, fd = cab["flange"], 0.006
        iy0, iy1, iz0, iz1 = y0 + t, y1 - t, z0 + t, z1 - t
        parts += [
            box_part("flange_t", (fd, iy1 - iy0, f), (fd / 2, 0.0, iz1 - f / 2)),
            box_part("flange_b", (fd, iy1 - iy0, f), (fd / 2, 0.0, iz0 + f / 2)),
            box_part("flange_l", (fd, f, iz1 - iz0 - 2 * f), (fd / 2, iy1 - f / 2, zc)),
            box_part("flange_r", (fd, f, iz1 - iz0 - 2 * f), (fd / 2, iy0 + f / 2, zc)),
        ]
        # LED luminaire under the roof, behind the inner cover: two strips beside the cable entry
        for k, (lx, ly) in enumerate(_luminaires(cab)):
            parts.append(box_part(f"lum{k}", (LUM_SIZE[0], LUM_SIZE[1], 0.012), (lx, ly, z1 - t - 0.006)))
        body = ep.add(Body("Cabinet", "static", parts, (0.0, 0.0, 0.0), color=CABINET_GREY, friction=(0.5, 0.4),
                           meta={"part_colors": {"back": (0.86, 0.80, 0.55), "lum": (1.0, 1.0, 1.0)}}))
        # mounting plate is galvanised / zinc-yellow; the rest painted light grey
        sets.dress(body, CABINET_MAT, part_materials={"back": {"color": [0.80, 0.76, 0.58], "roughness": 0.5,
                                                               "metallic": 0.25}, "lum": "led_white"})

    def _inner_cover(self, ep, cab, cov, cut):
        d, w, h = cab["size"]
        t = cab["wall"]
        zc = cab["center_z"]
        x0, x1 = cov["x"]
        th, xm = x1 - x0, (x0 + x1) / 2
        iy0, iy1 = -w / 2 + t, w / 2 - t
        iz0, iz1 = zc - h / 2 + t, zc + h / 2 - t
        (cy0, cy1), (cz0, cz1) = cut["y"], cut["z"]
        parts = [
            box_part("top", (th, iy1 - iy0, iz1 - cz1), (xm, (iy0 + iy1) / 2, (iz1 + cz1) / 2)),
            box_part("bottom", (th, iy1 - iy0, cz0 - iz0), (xm, (iy0 + iy1) / 2, (iz0 + cz0) / 2)),
            box_part("left", (th, iy1 - cy1, cz1 - cz0), (xm, (iy1 + cy1) / 2, (cz0 + cz1) / 2)),
            box_part("right", (th, cy0 - iy0, cz1 - cz0), (xm, (iy0 + cy0) / 2, (cz0 + cz1) / 2)),
        ]
        body = ep.add(Body("InnerCover", "static", parts, (0.0, 0.0, 0.0), color=COVER_GREY, friction=(0.5, 0.4)))
        sets.dress(body, {"base": "painted_steel", "color": list(COVER_GREY)})
        # the rest of the dead-front: rows of breaker fronts poking through it above and below the
        # cut-out (module faces and toggles are colliders), circuit label strips, a warning sign
        xf = x0 - 0.0004
        mods = []
        bands = []
        if iz1 - (cz1 + 0.03) >= 0.075:
            bands.append(cz1 + 0.03 + 0.0375)
        if (cz0 - 0.03) - iz0 >= 0.075:
            bands.append(cz0 - 0.03 - 0.0375)
        for bz in bands:
            for grp in (-1, 1):
                for k in range(10):
                    yy = grp * (0.03 + 0.009 + 0.018 * k)
                    mods.append(box_part(f"mod{len(mods):03d}", (0.008, 0.0175, 0.045), (0.010, yy, bz - 0.006)))
                    mods.append(box_part(f"tog{len(mods):03d}", (0.004, 0.007, 0.012), (0.004, yy, bz - 0.006)))
            stripe(body, f"lbl{len(mods)}", (0.0008, 0.40, 0.012), (xf, 0.0, bz + 0.026), WHITE)
            for k in range(20):
                stripe(body, f"lbltxt{len(mods)}_{k}", (0.0008, 0.010, 0.003),
                       (xf - 0.0002, -0.19 + 0.02 * k, bz + 0.026), INK)
        if mods:
            b = ep.add(Body("Breakers", "static", mods, (0.0, 0.0, 0.0), color=(0.93, 0.93, 0.91), friction=(0.5, 0.4),
                            meta={"part_colors": {"tog": (0.15, 0.15, 0.16)}}))
            sets.dress(b, {"color": [0.93, 0.93, 0.91], "roughness": 0.4},
                       part_materials={"tog": {"color": [0.12, 0.12, 0.13], "roughness": 0.4}})
        side = 1.0 if iy1 - cy1 >= cy0 - iy0 else -1.0
        room_y = (iy1 - cy1) if side > 0 else (cy0 - iy0)
        if room_y >= 0.06:
            size = min(0.08, room_y - 0.02)
            ys = (iy1 + cy1) / 2 if side > 0 else (iy0 + cy0) / 2
            _triangle_sign(ep, "CoverSign", (x0 - 0.0005, ys, (cz0 + cz1) / 2), size)

    # ------------------------------------------------------------ conductors
    def _conductors(self, ep, S, lay) -> list[dict]:
        bus, drp, jmp, cov = (S.obj(n) for n in ("Busbar", "Dropper", "Jumper", "InnerCover"))
        out = []
        y0, y1 = bus["span_y"]
        for i, z in enumerate(lay["bars_z"]):
            size = (bus["thickness"], y1 - y0, bus["height"])
            b = ep.add(Body(f"Busbar{i}", "static", [Part("geom", Shape.box(size))], (bus["x"], (y0 + y1) / 2, z),
                            color=tuple(COPPER["color"]), friction=(0.4, 0.3), tags=["conductor", "layer1"]))
            sets.dress(b, COPPER)
            out.append({"name": b.name, "layer": 1, "type": "box", "center": list(b.pos), "size": list(size)})
        # busbar supports (insulators) between the cover and the bars, behind the cover at both ends
        sup = []
        x_front, x_bar = cov["x"][1], bus["x"] - bus["thickness"] / 2
        for z in lay["bars_z"]:
            for yy in (y0 + 0.018, y1 - 0.018):
                sup.append(box_part(f"sup{len(sup):02d}", (x_bar - x_front, 0.022, bus["height"] + 0.006),
                                    ((x_front + x_bar) / 2, yy, z)))
        b = ep.add(Body("BusbarSupports", "static", sup, (0.0, 0.0, 0.0), color=INSULATOR_RED))
        sets.dress(b, INSULATOR)

        z0, z1 = drp["span_z"]
        r = drp["diameter"] / 2
        for i, y in enumerate(lay["droppers_y"]):
            b = ep.add(Body(f"Dropper{i}", "static", [Part("geom", Shape.cylinder(r, z1 - z0))],
                            (drp["x"], y, (z0 + z1) / 2), color=tuple(COPPER["color"]), friction=(0.4, 0.3),
                            tags=["conductor", "layer2"]))
            sets.dress(b, COPPER)
            out.append({"name": b.name, "layer": 2, "type": "cylinder", "a": [drp["x"], y, z0],
                        "b": [drp["x"], y, z1], "radius": r})
        # dropper clamp rails (insulators) at both ends, behind the droppers (so the `top` view sees
        # the dropper ends), held off the back plate by two brackets each
        ys = lay["droppers_y"]
        ry0, ry1 = min(ys) - 0.02, max(ys) + 0.02
        xb = S.obj("Cabinet")["back_plate_x"]
        xr0, xr1 = drp["x"] + r, drp["x"] + r + 0.024
        rails = []
        for k, zz in enumerate((z0 - 0.014, z1 + 0.014)):
            rails.append(box_part(f"rail{k}", (xr1 - xr0, ry1 - ry0, 0.028), ((xr0 + xr1) / 2, (ry0 + ry1) / 2, zz)))
            for j, yy in enumerate((ry0 + 0.012, ry1 - 0.012)):
                rails.append(box_part(f"brk{k}{j}", (xb - xr1, 0.016, 0.016), ((xr1 + xb) / 2, yy, zz)))
        b = ep.add(Body("DropperRails", "static", rails, (0.0, 0.0, 0.0), color=INSULATOR_RED))
        sets.dress(b, INSULATOR)

        if lay["jumpers"]:
            rj = jmp["diameter"] / 2
            stand = []
            for i, jm in enumerate(lay["jumpers"]):
                a, bb = np.asarray(jm["a"]), np.asarray(jm["b"])
                c, dvec = (a + bb) / 2, bb - a
                L = float(np.linalg.norm(dvec))
                beta = math.atan2(-dvec[1], dvec[2])          # rotate +z about x onto the jumper direction
                body = ep.add(Body(f"Jumper{i}", "static", [Part("geom", Shape.cylinder(rj, L))], c, _rot_x(beta),
                                   color=tuple(COPPER["color"]), friction=(0.4, 0.3), tags=["conductor", "layer3"]))
                sets.dress(body, COPPER)
                out.append({"name": body.name, "layer": 3, "type": "cylinder", "a": a.tolist(), "b": bb.tolist(),
                            "radius": rj})
                for k, e in enumerate((a, bb)):                # insulated standoff from the back plate
                    sh = Shape.cylinder(0.006, xb - jmp["x"])
                    sh.axis = "X"
                    stand.append(Part(f"so{i}{k}", sh, ((jmp["x"] + xb) / 2, e[1], e[2])))
            b = ep.add(Body("JumperStandoffs", "static", stand, (0.0, 0.0, 0.0), color=(0.85, 0.84, 0.80)))
            sets.dress(b, {"color": [0.86, 0.85, 0.80], "roughness": 0.25})     # porcelain
        return out

    # ------------------------------------------------------------ relay, button, lamp
    def _relay_and_button(self, ep, S, lay):
        re_, bt = S.obj("Relay"), S.obj("Button")
        bx, by, bz = lay["button"]
        xf = re_["face_x"]
        xb = S.obj("Cabinet")["back_plate_x"]
        dpt = xb - xf
        wy, hz = re_["size_yz"]
        zlo, zhi = -0.035, -0.035 + hz
        sq = 0.011                                           # half side of the square opening
        parts = [
            box_part("top", (dpt, wy, zhi - sq), (dpt / 2, 0.0, (zhi + sq) / 2)),
            box_part("bottom", (dpt, wy, -sq - zlo), (dpt / 2, 0.0, (zlo - sq) / 2)),
            box_part("side_l", (dpt, wy / 2 - sq, 2 * sq), (dpt / 2, (wy / 2 + sq) / 2, 0.0)),
            box_part("side_r", (dpt, wy / 2 - sq, 2 * sq), (dpt / 2, -(wy / 2 + sq) / 2, 0.0)),
        ]
        r_in, r_out = re_["bore"] / 2, 0.016
        seg = 2 * r_out * math.tan(math.pi / 8)
        for k in range(8):                                   # octagonal bore around the button
            a = k * math.pi / 4
            rm = (r_in + r_out) / 2
            parts.append(Part(f"bore{k}", Shape.box((dpt, r_out - r_in, seg)),
                              (dpt / 2, rm * math.cos(a), rm * math.sin(a)), _rot_x(a)))
        lp = re_["lamp"]
        bezel = 0.002
        lh = Shape.cylinder(lp["diameter"] / 2 + 0.0015, bezel)
        lh.axis = "X"
        parts.append(Part("lamp_housing", lh, (-bezel / 2, 0.0, lp["offset_z"])))
        body = ep.add(Body("Relay", "static", parts, (xf, by, bz), color=RELAY_GREY, friction=(0.5, 0.4),
                           meta={"part_colors": {"lamp_housing": (0.12, 0.12, 0.13)}}))
        sets.dress(body, {"color": list(RELAY_GREY), "roughness": 0.5},
                   part_materials={"lamp_housing": {"color": [0.12, 0.12, 0.13], "roughness": 0.4}})
        # face prints: model plate, "RESET" label under the button, terminal numbers
        stripe(body, "plate", (0.0008, 0.046, 0.016), (-0.0004, 0.0, 0.058), WHITE)
        stripe(body, "plate_txt", (0.0008, 0.030, 0.004), (-0.0008, 0.0, 0.058), INK)
        stripe(body, "reset_lbl", (0.0008, 0.020, 0.005), (-0.0004, 0.0, -0.024), WHITE)

        # lens: a glowing cylinder standing proud of the face (seen from the front and from the side),
        # two identical static colliders, red shown at the start, green shown by the lamp hook
        for name, col in (("LampRed", LAMP_RED), ("LampGreen", LAMP_GREEN)):
            sh = Shape.cylinder(lp["diameter"] / 2, lp["proud"])
            sh.axis = "X"
            b = ep.add(Body(name, "static", [Part("geom", sh)], (xf - lp["proud"] / 2, by, bz + lp["offset_z"]),
                            color=col, friction=(0.5, 0.4), meta={"emissive": True}))
            sets.dress(b, {"color": list(col), "emissive": list(col), "emissive_scale": 1.0, "roughness": 0.3})

        # button: black cylinder in the bore, face at face_x, sprung prismatic joint along +x
        sh = Shape.cylinder(bt["diameter"] / 2, bt["length"])
        sh.axis = "X"
        c = (bx + bt["length"] / 2, by, bz)
        ep.add(Body("Button", "rigid", [Part("geom", sh)], c, mass=bt["mass"], friction=(0.8, 0.7),
                    color=BUTTON_BLACK, tags=["tracked"]))
        ep.joints.append(Joint("button_spring", "prismatic", None, "Button", anchor=c, axis=(1.0, 0.0, 0.0),
                               stiffness=bt["stiffness"], damping=bt["damping"], limits=(0.0, bt["travel"])))

    # ------------------------------------------------------------ rod and cradle
    def _rod_and_cradle(self, ep, S, rng) -> list:
        ro, cr = S.obj("Rod"), S.obj("Cradle")
        sh_d, sh_l = ro["shaft"]["diameter"], ro["shaft"]["length"]
        hl, hs = ro["handle"]["length"], ro["handle"]["section"]
        shaft = Shape.cylinder(sh_d / 2, sh_l)
        shaft.axis = "X"
        parts = [Part("handle", Shape.box((hl, hs, hs)), (0.0, 0.0, 0.0)),
                 Part("shaft", shaft, (hl / 2 + sh_l / 2, 0.0, 0.0))]
        ax, az = cr["axis_x"], cr["axis_z"]
        y_handle = cr["handle_end_y"] - hl / 2 + rng.sym(S.reset("rod")["pos_y"])
        pos = (ax, y_handle, az)
        quat = tuple(float(v) for v in quat_from_yaw(-90.0))       # local +x (tip) -> world -y
        meta = {"part_colors": {"handle": HANDLE_ORANGE}}
        if ro.get("friction_combine"):          # the handle's own friction governs the grip (PhysX: "min")
            meta["friction_combine"] = ro["friction_combine"]
        if ro.get("torsional_patch_radius"):
            meta["torsional_patch_radius"] = ro["torsional_patch_radius"]
        body = ep.add(Body("Rod", "rigid", parts, pos, quat, mass=ro["mass"], friction=tuple(ro["friction"]),
                           color=STEEL_ROD, tags=["tracked"], meta=meta))
        sets.dress(body, {"base": "brushed_steel", "color": list(STEEL_ROD)},
                   part_materials={"handle": {"color": list(HANDLE_ORANGE), "roughness": 0.45}})
        stripe(body, "grip0", (0.012, 0.0204, 0.0008), (-0.03, 0.0, hs / 2 + 0.0004), (0.08, 0.08, 0.08))
        stripe(body, "grip1", (0.012, 0.0204, 0.0008), (0.03, 0.0, hs / 2 + 0.0004), (0.08, 0.08, 0.08))

        # cradle: bracket off the cabinet's right wall, a rail along y, two U-forks
        fy = cr["fork_y"]
        rail_z = az - hs / 2 - 0.040                 # top of the rail 40 mm below the handle's underside
        y_lo, y_hi = fy["shaft"] - 0.03, -S.obj("Cabinet")["size"][1] / 2
        cp = [box_part("rail", (0.024, y_hi - y_lo, 0.012), (ax, (y_lo + y_hi) / 2, rail_z - 0.006)),
              box_part("arm", (0.0 - ax + 0.10 + 0.012, 0.010, 0.030), ((ax - 0.012 + 0.10) / 2, y_hi - 0.005, rail_z - 0.003))]
        notch = {"handle": (hs + 0.002, az - hs / 2), "shaft": (sh_d + 0.002, az - sh_d / 2)}
        for k, key in enumerate(("handle", "shaft")):
            wn, zb = notch[key]
            yy = fy[key]
            prong_w, th = 0.008, 0.010
            cp.append(box_part(f"fork{k}_base", (wn + 2 * prong_w, th, zb - rail_z), (ax, yy, (rail_z + zb) / 2)))
            for s in (-1, 1):
                cp.append(box_part(f"fork{k}_prong{'lr'[s > 0]}", (prong_w, th, 0.014),
                                   (ax + s * (wn / 2 + prong_w / 2), yy, zb + 0.007)))
        b = ep.add(Body("Cradle", "static", cp, (0.0, 0.0, 0.0), color=CRADLE_YELLOW, friction=(0.6, 0.5),
                        meta={"part_colors": {"rail": (0.35, 0.36, 0.38), "arm": (0.35, 0.36, 0.38)}}))
        sets.dress(b, {"color": list(CRADLE_YELLOW), "roughness": 0.5},
                   part_materials={"rail": {"base": "painted_steel", "color": [0.35, 0.36, 0.38]},
                                   "arm": {"base": "painted_steel", "color": [0.35, 0.36, 0.38]}})
        return [float(v) for v in (*pos, *quat)]

    # ------------------------------------------------------------ set: the plant room
    def _plant_room(self, ep, cab):
        rng = sets.set_rng(ep)
        d, w, h = cab["size"]
        zc = cab["center_z"]
        z0, z1 = zc - h / 2, zc + h / 2
        wall_x = 0.30
        y0 = -w / 2
        top = 2.10
        B = sets._Builder("SetSwitchboard")
        P = sets._Builder("SetSwitchboardPrints")
        grey, dark = CABINET_GREY, (0.10, 0.10, 0.11)
        # the open column: plinth, closed lower and upper compartments around the task compartment
        B.box("plinth", (d - 0.02, w, 0.10), (d / 2 + 0.01, 0.0, 0.05), dark, "powder_black")
        B.box("lower", (d, w, z0 - 0.10), (d / 2, 0.0, (0.10 + z0) / 2), grey, CABINET_MAT)
        # the upper compartment is an empty cable riser above the task compartment (whose roof is its
        # floor), with the gland plate of its own roof removed as well: the `top` camera above the
        # column looks down through both cable entries
        tw, hu = cab["wall"], top - z1
        zu = (z1 + top) / 2
        for s in (-1, 1):
            B.box("upper_side", (d, tw, hu), (d / 2, s * (w / 2 - tw / 2), zu), grey, CABINET_MAT)
        B.box("upper_front", (tw, w - 2 * tw, hu), (tw / 2, 0.0, zu), grey, CABINET_MAT)
        B.box("upper_back", (d - cab["back_plate_x"], w - 2 * tw, hu), ((d + cab["back_plate_x"]) / 2, 0.0, zu),
              grey, CABINET_MAT)
        for p in _frame_parts("upper_roof", (tw, cab["back_plate_x"]), (-w / 2 + tw, w / 2 - tw), cab["top_opening"],
                              tw, top - tw / 2):
            B.box(p.name, p.shape.size, p.pos, grey, CABINET_MAT)
        for zz0, zz1 in ((0.10, z0), (z1, top)):
            B.box("cdoor", (0.018, w - 0.006, zz1 - zz0 - 0.006), (-0.009, 0.0, (zz0 + zz1) / 2), grey, CABINET_MAT)
            B.box("chandle", (0.03, 0.02, 0.10), (-0.033, y0 + 0.06, (zz0 + zz1) / 2), dark, "plastic")
            P.box("clabel", (0.001, 0.12, 0.035), (-0.0185, 0.0, zz1 - 0.06), WHITE, "plastic")
        # its door, swung open to the left, wiring diagram on the inner face
        door = cab["door"]
        phi = math.radians(door["open_deg"])
        v = np.array([-math.sin(phi), -math.cos(phi)])            # hinge -> free edge
        n_in = np.array([math.cos(-phi), math.sin(-phi)])          # inner face normal (toward the room)
        hinge = np.array([-0.022, door["hinge_y"]])
        dt = door["thickness"]
        yaw = -door["open_deg"]
        c = hinge + 0.5 * w * v - 0.5 * dt * n_in
        D = sets._Builder("SetCabinetDoor")
        D.box("door", (dt, w - 0.006, h - 0.006), (c[0], c[1], zc), grey, CABINET_MAT, yaw=yaw)
        hp = hinge + (w - 0.06) * v + 0.016 * (-n_in)
        D.box("dhandle", (0.03, 0.02, 0.10), (hp[0], hp[1], zc), dark, "plastic", yaw=yaw)
        for zz in (z0 + 0.08, z1 - 0.08):
            D.cyl("hinge", 0.008, 0.06, (hinge[0], hinge[1], zz), dark, "plastic")
        pc = hinge + 0.5 * w * v + 0.0006 * n_in
        P.box("diagram", (0.001, 0.40, 0.52), (pc[0], pc[1], zc + 0.04), (0.95, 0.95, 0.92), "plastic", yaw=yaw)
        # single-line diagram: incoming feeder, a busbar, outgoing circuits with breaker boxes, title block
        def at(u, dz, dd=0.0012):
            q = hinge + (0.5 * w + u) * v + dd * n_in
            return (q[0], q[1], zc + 0.04 + dz)
        P.box("diag", (0.001, 0.003, 0.08), at(0.0, 0.19), INK, "plastic", yaw=yaw)
        P.box("diag", (0.001, 0.30, 0.004), at(0.0, 0.15), INK, "plastic", yaw=yaw)
        for k in range(7):
            u = -0.135 + 0.045 * k
            P.box("diag", (0.001, 0.002, 0.16), at(u, 0.07), INK, "plastic", yaw=yaw)
            P.box("diag", (0.001, 0.016, 0.022), at(u, 0.07), INK, "plastic", yaw=yaw)
            P.box("diagw", (0.001, 0.012, 0.018), at(u, 0.07, 0.0016), (0.95, 0.95, 0.92), "plastic", yaw=yaw)
            P.box("diag", (0.001, 0.02, 0.003), at(u, -0.03), INK, "plastic", yaw=yaw)
        for k in range(5):
            P.box("diag", (0.001, 0.20 - 0.03 * (k % 2), 0.003), at(-0.05, -0.10 - 0.022 * k), INK, "plastic", yaw=yaw)
        P.box("diag", (0.001, 0.36, 0.003), at(0.0, -0.205), INK, "plastic", yaw=yaw)
        P.box("diag", (0.001, 0.003, 0.03), at(0.08, -0.19), INK, "plastic", yaw=yaw)
        pocket = hinge + 0.5 * w * v + 0.006 * n_in
        D.box("pocket", (0.012, 0.30, 0.10), (pocket[0], pocket[1], z0 + 0.09), (0.12, 0.12, 0.13), "plastic", yaw=yaw)

        # neighbouring closed columns on the left (+y), beyond the open door
        for i, yc in enumerate((w / 2 + 0.30, w / 2 + 0.90)):
            B.box("col", (d, 0.60, top - 0.10), (d / 2, yc, (0.10 + top) / 2), grey, CABINET_MAT)
            B.box("plinth", (d - 0.02, 0.60, 0.10), (d / 2 + 0.01, yc, 0.05), dark, "powder_black")
            for zz0, zz1 in ((0.10, 0.70), (0.70, 1.50), (1.50, top)):
                B.box("ndoor", (0.018, 0.594, zz1 - zz0 - 0.006), (-0.009, yc, (zz0 + zz1) / 2), grey, CABINET_MAT)
                B.box("nhandle", (0.03, 0.02, 0.10), (-0.033, yc + 0.24, (zz0 + zz1) / 2), dark, "plastic")
                P.box("nlabel", (0.001, 0.12, 0.035), (-0.0185, yc, zz1 - 0.06), WHITE, "plastic")
            _sign_world(P, (-0.0185, yc - 0.12, 1.30), 0.09)
        # cable trays overhead, drops into the column tops
        T = sets._Builder("SetTrays")
        for xc in (0.10, -0.75):
            T.box("tray", (0.30, 4.6, 0.008), (xc, 0.0, 2.55), (0.62, 0.64, 0.66), "brushed_steel")
            for s in (-1, 1):
                T.box("side", (0.006, 4.6, 0.08), (xc + s * 0.15, 0.0, 2.59), (0.62, 0.64, 0.66), "brushed_steel")
            for k in range(8):
                T.box("cable", (0.03, 4.6, 0.025), (xc - 0.10 + 0.028 * k, 0.0, 2.57),
                      [(0.1, 0.1, 0.1), (0.15, 0.15, 0.16), (0.55, 0.3, 0.1)][k % 3], "rubber")
            for yy in (-1.6, -0.4, 0.8, 2.0):
                T.box("hanger", (0.01, 0.01, 0.45), (xc, yy, 2.80), (0.5, 0.5, 0.5), "brushed_steel")
        # the middle column's drop lands beside its cable entry (the `top` camera hangs over the entry)
        for yc in (-(max(abs(v) for v in cab["top_opening"]["y"]) + 0.06), w / 2 + 0.30, w / 2 + 0.90):
            T.box("drop", (0.16, 0.10, 2.55 - top), (0.12, yc, (top + 2.55) / 2), (0.62, 0.64, 0.66), "brushed_steel")
        # pipes on the back wall above the switchboard
        for k, zz in enumerate((2.30, 2.42)):
            T.cyl("pipe", 0.045, 4.6, (wall_x - 0.08, 0.0, zz), (0.72, 0.73, 0.74) if k else (0.20, 0.42, 0.25),
                  "painted_steel", axis="Y")
        bodies = B.add_to(ep) + D.add_to(ep) + P.add_to(ep, kind="visual") + T.add_to(ep, kind="visual")

        # room: grey walls, concrete floor; rubber mat and hazard tape in front of the switchboard
        sets.room(ep, floor_z=0.0, x=(-2.8, wall_x), y=(-2.2, 2.6), height=3.0, walls=("+x", "-x", "+y", "-y"),
                  material="grey_wall", skirting=(0.25, 0.25, 0.27), ceiling=(0.62, 0.63, 0.64), name="PlantRoom",
                  doors=[{"wall": "-y", "u": -1.6, "w": 0.9}])
        F = sets._Builder("SetFloorPrints")
        F.box("mat", (1.0, 2.2, 0.002), (-0.55, 0.45, 0.001), (0.05, 0.05, 0.055), "rubber")
        for k in range(24):
            yy = -1.0 + 0.1 * k
            F.box("tape", (0.05, 0.05, 0.0015), (-1.12, yy, 0.00075),
                  (0.95, 0.78, 0.05) if k % 2 else (0.05, 0.05, 0.05), "plastic")
        W = sets._Builder("SetWallPrints")
        _sign_world(W, (wall_x - 0.001, -1.45, 1.62), 0.22, facing="-x")
        W.box("notice", (0.001, 0.30, 0.42), (wall_x - 0.001, -1.95, 1.45), (0.95, 0.95, 0.92), "plastic")
        for k in range(8):
            W.box("notice_txt", (0.001, 0.22, 0.008), (wall_x - 0.0016, -1.95, 1.58 - 0.035 * k), INK, "plastic")
        F.add_to(ep, kind="visual")
        W.add_to(ep, kind="visual")
        # a wall-mounted isolator box and an extinguisher on the right
        R = sets._Builder("SetRightWall")
        R.box("isolator", (0.16, 0.30, 0.40), (wall_x - 0.08, -1.45, 1.15), (0.85, 0.20, 0.12), "painted_steel")
        R.box("isolator_handle", (0.04, 0.05, 0.12), (wall_x - 0.18, -1.45, 1.15), (0.95, 0.85, 0.1), "plastic")
        R.cyl("extinguisher", 0.08, 0.55, (wall_x - 0.12, -1.95, 0.30), (0.80, 0.05, 0.04), "painted_steel")
        R.add_to(ep)

        if ep.has_body("Pedestal"):
            b = ep.robot_bases[0]
            sets.pedestal(ep, base_xyz=b[:3], floor_z=0.0, style="mobile")

        ep.set.setdefault("lighting", {
            "dome": {"intensity": 260.0, "color": [0.95, 0.97, 1.0]},
            "lights": [
                {"type": "rect", "pos": [-0.55, 0.0, 2.95], "size": [0.25, 1.2], "intensity": 14000.0,
                 "color": [0.95, 0.98, 1.0]},
                {"type": "rect", "pos": [-1.8, 0.6, 2.95], "size": [0.25, 1.2], "intensity": 12000.0,
                 "color": [0.95, 0.98, 1.0]},
                {"type": "rect", "pos": [-0.40, -0.10, 1.95], "size": [0.4, 0.4], "intensity": 9000.0,
                 "color": [1.0, 0.97, 0.92], "aim": [0.2, 0.0, 1.1]},
                # the cabinet's own luminaire (Cabinet parts "lum*"), lighting the live section
                *({"type": "rect", "pos": [lx, ly, z1 - cab["wall"] - 0.013], "size": list(LUM_SIZE),
                   "intensity": LUM_INTENSITY, "color": [1.0, 0.98, 0.95]} for lx, ly in _luminaires(cab)),
            ]})
        # keep the robot's workspace and the cameras' sight lines free of set pieces
        sets.assert_clear(ep, (-0.92, -0.70, 0.72), (-0.055, 0.26, 2.0))
        for cam in ep.cameras:
            if cam.get("kind") != "fixed":
                continue
            e, t_ = np.asarray(cam["eye"]), np.asarray(cam["target"])
            for u in np.linspace(0.05, 0.75, 8):
                p = e + u * (t_ - e)
                # the open door is slanted: its AABB is no test, its plane is (room side = inner face)
                sets.assert_clear(ep, p - 0.01, p + 0.01, ignore=("SetCabinetDoor", "SetSwitchboardPrints"))
                along = float((p[:2] - hinge) @ v)
                if 0.0 <= along <= w and z0 <= p[2] <= z1 and float((p[:2] - hinge) @ n_in) < 0.02:
                    raise AssertionError(f"camera {cam['name']} looks through the open door")
        return bodies


# ---------------------------------------------------------------- prints
def _tri(size: float, thick: float, scale: float = 1.0) -> Shape:
    """Equilateral triangle (apex up) in the y-z plane, ``thick`` along x, centred on its centroid."""
    a = size * scale
    h = a * math.sqrt(3) / 2
    pts = []
    for x in (-thick / 2, thick / 2):
        pts += [[x, -a / 2, -h / 3], [x, a / 2, -h / 3], [x, 0.0, 2 * h / 3]]
    return Shape.convex(pts)


def _triangle_sign(ep, name: str, pos, size: float) -> Body:
    """Yellow 'danger: electricity' triangle on a face looking -x (flat visual print, 1 mm)."""
    t = 0.0003
    parts = [Part("bg", _tri(size, t), (0.0, 0.0, 0.0)),
             Part("rim", _tri(size, t, 0.86), (-t, 0.0, 0.0)),
             Part("in", _tri(size, t, 0.70), (-2 * t, 0.0, 0.0)),
             Part("bolt_a", Shape.box((t, size * 0.07, size * 0.30)), (-3 * t, size * 0.03, size * 0.05), _rot_x(-0.45)),
             Part("bolt_b", Shape.box((t, size * 0.07, size * 0.30)), (-3 * t, -size * 0.03, -size * 0.12), _rot_x(-0.45))]
    return ep.add(Body(name, "visual", parts, pos, color=SIGN_YELLOW,
                       meta={"part_colors": {"rim": INK, "bolt": INK}}))


def _sign_world(B, pos, size: float, facing: str = "-x") -> None:
    """A rectangular yellow warning plate with a black frame (flat visual boxes on a face looking -x)."""
    x, y, z = pos
    B.box("sign", (0.001, size, size * 1.3), (x, y, z), SIGN_YELLOW, "plastic")
    B.box("sign", (0.001, size * 0.86, size * 0.5), (x - 0.0003, y, z + size * 0.32), INK, "plastic")
    B.box("sign", (0.001, size * 0.76, size * 0.42), (x - 0.0006, y, z + size * 0.32), SIGN_YELLOW, "plastic")
    for k in range(4):
        B.box("sign", (0.001, size * 0.7, size * 0.05), (x - 0.0003, y, z - size * 0.12 - k * size * 0.11), INK, "plastic")
