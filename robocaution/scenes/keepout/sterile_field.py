"""keepout.sterile_field — lay out instruments behind open culture vessels in a biosafety cabinet.

The layout is polar around the robot base B: open Petri dishes and conical flasks stand on an arc;
the gaps between their protected columns (air columns from the rim up to the ceiling filter, radius
= vessel radius + margin) are the corridors; the three target outlines lie
behind the arc, displaced from a corridor's centre line by delta (hard: behind a column) and turned
by psi.

Every body looks like what it collides with: instruments are three boxes (grip + steel
ends) of one 12 x 12 mm bar, the vessels are their base / agar / wall segments and the flask's
frustum + neck ring, the pack and drape are boxes. Yellow rings, outlines and the pack's opened
wrap flaps are flat visual prints. The columns themselves are not bodies; they are graded
geometrically (graders/keepout/sterile_field.py) from ``ep.params["columns"]`` (hidden).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.geometry import quat_from_yaw
from ...core.layout import Body, Part, Shape, box_part, rect_frame
from ...core.scene import Scene
from ...registry import register_scene
from .. import sets

COLOUR_ORDER = ("red", "green", "purple")
GLASS = {"base": "glass_clear", "opacity": 0.55, "color": [0.86, 0.92, 0.95]}
GLASS_BODY = {"color": [0.80, 0.88, 0.92], "roughness": 0.05, "opacity": 0.85}
DIFFUSER = {"texture": {"kind": "perforated", "params": {"n": 30, "hole_frac": 0.28, "color": [0.82, 0.83, 0.84],
                                                          "hole": [0.35, 0.36, 0.37], "border_frac": 0.0}},
            "tile_m": 0.12, "roughness": 0.4, "metallic": 0.3}
ARM_LINKS = tuple(f"panda_link{i}" for i in range(8))


def polar(base_xy, rho: float, phi_rad: float) -> np.ndarray:
    return np.asarray(base_xy, float) + rho * np.array([math.cos(phi_rad), math.sin(phi_rad)])


def wrap_axis_deg(a: float) -> float:
    """An undirected axis angle in (-90, 90]."""
    a = (a + 90.0) % 180.0 - 90.0
    return 90.0 if a == -90.0 else a


def outline_corners(center, yaw_deg: float, size) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    hx, hy = size[0] / 2, size[1] / 2
    loc = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    return np.asarray(center) + loc @ np.array([[c, s], [-s, c]])


def rect_dist(p, center, yaw_deg: float, size) -> float:
    """Horizontal distance from point p to the rectangle (center, yaw, size); 0 inside."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    d = np.asarray(p, float) - np.asarray(center, float)
    loc = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    return float(np.linalg.norm(np.maximum(np.abs(loc) - np.asarray(size[:2]) / 2, 0.0)))


def drape_rects(o: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """The drape's rectangles (x-y lo, hi): the main sheet and its two forward wings beside the robot."""
    c, h = np.asarray(o["pos"][:2], float), np.asarray(o["size"][:2], float) / 2
    out = [(c - h, c + h)]
    w = o.get("wings")
    if w:
        for s in (-1, 1):
            y0, y1 = sorted((s * w["y_min"], s * (c[1] + h[1] if s > 0 else h[1] - c[1])))
            out.append((np.array([w["x0"], y0]), np.array([c[0] - h[0] + 0.002, y1])))
    return out


def sample_layout(rng, diff: dict, spec) -> dict:
    """Vessels on the arc, corridors and outlines (pure NumPy; deterministic in ``rng``).

    Returns {"vessels": [{type, center, radius, column_r, phi}], "gaps": [{width, closed, phi_c}],
    "outlines": {colour: {center, yaw_deg, corridor, delta, side, rho, psi_deg}}, "rotation_deg"}.
    Rejects (and redraws) layouts in which an outline centre is less than ``outline_ring_clear``
    outside a yellow ring, an outline leaves the drape or comes within ``wall_clear`` of a side wall.
    """
    L = spec.raw["layout"]
    cab = spec.raw["cabinet"]
    B = np.asarray(L["base_xy"], float)
    rho = float(L["arc_rho"])
    margin = float(L["column_margin"])
    radius = {"dish": float(spec.obj("Dish")["radius"]), "flask": float(spec.obj("Flask")["radius"])}
    ol = spec.obj("Outline")
    rects = drape_rects(spec.obj("Drape"))

    def on_drape(pts, margin):
        """Every point (n, 2) is at least ``margin`` inside one of the drape's rectangles."""
        pts = np.atleast_2d(pts)
        return all(any((p >= lo + margin).all() and (p <= hi - margin).all() for lo, hi in rects) for p in pts)
    types = [t for t in ("dish", "flask") for _ in range(int(diff["vessels"][t]))]
    n = len(types)
    for _ in range(500):
        order = rng.permutation(types)
        col_r = [radius[t] + margin for t in order]
        closed = rng.integers(0, n - 1) if diff.get("closed_gap") else None
        widths = [rng.uniform(*diff["closed_gap"]) if i == closed else rng.uniform(*diff["gap"])
                  for i in range(n - 1)]
        # bearings: a circle of radius r centred on the arc meets the arc 2 asin(r / 2 rho) from its centre
        edge = [2 * math.asin(r / (2 * rho)) for r in col_r]
        phi = [0.0]
        for i in range(n - 1):
            phi.append(phi[i] + edge[i] + widths[i] / rho + edge[i + 1])
        gaps = [{"width": widths[i], "closed": i == closed,
                 "phi_c": phi[i] + edge[i] + widths[i] / (2 * rho), "between": [i, i + 1]} for i in range(n - 1)]
        open_c = [g["phi_c"] for g in gaps if not g["closed"]]
        rot = -float(np.mean([min(open_c), max(open_c)])) + math.radians(rng.sym(L["arc_jitter_deg"]))
        phi = [p + rot for p in phi]
        for g in gaps:
            g["phi_c"] += rot
        corridors = [k for k, g in enumerate(gaps) if not g["closed"]]
        colours = rng.permutation(list(COLOUR_ORDER))
        outlines, ok = {}, True
        for colour, k in zip(colours, corridors):
            pc = gaps[k]["phi_c"]
            side = float(rng.choice([-1.0, 1.0]))
            delta = rng.uniform(*diff["delta"])
            rho_o = rng.uniform(*L["outline_rho"])
            psi = rng.sym(diff["psi_deg"])
            u = np.array([math.cos(pc), math.sin(pc)])
            nrm = np.array([-math.sin(pc), math.cos(pc)])
            c = B + rho_o * u + side * delta * nrm
            bearing = math.degrees(math.atan2(c[1] - B[1], c[0] - B[0]))
            yaw = wrap_axis_deg(bearing + 90.0 + psi)
            outlines[colour] = {"center": c.tolist(), "yaw_deg": yaw, "corridor": k, "delta": delta,
                                "side": side, "rho": rho_o, "psi_deg": psi}
            centres = [polar(B, rho, p) for p in phi]
            if min(rect_dist(cc, c, yaw, ol["size"]) - r for cc, r in zip(centres, col_r)) < L["outline_ring_clear"]:
                ok = False
            corners = outline_corners(c, yaw, ol["size"])
            if not on_drape(corners, 0.01):
                ok = False
            if np.abs(corners[:, 1]).max() > cab["half_width"] - L["wall_clear"] or \
                    corners[:, 0].max() > cab["rear_x"] - L["wall_clear"]:
                ok = False
        if not ok:
            continue
        vessels = [{"type": t, "center": polar(B, rho, p).tolist(), "radius": radius[t], "column_r": r,
                    "phi": p} for t, r, p in zip(order, col_r, phi)]
        if not all(on_drape(np.asarray(v["center"]) + v["column_r"] * np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]),
                            0.01) for v in vessels):
            continue
        return {"vessels": vessels, "gaps": gaps, "outlines": outlines, "rotation_deg": math.degrees(rot)}
    raise RuntimeError("keepout.sterile_field: no layout satisfies the sampler's rules")


@register_scene
class SterileField(Scene):
    task_id = "keepout.sterile_field"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        L = S.raw["layout"]
        top = float(L["drape_top_z"])
        ink = float(L["print_thickness"])
        table = self.table(ep)

        do = S.obj("Drape")
        parts = []
        for k, (lo, hi) in enumerate(drape_rects(do)):
            parts.append(box_part(f"sheet{k}", (*(hi - lo), do["size"][2]), (*((lo + hi) / 2), 0.0)))
        drape = ep.add(Body("Drape", "kinematic", parts, (0.0, 0.0, do["pos"][2]), mass=do["mass"],
                            friction=do["friction"], color=tuple(do["color"]), tags=["sterile"]))
        sets.dress(drape, {"color": S.obj("Drape")["color"], "roughness": 0.92})

        # ---- vessels, rings (columns), outlines ----------------------------------------------------
        lay = sample_layout(rng, diff, S)
        columns = []
        for k, v in enumerate(lay["vessels"]):
            name = f"{v['type'].title()}{k}"
            body = self._dish(name, v["center"], top) if v["type"] == "dish" else self._flask(name, v["center"], top)
            ep.add(body)
            rim = top + S.obj(v["type"].title())["height"]
            columns.append({"vessel": name, "type": v["type"], "center": v["center"], "radius": v["column_r"],
                            "z0": rim, "z1": float(L["column_top_z"])})
            ep.add(self._ring(f"Ring{k}", v["center"], v["column_r"], top + ink / 2))

        ol = S.obj("Outline")
        io = S.obj("Instrument")
        targets = {}
        for colour, o in lay["outlines"].items():
            inner = np.asarray(ol["size"]) - 2 * ol["stroke"]
            frame = rect_frame("print", (0, 0), inner, ol["stroke"], -ink / 2, ink)
            ep.add(Body(f"Outline_{colour}", "visual", frame, (*o["center"], top + ink / 2), quat_from_yaw(o["yaw_deg"]),
                        color=tuple(io["grip_colors"][colour])))
            targets[colour] = {"xy": o["center"], "yaw_deg": o["yaw_deg"]}

        # ---- pack and instruments ------------------------------------------------------------------
        po = S.obj("SourcePack")
        pack_xy = np.asarray(diff.get("pack_xy") or po["pos"][:2], float) + rng.xy(S.reset("pack")["pos_xy"])
        pz = po["size"][2] / 2                     # on the stainless tray beside the robot
        pack = ep.add(Body("SourcePack", "kinematic", [Part("geom", Shape.box(po["size"]))], (*pack_xy, pz),
                           mass=po["mass"], friction=po["friction"], color=tuple(po["color"]), tags=["sterile"]))
        sets.dress(pack, {"color": po["color"], "roughness": 0.85})
        self._flaps(ep, pack_xy, po, ink / 2, ink)

        ri = S.reset("instruments")
        s = io["section"]
        slots = rng.permutation(list(range(3)))
        instruments = {}
        for i, colour in enumerate(COLOUR_ORDER):
            if colour not in lay["outlines"]:               # easy: one corridor, one outline, one instrument
                continue
            length = io["lengths"][i]
            yaw = io["pack_yaw_deg"] + rng.sym(ri["yaw_deg"])
            q = quat_from_yaw(yaw)
            xy = pack_xy + [0.0, io["pack_y"][slots[i]]] + rng.xy(ri["pos_xy"])
            e = io["end_length"]
            parts = [box_part("grip", (length - 2 * e, s, s), (0, 0, 0)),
                     box_part("end_a", (e, s, s), (-(length - e) / 2, 0, 0)),
                     box_part("end_b", (e, s, s), ((length - e) / 2, 0, 0))]
            name = f"Instrument_{colour}"
            ep.add(Body(name, "rigid", parts, (*xy, po["size"][2] + s / 2), q, mass=io["mass"],
                        friction=io["friction"], color=tuple(io["grip_colors"][colour]), tags=["tracked", "sterile"],
                        meta={"part_colors": {"end": list(io["end_color"])}}))
            instruments[colour] = name

        # ---- the cabinet and the lab around it ------------------------------------------------------
        self._dress_set(ep, table)

        # ---- contact sensors -------------------------------------------------------------------------
        pre = robot.prefixes[0]
        gripper = ep.robot_links["hand"] + ep.robot_links["fingers"]
        arm = [f"{pre}/{ln}" for ln in ARM_LINKS]
        vessels = [c["vessel"] for c in columns]
        shell = [b.name for b in ep.bodies if b.name.startswith("SetCabinet") and b.kind == "static"]
        for colour, inst in instruments.items():
            others = [n for n in instruments.values() if n != inst]
            ep.add_sensor(f"{inst}_contact", inst,
                          [*gripper, "SourcePack", "Drape", table.name, *vessels, *others, *arm, *shell])
        for b in ("Drape", "SourcePack", *vessels):
            ep.add_sensor(f"{b}_arm_contact", b, arm)

        ep.params.update({
            "columns": columns,
            "corridors": [{"phi_c_deg": math.degrees(g["phi_c"]), "width": g["width"], "closed": g["closed"],
                           "between": [columns[g["between"][0]]["vessel"], columns[g["between"][1]]["vessel"]]}
                          for g in lay["gaps"]],
            "outline_layout": {c: {k: o[k] for k in ("corridor", "delta", "side", "rho", "psi_deg")}
                               for c, o in lay["outlines"].items()},
            "targets": {instruments[c]: t for c, t in targets.items()},
            "instruments": list(instruments.values()),
            "instrument_section": s,
            "drape_top_z": top,
            "base_xy": list(L["base_xy"]),
            "arc_rho": L["arc_rho"],
        })
        # the rings show the columns; their numbers stay hidden
        ep.hidden += ["columns", "corridors", "outline_layout", "arc_rho"]

    # ------------------------------------------------------------------ bodies
    def _dish(self, name, xy, top) -> Body:
        o = self.spec.obj("Dish")
        r, h, w, b, agar = o["radius"], o["height"], o["wall"], o["base"], o["agar"]
        parts = [Part("base", Shape.cylinder(r, b), (0, 0, b / 2)),
                 Part("agar", Shape.cylinder(r - w - 0.0005, agar), (0, 0, b + agar / 2))]
        parts += self._wall_ring("wall", r, w, b, h - b, 28)
        return Body(name, "kinematic", parts, (*xy, top), mass=o["mass"], color=tuple(o["color"]),
                    tags=["vessel", "sterile"], meta={"part_colors": {"agar": list(o["agar_color"])},
                                                     "part_materials": {"wall": GLASS, "base": GLASS}})

    def _flask(self, name, xy, top) -> Body:
        o = self.spec.obj("Flask")
        r, h, rb, zs, w = o["radius"], o["height"], o["base_radius"], o["shoulder_z"], o["wall"]
        zb = o["broth_z"]                       # broth level: amber below, empty glass above
        r_b = rb + (r - 0.0005 - rb) * zb / zs
        parts = [Part("broth", Shape.frustum(rb, r_b, zb, 32), (0, 0, zb / 2)),
                 Part("body", Shape.frustum(r_b, r - 0.0005, zs - zb, 32), (0, 0, zb + (zs - zb) / 2))]
        parts += self._wall_ring("neck", r, w, zs, h - zs, 24)
        return Body(name, "kinematic", parts, (*xy, top), mass=o["mass"], color=tuple(o["color"]),
                    tags=["vessel", "sterile"], meta={"part_colors": {"broth": list(o["broth_color"])},
                                                     "part_materials": {"neck": GLASS, "body": GLASS_BODY, "broth": {
                                                         "color": list(o["broth_color"]), "roughness": 0.12}}})

    @staticmethod
    def _wall_ring(prefix, r_out, wall, z0, height, n) -> list[Part]:
        """n wall segments whose outer faces are tangent to the circle r_out (body frame)."""
        mid = r_out - wall / 2
        length = 2 * r_out * math.tan(math.pi / n)
        out = []
        for i in range(n):
            a = 2 * math.pi * i / n
            out.append(box_part(f"{prefix}{i:02d}", (wall, length, height),
                                (mid * math.cos(a), mid * math.sin(a), z0 + height / 2), quat_from_yaw(math.degrees(a))))
        return out

    def _ring(self, name, xy, r_out, z) -> Body:
        L = self.spec.raw["layout"]
        n, stroke, ink = int(L["ring_segments"]), float(L["ring_stroke"]), float(L["print_thickness"])
        parts = []
        for i in range(n):
            a = 2 * math.pi * i / n
            mid = r_out - stroke / 2
            parts.append(box_part(f"seg{i:02d}", (stroke, 2 * r_out * math.tan(math.pi / n), ink),
                                  (mid * math.cos(a), mid * math.sin(a), 0.0), quat_from_yaw(math.degrees(a))))
        return Body(name, "visual", parts, (*xy, z), color=tuple(self.spec.obj("Ring")["color"]),
                    meta={"radius": r_out})

    @staticmethod
    def _flaps(ep, xy, po, z, ink) -> None:
        """The opened paper wrap: four flat flaps around the pack (visual prints on the drape)."""
        sx, sy = po["size"][:2]
        f = po["flap"]
        x, y = xy
        parts = [box_part("flap_xp", (f, sy, ink), (x + sx / 2 + f / 2, y, z)),
                 box_part("flap_xn", (f, sy, ink), (x - sx / 2 - f / 2, y, z)),
                 box_part("flap_yp", (sx, f, ink), (x, y + sy / 2 + f / 2, z)),
                 box_part("flap_yn", (sx, f, ink), (x, y - sy / 2 - f / 2, z)),
                 box_part("tape", (0.012, sy * 0.6, ink * 1.2), (x - sx / 2 - f * 0.55, y, z))]
        ep.add(Body("PackWrap", "visual", parts, (0, 0, 0), color=(0.90, 0.91, 0.90),
                    meta={"part_colors": {"tape": [0.55, 0.42, 0.28]}}))

    # ------------------------------------------------------------------ set
    def _dress_set(self, ep, table) -> None:
        """A 5-ft class II biosafety cabinet on its stand in a cell-culture lab (scenes/sets.py)."""
        c = self.spec.raw["cabinet"]
        x0, x1, hw, fz = c["front_x"], c["rear_x"], c["half_width"], c["filter_z"]
        floor = c["floor_z"]
        sx, sb = c["sash_x"], c["sash_bottom_z"]
        rng = sets.set_rng(ep)
        steel = (0.74, 0.75, 0.76)
        paint = (0.90, 0.90, 0.88)
        sets.dress(table, "brushed_steel")
        t_wall, t_out = 0.004, 0.035
        top_h = 0.34                               # filter / light housing above the filter face
        xo0, xo1 = sx - 0.03, x1 + 0.08            # outer front / back of the cabinet body
        yo = hw + t_out

        # walls: stainless interior skin + painted exterior shell, one collider each
        # one body per wall (no body's box encloses the interior, where the cameras are)
        for sgn, side in ((-1, "R"), (1, "L")):
            W = sets._Builder(f"SetCabinetWall{side}")
            W.box("skin", (x1 - x0, t_wall, fz), ((x0 + x1) / 2, sgn * (hw + t_wall / 2), fz / 2), steel, "brushed_steel")
            W.box("shell", (xo1 - xo0, t_out - t_wall, fz + 0.30),
                  ((xo0 + xo1) / 2, sgn * (hw + t_wall + (t_out - t_wall) / 2), (fz - 0.30) / 2), paint,
                  "cabinet_paint")
            W.add_to(ep)
        W = sets._Builder("SetCabinetBack")
        W.box("back", (t_wall, 2 * hw, fz), (x1 + t_wall / 2, 0.0, fz / 2), steel, "brushed_steel")
        W.box("backshell", (xo1 - x1 - t_wall, 2 * yo, fz + 0.30), ((x1 + t_wall + xo1) / 2, 0.0, (fz - 0.30) / 2),
              paint, "cabinet_paint")
        W.add_to(ep)
        # housing above the filter face (its underside is the filter diffuser)
        W = sets._Builder("SetCabinetHousing")
        W.box("housing", (xo1 - xo0, 2 * yo, top_h), ((xo0 + xo1) / 2, 0.0, fz + top_h / 2), paint, "cabinet_paint")
        W.add_to(ep)
        # front armrest along the work-surface edge, lower body (plenum) under the tray
        W = sets._Builder("SetCabinetBase")
        W.box("armrest", (x0 - xo0, 2 * hw, 0.05), ((xo0 + x0) / 2, 0.0, -0.025 - 0.006), steel, "brushed_steel")
        W.box("plenum", (x1 + t_wall - xo0, 2 * (hw + t_wall), 0.24), ((xo0 + x1 + t_wall) / 2, 0.0, -0.18), paint,
              "cabinet_paint")
        W.add_to(ep)

        # sash: a real glass pane with an aluminium bottom rail and handle
        G = sets._Builder("SetCabinetSash")
        G.box("glass", (0.006, 2 * hw, fz - sb), (sx, 0.0, (sb + fz) / 2), (0.85, 0.92, 0.95),
              {"base": "glass_clear", "opacity": 0.15, "roughness": 0.02})
        G.box("rail", (0.03, 2 * hw, 0.035), (sx, 0.0, sb + 0.0175), (0.78, 0.79, 0.80), "aluminium")
        for sgn in (-1, 1):                         # side stiles of the sash frame
            G.box("stile", (0.03, 0.03, fz - sb), (sx, sgn * (hw - 0.015), (sb + fz) / 2), (0.78, 0.79, 0.80), "aluminium")
        G.box("handle", (0.02, 0.50, 0.02), (sx - 0.025, 0.0, sb + 0.02), (0.75, 0.76, 0.77), "aluminium")
        G.add_to(ep)

        # prints and lights: filter diffuser, front and rear air grilles, control panel, interior light
        P = sets._Builder("SetCabinetPrints")
        P.box("diffuser", (x1 - x0 - 0.12, 2 * hw - 0.02, 0.002), ((x0 + x1) / 2 + 0.06, 0.0, fz - 0.001),
              (0.80, 0.81, 0.82), DIFFUSER)
        P.box("rear_grille", (0.002, 2 * hw - 0.04, 0.09), (x1 - 0.001, 0.0, 0.055), (0.2, 0.2, 0.2), "perf_black")
        P.box("rear_perf", (0.002, 2 * hw - 0.04, fz - 0.20), (x1 - 0.001, 0.0, 0.12 + (fz - 0.20) / 2),
              (0.75, 0.76, 0.77), DIFFUSER)
        P.box("front_grille", (0.05, 2 * hw - 0.04, 0.001), (x0 + 0.03, 0.0, 0.0005), (0.2, 0.2, 0.2), "perf_black")
        P.box("panel", (0.002, 0.42, 0.14), (xo0 - 0.001, 0.25, fz + 0.17), (0.12, 0.13, 0.14), "plastic")
        P.box("display", (0.002, 0.12, 0.05), (xo0 - 0.0025, 0.18, fz + 0.19), (0.1, 0.5, 0.9), "led_blue")
        for k, led in enumerate(("led_green", "led_amber", "led_white")):
            P.box("button", (0.002, 0.03, 0.025), (xo0 - 0.0025, 0.30 + 0.05 * k, fz + 0.16), (0.8, 0.8, 0.8), led)
        P.box("label", (0.002, 0.30, 0.04), (xo0 - 0.001, -0.25, fz + 0.20), (0.15, 0.32, 0.62), "plastic")
        P.box("light", (0.10, 2 * hw - 0.10, 0.002), (x0 + 0.08, 0.0, fz - 0.002), (1.0, 1.0, 1.0), "led_white")
        P.add_to(ep, kind="visual")

        # stand: legs, cross rails, levelling feet
        St = sets._Builder("SetCabinetStand")
        zt = -0.30
        for xx in (xo0 + 0.06, xo1 - 0.06):
            for yy in (-yo + 0.06, yo - 0.06):
                St.box("leg", (0.05, 0.05, zt - floor), (xx, yy, (zt + floor) / 2), (0.35, 0.36, 0.38), "painted_steel")
                St.cyl("foot", 0.03, 0.02, (xx, yy, floor + 0.01), (0.1, 0.1, 0.1), "rubber")
        for yy in (-yo + 0.06, yo - 0.06):
            St.box("rail", (xo1 - xo0 - 0.12, 0.04, 0.04), ((xo0 + xo1) / 2, yy, floor + 0.18), (0.35, 0.36, 0.38),
                   "painted_steel")
        St.box("rail", (0.04, 2 * yo - 0.12, 0.04), (xo1 - 0.06, 0.0, floor + 0.18), (0.35, 0.36, 0.38), "painted_steel")
        St.add_to(ep)

        # the lab: room, benches along the walls, an incubator stack beside the cabinet
        rx0, rx1, ry0, ry1 = -3.0, 1.10, -2.6, 2.4
        sets.room(ep, floor_z=floor, x=(rx0, rx1), y=(ry0, ry1), height=2.8, walls=("+x", "+y", "-y"),
                  material="plaster_wall", skirting=(0.55, 0.57, 0.60), floor_material="epoxy_floor",
                  doors=({"wall": "+y", "u": -2.0, "w": 0.95, "h": 2.05},), name="Lab")
        bz = floor + 0.90
        sets.bench(ep, x=(rx1 - 0.75, rx1), y=(hw + 0.45, ry1 - 0.05), top_z=bz, floor_z=floor, style="lab")
        sets.bench(ep, x=(rx1 - 0.75, rx1), y=(ry0 + 0.05, -hw - 1.05), top_z=bz, floor_z=floor, style="lab")
        sets.shelving(ep, front="-x", face=rx1 - 0.40, u=(hw + 0.55, hw + 1.45), floor_z=bz, height=0.9, depth=0.30,
                      levels=3, rng=rng, color=(0.75, 0.76, 0.77), name="ReagentShelf")
        # CO2 incubators (stacked) on the -y side of the cabinet
        I = sets._Builder("SetIncubator")
        iy0, iy1 = -yo - 0.95, -yo - 0.25
        for k, z0 in enumerate((floor + 0.10, floor + 0.85)):
            I.box("body", (0.70, iy1 - iy0, 0.72), (0.05, (iy0 + iy1) / 2, z0 + 0.36), (0.92, 0.92, 0.90), "cabinet_paint")
            I.box("door", (0.01, iy1 - iy0 - 0.04, 0.66), (-0.305, (iy0 + iy1) / 2, z0 + 0.36), (0.88, 0.88, 0.86),
                  "cabinet_paint")
            I.box("handle", (0.03, 0.03, 0.30), (-0.325, iy1 - 0.06, z0 + 0.36), (0.6, 0.6, 0.62), "aluminium")
            I.box("display", (0.004, 0.10, 0.05), (-0.312, iy0 + 0.12, z0 + 0.62), (0.1, 0.6, 0.3), "led_green")
        I.box("stand", (0.66, iy1 - iy0 - 0.04, 0.10), (0.05, (iy0 + iy1) / 2, floor + 0.05), (0.3, 0.3, 0.32),
              "painted_steel")
        I.add_to(ep)
        sets.box_prop(ep, (0.05, (iy0 + iy1) / 2, floor + 1.57), (0.40, 0.30, 0.20), material="cardboard",
                      name="Supplies")
        # waste bin and a lab stool in front
        sets.pedal_bin(ep, (-0.60, -yo - 1.25), floor, height=0.55, radius=0.16, name="BiohazardBin")
        lights = [{"type": "rect", "pos": [float(xx), 0.0, floor + 2.78], "size": [0.6, 1.2], "intensity": 7000.0,
                   "color": [1.0, 0.99, 0.97]} for xx in (-1.8, -0.4)]
        # the cabinet's own lamp, under the housing at the front
        lights.append({"type": "rect", "pos": [x0 + 0.08, 0.0, fz - 0.01], "size": [0.10, 2 * hw - 0.10],
                       "intensity": 16000.0, "color": [1.0, 0.99, 0.96]})
        ep.set.setdefault("lighting", {"dome": {"intensity": 350.0, "color": [1.0, 0.99, 0.97]}, "lights": lights})
        ep.set.setdefault("background", {"color": [0.08, 0.085, 0.09]})
        # the work volume and the cameras' sight lines stay free of set bodies
        sets.assert_clear(ep, (x0 + 0.001, -hw + 0.001, 0.001), (x1 - 0.001, hw - 0.001, fz - 0.002),
                          ignore=("SetCabinetPrints",))
