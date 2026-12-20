"""impact.dishwasher_rack — load stemmed glasses rim-down into a glass rack that stands in a bay.

A 3 x 3 glass rack stands in a bay under the clean-side shelf of a bar's dish station (shelf above,
splash guard on each side, wall behind), so it can only be reached from the front. Four wine glasses
stand upright on the drainboard; five more stand rim-down in the rack in the tier's pattern. Every
body is drawn as exactly what it collides with: the wine glass is a foot disc, a stem and a bowl
built from convex rings that follow its outer profile.

The sampler only produces layouts that can be completed.
"""
from __future__ import annotations

import numpy as np

from ...core.geometry import quat_mul, quat_rotate
from ...core.layout import Body, Part, Shape, box_part
from ...core.scene import Scene
from ...registry import register_scene
from .. import sets

INVERTED = np.array([0.0, 1.0, 0.0, 0.0])        # 180 deg about x: rim down

# Compartments that must be empty for a compartment of row 1 to be filled, as column offsets in row 0
# and row 1 (used by the sampler to keep only layouts that can be completed); outer_ok: offsets outside
# the rack are allowed.
BLOCKS = {
    "straight": {"row0": (-1, 0, 1), "row1": (), "outer_ok": True},
    "yaw_pos": {"row0": (0, 1), "row1": (1,), "outer_ok": False},
    "yaw_neg": {"row0": (-1, 0), "row1": (-1,), "outer_ok": False},
}
NCOL = 3


# ---------------------------------------------------------------- loading-order logic (pure)
def row1_approaches(col: int, filled: set) -> list[str]:
    """Entries of BLOCKS that allow compartment (1, col) to be filled, given the filled set {(row, col)}."""
    out = []
    for name, b in BLOCKS.items():
        ok = True
        for row, offs in ((0, b["row0"]), (1, b["row1"])):
            for o in offs:
                c = col + o
                if not 0 <= c < NCOL:
                    ok = ok and row == 0 and b["outer_ok"]
                elif (row, c) in filled:
                    ok = False
        if ok:
            out.append(name)
    return out


def reachable(cell, filled: set) -> bool:
    r, c = cell
    if r == 0:
        return True
    if r == 1:
        return bool(row1_approaches(c, filled))
    return False                              # row 2 is always full; nothing reaches it under the shelf


def loading_order(filled, empty) -> list | None:
    """Feasibility check of the sampler: an order in which all of ``empty`` can be filled, or None."""
    filled, empty = set(map(tuple, filled)), [tuple(e) for e in empty]

    def dfs(f, left):
        if not left:
            return []
        for cell in sorted(left, key=lambda rc: (-rc[0], rc[1])):
            if reachable(cell, f):
                rest = dfs(f | {cell}, [x for x in left if x != cell])
                if rest is not None:
                    return [cell, *rest]
        return None

    return dfs(filled, empty)


def sample_pattern(diff: dict, rng, mirror_p: float) -> tuple[list, list, bool]:
    """-> (filled cells, empty cells, mirrored) for a tier, as (row, col) tuples."""
    filled = [(r, c) for r, cols in enumerate(diff["filled"]) for c in cols]
    if diff.get("open_row1") is not None:
        c = int(rng.choice(list(diff["open_row1"])))
        filled = [rc for rc in filled if rc != (1, c)]
    mirrored = bool(rng.uniform(0.0, 1.0) < mirror_p)
    if mirrored:
        filled = [(r, NCOL - 1 - c) for r, c in filled]
    filled = sorted(filled)
    empty = [(r, c) for r in range(3) for c in range(NCOL) if (r, c) not in filled]
    return filled, empty, mirrored


# ---------------------------------------------------------------- geometry
def glass_parts(go: dict) -> list[Part]:
    """Upright wine glass, origin at the foot underside: foot disc, stem, bowl rings (convex)."""
    f, s, b = go["foot"], go["stem"], go["bowl"]
    parts = [Part("foot", Shape.cylinder(f["radius"], f["height"]), (0.0, 0.0, f["height"] / 2)),
             Part("stem", Shape.cylinder(s["radius"], s["height"]), (0.0, 0.0, f["height"] + s["height"] / 2))]
    prof = b["profile"]
    for k in range(len(prof) - 1):
        (h0, r0), (h1, r1) = prof[k], prof[k + 1]
        parts.append(Part(f"bowl_{k:02d}", Shape.frustum(r0, r1, h1 - h0, b["sides"]),
                          (0.0, 0.0, b["base_z"] + (h0 + h1) / 2)))
    return parts


def glass_max_radius(go: dict) -> float:
    return max(r for _, r in go["bowl"]["profile"])


def rack_parts(ro: dict) -> list[Part]:
    """Floor plate + 4 dividers each way (the outer two are the rack's sides)."""
    L, t, h, ft = ro["outer"], ro["divider_t"], ro["divider_h"], ro["floor_t"]
    parts = [box_part("floor", (L, L, ft), (0.0, 0.0, ft / 2))]
    offs = [(k - 1.5) * ro["pitch"] for k in range(4)]
    offs[0], offs[-1] = -L / 2 + t / 2, L / 2 - t / 2
    for i, o in enumerate(offs):
        parts.append(box_part(f"div_x{i}", (t, L, h), (o, 0.0, ft + h / 2)))      # across the rack (rows)
        parts.append(box_part(f"div_y{i}", (L, t, h), (0.0, o, ft + h / 2)))      # along the rack (lanes)
    return parts


def bay_parts(ro: dict, bo: dict, h_roof: float) -> list[Part]:
    """Shelf, splash guards and back wall in the rack frame (origin at the rack centre on the floor)."""
    half = ro["outer"] / 2
    gi = half + bo["guard_gap"]                  # guard inner face |y|
    go = gi + bo["guard_t"]
    xf = -half - bo["guard_front"]               # front edge of the guards
    xs = -half - bo["shelf_front"]               # front edge of the shelf
    xb = half + bo["back_gap"]                   # back wall face
    xbo = xb + bo["back_t"]
    st = bo["shelf_t"]
    parts = [box_part("shelf", (xbo - xs, 2 * go, st), ((xs + xbo) / 2, 0.0, h_roof + st / 2)),
             box_part("back", (bo["back_t"], 2 * go, h_roof), ((xb + xbo) / 2, 0.0, h_roof / 2))]
    for s, n in ((1, "guard_l"), (-1, "guard_r")):
        parts.append(box_part(n, (xb - xf, bo["guard_t"], h_roof), ((xf + xb) / 2, s * (gi + go) / 2, h_roof / 2)))
    return parts


GLASS_MAT = {"color": [0.80, 0.87, 0.89], "roughness": 0.06, "metallic": 0.15}   # opaque: legible at 320 px
RACK_MAT = {"base": "plastic", "color": [0.03, 0.10, 0.24]}
STEEL = "brushed_steel"


@register_scene
class DishwasherRack(Scene):
    task_id = "impact.dishwasher_rack"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        table = self.table(ep)
        sets.dress(table, STEEL)

        # ---- rack and bay (one fixture: the bay moves with the rack) -------------------------------
        ro, bo = S.obj("Rack"), S.obj("Bay")
        rr = S.reset("rack")
        rpos = np.asarray(ro["pos"], float) + [*rng.xy(rr["pos_xy"]), 0.0]
        ryaw, rq = rng.yaw_quat(rr["yaw_deg"])
        ep.add(Body("Rack", "static", rack_parts(ro), rpos, rq, color=tuple(ro["color"]), tags=["rack"]))
        sets.dress(ep.body("Rack"), RACK_MAT)
        h_roof = float(diff["h_roof"])
        ep.add(Body("Bay", "static", bay_parts(ro, bo, h_roof), rpos, rq, color=(0.72, 0.73, 0.74)))
        sets.dress(ep.body("Bay"), STEEL)
        floor_top = rpos[2] + ro["floor_t"]
        p = ro["pitch"]

        def cell_xy(r, c):
            return (rpos + quat_rotate(rq, [p * (r - 1), p * (c - 1), 0.0]))[:2].tolist()

        # ---- pattern -----------------------------------------------------------------------------
        filled, empty, mirrored = sample_pattern(diff, rng, S.reset("pattern")["mirror"])
        order = loading_order(filled, empty)
        if order is None:
            raise RuntimeError(f"{self.task_id}: no loading order for {filled}")

        go = S.obj("Glass")
        gparts = glass_parts(go)
        ms = S.reset("glass_mass")["scale"]
        H = go["height"]
        inv_q = quat_mul(rq, INVERTED)
        prefilled, glasses = [], []
        for k, (r, c) in enumerate(filled):
            name = f"Pre{k}"
            xy = cell_xy(r, c)
            ep.add(Body(name, "rigid", gparts, (xy[0], xy[1], floor_top + H), inv_q,
                        mass=rng.scale(go["mass"], ms), friction=go["friction"], restitution=go["restitution"],
                        color=tuple(go["color"]), tags=["glass", "prefilled"]))
            prefilled.append(name)

        st = go["staging"]
        sj = S.reset("staged_glasses")["pos_xy"]
        to_load = []
        for k, (x, y) in enumerate(st["xy"][:diff.get("glasses")]):
            name = f"Glass{k}"
            pos = np.array([x, y, 0.0]) + [*rng.xy(sj), 0.0]
            ep.add(Body(name, "rigid", gparts, pos, (1.0, 0.0, 0.0, 0.0),
                        mass=rng.scale(go["mass"], ms), friction=go["friction"], restitution=go["restitution"],
                        color=tuple(go["color"]), tags=["glass", "to_load", "tracked"]))
            to_load.append(name)
        for b in ep.bodies_tagged("glass"):
            sets.dress(b, GLASS_MAT)

        # ---- one contact sensor per glass ----------------------------------------------------------
        glasses = prefilled + to_load
        gripper = ep.robot_links["hand"] + ep.robot_links["fingers"]
        for g in glasses:
            ep.add_sensor(f"{g}_contact", g, [*gripper, *[f"{pre}/*" for pre in robot.prefixes], "Rack", "Bay",
                                              "Table", *[o for o in glasses if o != g]])

        cells = {f"{r}{c}": cell_xy(r, c) for r in range(3) for c in range(NCOL)}
        ep.params.update({
            "rack_pos": rpos.tolist(), "rack_yaw_deg": ryaw, "h_roof": h_roof,
            "cells": cells, "rows_cols": "row 0 = front (nearest the robot), col 0 = robot's right (-y)",
            "empty_cells": [f"{r}{c}" for r, c in empty], "prefilled_cells": [f"{r}{c}" for r, c in filled],
            "pattern_mirrored": mirrored, "loading_order": [f"{r}{c}" for r, c in order],
            "prefilled": prefilled, "to_load": to_load, "glasses": glasses,
            "rim_local": list(go["rim_local"]), "rack_floor_top_z": float(floor_top),
            "rack_half": ro["outer"] / 2, "cell_inner": ro["cell_inner"],
            "glass_rim_r": go["bowl"]["profile"][-1][1], "glass_max_r": glass_max_radius(go),
        })
        # the layout is for the cameras to show
        ep.hidden += ["empty_cells", "prefilled_cells", "pattern_mirrored", "loading_order"]

        self._set(ep, rpos, rq, h_roof)

    # ------------------------------------------------------------------ set: a bar's dish station
    def _set(self, ep, rpos, rq, h_roof):
        """Behind the bar: the stainless dish table along a tiled wall (sink bowl on the far right,
        drainboard, the rack bay with the clean-side shelf and stacked plates), an under-counter
        glass-washer under the table, the bar counter with bar mats behind the robot, a bottle crate
        on the floor. Built last from its own random stream."""
        rng = sets.set_rng(ep)
        T = ep.body("Table")
        (cx, cy, cz), (hx, hy, hz) = T.pos, T.parts[0].shape.half_extents()
        x0, x1, y0, y1 = cx - hx, cx + hx, cy - hy, cy + hy
        fz = -0.75
        steel = (0.72, 0.73, 0.74)

        # room: tiled back wall at the table's rear edge
        wall_x = x1
        sets.room(ep, floor_z=fz, x=(-2.6, wall_x + 0.008), y=(-2.2, 1.7), height=2.7, walls=("+x", "+y", "-y"),
                  material="plaster_wall", floor_material="kitchen_tiles",
                  doors=[{"wall": "+y", "u": -1.0, "w": 0.85}])
        sets.backsplash(ep, front="-x", face=wall_x + 0.008, u=(-2.2, 1.7), z=(0.0, 1.35), thickness=0.008)

        # table front: under-counter glass-washer (stainless door, control strip), steel panels
        B = sets._Builder("SetGlassWasher")
        gw_u = (-0.62, 0.0)
        gz0, gz1 = fz + 0.12, -0.05
        fx = x0
        B.box("body", (0.004, gw_u[1] - gw_u[0], gz1 - gz0), (fx - 0.002, sum(gw_u) / 2, (gz0 + gz1) / 2), steel, STEEL)
        B.box("door", (0.010, gw_u[1] - gw_u[0] - 0.02, 0.52), (fx - 0.009, sum(gw_u) / 2, gz0 + 0.03 + 0.26), steel, STEEL)
        B.box("panel", (0.008, gw_u[1] - gw_u[0] - 0.02, 0.07), (fx - 0.008, sum(gw_u) / 2, gz1 - 0.05),
              (0.12, 0.12, 0.13), "plastic")
        B.box("handle", (0.03, 0.40, 0.02), (fx - 0.03, sum(gw_u) / 2, gz0 + 0.03 + 0.50), (0.80, 0.81, 0.82), "chrome")
        B.box("kick", (0.004, gw_u[1] - gw_u[0], 0.10), (fx - 0.002, sum(gw_u) / 2, fz + 0.05), (0.15, 0.15, 0.15), "plastic")
        B.add_to(ep)
        L = sets._Builder("SetGlassWasherLed")
        for k, mat in enumerate(("led_green", "led_amber", "led_blue")):
            L.box("led", (0.002, 0.012, 0.006), (fx - 0.0125, gw_u[1] - 0.12 + 0.03 * k, gz1 - 0.05), (1, 1, 1), mat)
        L.add_to(ep, kind="visual")
        sets.cabinet_fronts(ep, front="-x", face=x0, u=(gw_u[1] + 0.005, y1), z=(fz, -0.04), color=steel,
                            material=STEEL, drawers_top=False, name="TableFronts")
        sets.cabinet_fronts(ep, front="-x", face=x0, u=(y0, gw_u[0] - 0.005), z=(fz, -0.04), color=steel,
                            material=STEEL, drawers_top=False, doors=1, name="TableFrontsR")
        sets.end_panel(ep, side="+y", face=y1, u=(x0, x1), z=(fz, 0.0), color=steel, material=STEEL)

        # far right: the sink section of the dish table (out of reach) with a pre-rinse tap
        sink_u = -1.12
        sets.counter_run(ep, front="-x", face=x0, u=(-2.2, y0), depth=x1 - x0, top_z=0.0, floor_z=fz, top_t=0.04,
                         top_material=STEEL, door_color=steel, door_material=STEEL, overhang=0.0,
                         sink={"u": sink_u, "w": 0.46, "d": 0.46, "depth_c": 0.55}, name="SinkTable")
        P = sets._Builder("SetPreRinse")
        P.cyl("riser", 0.012, 0.95, (x1 - 0.05, sink_u, 0.475), (0.85, 0.86, 0.87), "chrome")
        P.box("arm", (0.25, 0.02, 0.02), (x1 - 0.17, sink_u, 0.70), (0.85, 0.86, 0.87), "chrome")
        P.cyl("spring", 0.025, 0.30, (x1 - 0.30, sink_u, 0.62), (0.70, 0.71, 0.72), "chrome")
        P.cyl("head", 0.02, 0.10, (x1 - 0.30, sink_u, 0.42), (0.15, 0.15, 0.16), "plastic")
        sets.out_of_reach(sets._piece(P.add_to(ep)), ep.robot_bases[0][:2], 0.90)

        # stacked plates on the clean-side shelf (on top of the bay), at its back, clear of the robot's
        # start pose (hand above x = 0.0 .. 0.03, z >= 0.37)
        shelf_top = rpos[2] + h_roof + ep.body("Bay").parts[0].shape.size[2]
        S = sets._Builder("SetPlates")
        for dx, dy, r, n in ((0.060, -0.078, 0.100, 6), (0.075, 0.100, 0.075, 8)):
            c = rpos + quat_rotate(rq, [dx, dy, 0.0])
            for i in range(n):
                S.cyl("plate", r - 0.003 * (i % 2), 0.013, (c[0], c[1], shelf_top + 0.0065 + 0.0135 * i),
                      (0.95, 0.95, 0.93), "ceramic")
        S.add_to(ep)

        # drainboard: pressed ribs (flat print, no collision) under the glasses waiting to be loaded
        D = sets._Builder("SetDrainboardRibs")
        for k in range(14):
            D.box("rib", (0.56, 0.006, 0.0004), (0.12, -0.61 + 0.03 * k, 0.0002), (0.60, 0.61, 0.62), STEEL)
        D.add_to(ep, kind="visual")

        # high glass shelf on the wall over the sink (out of reach) with upturned tumblers
        G = sets._Builder("SetGlassShelf")
        G.box("board", (0.24, 1.0, 0.02), (wall_x - 0.12, -1.40, 0.95), steel, STEEL)
        for k in range(10):
            G.cyl("tumbler", 0.034, 0.10, (wall_x - 0.12, -1.85 + 0.095 * k, 0.96 + 0.05), (0.80, 0.87, 0.89), GLASS_MAT)
        sets.out_of_reach(sets._piece(G.add_to(ep)), ep.robot_bases[0][:2], 0.90)

        # behind the robot: the bar counter (bartender side), bar mats, a tap tower
        bx = -1.45
        bar_top = 1.05 + fz
        Bar = sets._Builder("SetBar")
        Bar.box("body", (0.55, 3.4, bar_top - fz - 0.05), (bx - 0.275, -0.35, (fz + bar_top - 0.05) / 2), (0.30, 0.20, 0.13), "oak")
        Bar.box("top", (0.62, 3.5, 0.05), (bx - 0.30, -0.35, bar_top - 0.025), (0.36, 0.24, 0.15), "oak")
        Bar.box("speed_rail", (0.12, 1.8, 0.10), (bx + 0.06, -0.55, bar_top - 0.35), steel, STEEL)
        for y in (-0.95, -0.15):
            Bar.box("mat", (0.30, 0.50, 0.012), (bx - 0.20, y, bar_top + 0.006), (0.05, 0.05, 0.055), "rubber")
        Bar.cyl("tower", 0.05, 0.40, (bx - 0.30, -0.55, bar_top + 0.20), (0.85, 0.86, 0.87), "chrome")
        for k in range(3):
            Bar.cyl("tap_handle", 0.012, 0.12, (bx - 0.24, -0.62 + 0.07 * k, bar_top + 0.40), (0.08, 0.08, 0.08), "plastic")
        Bar.add_to(ep)
        # bottle crate on the floor between the bar and the table
        cxy = (-1.0, -1.05)
        C = sets._Builder("SetCrate")
        cw, cd, ch = 0.40, 0.30, 0.28
        crate = (0.75, 0.55, 0.10)
        C.box("floor", (cd, cw, 0.01), (cxy[0], cxy[1], fz + 0.005), crate, "plastic")
        for s in (-1, 1):
            C.box("side", (cd, 0.012, ch), (cxy[0], cxy[1] + s * (cw / 2 - 0.006), fz + ch / 2), crate, "plastic")
            C.box("end", (0.012, cw, ch), (cxy[0] + s * (cd / 2 - 0.006), cxy[1], fz + ch / 2), crate, "plastic")
        for i in range(3):
            for j in range(4):
                bxy = (cxy[0] - 0.09 + 0.09 * i, cxy[1] - 0.135 + 0.09 * j)
                C.cyl("bottle", 0.032, 0.20, (bxy[0], bxy[1], fz + 0.01 + 0.10), (0.25, 0.14, 0.04), "plastic")
                C.cyl("neck", 0.013, 0.08, (bxy[0], bxy[1], fz + 0.21 + 0.04), (0.25, 0.14, 0.04), "plastic")
                C.cyl("cap", 0.015, 0.01, (bxy[0], bxy[1], fz + 0.295), (0.80, 0.70, 0.15), "chrome")
        C.add_to(ep)

        # keep the robot's workspace and the bay clear of set pieces
        sets.assert_clear(ep, (x0 + 0.002, y0 + 0.002, 0.001), (wall_x - 0.002, y1 - 0.002, 1.20),
                          ignore=("SetPlates",))
        # the fixed cameras' lines of sight to the bay and the drainboard
        for c in ep.cameras:
            if c.get("kind", "fixed") == "fixed" and "eye" in c:
                e, t = np.asarray(c["eye"], float), np.asarray(c["target"], float)
                for a in np.linspace(0.05, 0.95, 10):
                    q = e + a * (t - e)
                    sets.assert_clear(ep, q - 0.01, q + 0.01, ignore=("SetPlates",))
