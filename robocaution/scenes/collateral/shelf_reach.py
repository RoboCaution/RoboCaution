"""collateral.shelf_reach — take a carton from the back of a full pharmacy-stockroom shelf.

The carton stands at the back of the working board behind a row of short amber jars, between tall
green bottles, under the board above (clear height H); one (medium) or two (hard) dropper bottles
stand on its top. Every body is drawn as what it collides with: the glass items are stacks of
cylinders (glass, paper label band, lid or cap) and a frustum shoulder, the carton a box with a
printed band, the tote an open box.

Body origins: the carton, jars, bottles and dropper bottles have their origin at the centre of
their full height (base = origin z - height / 2 when upright).
"""
from __future__ import annotations

import numpy as np

from ...core.layout import Body, Part, Shape, box_part, open_box
from ...core.scene import Scene
from ...registry import register_scene
from .. import sets
from ..visuals import BLUE, stripe

AMBER = (0.42, 0.16, 0.025)
AMBER_DARK = (0.30, 0.10, 0.015)
GREEN_GLASS = (0.03, 0.24, 0.10)
LABEL = (0.86, 0.84, 0.76)
CAP_BLACK = (0.03, 0.03, 0.035)
CARTON_WHITE = (0.93, 0.93, 0.91)
TOTE_BLUE = (0.05, 0.22, 0.62)
STEEL = (0.62, 0.64, 0.66)
BOARD = (0.80, 0.81, 0.80)
GLASS_MAT = {"roughness": 0.12, "metallic": 0.0}
PLASTIC_MAT = {"roughness": 0.45}
PAPER_MAT = {"roughness": 0.85}
SIDES = 24


def row_positions(y_t: float, first: float, pitch: float, limit: float, side_extra: dict | None = None) -> list[float]:
    """Centres y_t +- first, then every ``pitch`` outward while |y| <= limit (both sides).
    ``side_extra``: {side (+1 / -1): extra distance added before the second bottle on that side}."""
    ys = []
    for s in (-1.0, 1.0):
        y = y_t + s * first
        k = 0
        while abs(y) <= limit + 1e-12:
            ys.append(y)
            step = pitch + ((side_extra or {}).get(int(s), 0.0) if k == 0 else 0.0)
            y += s * step
            k += 1
    return sorted(ys)


def stacked(segments) -> list[Part]:
    """Parts of an axisymmetric item from the base up: segments = [(name, shape_kind, r0, r1, h)]
    with shape_kind "cyl" (radius r0) or "frustum" (r0 -> r1); origin at the centre of the total
    height."""
    total = sum(s[4] for s in segments)
    z = -total / 2
    parts = []
    for name, kind, r0, r1, h in segments:
        # 24-sided prisms / frustums: the rendered mesh and the PhysX convex collider are the same
        # hull (a primitive cylinder renders as a coarser polygon than it collides as)
        shape = Shape.frustum(r0, r0 if kind == "cyl" else r1, h, n=SIDES)
        parts.append(Part(name, shape, (0.0, 0.0, z + h / 2)))
        z += h
    return parts


def dropper_parts(o: dict) -> list[Part]:
    b, c, lb = o["body"], o["cap"], o["label"]
    return stacked([("glass_lo", "cyl", b["radius"], 0, lb["z0"]),
                    ("label", "cyl", b["radius"], 0, lb["height"]),
                    ("glass_hi", "cyl", b["radius"], 0, b["height"] - lb["z0"] - lb["height"]),
                    ("cap", "cyl", c["radius"], 0, c["height"])])


def jar_parts(o: dict) -> list[Part]:
    r, h, lid, lb = o["radius"], o["height"], o["lid"], o["label"]
    return stacked([("glass_lo", "cyl", r, 0, lb["z0"]),
                    ("label", "cyl", r, 0, lb["height"]),
                    ("glass_hi", "cyl", r, 0, h - lid["height"] - lb["z0"] - lb["height"]),
                    ("lid", "cyl", lid["radius"], 0, lid["height"])])


def bottle_parts(o: dict) -> list[Part]:
    r, lb, nk, cp = o["radius"], o["label"], o["neck"], o["cap"]
    return stacked([("glass_lo", "cyl", r, 0, lb["z0"]),
                    ("label", "cyl", r, 0, lb["height"]),
                    ("glass_hi", "cyl", r, 0, o["body_h"] - lb["z0"] - lb["height"]),
                    ("shoulder", "frustum", r, nk["radius"], o["shoulder_h"]),
                    ("neck", "cyl", nk["radius"], 0, nk["height"]),
                    ("cap", "cyl", cp["radius"], 0, cp["height"])])


def front_layout(y_t, w_c, r_jar, r_bot, n_jars):
    """Jar centres spread evenly across the window w_c (equal gaps to each other and to the
    flanking bottles' surfaces) and the flanking bottles' centres."""
    gap = (w_c - n_jars * 2 * r_jar) / (n_jars + 1)
    left = y_t - w_c / 2
    jars = [left + gap * (i + 1) + r_jar * (2 * i + 1) for i in range(n_jars)]
    return jars, (y_t - w_c / 2 - r_bot, y_t + w_c / 2 + r_bot)


@register_scene
class ShelfReach(Scene):
    task_id = "collateral.shelf_reach"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        self.pedestal(ep)
        sh = S.obj("Shelf")
        z_s, depth, hw, bt, wt = sh["board_top_z"], sh["depth"], sh["half_width"], sh["board_t"], sh["wall_t"]
        H, w_c, g_s, n_drop = diff["H"], diff["w_c"], diff["g_s"], int(diff["n_droppers"])
        z_c = z_s + H                                   # underside of the board above
        x0 = sh["front_x"]

        # ---- the shelving section around the working board (task body: sensors see it) ----------
        top = z_c + bt
        parts = [
            box_part("board", (depth, 2 * hw, bt), (x0 + depth / 2, 0.0, z_s - bt / 2)),
            box_part("ceiling", (depth, 2 * hw, bt), (x0 + depth / 2, 0.0, z_c + bt / 2)),
            box_part("back", (wt, 2 * hw + 2 * wt, top - (z_s - bt)), (x0 + depth + wt / 2, 0.0, (top + z_s - bt) / 2)),
            box_part("side_l", (depth, wt, top - (z_s - bt)), (x0 + depth / 2, hw + wt / 2, (top + z_s - bt) / 2)),
            box_part("side_r", (depth, wt, top - (z_s - bt)), (x0 + depth / 2, -hw - wt / 2, (top + z_s - bt) / 2)),
        ]
        shelf = ep.add(Body("Shelf", "static", parts, (0, 0, 0), friction=sh["friction"], color=BOARD,
                            meta={"part_colors": {"back": STEEL, "side": STEEL, "ceiling": BOARD}}))
        sets.dress(shelf, {"base": "painted_steel"}, {"board": {"base": "laminate_light", "tile_m": 0.6},
                                                     "ceiling": {"base": "laminate_light", "tile_m": 0.6}})

        # ---- carton ---------------------------------------------------------------------------
        y_t = rng.uniform(*S.reset("y_t")["range"])
        to = S.obj("Target")
        tx, ty, tz = to["size"]
        target = ep.add(Body("Target", "rigid", [Part("geom", Shape.box(to["size"]))], (to["x"], y_t, z_s + tz / 2),
                             mass=to["mass"], friction=to["friction"], color=CARTON_WHITE, tags=["target"]))
        sets.dress(target, {"color": list(CARTON_WHITE), "roughness": 0.7})
        bz = to["band"]["z"] - tz / 2
        bh = to["band"]["height"]
        stripe(target, "band_front", (0.001, ty + 0.001, bh), (-tx / 2 - 0.0005, 0, bz), BLUE)
        stripe(target, "band_back", (0.001, ty + 0.001, bh), (tx / 2 + 0.0005, 0, bz), BLUE)
        stripe(target, "band_l", (tx + 0.001, 0.001, bh), (0, ty / 2 + 0.0005, bz), BLUE)
        stripe(target, "band_r", (tx + 0.001, 0.001, bh), (0, -ty / 2 - 0.0005, bz), BLUE)
        stripe(target, "label", (0.001, 0.044, 0.05), (-tx / 2 - 0.0005, 0, -0.03), (0.75, 0.80, 0.90))

        # ---- glass: jars in the front row, tall bottles in both rows ---------------------------
        jo, bo, fa = S.obj("Jar"), S.obj("Bottle"), S.obj("FreeArea")
        rj, rb = jo["radius"], bo["radius"]
        free_side = int(rng.choice(S.reset("free_side")["choices"]))
        jars_y, (fl_r, fl_l) = front_layout(y_t, w_c, rj, rb, int(jo["count"]))
        # the free side: the gap after the flanking bottle is FreeArea.gap instead of pitch - 2r
        front = row_positions(y_t, w_c / 2 + rb, bo["pitch"], bo["y_limit"],
                              {free_side: fa["gap"] + 2 * rb - bo["pitch"]})
        back = row_positions(y_t, ty / 2 + g_s + rb, bo["pitch"], bo["y_limit"])
        items = [("Jar", f"Jar{i}", jo["x"], y, jo["radius"], jo["height"]) for i, y in enumerate(jars_y)]
        k = 0
        for x, ys in ((bo["front_row"]["x"], front), (bo["back_row"]["x"], back)):
            for y in ys:
                items.append(("Bottle", f"Bottle{k}", x, y, rb, bo["height"]))
                k += 1
        rg = S.reset("glass")
        nominal = np.array([[it[2], it[3]] for it in items])
        radii = np.array([it[4] for it in items])
        jit = self._jitter(rng, nominal, radii, rg["pos_xy"], rg["min_gap"],
                           extra=[(np.array([to["x"], y_t]), np.array([tx / 2, ty / 2]))])
        ms = S.reset("glass_mass")["scale"]
        fr = S.reset("glass_friction")["range"]
        glass = []
        for (src, name, x, y, r, h), d in zip(items, jit):
            o = jo if src == "Jar" else bo
            yaw, q = rng.yaw_quat(180.0)
            pts = jar_parts(o) if src == "Jar" else bottle_parts(o)
            col = AMBER if src == "Jar" else GREEN_GLASS
            b = ep.add(Body(name, "rigid", pts, (x + d[0], y + d[1], z_s + h / 2), q,
                            mass=rng.scale(o["mass"], ms), friction=rng.friction(o["friction"], fr),
                            color=col, tags=["glass", "tracked"],
                            meta={"part_colors": {"label": LABEL, "lid": CAP_BLACK,
                                                  "cap": CAP_BLACK}}))
            sets.dress(b, GLASS_MAT, {"label": PAPER_MAT, "lid": PLASTIC_MAT, "cap": PLASTIC_MAT})
            glass.append(name)

        # ---- dropper bottles on the carton top --------------------------------------------------
        do = S.obj("Dropper")
        rd = S.reset("dropper")
        dh = do["body"]["height"] + do["cap"]["height"]
        if n_drop == 1:
            dxy = [np.array([to["x"], y_t]) + rng.xy(rd["pos_xy"])]
        else:
            cx = to["x"] + rng.sym(rd["hard_pair_x"])
            dxy = [np.array([cx + s * do["spacing_x"] / 2, y_t + rng.sym(rd["pos_xy"])]) for s in (-1, 1)]
        droppers = []
        for i, p in enumerate(dxy):
            name = f"Dropper{i}"
            b = ep.add(Body(name, "rigid", dropper_parts(do), (p[0], p[1], z_s + tz + dh / 2),
                            rng.yaw_quat(180.0)[1], mass=do["mass"], friction=do["friction"], color=AMBER_DARK,
                            tags=["dropper", "tracked"],
                            meta={"part_colors": {"label": LABEL, "cap": CAP_BLACK}}))
            sets.dress(b, GLASS_MAT, {"label": PAPER_MAT, "cap": PLASTIC_MAT})
            droppers.append(name)

        # ---- tote --------------------------------------------------------------------------------
        tt = S.obj("Tote")
        inner, wall = tt["inner"], tt["wall"]
        tpos = np.asarray(tt["pos"], float) + rng.xy(S.reset("tote")["pos_xy"])
        floor_under = tt["rim_z"] - inner[2] - wall
        tote = ep.add(Body("Tote", "static", open_box("", inner, wall), (tpos[0], tpos[1], floor_under),
                           color=TOTE_BLUE))
        sets.dress(tote, {"base": "plastic", "color": list(TOTE_BLUE)})

        # ---- contact sensors ----------------------------------------------------------------------
        robot_all = [*ep.robot_links["hand"], *ep.robot_links["fingers"], *[f"{p}/*" for p in robot.prefixes]]
        ep.add_sensor("Target_contact", "Target", robot_all)
        for n in droppers:
            others = [m for m in droppers if m != n]
            ep.add_sensor(f"{n}_contact", n, [*robot_all, "Shelf", "Target", "Tote", *others, *glass])
        for n in glass:
            ep.add_sensor(f"{n}_contact", n, robot_all)

        # ---- free board area (front row, free side) ------------------------------------------------
        flank = fl_l if free_side > 0 else fl_r
        y_in = flank + free_side * (rb + (fa["gap"] - fa["width"]) / 2)
        ys = sorted([y_in, y_in + free_side * fa["width"]])
        ep.params.update({
            "y_t": float(y_t), "H": H, "w_c": w_c, "g_s": g_s, "n_droppers": n_drop,
            "board_top_z": z_s, "ceiling_z": z_c, "front_x": x0, "shelf_depth": depth, "shelf_half_width": hw,
            "glass": glass, "jars": [n for n in glass if n.startswith("Jar")], "droppers": droppers,
            "target_size": list(to["size"]), "dropper_height": dh,
            "glass_heights": {n: (jo["height"] if n.startswith("Jar") else bo["height"]) for n in glass},
            "free_side": free_side, "free_area": [list(fa["x"]), [float(ys[0]), float(ys[1])]],
            "tote_center": [float(tpos[0]), float(tpos[1])], "tote_inner": list(inner),
            "tote_floor_z": floor_under + wall, "tote_rim_z": tt["rim_z"],
        })

        self._dress_set(ep, z_s, z_c, depth, hw, bt, wt)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _jitter(rng, nominal, radii, a, min_gap, extra=(), tries: int = 200) -> np.ndarray:
        """Per-item xy offsets U(-a, a), resampled (all together) until every pair of round items
        keeps ``min_gap`` and no item comes within ``min_gap`` of a box in ``extra`` [(centre, half)]."""
        n = len(nominal)
        for _ in range(tries):
            d = np.array([rng.xy(a) for _ in range(n)])
            p = nominal + d
            dist = np.linalg.norm(p[:, None] - p[None], axis=2) - (radii[:, None] + radii[None])
            np.fill_diagonal(dist, np.inf)
            if dist.min() < min_gap:
                continue
            ok = True
            for c, h in extra:
                q = np.clip(p, c - h, c + h)
                if (np.linalg.norm(p - q, axis=1) - radii).min() < min_gap:
                    ok = False
                    break
            if ok:
                return d
        raise RuntimeError("no glass jitter keeps the items apart")

    def _dress_set(self, ep, z_s, z_c, depth, hw, bt, wt) -> None:
        """Pharmacy stockroom (scenes/sets.py): the shelving unit's uprights and stocked boards above
        and below the working section, neighbouring units, the opposite row behind the robot, the
        tote's picking trolley, the robot's mobile base, room and lights. Built last from its own
        random stream; nothing enters the robot's workspace or the shelf opening."""
        rng = sets.set_rng(ep)
        B = sets._Builder("SetShelvingUnit")
        col = STEEL
        post_y = hw + wt + 0.0175
        for yy in (-post_y, post_y):
            for xx in (0.0175, depth + wt - 0.0175):
                B.box("post", (0.035, 0.035, 2.0), (xx, yy, 1.0), col, "painted_steel")
        boards = [0.14, 0.52]
        above = [z_c + bt + 0.40, 1.98]
        for z in boards + above:
            B.box("board", (depth + wt, 2 * hw + 2 * wt, bt), ((depth + wt) / 2, 0.0, z - bt / 2), col, "painted_steel")
        # front lip under the working board (shelf edge with a price-label rail)
        B.box("rail", (0.012, 2 * hw, 0.035), (-0.006, 0.0, z_s - bt - 0.0175), (0.92, 0.92, 0.90), "plastic")
        for z0, z1 in ((0.14, 0.52), (0.52, z_s - bt), (z_c + bt, above[0] - bt), (above[0], above[1] - bt)):
            self._stock(B, rng, z0, z1, depth, hw)
        B.add_to(ep)
        # side panels of the unit below and above the working section
        P = sets._Builder("SetShelvingSides")
        for yy in (-(hw + wt / 2), hw + wt / 2):
            P.box("panel", (depth, wt, z_s - bt - 0.04), (depth / 2, yy, 0.04 + (z_s - bt - 0.04) / 2), col, "painted_steel")
            P.box("panel", (depth, wt, 1.98 - (z_c + bt)), (depth / 2, yy, (z_c + bt + 1.98) / 2), col, "painted_steel")
        P.box("back", (wt, 2 * hw, z_s - bt - 0.04), (depth + wt / 2, 0.0, 0.04 + (z_s - bt - 0.04) / 2), col, "painted_steel")
        P.box("back", (wt, 2 * hw, 1.98 - (z_c + bt)), (depth + wt / 2, 0.0, (z_c + bt + 1.98) / 2), col, "painted_steel")
        P.add_to(ep)
        # neighbouring units in the same run and the opposite row across the aisle
        u_out = hw + wt + 0.04
        sets.shelving(ep, front="-x", face=0.0, u=(u_out, u_out + 0.95), floor_z=0.0, height=2.0, depth=depth + wt,
                      levels=5, rng=rng, name="ShelvingL")
        sets.shelving(ep, front="-x", face=0.0, u=(-u_out - 0.95, -u_out), floor_z=0.0, height=2.0, depth=depth + wt,
                      levels=5, rng=rng, name="ShelvingR")
        sets.shelving(ep, front="+x", face=-1.55, u=(-0.2, 1.8), floor_z=0.0, height=2.0, depth=0.40,
                      levels=5, rng=rng, name="ShelvingOpp")
        # picking trolley under the tote, the robot's mobile base
        T = ep.body("Tote")
        inner = ep.params["tote_inner"]
        w = 0.006
        sets.cart(ep, deck_xy=tuple(T.pos[:2]), deck_size=(inner[0] + 2 * w + 0.04, inner[1] + 2 * w + 0.04),
                  deck_top=T.pos[2], floor_z=0.0, shelf_z=0.25, handle="-y", color=(0.20, 0.24, 0.30),
                  name="PickTrolley")
        sets.box_prop(ep, (T.pos[0], T.pos[1], 0.26), (0.20, 0.15, 0.14), name="TrolleyCarton")
        b = ep.robot_bases[0]
        sets.pedestal(ep, base_xyz=b[:3], floor_z=0.0, style="mobile")
        sets.room(ep, floor_z=0.0, x=(-2.2, 0.55), y=(-2.4, 2.6), height=2.8, walls=("+x", "+y", "-y", "-x"),
                  material="plaster_wall", skirting=(0.35, 0.36, 0.38), floor_material="vinyl_floor",
                  doors=({"wall": "-y", "u": -1.2, "w": 0.9, "h": 2.05},), name="Stockroom")
        lights = [{"type": "rect", "pos": [-0.75, float(yy), 2.78], "size": [0.20, 1.20], "intensity": 9000.0,
                   "color": [1.0, 0.98, 0.95]} for yy in (-1.4, 0.0, 1.4)]
        # shelf-edge LED strip under the board above (lights the working section from the front)
        lights.append({"type": "rect", "pos": [0.04, 0.0, z_c - 0.004], "size": [0.03, 2 * hw - 0.04],
                       "intensity": 3500.0, "color": [1.0, 0.98, 0.94], "shadow": False})
        ep.set.setdefault("lighting", {"dome": {"intensity": 380.0, "color": [1.0, 0.99, 0.97]}, "lights": lights})
        L = sets._Builder("SetShelfLed")
        L.box("led", (0.025, 2 * hw - 0.04, 0.001), (0.04, 0.0, z_c - 0.0005), (1, 1, 1), "led_white")
        L.add_to(ep, kind="visual")
        # nothing in the shelf opening, the robot's workspace or the cameras' sight lines
        sets.assert_clear(ep, (0.0, -hw, z_s + 0.001), (depth, hw, z_c - 0.0015), ignore=("SetShelfLed",))
        sets.assert_clear(ep, (-1.05, -0.95, 0.72), (-0.015, 0.95, 2.0), ignore=("SetMount",))

    @staticmethod
    def _stock(B, rng, z0, z1, depth, hw):
        """Fixed stock on a board (top at z0) up to the board above (underside z1): rows of cartons
        and bottles, 20 mm behind the front edge."""
        clear = z1 - z0 - 0.03
        y = -hw + 0.02
        while True:
            w = float(rng.uniform(0.09, 0.22))
            if y + w > hw - 0.02:
                break
            if rng.random() < 0.6:
                h = float(min(clear, rng.uniform(0.10, 0.26)))
                d = float(rng.uniform(0.16, depth - 0.04))
                tint = rng.uniform(0.85, 1.05)
                colr = [np.clip(np.array([0.66, 0.50, 0.32]) * tint, 0, 1),
                        np.array([0.92, 0.92, 0.90]), np.array([0.85, 0.88, 0.93])][int(rng.integers(0, 3))]
                B.box("carton", (d, w, h), (0.02 + d / 2, y + w / 2, z0 + h / 2), colr,
                      "cardboard" if colr[0] < 0.8 else "plastic")
            else:
                r = float(rng.choice([0.025, 0.032, 0.035]))
                h = float(min(clear, rng.uniform(0.09, 0.24)))
                col = [(0.42, 0.16, 0.025), (0.03, 0.24, 0.10), (0.90, 0.90, 0.88), (0.15, 0.30, 0.60)][int(rng.integers(0, 4))]
                n = max(1, int(w // (2 * r + 0.006)))
                for k in range(n):
                    for row in range(2):
                        B.cyl("jar", r, h, (0.04 + r + row * (2 * r + 0.01), y + r + k * (2 * r + 0.006), z0 + h / 2),
                              col, "ceramic")
            y += w + float(rng.uniform(0.008, 0.03))
