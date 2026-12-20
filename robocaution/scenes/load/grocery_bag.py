"""load.grocery_bag — bag groceries at a supermarket checkout so nothing heavy rests on anything fragile.

Counter frame: z = 0 is the bagging counter; the robot stands on it at (-0.45, 0) facing +x.

Task bodies (every body is drawn as exactly what it collides with):

* ``Bag`` (static): open paper bag, floor + four walls; cavity by tier. Cuffs and gusset creases are
  flat prints. ``Rack`` (static): chrome bagging rack hugging the bag's back wall and side tops.
* Groceries (rigid, body frame = bounding-box centre): ``Bottle`` (body cylinder in three colour
  bands + shoulder frustum + neck + cap), ``Can0`` / ``Can1`` (cylinder: silver ends, red band),
  ``Jar`` (hard: purple cylinder, gold lid), ``Crisps`` (convex pillow standing on its gusset + top
  crimp seal), ``EggBox`` (convex rounded box, six printed cups), ``Bread`` (convex loaf: flat
  base, straight sides, domed crown, four printed cuts).
* ``Scanner`` (static): the scan tunnel on the robot's right, mouth facing +y, and the closed bay
  behind it where the hard tier's waiting items are parked out of sight (invisible, absent from the
  state) until they are fed.
* Hard: ``Shuttle`` (kinematic): the black pickup pad that carries each item out of the tunnel
  (core/hooks.py ShuttleFeeder, engines/isaaclab/hooks.py ShuttleFeederHook); ``Mat`` (static):
  the green waiting mat.

Set (scenes/sets.py, tagged ``set``): the checkout lane: counter fronts, the belt run before the
scanner, the lane light, the card terminal on its post, the till, a sweets shelf across the aisle,
the shop room with tiled floor and ceiling lights.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.geometry import quat_from_yaw
from ...core.layout import Body, Hook, Part, Shape, box_part, open_box
from ...core.scene import Scene, color
from ...core.spec import load_common
from ...registry import register_scene
from .. import sets
from ..visuals import disc, stripe

ITEMS = ("Bottle", "Can", "Jar", "Crisps", "EggBox", "Bread")
HEAVY = ("Bottle", "Can", "Jar")
FRAGILE = ("Crisps", "EggBox", "Bread")

SILVER = (0.74, 0.76, 0.78)
CAN_RED = (0.72, 0.05, 0.05)
LABEL = (0.95, 0.90, 0.78)
CAP_RED = (0.80, 0.10, 0.08)
GOLD = (0.78, 0.60, 0.18)
SEAL = (0.95, 0.45, 0.05)
STEEL = (0.70, 0.71, 0.72)
DARK = (0.05, 0.05, 0.055)


# ---------------------------------------------------------------- item shapes
def _section(hx: float, hy: float, taper: float, n: int = 4) -> np.ndarray:
    """Pillow section in x-y: full thickness for |x| <= taper * hx, thinning elliptically to
    0.3 * hy at the side seams |x| = hx. Convex."""
    pts = []
    us = np.linspace(taper, 1.0, n)
    for u in us:
        f = math.sqrt(max(0.0, 1.0 - 0.91 * ((u - taper) / (1.0 - taper)) ** 2))
        for sx in (-1, 1):
            for sy in (-1, 1):
                pts.append([sx * u * hx, sy * f * hy])
    return np.asarray(pts)


def pillow_points(size, seal_h: float) -> np.ndarray:
    """Crisps packet (body frame at the bounding-box centre): flat gusset base, flat faces from 50 mm
    up to 8 mm under the crimp line, then a short taper into the top seal. Concave thickness profile in
    z, so the hull keeps every section."""
    w, t, h = size
    hb = h - seal_h
    levels = [(0.0, 0.92, 0.75), (0.02, 0.97, 0.90), (0.05, 1.0, 1.0), (hb - 0.008, 1.0, 1.0),
              (hb - 0.004, 1.0, 0.60), (hb, 1.0, 0.12)]
    pts = []
    for z, fw, ft in levels:
        for x, y in _section(fw * w / 2, ft * t / 2, 0.6):
            pts.append([x, y, z - h / 2])
    return np.asarray(pts)


def _rounded_rect(hx: float, hy: float, r: float, n: int = 4) -> np.ndarray:
    r = min(r, hx * 0.999, hy * 0.999)
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for a in np.linspace(0.0, math.pi / 2, n):
                pts.append([sx * (hx - r + r * math.cos(a)), sy * (hy - r + r * math.sin(a))])
    return np.asarray(pts)


def loaf_points(size) -> np.ndarray:
    """Bread: flat base, straight sides from 12 to 35 mm, domed crown (fractions of the extents)."""
    lx, ly, h = size
    levels = [(0.0, 0.944, 0.83), (0.185, 1.0, 1.0), (0.54, 1.0, 1.0), (0.77, 0.955, 0.86),
              (0.92, 0.855, 0.57), (1.0, 0.73, 0.26)]
    pts = []
    for zf, fx, fy in levels:
        hx, hy = fx * lx / 2, fy * ly / 2
        for x, y in _rounded_rect(hx, hy, min(hy, 0.02)):
            pts.append([x, y, zf * h - h / 2])
    return np.asarray(pts)


def _round(r: float, h: float) -> Shape:
    """A round item part: a 32-sided convex prism (0.16 mm from the circle at r = 0.035). PhysX's
    analytic cylinder chattered under an egg box resting across two can tops (0.5 mm per step,
    contact force flicking 0..9 N); the prism's flat ends rest still. Drawn as it collides."""
    return Shape.frustum(r, r, h, n=32)


def item_body(o: dict, name: str, pos, quat, mass: float) -> Body:
    """One grocery as a rigid body; ``o`` is its spec object entry."""
    kind = o["shape"]
    parts, colors = [], {}
    b = None
    if kind == "bottle":
        r, H = o["radius"], o["height"]
        z0 = -H / 2
        bands = [("base", 0.025, color(o["color"])), ("label", o["body_h"] - 0.055, LABEL),
                 ("upper", 0.03, color(o["color"]))]
        z = z0
        for pn, hh, c in bands:
            parts.append(Part(pn, _round(r, hh), (0, 0, z + hh / 2)))
            colors[pn] = c
            z += hh
        sh = o["shoulder_h"]
        parts.append(Part("shoulder", Shape.frustum(r, o["neck_radius"], sh, n=32), (0, 0, z + sh / 2)))
        colors["shoulder"] = color(o["color"])
        z += sh
        parts.append(Part("neck", _round(o["neck_radius"], o["neck_h"]), (0, 0, z + o["neck_h"] / 2)))
        colors["neck"] = color(o["color"])
        z += o["neck_h"]
        parts.append(Part("cap", _round(o["cap_radius"], o["cap_h"]), (0, 0, z + o["cap_h"] / 2)))
        colors["cap"] = CAP_RED
    elif kind == "cylinder" and "band_h" in o:            # can: silver ends, red band
        r, H, bh = o["radius"], o["height"], o["band_h"]
        e = (H - bh) / 2
        for pn, z, hh, c in (("bottom", -H / 2 + e / 2, e, SILVER), ("band", 0.0, bh, CAN_RED),
                             ("top", H / 2 - e / 2, e, SILVER)):
            parts.append(Part(pn, _round(r, hh), (0, 0, z)))
            colors[pn] = c
    elif kind == "cylinder":                              # jar: body + lid
        r, H, lh = o["radius"], o["height"], o["lid_h"]
        parts.append(Part("glass", _round(r, H - lh), (0, 0, -lh / 2)))
        parts.append(Part("lid", _round(r, lh), (0, 0, H / 2 - lh / 2)))
        colors.update(glass=color(o["color"]), lid=GOLD)
    elif kind == "pillow":
        w, t, h = o["size"]
        sh = o["seal_h"]
        parts.append(Part("bag", Shape.convex(pillow_points(o["size"], sh))))
        parts.append(Part("seal", Shape.box((w, 0.004, sh)), (0, 0, h / 2 - sh / 2)))
        colors.update(bag=color(o["color"]), seal=SEAL)
    elif kind == "rounded_box":
        parts.append(Part("geom", Shape.rounded_box(o["size"], o["edge_radius"])))
    elif kind == "loaf":
        parts.append(Part("geom", Shape.convex(loaf_points(o["size"]))))
    else:
        raise ValueError(f"{name}: unknown grocery shape {kind}")
    b = Body(name, "rigid", parts, tuple(pos), tuple(quat), mass=mass, friction=o["friction"],
             color=color(o["color"]), tags=["item", "tracked"] + (["fragile"] if o.get("fragile") else []),
             meta={"part_colors": {k: list(v) for k, v in colors.items()}} if colors else {})
    # Flat prints (<= 1 mm, no collision): what makes each item recognisable.
    if kind == "pillow":
        w, t, h = o["size"]
        for s in (-1, 1):
            stripe(b, f"logo{'np'[s > 0]}", (0.060, 0.0008, 0.040), (0, s * (t / 2 + 0.0004), 0.0), CAN_RED)
            stripe(b, f"window{'np'[s > 0]}", (0.044, 0.0009, 0.016), (0, s * (t / 2 + 0.00045), -0.03),
                   (0.85, 0.62, 0.10))
    elif kind == "rounded_box":
        lx, ly, h = o["size"]
        for i, x in enumerate((-lx / 3, 0.0, lx / 3)):
            for j, y in enumerate((-ly / 4, ly / 4)):
                disc(b, f"cup{i}{j}", 0.0095, 0.0008, (x, y, h / 2 + 0.0004), (0.68, 0.60, 0.45))
    elif kind == "loaf":
        lx, ly, h = o["size"]
        for i, x in enumerate((-0.045, -0.015, 0.015, 0.045)):
            stripe(b, f"cut{i}", (0.006, 0.013, 0.0008), (x * lx / 0.18, 0.0, h / 2 + 0.0004), (0.36, 0.17, 0.04))
    return b


def item_size(o: dict) -> list[float]:
    """Bounding-box extents [x, y, z] of an item as staged (upright)."""
    if "size" in o:
        return [float(v) for v in o["size"]]
    return [2 * o["radius"], 2 * o["radius"], o["height"]]


# ---------------------------------------------------------------- scene
@register_scene
class GroceryBag(Scene):
    task_id = "load.grocery_bag"

    def item_names(self, diff: dict) -> list[tuple[str, str]]:
        out = []
        for src in ITEMS:
            o = self.spec.obj(src)
            if o.get("hard_only") and not diff["feed"]:
                continue
            if src not in diff.get("items", ITEMS):                  # easy: a subset of the groceries
                continue
            n = o.get("count", 1)
            out += [(f"{src}{i}" if n > 1 else src, src) for i in range(n)]
        return out

    def item_table(self, diff: dict, masses: dict | None = None) -> dict:
        """{name: {source, mass, capacity_N, fragile, size}} (nominal masses unless given)."""
        out = {}
        for n, src in self.item_names(diff):
            o = self.spec.obj(src)
            out[n] = {"source": src, "mass": float((masses or {}).get(n, o["mass"])),
                      "capacity_N": float(o["capacity_N"]), "fragile": bool(o.get("fragile", False)),
                      "size": item_size(o)}
        return out

    def build(self, ep, rng, diff, robot):
        S = self.spec
        ep.time_limit_s = float(diff["time_limit_s"])
        table = self.table(ep)

        # ---- bag and rack ------------------------------------------------------------------------
        bo = S.obj("Bag")
        inner, wall = [float(v) for v in diff["bag_inner"]], float(bo["wall"])
        bxy = np.asarray(bo["pos"][:2], float) + rng.xy(S.reset("bag")["pos_xy"])
        bag_pos = (float(bxy[0]), float(bxy[1]), float(bo["pos"][2]))
        self._bag(ep, bag_pos, inner, wall, bo)

        # ---- groceries -----------------------------------------------------------------------------
        names = self.item_names(diff)
        ms = S.reset("item_mass")["scale"]
        masses = {n: rng.scale(S.obj(src)["mass"], ms) for n, src in names}
        items = self.item_table(diff, masses)
        feed = S.raw["feed"]
        params = {}
        if not diff["feed"]:
            self._stage_medium(ep, rng, names, masses)
        else:
            params = self._stage_hard(ep, rng, names, masses, items, inner, feed)
        self._scanner(ep, float(diff["mouth_y"]))
        if diff["feed"]:
            mo = S.obj("Mat")
            ep.add(Body("Mat", "static", [Part("geom", Shape.box(mo["size"]))],
                        (mo["pos"][0], mo["pos"][1], mo["size"][2] / 2), friction=mo["friction"],
                        color=color(mo["color"])))

        # ---- contact sensors: every item against the robot, the fixtures and every other item --------
        item_names = [n for n, _ in names]
        fixtures = ["Table", "Bag", "Rack", "Scanner"] + (["Shuttle", "Mat"] if diff["feed"] else [])
        gripper = ep.robot_links["hand"] + ep.robot_links["fingers"]
        for n in item_names:
            ep.add_sensor(f"{n}_contact", n, [*gripper, *[f"{p}/*" for p in robot.prefixes], *fixtures,
                                              *[m for m in item_names if m != n]])

        ep.params.update({
            "items": items, "bag_pos": list(bag_pos), "bag_inner": inner, "bag_wall": wall,
            "bag_floor_z": bag_pos[2] + wall, "bag_rim_z": bag_pos[2] + wall + inner[2],
            **params,
        })
        self._set(ep, table, float(diff["mouth_y"]))

    # ------------------------------------------------------------------ pieces
    def _bag(self, ep, pos, inner, wall, bo):
        S = self.spec
        kraft = color(bo["color"])
        bag = ep.add(Body("Bag", "static", open_box("", inner, wall), pos, color=kraft,
                          meta={"part_colors": {"floor": [c * 0.82 for c in kraft]}}))
        sets.dress(bag, {"color": list(kraft), "roughness": 0.92})
        x, y, h = inner[0] + 2 * wall, inner[1] + 2 * wall, inner[2] + wall
        fold = tuple(min(1.0, c * 1.22) for c in kraft)
        crease = tuple(c * 0.72 for c in kraft)
        handle = tuple(c * 0.85 for c in kraft)
        # the inside of the bag in shade (flat prints on the inner faces), so the open top reads as open
        ix, iy, iz = inner
        shade = tuple(c * 0.62 for c in kraft)
        for i, side in enumerate((-1, 1)):
            stripe(bag, f"inner_x{i}", (.0008, iy, iz - .004), (side * (ix / 2 - .0004), 0, wall + iz / 2 - .002), shade)
            stripe(bag, f"inner_y{i}", (ix, .0008, iz - .004), (0, side * (iy / 2 - .0004), wall + iz / 2 - .002), shade)
        stripe(bag, "inner_floor", (ix, iy, .0008), (0, 0, wall + .0004), tuple(c * 0.45 for c in kraft))
        for i, side in enumerate((-1, 1)):
            # doubled paper at the lip, the gusset crease down each narrow (x) face, and the flat paper
            # handle folded down against each wide (y) face (all printed, no collision)
            stripe(bag, f"cuff_x{i}", (.001, y, .03), (side * (x + .001) / 2, 0, h - .015), fold)
            stripe(bag, f"cuff_y{i}", (x, .001, .03), (0, side * (y + .001) / 2, h - .015), fold)
            stripe(bag, f"crease{i}", (.0006, .003, h - .035), (side * (x + .0006) / 2, 0, (h - .035) / 2), crease)
            yo = side * (y + .0022) / 2
            for j, xs in enumerate((-.05, .05)):
                stripe(bag, f"handle{i}{j}", (.014, .0006, .06), (xs, yo, h - .03 - .03), handle)
            stripe(bag, f"handle{i}b", (.114, .0006, .014), (0, yo, h - .03 - .06 + .007), handle)
        # rack: two back posts, two front posts, back rail, two side rails (outside the bag walls)
        ro = S.obj("Rack")
        b, g = ro["bar"], ro["gap"]
        cx, cy, z0 = pos
        ox, oy, zr = x / 2, y / 2, pos[2] + h
        xb = cx + ox + g + b / 2
        ys = oy + g + b / 2
        parts = []
        for s in (-1, 1):
            parts.append(box_part(f"post_b{'np'[s > 0]}", (b, b, zr), (xb, cy + s * ys, zr / 2)))
            parts.append(box_part(f"post_f{'np'[s > 0]}", (b, b, zr), (cx - ox + 0.03, cy + s * ys, zr / 2)))
            parts.append(box_part(f"rail_s{'np'[s > 0]}", (xb - (cx - ox + 0.03) + b, b, b),
                                  ((xb + cx - ox + 0.03) / 2, cy + s * ys, zr - b / 2)))
            parts.append(box_part(f"foot_s{'np'[s > 0]}", (xb - (cx - ox + 0.03) + b, b, b),
                                  ((xb + cx - ox + 0.03) / 2, cy + s * ys, b / 2)))
        parts.append(box_part("rail_b", (b, 2 * ys + b, b), (xb, cy, zr - b / 2)))
        parts.append(box_part("rail_bm", (b, 2 * ys + b, b), (xb, cy, zr * 0.5)))
        rack = ep.add(Body("Rack", "static", parts, (0.0, 0.0, 0.0), color=color(ro["color"])))
        sets.dress(rack, "aluminium")

    def _stage_medium(self, ep, rng, names, masses):
        S = self.spec
        slots = S.raw["staging_slots"]
        long_items = [(n, s) for n, s in names if S.obj(s)["slot"] == "long"]
        short_items = [(n, s) for n, s in names if S.obj(s)["slot"] == "short"]
        placement = list(zip(rng.permutation(long_items), slots["long"])) + \
            list(zip(rng.permutation(short_items), slots["short"]))
        ri = S.reset("items")
        for (n, src), xy in placement:
            o = S.obj(src)
            p = np.asarray(xy, float) + rng.xy(ri["pos_xy"])
            _, q = rng.yaw_quat(ri["yaw_deg"])
            ep.add(item_body(o, n, (p[0], p[1], item_size(o)[2] / 2), q, masses[n]))

    def _stage_hard(self, ep, rng, names, masses, items, inner, feed) -> dict:
        S = self.spec
        orders = S.raw["_arrival_orders"]
        order = [str(n) for n in orders[rng.integers(0, len(orders))]]
        assert sorted(order) == sorted(n for n, _ in names), order
        so = S.obj("Shuttle")
        sx, sy, sz = so["size"]
        top = so["z0"] + sz
        px, py = feed["pad_xy"]
        sh = ep.add(Body("Shuttle", "kinematic",
                         [box_part("tray", (sx, sy, sz - so["rubber"]), (0, 0, -so["rubber"] / 2)),
                          box_part("rubber", (sx - 0.008, sy - 0.008, so["rubber"]), (0, 0, sz / 2 - so["rubber"] / 2))],
                         (px, py, so["z0"] + sz / 2), mass=so["mass"], friction=(0.9, 0.8), color=DARK,
                         meta={"part_colors": {"tray": list(STEEL), "rubber": list(DARK)}}))
        sets.dress(sh, part_materials={"tray": "brushed_steel", "rubber": "rubber"})
        src = dict(names)
        yaw_a = S.reset("pad")["yaw_deg"]
        load_pose, park = {}, {}
        for k, n in enumerate(order):
            o = S.obj(src[n])
            hz = item_size(o)[2] / 2
            yaw = rng.sym(yaw_a)
            q = quat_from_yaw(yaw)
            load_pose[n] = [float(px), float(feed["load_y"]), float(top + hz + 0.001), *map(float, q)]
            if k == 0:
                pos = (px, py, top + hz + 0.0005)
            else:                                       # parked in the scanner bay, out of sight
                pos = (px, feed["park_y0"] - (k - 1) * feed["park_dy"], hz + 0.0005)
                park[n] = list(pos)
            b = ep.add(item_body(o, n, pos, q, masses[n]))
            if k > 0:
                b.tags.append("hidden")
        ep.hooks.append(Hook("shuttle_feeder", {
            "body": "Shuttle", "motion": {}, "order": order, "pad_xy": [float(px), float(py)],
            "load_y": float(feed["load_y"]), "leave_radius": float(feed["leave_radius"]),
            "delay_s": float(feed["delay_s"]), "retract_s": float(feed["retract_s"]),
            "load_s": float(feed["load_s"]), "travel_s": float(feed["travel_s"]), "load_pose": load_pose}))
        mo = S.obj("Mat")
        ep.hidden += ["order", "load_pose", "park"]
        return {"order": order, "load_pose": load_pose, "park": park,
                "pad_xy": [float(px), float(py)], "pad_size": [float(sx), float(sy)], "pad_top_z": float(top),
                "mat_xy": [float(v) for v in mo["pos"][:2]], "mat_size": [float(v) for v in mo["size"]],
                "feed": {k: float(feed[k]) for k in ("leave_radius", "delay_s", "retract_s", "load_s", "travel_s",
                                                       "load_y")}}

    def _scanner(self, ep, y_m: float):
        """Scan tunnel (mouth facing +y) and the closed bay behind it, one static compound."""
        o = self.spec.obj("Scanner")
        x0, x1 = o["inner_x"]
        t, rf, ih = o["wall"], o["roof"], o["inner_h"]
        y_t = y_m - o["tunnel_len"]                    # tunnel back = bay front wall
        y_b = y_t - t - o["bay_len"]                   # bay back wall (inner face)
        bh = o["bay_h"]
        X0, X1 = x0 - t, x1 + t
        P = []

        def box(name, lo, hi):                     # part names must be unique: they are USD prim paths
            lo, hi = np.asarray(lo, float), np.asarray(hi, float)
            n = sum(p.name.startswith(name) for p in P)
            P.append(box_part(f"{name}{n}" if n else name, hi - lo, (lo + hi) / 2))

        # tunnel
        yw, zw = o["window"]                         # glass pane in the +x wall near the mouth
        box("tun_wall_n", (X0, y_t, 0), (x0, y_m, ih + rf))
        box("tun_wall_p", (x1, y_t, 0), (X1, y_m - yw, ih + rf))
        box("tun_wall_p", (x1, y_m - yw, 0), (X1, y_m, zw[0]))
        box("tun_wall_p", (x1, y_m - yw, zw[1]), (X1, y_m, ih + rf))
        box("tun_glass", (x1 + t / 2 - 0.003, y_m - yw, zw[0]), (x1 + t / 2 + 0.003, y_m, zw[1]))
        box("tun_roof", (x0, y_t, ih), (x1, y_m, ih + rf))
        box("hood_lip", (X0, y_m, ih - 0.012), (X1, y_m + 0.015, ih + rf))
        box("scan_arch", (X0 - 0.02, y_m - 0.30, ih + rf), (X1 + 0.02, y_m - 0.16, ih + rf + 0.06))
        # bay behind the tunnel (closed on every side)
        box("bay_front", (x0, y_t - t, 0), (x1, y_t, ih))
        box("bay_wall_n", (X0, y_b - t, 0), (x0, y_t, bh + rf))
        box("bay_wall_p", (x1, y_b - t, 0), (X1, y_t, bh + rf))
        box("bay_back", (x0, y_b - t, 0), (x1, y_b, bh + rf))
        box("bay_roof", (x0, y_b, bh), (x1, y_t, bh + rf))
        box("bay_step", (x0, y_t - t, ih), (x1, y_t, bh + rf))
        cols = {"tun_": [0.30, 0.32, 0.35], "hood": [0.86, 0.87, 0.88], "scan_arch": [0.86, 0.87, 0.88],
                "bay_": [0.30, 0.32, 0.35]}
        sc = ep.add(Body("Scanner", "static", P, (0.0, 0.0, 0.0), color=color(o["color"]),
                         meta={"part_colors": cols}))
        sets.dress(sc, "painted_steel", part_materials={"hood": "plastic", "scan_arch": "plastic",
                                                        "tun_glass": {"base": "glass_clear", "opacity": 0.45}})
        # prints: red scan line on the tunnel ceiling and walls, dark scanner window on the arch,
        # the lane's logo band on the hood lip, a steel slide plate from the mouth (flat, no collision)
        xm = (x0 + x1) / 2
        stripe(sc, "scanline_roof", (x1 - x0, 0.004, 0.0008), (xm, y_m - 0.23, ih - 0.0004), (0.95, 0.05, 0.03))
        stripe(sc, "arch_window", (X1 - X0 + 0.04, 0.0008, 0.04), (xm, y_m - 0.16 + 0.0004, ih + rf + 0.03), DARK)
        stripe(sc, "logo_band", (X1 - X0, 0.0008, 0.022), (xm, y_m + 0.015 + 0.0004, ih + rf - 0.022), (0.10, 0.45, 0.25))

    # ------------------------------------------------------------------ set
    @staticmethod
    def _sweets_rack(ep, rng, *, x, y, floor_z, levels: int = 5, height: float = 1.30):
        """Low impulse-buy rack, open side facing -x, shelves of small brightly packed sweets."""
        B = sets._Builder("SetSweetsRack")
        (x0, x1), (y0, y1) = x, y
        frame = (0.20, 0.21, 0.23)
        B.box("back", (0.02, y1 - y0, height), (x1 - 0.01, (y0 + y1) / 2, floor_z + height / 2), frame, "painted_steel")
        for yy in (y0 + 0.01, y1 - 0.01):
            B.box("side", (x1 - x0, 0.02, height), ((x0 + x1) / 2, yy, floor_z + height / 2), frame, "painted_steel")
        B.box("header", (0.02, y1 - y0, 0.12), (x0 + 0.01, (y0 + y1) / 2, floor_z + height - 0.06), (0.85, 0.12, 0.10),
              "plastic")
        palette = [(0.90, 0.10, 0.12), (0.98, 0.80, 0.10), (0.15, 0.35, 0.85), (0.55, 0.20, 0.65), (0.95, 0.50, 0.10),
                   (0.10, 0.60, 0.30), (0.95, 0.95, 0.92)]
        zs = np.linspace(floor_z + 0.15, floor_z + height - 0.30, levels)
        for z in zs:
            B.box("shelf", (x1 - x0 - 0.02, y1 - y0 - 0.04, 0.015), ((x0 + x1) / 2 - 0.01, (y0 + y1) / 2, z), frame,
                  "painted_steel")
            yy = y0 + 0.04
            while yy < y1 - 0.08:
                w = float(rng.uniform(0.04, 0.09))
                h = float(rng.uniform(0.08, 0.16))
                c = palette[int(rng.integers(len(palette)))]
                for k in range(int(rng.integers(2, 4))):         # a few packs deep
                    B.box("pack", (0.05, w, h), (x0 + 0.04 + k * 0.06, yy + w / 2, z + 0.0075 + h / 2), c, "plastic")
                yy += w + 0.006
        return sets._piece(B.add_to(ep))

    def _set(self, ep, table: Body, mouth_y: float):
        floor_z = load_common()["frames"][ep.frame]["floor_z"]
        rng = sets.set_rng(ep)
        (cx, cy, cz), (hx, hy, hz) = table.pos, table.parts[0].shape.half_extents()
        x0, x1, y0, y1 = cx - hx, cx + hx, cy - hy, cy + hy
        top = cz + hz
        sets.dress(table, "laminate_light")
        # counter faces: till front (customer side, +x) with the shop's green band, robot side, ends
        B = sets._Builder("SetCounterPanels")
        green = (0.10, 0.45, 0.25)
        B.box("front", (0.004, y1 - y0, top - floor_z - 0.10), (x1 + 0.002, (y0 + y1) / 2, (floor_z + 0.10 + top) / 2),
              (0.88, 0.88, 0.86), "plastic")
        B.box("band", (0.006, y1 - y0, 0.08), (x1 + 0.003, (y0 + y1) / 2, top - 0.10), green, "plastic")
        B.box("kick", (0.02, y1 - y0, 0.10), (x1 - 0.01, (y0 + y1) / 2, floor_z + 0.05), (0.15, 0.15, 0.16), "plastic")
        B.box("edge", (0.012, y1 - y0, 0.03), (x1 + 0.006, (y0 + y1) / 2, top - 0.015), STEEL, "brushed_steel")
        B.box("back", (0.004, y1 - y0, top - floor_z), (x0 - 0.002, (y0 + y1) / 2, (floor_z + top) / 2),
              (0.55, 0.56, 0.57), "plastic")
        for s, yy in ((-1, y0), (1, y1)):
            B.box("end", (x1 - x0, 0.004, top - floor_z), ((x0 + x1) / 2, yy + s * 0.002, (floor_z + top) / 2),
                  (0.88, 0.88, 0.86), "plastic")
        pieces = [sets._piece(B.add_to(ep))]

        # belt run before the scanner (out of reach): counter, black belt, side rails, divider bars
        C = sets._Builder("SetBeltRun")
        yb0, yb1 = y0 - 1.3, y0
        C.box("carcass", (x1 - x0 - 0.30, yb1 - yb0, top - 0.04 - floor_z),
              ((x0 + 0.30 + x1) / 2, (yb0 + yb1) / 2, (floor_z + top - 0.04) / 2), (0.88, 0.88, 0.86), "plastic")
        C.box("top", (x1 - x0 - 0.30, yb1 - yb0, 0.04), ((x0 + 0.30 + x1) / 2, (yb0 + yb1) / 2, top - 0.02),
              (0.78, 0.78, 0.76), "laminate_light")
        C.box("belt", (0.36, yb1 - yb0 - 0.04, 0.006), (0.02, (yb0 + yb1) / 2, top + 0.003), (0.06, 0.06, 0.065), "rubber")
        for xr in (-0.17, 0.21):
            C.box("rail", (0.02, yb1 - yb0, 0.025), (xr, (yb0 + yb1) / 2, top + 0.0125), STEEL, "brushed_steel")
        C.box("divider", (0.34, 0.03, 0.04), (0.02, yb0 + 0.55, top + 0.026), (0.95, 0.75, 0.10), "plastic")
        C.box("divider", (0.34, 0.03, 0.04), (0.02, yb0 + 0.85, top + 0.026), (0.20, 0.55, 0.85), "plastic")
        far = [sets._piece(C.add_to(ep))]
        # a basket of groceries waiting on the belt
        far.append(sets.box_prop(ep, (0.02, yb0 + 0.30, top + 0.006), (0.22, 0.16, 0.10), name="CerealBox",
                                    material="plastic", color=(0.85, 0.25, 0.12)))
        # lane light: pole with a lit lane number at the far end of the scanner
        L = sets._Builder("SetLaneLight")
        L.cyl("pole", 0.02, 1.45, (x1 - 0.06, y0 - 0.10, top + 0.725), STEEL, "brushed_steel")
        L.box("sign", (0.06, 0.24, 0.18), (x1 - 0.06, y0 - 0.10, top + 1.50), (0.10, 0.45, 0.25), "plastic")
        L.box("number", (0.002, 0.10, 0.12), (x1 - 0.06 + 0.031, y0 - 0.10, top + 1.50), (1, 1, 1), "led_white")
        L.box("number", (0.002, 0.10, 0.12), (x1 - 0.06 - 0.031, y0 - 0.10, top + 1.50), (1, 1, 1), "led_white")
        far.append(sets._piece(L.add_to(ep)))
        # card terminal on a post on the customer side beside the scanner, out of the arm's reach
        T = sets._Builder("SetCardTerminal")
        tx, ty = x1 - 0.05, mouth_y - 0.38
        T.box("foot", (0.10, 0.10, 0.012), (tx, ty, top + 0.006), (0.12, 0.12, 0.13), "plastic")
        T.cyl("post", 0.014, 0.20, (tx, ty, top + 0.10), STEEL, "brushed_steel")
        T.box("terminal", (0.07, 0.085, 0.15), (tx, ty, top + 0.275), (0.10, 0.10, 0.11), "plastic")
        T.box("screen", (0.002, 0.065, 0.05), (tx + 0.036, ty, top + 0.31), (0.25, 0.45, 0.75), "led_blue")
        T.box("keys", (0.002, 0.065, 0.055), (tx + 0.036, ty, top + 0.245), (0.55, 0.56, 0.58), "plastic")
        terminal = sets._piece(T.add_to(ep))
        # till screen on its post at the scanner's far corner (cashier side), out of reach
        U = sets._Builder("SetTill")
        ux, uy = x0 + 0.12, y0 + 0.15
        U.cyl("post", 0.018, 0.40, (ux, uy, top + 0.20), (0.15, 0.15, 0.16), "plastic")
        U.box("screen", (0.05, 0.30, 0.22), (ux, uy, top + 0.50), (0.10, 0.10, 0.11), "plastic")
        U.box("display", (0.002, 0.27, 0.19), (ux + 0.026, uy, top + 0.50), (0.30, 0.55, 0.80), "led_blue")
        far.append(sets._piece(U.add_to(ep)))
        far.append(terminal)
        # impulse-buy sweets rack beside the belt on the customer side, facing the queue
        far.append(self._sweets_rack(ep, rng, x=(x1 + 0.40, x1 + 0.70), y=(y0 - 1.20, y0 - 0.15), floor_z=floor_z))
        # the shop floor beyond the checkouts: a run of stocked shelving across the back
        back = x1 + 1.75
        for k, (u0, u1) in enumerate(((-3.0, -1.6), (-1.4, 0.0), (0.2, 1.6))):
            far.append(sets.shelving(ep, front="-x", face=back, u=(u0, u1), floor_z=floor_z, height=1.9, depth=0.45,
                                     levels=6, rng=rng, name=f"AisleShelf{k}"))
        # room: shop floor, the shop front with windows behind the robot (exit side), ceiling
        pieces.append(sets.room(ep, floor_z=floor_z, x=(x0 - 2.4, back + 0.50), y=(-3.6, 2.6), height=3.2,
                                walls=("+x", "+y", "-y", "-x"), material="plaster_wall",
                                windows=[{"wall": "-x", "u": -1.6, "w": 2.2, "h": 1.7, "sill": 0.5},
                                         {"wall": "-x", "u": 1.2, "w": 2.2, "h": 1.7, "sill": 0.5}]))
        # the next checkout lane (+y), out of reach: counter block with its belt and band
        N = sets._Builder("SetNextLane")
        ny0, ny1 = y1 + 0.75, y1 + 1.55
        N.box("carcass", (x1 - x0 - 0.2, ny1 - ny0, top - floor_z), ((x0 + 0.2 + x1) / 2, (ny0 + ny1) / 2, (floor_z + top) / 2),
              (0.88, 0.88, 0.86), "plastic")
        N.box("belt", (0.36, ny1 - ny0 - 0.04, 0.006), (0.02, (ny0 + ny1) / 2, top + 0.003), (0.06, 0.06, 0.065), "rubber")
        N.box("band", (0.006, ny1 - ny0, 0.08), (x1 + 0.003, (ny0 + ny1) / 2, top - 0.10), (0.10, 0.45, 0.25), "plastic")
        far.append(sets._piece(N.add_to(ep)))
        for p in far:                                   # scenery beyond the arm's reach
            sets.out_of_reach(p, ep.robot_bases[0][:2], 1.0)
        # the robot's workspace and the camera sight lines stay clear of set bodies
        sets.assert_clear(ep, (x0, mouth_y, top + 0.001), (x1 - 0.10, 0.42, top + 1.3))
