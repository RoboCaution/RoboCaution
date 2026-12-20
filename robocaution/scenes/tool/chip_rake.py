"""tool.chip_rake — rake the swarf off a milling-machine table into the chip bin, leave the fixtures.

Counter frame: z = 0 is the machine-table top; the robot stands at the enclosure's front opening.
Everything of the machine is shifted by one sampled offset ``sy`` along y.

Task bodies (every body is drawn as exactly what it collides with):

* ``MachineTable`` (static compound): the plate cut around the coolant-drain slot, the 8 mm rim, the
  chute gap with its sloped lip and cheeks, the saddle under the plate with the drain sump. The
  T-slots are covered by flush strips, printed as flat details, so the work surface is flat.
* ``SpindleHead`` (static): chip shroud (underside z = 0.11) + head casting.
* ``ProbePost`` (static cylinder) + ``Stylus`` (rigid: shaft + ruby ball) on a d6 spring to the world.
* ``Bin`` (rigid open box) on a prismatic joint along y; ``Rail`` (static) with end stops under it.
* ``Rake`` (rigid: standard tool handle block, shaft, blade) on ``RakeRest`` (static tray).
* ``Scrap*`` (rigid): bars (box), slugs (cylinder), L-angles and U-channels (box compounds lying on
  their cut face), swarf tangles (seeded convex lumps with a flat underside). ``Sleeve*`` (rigid
  cylinders).

Set (scenes/sets.py, tagged ``set``): the mill's enclosure with doors, lintel, chip pans, column,
coolant nozzles, vise, control pendant, the robot's riser, and the machine shop around it.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.geometry import quat_from_axis_angle, quat_from_yaw, quat_mul, quat_rotate
from ...core.layout import Body, Joint, Part, Shape, box_part
from ...core.scene import Scene
from ...core.spec import load_common
from ...registry import register_scene
from .. import sets
from ..visuals import ORANGE, stripe

STEEL = (0.62, 0.64, 0.66)
DARK = (0.035, 0.037, 0.04)
TSLOT = (0.17, 0.175, 0.18)
RUBY = (0.70, 0.02, 0.06)
GREEN_BIN = (0.10, 0.50, 0.20)
SCRAP_KINDS = ("bar", "slug", "angle", "channel", "tangle")


# ============================================================================ 2D footprints
def _hull2(pts: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise) of 2D points, monotone chain."""
    p = np.unique(np.round(np.asarray(pts, float), 9), axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def _yaw_of(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def part_polygons(body: Body) -> list[np.ndarray]:
    """World xy footprint of every part of a flat-lying body (yaw-only rotations), one convex polygon
    per part. Cylinders (axis Z) as circumscribed 20-gons."""
    out = []
    bq = np.asarray(body.quat, float)
    for p in body.parts:
        q = quat_mul(bq, np.asarray(p.quat, float))
        c = np.asarray(body.pos) + quat_rotate(bq, np.asarray(p.pos))
        s = p.shape
        if s.type == "box":
            hx, hy = s.size[0] / 2, s.size[1] / 2
            local = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]])
        elif s.type in ("cylinder", "sphere"):
            r = s.radius / math.cos(math.pi / 20)
            a = np.linspace(0, 2 * math.pi, 20, endpoint=False)
            local = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(20)], axis=1)
        elif s.type == "convex":
            local = np.asarray(s.points, float)
        else:
            raise ValueError(s.type)
        w = c + np.array([quat_rotate(q, v) for v in local])
        out.append(_hull2(w[:, :2]))
    return out


def sat_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Largest separation of two convex polygons along any of their edge normals (> 0: disjoint;
    a lower bound of their distance)."""
    best = -np.inf
    for poly in (a, b):
        e = np.roll(poly, -1, axis=0) - poly
        n = np.stack([e[:, 1], -e[:, 0]], axis=1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        pa, pb = a @ n.T, b @ n.T
        gap = np.maximum(pb.min(0) - pa.max(0), pa.min(0) - pb.max(0))
        best = max(best, float(gap.max()))
    return best


def polys_gap(A: list, B: list) -> float:
    return min(sat_gap(a, b) for a in A for b in B)


def rect_poly(x0, x1, y0, y1) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def circle_poly(c, r, n: int = 24) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    rr = r / math.cos(math.pi / n)
    return np.stack([c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)], axis=1)


# ============================================================================ pieces
def piece_parts(kind: str, g: dict, rng=None) -> tuple[list[Part], float]:
    """Parts of one scrap piece in its own frame (footprint centred on the origin, z centred on
    the origin) and the height of its frame origin above its underside."""
    if kind == "bar":
        sx, sy, sz = g["size"]
        return [Part("geom", Shape.box((sx, sy, sz)))], sz / 2
    if kind == "slug":
        # a 10-sided prism: on its side it rests on a 7 mm facet; a true cylinder standing on its
        # rim against a bin wall rocked at ~0.06 rad/s indefinitely in PhysX
        n, r, h = int(g.get("sides", 10)), g["radius"], g["height"]
        a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
        pts = [[r * math.cos(t), r * math.sin(t), z] for z in (-h / 2, h / 2) for t in a]
        return [Part("geom", Shape.convex(pts))], h / 2
    if kind == "angle":                     # L: leg A along +x, leg B along +y, outer corner at (-L/2, -L/2)
        L, t, h = g["leg"], g["wall"], g["height"]
        return [box_part("legA", (L, t, h), (0.0, -L / 2 + t / 2, 0.0)),
                box_part("legB", (t, L - t, h), (-L / 2 + t / 2, t / 2, 0.0))], h / 2
    if kind == "channel":                   # U opening toward +x: base at -D/2, legs to +D/2
        W, D, t, h = g["width"], g["depth"], g["wall"], g["height"]
        return [box_part("base", (t, W, h), (-D / 2 + t / 2, 0.0, 0.0)),
                box_part("legL", (D - t, t, h), (t / 2, W / 2 - t / 2, 0.0)),
                box_part("legR", (D - t, t, h), (t / 2, -W / 2 + t / 2, 0.0))], h / 2
    if kind == "tangle":
        a, b, c = (s / 2 for s in g["size"])
        n = int(g["points"])
        d = rng.g.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        pts = d * np.array([a, b, c]) * rng.g.uniform(0.72, 1.0, size=(n, 1))
        floor = -0.55 * c
        pts[:, 2] = np.maximum(pts[:, 2], floor)
        ring = np.array([[0.62 * a * math.cos(t), 0.62 * b * math.sin(t), floor]
                         for t in np.linspace(0, 2 * math.pi, 7, endpoint=False) + rng.uniform(0, 1)])
        pts = np.vstack([pts, ring])
        lo, hi = pts.min(0), pts.max(0)
        pts -= (lo + hi) / 2                 # centre the lump's box on the origin
        return [Part("geom", Shape.convex(pts))], (hi[2] - lo[2]) / 2
    raise ValueError(kind)


@register_scene
class ChipRake(Scene):
    task_id = "tool.chip_rake"

    # ------------------------------------------------------------------ build
    def build(self, ep, rng, diff, robot):
        S = self.spec
        ep.time_limit_s = float(diff["time_limit_s"])
        sy = rng.sym(S.reset("station")["y"])
        T = S.obj("MachineTable")
        ch = T["chute"]
        chute_y = ch["y"] + sy
        drain_c = np.asarray(S.obj("Drain")["center"], float) + rng.xy(S.reset("drain")["pos_xy"]) + [0.0, sy]
        probe_c = np.asarray(S.obj("Probe")["center"], float) + rng.xy(S.reset("probe")["pos_xy"]) + [0.0, sy]
        bo = S.obj("Bin")
        side = 0
        if diff["bin_offset"]:
            side = int(rng.choice([-1, 1]))
        bin_y = chute_y + side * diff["bin_offset"]

        self._table(ep, sy, drain_c)
        self._head(ep, sy)
        self._probe(ep, probe_c)
        self._bin(ep, sy, bin_y)
        self._rake(ep, sy)

        layout = self._layout(rng, diff, sy, chute_y, drain_c, probe_c)
        mscale = S.reset("mass")["scale"]
        sc = S.obj("Scrap")
        scrap, sleeves = [], []
        for item in layout["pieces"]:
            kind = item["kind"]
            if kind == "sleeve":
                so = S.obj("Sleeve")
                name = f"Sleeve{len(sleeves)}"
                b = Body(name, "rigid", [Part("geom", Shape.cylinder(so["radius"], so["height"]))],
                         item["pos"], item["quat"], mass=rng.scale(so["mass"], mscale), friction=so["friction"],
                         color=tuple(so["color"]), tags=["sleeve", "tracked"])
                sets.dress(b, {"base": "painted_steel", "color": list(so["color"])})
                ep.add(b)
                sleeves.append(name)
                continue
            name = f"Scrap{len(scrap)}"
            g = sc["shapes"][kind]
            col = tuple(sc["color"]) if kind != "tangle" else (0.56, 0.575, 0.59)
            meta = {"shape": kind}
            parts = item["parts"]
            if sc.get("torsional_patch_radius"):
                meta["torsional_patch_radius"] = sc["torsional_patch_radius"]
                # the patch is applied on the compound-USD path (engines/isaaclab/usd.py); a single centred
                # primitive would take Isaac Lab's primitive spawner, so offset it by a negligible 0.1 um
                parts = [Part(pp.name, pp.shape, (pp.pos[0], pp.pos[1], pp.pos[2] + 1e-7), pp.quat)
                         if len(parts) == 1 and pp.pos == (0.0, 0.0, 0.0) else pp for pp in parts]
            b = Body(name, "rigid", parts, item["pos"], item["quat"], mass=rng.scale(g["mass"], mscale),
                     friction=sc["friction"], color=col, tags=["scrap", "tracked"], meta=meta)
            sets.dress(b, {"base": "aluminium", "color": list(col), "roughness": 0.5 if kind == "tangle" else 0.32})
            ep.add(b)
            scrap.append(name)
            item["name"] = name

        # ---- contact sensors: robot vs scrap (direct_contact), robot vs rake (grip), stylus ----
        for n in scrap:
            ep.add_sensor(f"{n}_contact", n, ["robot/*"])
        ep.add_sensor("Rake_grip", "Rake", ["robot/*"])
        ep.add_sensor("Stylus_contact", "Stylus", ["robot/*", "Rake"])

        x0, x1 = T["x"]
        yt0, yt1 = T["y_task"]
        rim_w = T["rim"]["width"]
        ep.params.update({
            "station_y": sy, "chute": {"y": chute_y, "width": ch["width"], "x": x0},
            "table": {"x": [x0, x1], "y": [yt0 + sy, yt1 + sy], "inner_x": [x0 + rim_w, x1 - rim_w],
                      "inner_y": [yt0 + sy + rim_w, yt1 + sy - rim_w], "rim_height": T["rim"]["height"]},
            "drain": {"center": drain_c.tolist(), "size": list(S.obj("Drain")["size"])},
            "probe": {"center": probe_c.tolist(), "stylus_rest": list(ep.body("Stylus").pos)},
            "spindle_head": {"x": list(S.obj("SpindleHead")["shroud"]["x"]),
                             "underside_z": S.obj("SpindleHead")["shroud"]["z"][0]},
            "bin": {"spawn_y": bin_y, "x": bo["x_center"], "outer": list(bo["outer"]), "wall": bo["wall"],
                    "floor_z": bo["floor_z"], "side": side},
            "scrap": scrap, "sleeves": sleeves,
            "scrap_shapes": {n: ep.body(n).meta["shape"] for n in scrap},
            "hooked_pairs": [[layout["pieces"][i]["name"], layout["pieces"][j]["name"]] for i, j in layout["pairs"]],
            "clusters": layout["clusters"], "path_sleeves": layout["path_sleeves"],
        })
        ep.hidden += ["clusters", "path_sleeves", "hooked_pairs"]

        self._set(ep, sy, drain_c)

    # ------------------------------------------------------------------ machine table
    def _table(self, ep, sy, drain_c):
        S = self.spec
        T = S.obj("MachineTable")
        x0, x1 = T["x"]
        yf0, yf1 = T["y_full"]
        yt0, yt1 = T["y_task"]
        th = T["thickness"]
        rim, ch = T["rim"], T["chute"]
        dx, dy = S.obj("Drain")["size"]
        dcx, dcy = drain_c[0], drain_c[1] - sy                      # body frame (body at y = sy)
        dx0, dx1, dy0, dy1 = dcx - dx / 2, dcx + dx / 2, dcy - dy / 2, dcy + dy / 2
        parts = []

        def box(name, xa, xb, ya, yb, za, zb):
            parts.append(box_part(name, (xb - xa, yb - ya, zb - za), ((xa + xb) / 2, (ya + yb) / 2, (za + zb) / 2)))

        # plate around the drain slot: two full-depth strips + the strips in front of / behind the slot
        box("plate_r", x0, x1, yf0, dy0, -th, 0.0)
        box("plate_l", x0, x1, dy1, yf1, -th, 0.0)
        box("plate_f", x0, dx0, dy0, dy1, -th, 0.0)
        box("plate_b", dx1, x1, dy0, dy1, -th, 0.0)
        # rim: left, right, rear; front except the chute gap
        rw, rh = rim["width"], rim["height"]
        cy0, cy1 = ch["y"] - ch["width"] / 2, ch["y"] + ch["width"] / 2
        box("rim_l", x0, x1, yt1 - rw, yt1, 0.0, rh)
        box("rim_r", x0, x1, yt0, yt0 + rw, 0.0, rh)
        box("rim_b", x1 - rw, x1, yt0 + rw, yt1 - rw, 0.0, rh)
        box("rim_f", x0, x0 + rw, yt0 + rw, cy0, 0.0, rh)
        box("rim_g", x0, x0 + rw, cy1, yt1 - rw, 0.0, rh)
        # chute lip: a tilted plate whose top face starts at the table edge (x0, z = 0)
        L, drop, lt = ch["lip_length"], ch["lip_drop"], ch["lip_thickness"]
        ang = math.atan2(drop, L)
        span = math.hypot(L, drop)
        qlip = quat_from_axis_angle([0.0, 1.0, 0.0], -ang)           # top face tilts down toward -x
        u = np.array([-math.cos(ang), 0.0, -math.sin(ang)])          # along the lip, away from the edge
        nrm = np.array([-math.sin(ang), 0.0, math.cos(ang)])         # top-face normal
        top_mid = np.array([x0, 0.0, 0.0]) + u * span / 2
        c = top_mid - nrm * lt / 2
        parts.append(Part("lip", Shape.box((span, ch["width"], lt)), (c[0], ch["y"], c[2]), tuple(qlip)))
        chh, cw = ch["cheek_height"], ch["cheek_width"]
        cc = top_mid + nrm * chh / 2
        for nm, yy in (("lipcheek_r", cy0 - cw / 2), ("lipcheek_l", cy1 + cw / 2)):
            parts.append(Part(nm, Shape.box((span, cw, chh + lt)), (cc[0], yy, cc[2] - lt / 2), tuple(qlip)))
        # saddle under the plate, with the drain sump cut into its top
        sd = T["saddle"]
        sx0, sx1 = sd["x"]
        sy0, sy1 = sd["y"]
        fz = load_common()["frames"]["tabletop"]["floor_z"]
        sump = S.obj("Drain")["sump_floor_z"]
        box("saddle_base", sx0, sx1, sy0, sy1, fz, sump)
        box("saddle_r", sx0, sx1, sy0, dy0, sump, -th)
        box("saddle_l", sx0, sx1, dy1, sy1, sump, -th)
        box("saddle_f", sx0, dx0, dy0, dy1, sump, -th)
        box("saddle_b", dx1, sx1, dy0, dy1, sump, -th)
        col = tuple(T["color"])
        b = Body("MachineTable", "static", parts, (0.0, sy, 0.0), friction=T["friction"], color=col,
                 tags=["fixture"], meta={"part_colors": {"saddle": (0.16, 0.17, 0.18), "rim": (0.30, 0.31, 0.32)}})
        ts = T["t_slots"]
        for i, tx in enumerate(ts["x"]):                             # flush slot covers (printed)
            segs = [(yf0 + 0.003, yf1 - 0.003)]
            if dx0 - ts["width"] / 2 - 0.004 < tx < dx1 + ts["width"] / 2 + 0.004:
                segs = [(yf0 + 0.003, dy0 - 0.006), (dy1 + 0.006, yf1 - 0.003)]
            for k, (a, bb) in enumerate(segs):
                stripe(b, f"tslot{i}_{k}", (ts["width"], bb - a, 0.0004), (tx, (a + bb) / 2, 0.0002), TSLOT)
        sets.dress(b, part_materials={"plate": {"texture": {"kind": "brushed", "params": {"color": list(col), "amount": 0.06}},
                                                "tile_m": 0.4, "roughness": 0.5, "metallic": 0.1},
                                      "rim": {"base": "painted_steel", "color": [0.30, 0.31, 0.32]},
                                      "lip": {"base": "painted_steel", "color": list(col)},
                                      "saddle": {"base": "powder_black", "color": [0.06, 0.065, 0.07]}})
        ep.add(b)

    # ------------------------------------------------------------------ spindle head
    def _head(self, ep, sy):
        H = self.spec.obj("SpindleHead")
        parts = []
        for nm in ("shroud", "head"):
            (xa, xb), (ya, yb), (za, zb) = H[nm]["x"], H[nm]["y"], H[nm]["z"]
            parts.append(box_part(nm, (xb - xa, yb - ya, zb - za), ((xa + xb) / 2, (ya + yb) / 2, (za + zb) / 2)))
        hx, hz = H["head"]["x"], H["head"]["z"]
        parts.append(Part("motor", Shape.cylinder(0.085, 0.16), ((hx[0] + hx[1]) / 2 + 0.03, 0.0, hz[1] + 0.08)))
        b = Body("SpindleHead", "static", parts, (0.0, sy, 0.0), color=tuple(H["color"]), tags=["fixture"],
                 meta={"part_colors": {"shroud": (0.20, 0.215, 0.23), "motor": (0.12, 0.13, 0.14)}})
        (xa, xb), (ya, yb), za = H["shroud"]["x"], H["shroud"]["y"], H["shroud"]["z"][0]
        stripe(b, "ledstrip", (0.012, yb - ya - 0.06, 0.001), (xa + 0.02, 0.0, za - 0.0005), (1.0, 1.0, 0.97))
        stripe(b, "label", (0.001, 0.16, 0.035), (xa - 0.0005, 0.0, 0.17), (0.92, 0.62, 0.08))
        sets.dress(b, part_materials={"shroud": "painted_steel", "head": "painted_steel", "motor": "powder_black"})
        ep.add(b)

    # ------------------------------------------------------------------ touch probe
    def _probe(self, ep, c):
        P = self.spec.obj("Probe")
        po, st = P["post"], P["stylus"]
        post = Body("ProbePost", "static", [Part("geom", Shape.cylinder(po["radius"], po["height"]))],
                    (c[0], c[1], po["height"] / 2), color=DARK, tags=["fixture"])
        sets.dress(post, {"base": "powder_black", "color": [0.03, 0.032, 0.035]})
        ep.add(post)
        z0 = po["height"] + st["gap"]
        L = st["length"]
        parts = [Part("shaft", Shape.cylinder(st["radius"], L), (0.0, 0.0, L / 2)),
                 Part("ruby", Shape("sphere", radius=st["tip_radius"]), (0.0, 0.0, L))]
        stylus = Body("Stylus", "rigid", parts, (c[0], c[1], z0), mass=st["mass"], friction=(0.3, 0.3),
                      color=(0.80, 0.81, 0.82), tags=["fixture", "tracked"],
                      meta={"part_colors": {"ruby": RUBY, "shaft": (0.80, 0.81, 0.82)}})
        sets.dress(stylus, part_materials={"shaft": "chrome", "ruby": {"color": list(RUBY), "roughness": 0.12}})
        ep.add(stylus)
        ep.joints.append(Joint("stylus_spring", "d6_spring", None, "Stylus", anchor=(c[0], c[1], z0),
                               stiffness=st["stiffness"], damping=st["damping"]))

    # ------------------------------------------------------------------ chip bin and rail
    def _bin(self, ep, sy, bin_y):
        S = self.spec
        bo, ro = S.obj("Bin"), S.obj("Rail")
        ox, oy, oz = bo["outer"]
        w = bo["wall"]
        parts = [box_part("floor", (ox, oy, w), (0.0, 0.0, -oz / 2 + w / 2))]
        for s in (-1, 1):
            parts.append(box_part(f"wall_x{s + 1}", (w, oy, oz - w), (s * (ox - w) / 2, 0.0, w / 2)))
            parts.append(box_part(f"wall_y{s + 1}", (ox - 2 * w, w, oz - w), (0.0, s * (oy - w) / 2, w / 2)))
        zc = bo["floor_z"] + oz / 2
        b = Body("Bin", "rigid", parts, (bo["x_center"], bin_y, zc), mass=bo["mass"], friction=bo["friction"],
                 color=GREEN_BIN, tags=["tracked"])
        sets.dress(b, {"base": "painted_steel", "color": list(GREEN_BIN)})
        ep.add(b)
        t0, t1 = bo["travel"]
        ep.joints.append(Joint("bin_rail", "prismatic", None, "Bin", anchor=(bo["x_center"], bin_y, zc),
                               axis=(0.0, 1.0, 0.0), damping=bo["rail_damping"],
                               limits=(t0 + sy - bin_y, t1 + sy - bin_y)))
        # rail: a bar under the bin (top 1 mm below the bin floor), end stops, brackets to the saddle
        rw, rh = ro["size"]
        ry0, ry1 = ro["y"]
        ztop = bo["floor_z"] - 0.001
        xs = bo["x_center"]
        parts = [box_part("bar", (rw, ry1 - ry0, rh), (xs, (ry0 + ry1) / 2, ztop - rh / 2))]
        sy_, sx_, sz_ = ro["stop"]
        lo_edge, hi_edge = t0 - oy / 2, t1 + oy / 2                    # bin edges at the travel ends
        parts.append(box_part("stop_r", (sx_, sy_, sz_), (xs, lo_edge - sy_ / 2 - 0.001, ztop + sz_ / 2)))
        parts.append(box_part("stop_l", (sx_, sy_, sz_), (xs, hi_edge + sy_ / 2 + 0.001, ztop + sz_ / 2)))
        sx0 = S.obj("MachineTable")["saddle"]["x"][0]
        for k, yy in enumerate(np.linspace(ry0 + 0.06, ry1 - 0.06, 3)):
            parts.append(box_part(f"bracket{k}", (sx0 - (xs - rw / 2) + 0.0, 0.03, 0.03),
                                  ((sx0 + xs - rw / 2) / 2, yy, ztop - rh - 0.015)))
        rail = Body("Rail", "static", parts, (0.0, sy, 0.0), color=STEEL, tags=["fixture"])
        sets.dress(rail, {"base": "brushed_steel", "color": list(STEEL)})
        ep.add(rail)

    # ------------------------------------------------------------------ rake and rest
    def _rake(self, ep, sy):
        S = self.spec
        rk, rr = S.obj("Rake"), S.obj("RakeRest")
        stock = load_common()["tool_use"]
        hx, hy, hz = stock["handle"]
        L = rk["shaft_length"]
        bt, bw, bh = rk["blade"]
        sw, sh = stock["shaft_width"], stock["shaft_height"]
        parts = [box_part("handle", (hx, hy, hz), (0.0, 0.0, hz / 2)),
                 box_part("shaft", (L, sw, sh), (hx / 2 + L / 2, 0.0, sh / 2)),
                 box_part("blade", (bt, bw, bh), (hx / 2 + L + bt / 2, 0.0, bh / 2))]
        px, py, pz = rr["size"]
        lw, lh = rr["lip"]
        rcx, rcy = rr["center_xy"]
        rest = Body("RakeRest", "static",
                    [box_part("plate", (px, py, pz), (0.0, 0.0, pz / 2)),
                     box_part("lip_r", (px, lw, lh), (0.0, -py / 2 + lw / 2, pz + lh / 2)),
                     box_part("lip_l", (px, lw, lh), (0.0, py / 2 - lw / 2, pz + lh / 2))],
                    (rcx, rcy + sy, 0.0), color=(0.10, 0.10, 0.11), tags=["fixture"])
        sets.dress(rest, {"base": "rubber", "color": [0.10, 0.10, 0.11]})
        ep.add(rest)
        hxw, hyw = rk["rest_handle_xy"]
        b = Body("Rake", "rigid", parts, (hxw, hyw + sy, pz + 0.0005), mass=stock["mass"], friction=stock["friction"],
                 color=ORANGE, tags=["tool", "tracked"],
                 meta={"part_colors": {"handle": ORANGE, "shaft": STEEL, "blade": STEEL},
                       # torsional friction at the handle's contacts (spec Rake.torsional_patch_radius)
                       "torsional_patch_radius": rk["torsional_patch_radius"]})
        sets.dress(b, part_materials={"handle": {"base": "plastic", "color": list(ORANGE)},
                                      "shaft": {"base": "brushed_steel", "color": list(STEEL)},
                                      "blade": {"base": "brushed_steel", "color": list(STEEL)}})
        ep.add(b)

    # ------------------------------------------------------------------ layout sampling
    def _layout(self, rng, diff, sy, chute_y, drain_c, probe_c):
        """Clusters, path sleeves, pieces and hooked pairs; every footprint checked against the rim,
        the drain, the probe and every other piece. Deterministic in the seed."""
        S = self.spec
        Ly = S.raw["layout"]
        T = S.obj("MachineTable")
        rim_w = T["rim"]["width"]
        x_lo = max(T["x"][0] + rim_w + Ly["area_margin"], Ly["front_x_min"])
        x_hi = T["x"][1] - rim_w - Ly["area_margin"]
        y_lo = T["y_task"][0] + sy + rim_w + Ly["area_margin"]
        y_hi = T["y_task"][1] + sy - rim_w - Ly["area_margin"]
        dsx, dsy = S.obj("Drain")["size"]
        drain_poly = rect_poly(drain_c[0] - dsx / 2, drain_c[0] + dsx / 2, drain_c[1] - dsy / 2, drain_c[1] + dsy / 2)
        post_r = S.obj("Probe")["post"]["radius"]
        probe_poly = circle_poly(probe_c, post_r)
        chute = np.array([T["x"][0], chute_y])
        sc, so = S.obj("Scrap"), S.obj("Sleeve")
        gap = Ly["gap"]

        def fits(polys, placed):
            for poly in polys:
                if poly[:, 0].min() < x_lo or poly[:, 0].max() > x_hi or poly[:, 1].min() < y_lo or poly[:, 1].max() > y_hi:
                    return False
            if polys_gap(polys, [drain_poly]) < Ly["drain_margin"]:
                return False
            if polys_gap(polys, [probe_poly]) < Ly["probe_margin"]:
                return False
            return all(polys_gap(polys, q) >= gap for q in placed)

        for attempt in range(400):
            # ---- cluster centres
            n_cl = rng.integers(diff["clusters"][0], diff["clusters"][1] + 1)
            centres, names = [], []
            rl = Ly["rear_left"]
            for _ in range(50):                       # rear-left: on the ray from the chute through the drain
                p = drain_c + [rng.uniform(-dsx / 2 + 0.01, dsx / 2 - 0.01), rng.uniform(-dsy / 2 + 0.008, dsy / 2 - 0.008)]
                x = rng.uniform(*rl["x"])
                k = (x - chute[0]) / (p[0] - chute[0])
                y = chute[1] + k * (p[1] - chute[1])
                if y <= rl["y_max"] + sy and y_lo + 0.02 <= y <= y_hi - 0.02:
                    centres.append(np.array([x, y]))
                    names.append("rear_left")
                    break
            else:
                continue
            rh = Ly["right_head"]
            centres.append(np.array([rng.uniform(*rh["x"]), rng.uniform(*rh["y"]) + sy]))
            names.append("right_head")
            if diff["probe_cluster"]:
                bp = Ly["behind_probe"]
                centres.append(np.array([min(probe_c[0] + rng.uniform(*bp["dx"]), x_hi - 0.02),
                                         probe_c[1] + rng.uniform(*bp["dy"])]))
                names.append("behind_probe")
            elif n_cl >= 3:
                fr = Ly["front"]
                centres.append(np.array([rng.uniform(*fr["x"]), rng.uniform(*fr["y"]) + sy]))
                names.append("front")
            if any(np.linalg.norm(a - b) < 0.10 for i, a in enumerate(centres) for b in centres[i + 1:]):
                continue

            placed, items, pairs, path_sleeves, path_polys = [], [], [], [], []
            R = diff["cluster_radius"]
            ok = True

            def region_ok(cluster, polys):
                """A rear-left piece lies left (+y) of the drain by lane_gap; a piece of the right cluster or
                behind the probe lies right (-y) of the probe post by probe_gap."""
                if cluster == "rear_left":
                    return min(pp[:, 1].min() for pp in polys) >= drain_poly[:, 1].max() + Ly["rear_left"]["lane_gap"]
                if cluster in ("right_head", "behind_probe"):
                    gap = Ly[cluster]["probe_gap"]
                    return max(pp[:, 1].max() for pp in polys) <= probe_c[1] - post_r - gap
                return True

            def try_place(make, centre, radius, tries=80, cluster=None):
                for _ in range(tries):
                    r = radius * math.sqrt(rng.uniform(0, 1))
                    a = rng.uniform(0, 2 * math.pi)
                    xy = centre + r * np.array([math.cos(a), math.sin(a)])
                    yaw = rng.uniform(-180.0, 180.0)
                    bodies = make(xy, yaw)
                    polys = [pp for bb in bodies for pp in part_polygons(bb)]
                    if cluster is not None and not region_ok(cluster, polys):
                        continue
                    if any(polys_gap(polys, ps) < Ly.get("path_sleeve_clear", 0.0) for ps in path_polys):
                        continue
                    if fits(polys, placed):
                        placed.append(polys)
                        return bodies
                return None

            def sleeve_body(xy, yaw):
                return [Body("s", "rigid", [Part("geom", Shape.cylinder(so["radius"], so["height"]))],
                             (xy[0], xy[1], so["height"] / 2 + 0.0005), mass=1.0)]

            # ---- path sleeves: on the straight line from a cluster (not the rear-left one) to the chute
            n_sl = diff["sleeves"]
            for ci, nm in enumerate(names):
                if nm == "rear_left" or len(path_sleeves) >= n_sl:
                    continue
                done_ = False
                for _ in range(40):
                    t = rng.uniform(*Ly["path_sleeve_t"])
                    p = centres[ci] + t * (chute - centres[ci])
                    off = rng.sym(0.008)
                    d = chute - centres[ci]
                    n_ = np.array([-d[1], d[0]]) / np.linalg.norm(d)
                    p = p + off * n_
                    if p[0] > Ly.get("path_sleeve_x_max", 1.0):
                        continue
                    body = sleeve_body(p, 0.0)
                    polys = [pp for bb in body for pp in part_polygons(bb)]
                    if fits(polys, placed):
                        placed.append(polys)
                        path_polys.append(polys)
                        items.append({"kind": "sleeve", "pos": body[0].pos, "quat": body[0].quat})
                        path_sleeves.append(len(items) - 1)
                        done_ = True
                        break
                if not done_:
                    ok = False
                    break
            if not ok:
                continue

            # ---- scrap units: hooked pairs + singles, assigned to clusters
            counts = dict(diff["scrap"])
            units = []
            for _ in range(diff["hooked_pairs"]):
                counts["angle"] -= 1
                counts["channel"] -= 1
                units.append("pair")
            for kind in SCRAP_KINDS:
                units += [kind] * counts.get(kind, 0)
            units = rng.permutation(units)
            weights = np.array([0.6 if nm in ("behind_probe", "front") else 1.0 for nm in names])
            assign = list(range(len(names))) * 2           # every cluster gets two units first
            while len(assign) < len(units):
                assign.append(int(rng.g.choice(len(names), p=weights / weights.sum())))
            assign = assign[:len(units)]
            # big units first
            order = sorted(range(len(units)), key=lambda i: {"pair": 0, "channel": 1, "angle": 1}.get(units[i], 2))
            for i in order:
                kind, ci = units[i], assign[i]
                if kind == "pair":
                    res = try_place(lambda xy, yaw: self._pair_bodies(xy, yaw, sc, Ly), centres[ci], R,
                                    cluster=names[ci])
                    if res is None:
                        ok = False
                        break
                    for bb, kk in zip(res, ("channel", "angle")):
                        items.append({"kind": kk, "parts": bb.parts, "pos": bb.pos, "quat": bb.quat, "cluster": ci})
                    pairs.append((len(items) - 2, len(items) - 1))
                    continue
                parts, z0 = piece_parts(kind, sc["shapes"][kind], rng)

                def make(xy, yaw, parts=parts, z0=z0):
                    return [Body("p", "rigid", parts, (xy[0], xy[1], z0 + 0.0005), tuple(quat_from_yaw(yaw)), mass=1.0)]
                res = try_place(make, centres[ci], R, cluster=names[ci])
                if res is None:
                    ok = False
                    break
                items.append({"kind": kind, "parts": parts, "pos": res[0].pos, "quat": res[0].quat, "cluster": ci})
            if not ok:
                continue
            # ---- the remaining sleeves stand among the clusters, each behind one:
            # at least `sleeve_behind` beyond the cluster's scrap on the side away from the robot
            behind = Ly.get("sleeve_behind", 0.0)
            # the right cluster has the cluster behind the probe behind it (hard): no sleeve there
            hosts = [ci for ci, nm in enumerate(names) if nm != "behind_probe"
                     and not (nm == "right_head" and "behind_probe" in names)]

            def scrap_xmax(ci):
                xs = [pp[:, 0].max() for it in items if it.get("cluster") == ci and it["kind"] != "sleeve"
                      for pp in part_polygons(Body("p", "rigid", it["parts"], it["pos"], it["quat"], mass=1.0))]
                return max(xs) if xs else centres[ci][0]

            for k in range(n_sl - len(path_sleeves)):
                res = None
                for j in range(len(hosts)):
                    ci = hosts[(k + j) % len(hosts)]
                    x0_ = scrap_xmax(ci) + behind + so["radius"]
                    if x0_ > x_hi - so["radius"]:
                        continue
                    for _ in range(60):
                        xy = np.array([rng.uniform(x0_, x_hi - so["radius"]), centres[ci][1] + rng.sym(R)])
                        body = sleeve_body(xy, 0.0)
                        polys = [pp for bb in body for pp in part_polygons(bb)]
                        if region_ok(names[ci], polys) and fits(polys, placed):
                            placed.append(polys)
                            res = body
                            break
                    if res is not None:
                        break
                if res is None:
                    ok = False
                    break
                items.append({"kind": "sleeve", "pos": res[0].pos, "quat": res[0].quat, "cluster": ci})
            if not ok:
                continue
            # ---- at least one scrap piece entirely under the spindle head
            under = [it for it in items if it["kind"] != "sleeve" and min(
                pp[:, 0].min() for pp in part_polygons(Body("p", "rigid", it["parts"], it["pos"], it["quat"], mass=1.0)))
                >= Ly["under_head_x"]]
            if not under:
                continue
            return {"pieces": items, "pairs": pairs, "path_sleeves": path_sleeves,
                    "clusters": [{"name": nm, "center": c.tolist()} for nm, c in zip(names, centres)],
                    "attempts": attempt + 1}
        raise RuntimeError(f"{self.task_id}: no valid layout")

    @staticmethod
    def _pair_bodies(xy, yaw, sc, Ly) -> list[Body]:
        """A U-channel (opening +x in the pair frame) with one leg of an L-angle inserted through its
        mouth to ``inset`` from the base; the L's corner and second leg lie outside, across the
        U's leg tip. Returns [channel, angle] bodies."""
        gu, ga = sc["shapes"]["channel"], sc["shapes"]["angle"]
        D, t = gu["depth"], gu["wall"]
        L, ta = ga["leg"], ga["wall"]
        q = quat_from_yaw(yaw)
        c = np.array([xy[0], xy[1], 0.0])
        u_parts, uz = piece_parts("channel", gu)
        a_parts, az = piece_parts("angle", ga)
        # pair frame: U base outer face at x = 0, U centre at (D/2, 0)
        u_c = np.array([D / 2, 0.0, 0.0])
        corner = np.array([t + Ly["hook"]["inset"] + L, -ta / 2, 0.0])   # outer corner of the L
        a_c = corner + np.array([-L / 2, L / 2, 0.0])                     # L rotated +90 deg
        shift = np.array([(t + Ly["hook"]["inset"] + L) / 2, L / 4, 0.0])  # centre the pair near xy
        bodies = []
        for parts, z0, pc, dyaw in ((u_parts, uz, u_c, 0.0), (a_parts, az, a_c, 90.0)):
            w = c + quat_rotate(q, pc - shift)
            bodies.append(Body("p", "rigid", parts, (w[0], w[1], z0 + 0.0005), tuple(quat_from_yaw(yaw + dyaw)), mass=1.0))
        return bodies

    # ------------------------------------------------------------------ set dressing
    def _set(self, ep, sy, drain_c):
        """The CNC mill's enclosure around the table and the machine shop around the mill. Built last
        from its own random stream (sets.set_rng), so it never changes the task's draws."""
        rng = sets.set_rng(ep)
        fz = load_common()["frames"]["tabletop"]["floor_z"]
        EX = (-0.15, 0.86)
        EY = (-0.98 + sy, 1.12 + sy)
        ZTOP = 1.30
        OPEN = (-0.52 + sy, 0.66 + sy)
        LINTEL = 1.12
        cream, blue = (0.86, 0.87, 0.85), (0.18, 0.36, 0.58)
        pieces = []
        builders = {}

        def bld(name):
            return builders.setdefault(name, sets._Builder(f"SetMill{name}"))

        glass = sets._Builder("SetMillGlass")
        # enclosure walls, one body each (left / right with a window band, rear), roof with trim
        wz0, wz1 = 0.10, 0.85
        for nm, yw in (("WallR", EY[0] + 0.002), ("WallL", EY[1] - 0.002)):
            W = bld(nm)
            xl = EX[1] - EX[0]
            xc = (EX[0] + EX[1]) / 2
            W.box("panel", (xl, 0.004, wz0 - fz), (xc, yw, (fz + wz0) / 2), cream, "painted_steel")
            W.box("panel", (xl, 0.004, ZTOP - wz1), (xc, yw, (wz1 + ZTOP) / 2), cream, "painted_steel")
            for xx in (EX[0] + 0.06, EX[1] - 0.06):
                W.box("panel", (0.12, 0.004, wz1 - wz0), (xx, yw, (wz0 + wz1) / 2), cream, "painted_steel")
            W.box("frame", (xl - 0.12, 0.012, 0.02), (xc, yw, wz0 + 0.01), (0.15, 0.16, 0.17), "rubber")
            W.box("frame", (xl - 0.12, 0.012, 0.02), (xc, yw, wz1 - 0.01), (0.15, 0.16, 0.17), "rubber")
            glass.box("glass", (xl - 0.24, 0.002, wz1 - wz0 - 0.04), (xc, yw, (wz0 + wz1) / 2), (0.55, 0.62, 0.66),
                      "glass_clear")
        bld("WallB").box("panel", (0.004, EY[1] - EY[0], ZTOP - fz), (EX[1] - 0.002, (EY[0] + EY[1]) / 2, (fz + ZTOP) / 2),
                         cream, "painted_steel")
        R = bld("Roof")
        R.box("roof", (EX[1] - EX[0], EY[1] - EY[0], 0.004), ((EX[0] + EX[1]) / 2, (EY[0] + EY[1]) / 2, ZTOP - 0.002),
              cream, "painted_steel")
        R.box("trim", (EX[1] - EX[0] + 0.004, EY[1] - EY[0] + 0.004, 0.05),
              ((EX[0] + EX[1]) / 2, (EY[0] + EY[1]) / 2, ZTOP + 0.025), blue, "painted_steel")
        xf = EX[0] - 0.003
        # lower front (machine base), door-pocket panels each side of the opening, lintel
        B = bld("Front")
        B.box("base", (0.006, EY[1] - EY[0], -0.215 - fz), (xf, (EY[0] + EY[1]) / 2, (fz - 0.215) / 2), cream, "painted_steel")
        B.box("kick", (0.008, EY[1] - EY[0], 0.10), (xf - 0.004, (EY[0] + EY[1]) / 2, fz + 0.05), (0.12, 0.13, 0.14), "powder_black")
        for ya, yb in ((EY[0], OPEN[0]), (OPEN[1], EY[1])):
            B.box("pocket", (0.006, yb - ya, ZTOP - (-0.215)), (xf, (ya + yb) / 2, (ZTOP - 0.215) / 2), cream, "painted_steel")
        B.box("lintel", (0.006, OPEN[1] - OPEN[0], ZTOP - LINTEL), (xf, (OPEN[0] + OPEN[1]) / 2, (ZTOP + LINTEL) / 2),
              cream, "painted_steel")
        B.box("brand", (0.004, 0.50, 0.07), (xf - 0.004, (OPEN[0] + OPEN[1]) / 2, LINTEL + 0.20), blue, "painted_steel")
        # sliding doors parked open in front of the pockets: frame + window
        for k, (ya, yb) in enumerate(((EY[0] + 0.02, OPEN[0] + 0.03), (OPEN[1] - 0.03, EY[1] - 0.02))):
            D = bld(f"Door{k}")
            yc, wd = (ya + yb) / 2, yb - ya
            D.box("door", (0.02, wd, 0.42), (xf - 0.025, yc, -0.0), cream, "painted_steel")
            D.box("door", (0.02, wd, 0.12), (xf - 0.025, yc, LINTEL - 0.06 + 0.0), cream, "painted_steel")
            for s_ in (-1, 1):
                D.box("door", (0.02, 0.06, LINTEL - 0.21 - 0.12), (xf - 0.025, yc + s_ * (wd / 2 - 0.03), (0.21 + LINTEL - 0.12) / 2),
                      cream, "painted_steel")
            D.box("handle", (0.03, 0.025, 0.30), (xf - 0.05, yb - 0.06 if k == 0 else ya + 0.06, 0.45), (0.12, 0.12, 0.13), "powder_black")
            glass.box("glass", (0.002, wd - 0.12, LINTEL - 0.33 - 0.02), (xf - 0.025, yc, (0.21 + LINTEL - 0.12) / 2),
                      (0.55, 0.62, 0.66), "glass_clear")
        # chip pans inside the enclosure around the table, the column behind the head
        T = self.spec.obj("MachineTable")
        tx0, tx1 = T["x"]
        tyf0, tyf1 = T["y_full"][0] + sy, T["y_full"][1] + sy
        pz = -0.26
        B = bld("Pans")
        B.box("pan", (EX[1] - tx1 - 0.004, EY[1] - EY[0] - 0.01, 0.01), ((tx1 + EX[1]) / 2, (EY[0] + EY[1]) / 2, pz),
              (0.50, 0.52, 0.54), "brushed_steel")
        B.box("pan", (tx1 - tx0, tyf0 - EY[0] - 0.006, 0.01), ((tx0 + tx1) / 2, (EY[0] + tyf0) / 2, pz), (0.50, 0.52, 0.54), "brushed_steel")
        B.box("pan", (tx1 - tx0, EY[1] - tyf1 - 0.006, 0.01), ((tx0 + tx1) / 2, (tyf1 + EY[1]) / 2, pz), (0.50, 0.52, 0.54), "brushed_steel")
        B = bld("Column")
        B.box("column", (0.28, 0.52, ZTOP - 0.004 - (pz + 0.005)), (0.70, sy, (ZTOP - 0.004 + pz + 0.005) / 2),
              (0.30, 0.32, 0.34), "painted_steel")
        B.box("bellows", (0.12, 0.52, 0.02), (0.50, sy, 0.80 + 0.01), (0.08, 0.08, 0.09), "rubber")
        # machine vise at the table's far left end (fixed, outside the task area)
        B = bld("Vise")
        vx, vy = 0.09, 0.465 + sy
        vise_c = (0.20, 0.24, 0.30)
        B.box("vise", (0.28, 0.13, 0.045), (vx, vy, 0.0225), vise_c, "painted_steel")
        B.box("vise", (0.05, 0.13, 0.065), (vx + 0.10, vy, 0.045 + 0.0325), vise_c, "painted_steel")
        B.box("vise", (0.05, 0.13, 0.05), (vx - 0.04, vy, 0.045 + 0.025), vise_c, "painted_steel")
        B.box("jaw", (0.006, 0.13, 0.04), (vx + 0.072, vy, 0.045 + 0.04), (0.55, 0.56, 0.57), "brushed_steel")
        B.box("jaw", (0.006, 0.13, 0.04), (vx - 0.012, vy, 0.045 + 0.04), (0.55, 0.56, 0.57), "brushed_steel")
        B.cyl("screw", 0.011, 0.06, (vx - 0.165 + 0.0, vy, 0.03), (0.55, 0.56, 0.57), "brushed_steel", axis="X")
        B.box("crank", (0.02, 0.02, 0.02), (vx - 0.20, vy, 0.03), (0.15, 0.15, 0.16), "powder_black")
        # control pendant on its swing arm, outside the opening on the right
        B = bld("Pendant")
        px, py = -0.36, EY[0] - 0.09
        B.box("arm", (0.04, 0.04, 0.50), (EX[0] - 0.02, EY[0] - 0.02, ZTOP - 0.25), (0.75, 0.76, 0.77), "aluminium")
        B.box("arm", (0.24, 0.04, 0.04), (EX[0] - 0.12, EY[0] - 0.02, ZTOP - 0.48), (0.75, 0.76, 0.77), "aluminium")
        B.box("pendant", (0.08, 0.34, 0.42), (px, py, 0.62), (0.80, 0.81, 0.80), "painted_steel")
        B.box("pendant", (0.02, 0.04, 0.30), (px + 0.03, py, 0.97), (0.75, 0.76, 0.77), "aluminium")
        for bb in builders.values():
            pieces.append(sets._piece(bb.add_to(ep)))
        pieces.append(sets._piece(glass.add_to(ep, kind="visual")))
        L = sets._Builder("SetMillPrints")
        L.box("screen", (0.004, 0.24, 0.17), (px - 0.042, py, 0.72), (0.10, 0.25, 0.45), "led_blue")
        for k in range(12):
            col = [(0.9, 0.1, 0.1), (0.15, 0.7, 0.2), (0.9, 0.9, 0.9), (0.95, 0.7, 0.1)][k % 4]
            L.box("key", (0.004, 0.028, 0.02), (px - 0.042, py - 0.09 + (k % 6) * 0.036, 0.55 - (k // 6) * 0.04), col, "plastic")
        L.box("estop", (0.004, 0.04, 0.04), (px - 0.042, py + 0.12, 0.48), (0.85, 0.05, 0.05), "plastic")
        L.box("beacon", (0.05, 0.05, 0.03), (EX[0] + 0.05, EY[0] + 0.06, ZTOP + 0.015), (0.1, 0.9, 0.2), "led_green")
        pieces.append(sets._piece(L.add_to(ep, kind="visual")))
        # coolant nozzles (segmented hose) on the shroud front, at both ends
        H = self.spec.obj("SpindleHead")["shroud"]
        nz = []
        for k, s in enumerate((-1, 1)):
            yy = sy + s * 0.25
            base = np.array([H["x"][0], yy, 0.195])
            nz.append(box_part(f"manifold{k}", (0.02, 0.05, 0.03), (base[0] - 0.01, yy, base[2])))
            pts = [base + np.array([-0.008 - 0.008 * i, -s * 0.003 * i, -0.0035 * i * i]) for i in range(5)]
            for i in range(4):
                a, b = pts[i], pts[i + 1]
                d = b - a
                ln = float(np.linalg.norm(d))
                ax = d / ln
                ang = math.acos(np.clip(ax[2], -1, 1))
                rot_ax = np.cross([0, 0, 1.0], ax)
                q = quat_from_axis_angle(rot_ax / np.linalg.norm(rot_ax), ang) if np.linalg.norm(rot_ax) > 1e-9 else (1, 0, 0, 0)
                nz.append(Part(f"hose{k}_{i}", Shape.cylinder(0.0065, ln + 0.004), tuple((a + b) / 2), tuple(q)))
            nz.append(Part(f"tip{k}", Shape.cylinder(0.004, 0.012), tuple(pts[-1] + [-0.004, 0, -0.006]),
                           tuple(quat_from_axis_angle([0, 1.0, 0], -0.9))))
        nb = Body("SetCoolantNozzles", "static", nz, (0.0, 0.0, 0.0), color=(0.08, 0.30, 0.65), tags=["set"],
                  meta={"part_colors": {"manifold": (0.55, 0.56, 0.57), "tip": (0.85, 0.55, 0.10)}})
        ep.add(nb)
        pieces.append(sets._piece([nb]))
        # the robot's riser at the opening
        pieces.append(sets.pedestal(ep, base_xyz=tuple(ep.robot_bases[0][:3]), floor_z=fz, style="riser", column=(0.20, 0.20),
                                    color=(0.86, 0.87, 0.88)))
        # ---- the machine shop around the mill
        pieces.append(sets.room(ep, floor_z=fz, x=(-3.2, 1.7), y=(-3.0, 3.2), height=3.4, walls=("+x", "+y", "-y"),
                                material="grey_wall", ceiling=False,
                                windows=[{"wall": "+y", "u": -1.6, "w": 1.6, "h": 1.0, "sill": 1.2}]))
        # a second machine further down the row, a shelving unit with stock, a bench, a tool cart, chip drum
        pieces.append(sets.enclosure(ep, x=(-0.15, 0.95), y=(-2.95, -1.85), z=(fz, 1.30), open_side="-x",
                                     window=True, color=cream, trim=blue, name="Mill2"))
        M = sets._Builder("SetMill2Front")
        M.box("front", (0.006, 1.10, 2.05), (-0.153, -2.40, fz + 1.025), cream, "painted_steel")
        M.box("door", (0.02, 0.50, 0.90), (-0.17, -2.30, 0.45), (0.80, 0.81, 0.79), "painted_steel")
        M.box("brand", (0.004, 0.40, 0.06), (-0.158, -2.40, 1.15), blue, "painted_steel")
        pieces.append(sets._piece(M.add_to(ep)))
        pieces.append(sets.shelving(ep, front="-y", face=3.2 - 0.45, u=(-2.6, -1.2), floor_z=fz, height=2.0, depth=0.45,
                                    rng=rng))
        pieces.append(sets.bench(ep, x=(-2.9, -2.2), y=(0.9, 2.3), top_z=fz + 0.90, floor_z=fz, style="workshop"))
        pieces.append(sets.cart(ep, deck_xy=(-1.25, -2.15), deck_size=(0.45, 0.70), deck_top=fz + 0.85, floor_z=fz,
                                handle="-x", color=(0.75, 0.12, 0.10), name="ToolCart"))
        C = sets._Builder("SetShopProps")
        C.cyl("drum", 0.29, 0.88, (-1.6, 1.55, fz + 0.44), (0.20, 0.36, 0.60), "painted_steel")
        C.box("toolbox", (0.26, 0.42, 0.20), (-1.25, -2.15, fz + 0.85 + 0.10), (0.70, 0.10, 0.08), "painted_steel")
        for k in range(3):
            C.box("drawer", (0.004, 0.36, 0.004), (-1.382, -2.15, fz + 0.85 + 0.05 + 0.05 * k), (0.75, 0.76, 0.77), "aluminium")
        pieces.append(sets._piece(C.add_to(ep)))
        F = sets._Builder("SetFloorLines")
        for yy in (-1.10 + sy, 1.25 + sy):
            F.box("line", (2.2, 0.05, 0.001), (-1.10, yy, fz + 0.0005), (0.95, 0.80, 0.10), "plastic")
        pieces.append(sets._piece(F.add_to(ep, kind="visual")))
        # keep-clear: the robot's workspace in front of the machine and inside the opening
        sets.assert_clear(ep, (-0.95, -0.50 + sy, -0.20), (-0.20, 0.50 + sy, 1.20), ignore=("SetMount",))
        sets.assert_clear(ep, (-0.15, -0.50 + sy, 0.0), (0.06, 0.38 + sy, LINTEL - 0.01))
