"""Set dressing: the room, furniture and equipment around a task, built from honest shapes.

A set makes a scene read as the real place where the job happens without
changing the task: same work surface, same physics, nothing in the robot's way unless the scene
design puts it there. Everything here is pure NumPy (no Isaac Sim) and deterministic: a set is a
function of the spec and the episode seed.

How a scene uses it
-------------------
1. In the spec, an optional ``set:`` block (copied into ``ep.set``) sets the floor, lights and
   background::

       set:
         floor: {material: oak_floor}                # visible floor; the collider is always the
                                                     # frame's floor plane, friction 0.5
         background: {color: [0.08, 0.085, 0.09]}    # backdrop seen past the walls (never white)
         lighting:
           dome: {intensity: 350, color: [1.0, 0.97, 0.92]}
           lights:                                    # shadow-casting
             - {type: rect, pos: [0.1, 0.0, 1.8], size: [1.2, 0.6], intensity: 9000}
             - {type: distant, dir: [0.4, -0.3, -1.0], intensity: 800, angle: 3}
             # also: {type: disk, pos, radius, aim}, {type: sphere, pos, radius}; rect/disk point
             # straight down unless `aim: [x, y, z]`; optional color, exposure, shadow: false

2. At the END of ``build()`` (after every task body, so the task's random draws are unchanged), call
   the helpers below with ``rng = set_rng(ep)`` (a stream of its own). Each helper adds one or a few
   static bodies tagged ``set`` and returns a :class:`Piece` with the bodies and the world AABB it
   occupies. ``assert_clear(ep, lo, hi)`` checks that no set body enters a box you must keep free
   (the robot's workspace, the cameras' lines of sight).

3. ``dress(body, material=..., part_materials=...)`` gives an existing task body a finish (texture,
   roughness, metal) without touching its shape or physics, e.g. ``dress(ep.body("Table"),
   "quartz_dark")``. A texture replaces the drawn surface only; colliders stay.

Helpers (all keyword arguments after ``ep``; every one returns a Piece)
-----------------------------------------------------------------------
Composites (a whole place around existing task geometry):
  home_kitchen(ep, counter="Table", floor_z, base_xy, reach=1.05)      counter-frame kitchen
  data_center_aisle(ep, rack_front_x, rack_y, fill, keep_free, tray)   floor-frame cold aisle
Rooms and finishes: room, backsplash, floor_decals, dress (finish an existing body), set_rng
Kitchen: cabinet_fronts (on a face of an existing body), end_panel, counter_run (complete counter,
  optional sink), wall_cabinets, fridge
Furniture: bench (free-standing), bench_frame (legs drawn outside an existing work surface),
  shelving (stocked steel shelves), enclosure (machine housing with windows), cart, pedestal
Data centre: rack_frame (open rack with dummy servers), rack_row (closed racks), cable_tray
Props: utensil_crock, paper_towel, kettle, dish_rack, box_prop, bottle, pedal_bin, step_stool
Checks: assert_clear(ep, lo, hi) (no set part in a box), out_of_reach(piece, base_xy, radius),
  body_aabb / part_aabb (world AABBs)

Conventions
-----------
* All coordinates are world coordinates in metres. ``front`` names the direction a piece faces
  (where its doors / openings are): one of ``-x``, ``+x``, ``-y``, ``+y``.
* Every helper's bodies are colliders (kind ``static``) and look exactly like they collide
 , except where a docstring says ``visual``: flat prints (window glass, labels) and
  scenery that nothing can reach.
* Materials: a name from :data:`MATERIALS`, or a dict ``{"base": name, ...overrides}`` or a full
  dict (keys: color, roughness, metallic, opacity, emissive, emissive_scale, texture {kind, params,
  seed}, tile_m (metres per texture repeat, scalar or (u, v)), tint, long_u, world_uv).
"""
from __future__ import annotations

import copy
import math
import zlib
from typing import NamedTuple

import numpy as np

from ..core.geometry import quat_from_yaw, quat_mul, quat_rotate
from ..core.layout import Body, Part, Shape

# ---------------------------------------------------------------- materials
MATERIALS: dict[str, dict] = {
    # --- floors
    "oak_floor": {"texture": {"kind": "wood", "params": {"color": [0.60, 0.43, 0.27], "planks": 6, "ring_freq": 10}},
                  "tile_m": [2.4, 0.9], "roughness": 0.45},
    "kitchen_tiles": {"texture": {"kind": "tiles", "params": {"nx": 2, "ny": 2, "color": [0.80, 0.78, 0.74],
                                                             "grout": [0.55, 0.54, 0.52], "grout_frac": 0.006}},
                      "tile_m": 1.2, "roughness": 0.35},
    "concrete_floor": {"texture": {"kind": "concrete", "params": {"color": [0.50, 0.50, 0.49]}},
                       "tile_m": 3.0, "roughness": 0.75},
    "epoxy_floor": {"texture": {"kind": "concrete", "params": {"color": [0.42, 0.47, 0.45], "amount": 0.06,
                                                               "pores": 0.002}}, "tile_m": 3.0, "roughness": 0.35},
    "vinyl_floor": {"texture": {"kind": "speckle", "params": {"color": [0.72, 0.72, 0.70], "fleck": [0.45, 0.46, 0.47],
                                                              "density": 0.08}}, "tile_m": 1.0, "roughness": 0.5},
    "raised_floor": {"texture": {"kind": "tiles", "params": {"nx": 1, "ny": 1, "color": [0.74, 0.75, 0.75],
                                                             "grout": [0.30, 0.31, 0.32], "grout_frac": 0.006,
                                                             "vary": 0.02, "bevel": 0.08}},
                     "tile_m": 0.6, "roughness": 0.55},
    "raised_floor_perf": {"texture": {"kind": "perforated", "params": {"n": 22, "hole_frac": 0.30,
                                                                       "color": [0.70, 0.71, 0.72]}},
                          "tile_m": 0.6, "roughness": 0.5, "metallic": 0.3},
    # --- walls
    "plaster_wall": {"texture": {"kind": "plaster", "params": {"color": [0.87, 0.85, 0.80]}},
                     "tile_m": 2.0, "roughness": 0.9},
    "grey_wall": {"texture": {"kind": "plaster", "params": {"color": [0.62, 0.64, 0.66]}},
                  "tile_m": 2.0, "roughness": 0.9},
    "subway_tiles": {"texture": {"kind": "tiles", "params": {"nx": 4, "ny": 8, "stagger": True, "color": [0.93, 0.93, 0.91],
                                                             "grout": [0.66, 0.66, 0.64], "grout_frac": 0.012,
                                                             "vary": 0.015, "bevel": 0.12}},
                     "tile_m": 0.6, "roughness": 0.12},
    # --- worktops and furniture
    "quartz_dark": {"texture": {"kind": "speckle", "params": {"color": [0.16, 0.165, 0.17], "fleck": [0.62, 0.61, 0.58],
                                                              "density": 0.05}}, "tile_m": 0.8, "roughness": 0.42},
    "laminate_light": {"texture": {"kind": "speckle", "params": {"color": [0.82, 0.81, 0.78], "fleck": [0.55, 0.54, 0.52],
                                                                 "density": 0.04}}, "tile_m": 0.8, "roughness": 0.4},
    "oak": {"texture": {"kind": "wood", "params": {"color": [0.66, 0.50, 0.32], "planks": 3, "ring_freq": 12}},
            "tile_m": [1.2, 0.45], "roughness": 0.5, "long_u": True},
    "phenolic_black": {"color": [0.06, 0.065, 0.07], "roughness": 0.35},          # lab bench top
    "cabinet_paint": {"color": [0.90, 0.89, 0.85], "roughness": 0.45},
    "cabinet_sage": {"color": [0.55, 0.61, 0.55], "roughness": 0.45},
    # --- metals and plastics
    # metals are only half metallic: the sets have little to reflect, full metal renders black
    "brushed_steel": {"texture": {"kind": "brushed", "params": {"color": [0.72, 0.73, 0.74]}},
                      "tile_m": 0.5, "roughness": 0.38, "metallic": 0.45},
    "painted_steel": {"roughness": 0.45, "metallic": 0.2},                          # takes the part colour
    "powder_black": {"color": [0.045, 0.047, 0.05], "roughness": 0.55, "metallic": 0.1},
    "chrome": {"color": [0.85, 0.86, 0.87], "roughness": 0.2, "metallic": 0.55},
    "aluminium": {"color": [0.78, 0.79, 0.80], "roughness": 0.35, "metallic": 0.45},
    "plastic": {"roughness": 0.45},                                                # takes the part colour
    "rubber": {"roughness": 0.9},
    "ceramic": {"roughness": 0.18},
    "perf_black": {"texture": {"kind": "perforated", "params": {"n": 12, "hole_frac": 0.33, "border_frac": 0.0,
                                                                "color": [0.05, 0.052, 0.056],
                                                                "hole": [0.005, 0.005, 0.006],
                                                                "border": [0.05, 0.052, 0.056]}},
                   "tile_m": 0.06, "roughness": 0.5, "metallic": 0.3},
    "server_bezel": {"texture": {"kind": "vents", "params": {"n": 6, "color": [0.16, 0.17, 0.18]}},
                     "tile_m": [0.15, 0.0445], "roughness": 0.45, "world_uv": False},
    "cardboard": {"texture": {"kind": "cardboard", "params": {}}, "tile_m": 0.4, "roughness": 0.85},
    # --- light and glass
    "window_sky": {"color": [0.80, 0.88, 0.96], "emissive": [0.80, 0.88, 0.98], "emissive_scale": 1.0,
                   "roughness": 0.05},
    "glass_clear": {"color": [0.85, 0.92, 0.95], "opacity": 0.25, "roughness": 0.05},
    "led_white": {"color": [1.0, 1.0, 1.0], "emissive": [1.0, 0.98, 0.94], "emissive_scale": 4.0},
    "led_green": {"color": [0.1, 0.9, 0.2], "emissive": [0.1, 1.0, 0.25], "emissive_scale": 3.0},
    "led_blue": {"color": [0.1, 0.3, 1.0], "emissive": [0.15, 0.35, 1.0], "emissive_scale": 3.0},
    "led_amber": {"color": [1.0, 0.6, 0.1], "emissive": [1.0, 0.55, 0.08], "emissive_scale": 3.0},
}

# Floor, lights and background of a scene without a `set:` block (or for the keys it leaves out).
DEFAULT_SET = {
    "floor": {"material": "vinyl_floor", "size": 30.0},
    "background": {"color": [0.075, 0.08, 0.085]},
    "lighting": {
        "dome": {"intensity": 450.0, "color": [1.0, 0.99, 0.97]},
        "lights": [
            {"type": "rect", "pos": [0.0, 0.0, 2.2], "size": [1.6, 1.2], "intensity": 6000.0,
             "color": [1.0, 0.98, 0.95]},
            {"type": "distant", "dir": [0.35, -0.25, -1.0], "intensity": 600.0, "angle": 4.0},
        ],
    },
}


def resolve_material(spec) -> dict:
    """Material name / {"base": name, ...} / full dict -> a plain dict (copied)."""
    if isinstance(spec, str):
        if spec not in MATERIALS:
            raise KeyError(f"unknown material {spec!r}; known: {sorted(MATERIALS)}")
        return copy.deepcopy(MATERIALS[spec])
    m = dict(spec)
    base = m.pop("base", None)
    return {**(resolve_material(base) if base else {}), **copy.deepcopy(m)}


def dress(body: Body, material=None, part_materials: dict | None = None) -> Body:
    """Give an existing body a finish (visual only; shape, colliders and physics unchanged).
    ``part_materials``: {part-name prefix: material}; parts without a match use ``material``."""
    if material is not None:
        body.meta["material"] = resolve_material(material)
    if part_materials:
        body.meta.setdefault("part_materials", {}).update(
            {k: resolve_material(v) for k, v in part_materials.items()})
    return body


# ---------------------------------------------------------------- bookkeeping
class Piece(NamedTuple):
    """What a helper added: its bodies and the world AABB (lo, hi) they occupy."""
    bodies: list
    lo: np.ndarray
    hi: np.ndarray

    def __add__(self, other):                    # Piece + Piece -> combined
        if not isinstance(other, Piece):
            return NotImplemented
        return Piece(self.bodies + other.bodies, np.minimum(self.lo, other.lo), np.maximum(self.hi, other.hi))


def set_rng(ep, salt: str = "set") -> np.random.Generator:
    """The set's random stream: seeded by the episode seed and task, independent of the task RNG
    (dressing a scene never changes the task's draws)."""
    return np.random.default_rng([int(ep.seed), zlib.crc32(f"{ep.task_id}:{salt}".encode())])


def _unique(ep, name: str) -> str:
    n, k = name, 1
    while ep.has_body(n):
        k += 1
        n = f"{name}{k}"
    return n


_CORNERS = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)


def part_aabb(b: Body, p: Part) -> tuple[np.ndarray, np.ndarray]:
    """World AABB of one part (round shapes along their own axis)."""
    h = p.shape.half_extents()
    if p.shape.type in ("cylinder", "capsule") and p.shape.axis != "Z":     # (r, r, l) -> along X / Y
        h = h[[2, 0, 1]] if p.shape.axis == "X" else h[[0, 2, 1]]
    q = quat_mul(np.asarray(b.quat, float), np.asarray(p.quat, float))
    c = np.asarray(b.pos) + quat_rotate(np.asarray(b.quat), np.asarray(p.pos))
    w = c + quat_rotate(q, _CORNERS * h)
    return w.min(0), w.max(0)


def body_aabb(b: Body) -> tuple[np.ndarray, np.ndarray]:
    los, his = zip(*(part_aabb(b, p) for p in b.parts))
    return np.min(los, axis=0), np.max(his, axis=0)


class _Builder:
    """Collects parts (world coordinates) with per-part colours and finishes into one body."""

    def __init__(self, name: str):
        self.name, self.parts, self.colors, self.mats = name, [], {}, {}
        self._n: dict[str, int] = {}

    def _pname(self, prefix: str) -> str:
        k = self._n.get(prefix, 0)
        self._n[prefix] = k + 1
        return f"{prefix}_{k:03d}"          # fixed width: no part name is a prefix of another

    def box(self, prefix, size, pos, color, material=None, yaw: float = 0.0):
        n = self._pname(prefix)
        q = tuple(quat_from_yaw(yaw)) if yaw else (1.0, 0.0, 0.0, 0.0)
        self.parts.append(Part(n, Shape.box(size), tuple(pos), q))
        self._tag(n, color, material)
        return n

    def cyl(self, prefix, radius, height, pos, color, material=None, axis="Z"):
        n = self._pname(prefix)
        s = Shape.cylinder(radius, height)
        s.axis = axis
        self.parts.append(Part(n, s, tuple(pos)))
        self._tag(n, color, material)
        return n

    def _tag(self, n, color, material):
        self.colors[n] = tuple(float(c) for c in color)
        if material is not None:
            self.mats[n] = resolve_material(material)

    def add_to(self, ep, kind: str = "static") -> list[Body]:
        if not self.parts:
            return []
        b = Body(_unique(ep, self.name), kind, self.parts, (0.0, 0.0, 0.0), color=(0.5, 0.5, 0.5),
                 tags=["set"], meta={"part_colors": {k: list(v) for k, v in self.colors.items()},
                                     "part_materials": self.mats})
        ep.add(b)
        return [b]


def _piece(bodies) -> Piece:
    if not bodies:
        return Piece([], np.zeros(3), np.zeros(3))
    los, his = zip(*(body_aabb(b) for b in bodies))
    return Piece(list(bodies), np.min(los, axis=0), np.max(his, axis=0))


def assert_clear(ep, lo, hi, ignore=()) -> None:
    """Raise if any set body's AABB overlaps the box [lo, hi] (e.g. the robot's workspace)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    for b in ep.bodies:
        if "set" not in b.tags or b.name in ignore:
            continue
        for p in b.parts:
            plo, phi = part_aabb(b, p)
            if np.all(plo < hi) and np.all(phi > lo):
                raise AssertionError(f"set part {b.name}/{p.name} [{plo.round(3)}, {phi.round(3)}] "
                                     f"enters the keep-clear box [{lo}, {hi}]")


# Frame helpers: a piece is described in its own (u, v) = (along the front, depth into the piece)
# and placed by `front`. u runs to the right when facing the piece's front.
_FRONTS = {"-x": (np.array([0.0, -1.0]), np.array([1.0, 0.0])),   # facing -x: right = -y, depth +x
           "+x": (np.array([0.0, 1.0]), np.array([-1.0, 0.0])),
           "-y": (np.array([1.0, 0.0]), np.array([0.0, 1.0])),
           "+y": (np.array([-1.0, 0.0]), np.array([0.0, -1.0]))}
_YAW = {"-x": 0.0, "+x": 180.0, "-y": 90.0, "+y": -90.0}            # box size given as (depth, width, h)


def _frame(front: str, face_xy, u: float, d: float) -> np.ndarray:
    ru, rd = _FRONTS[front]
    return np.asarray(face_xy, float) + u * ru + d * rd


def _sz(front: str, depth: float, width: float, h: float):
    """Box size (x, y, z) for a box `depth` deep (away from the front) and `width` wide."""
    return (depth, width, h) if front in ("-x", "+x") else (width, depth, h)


# ---------------------------------------------------------------- rooms
def room(ep, *, floor_z: float, x: tuple, y: tuple, height: float = 2.6, walls=("+x", "+y", "-y"),
         material="plaster_wall", skirting=(0.92, 0.91, 0.88), thickness: float = 0.12,
         floor_material=None, windows=(), doors=(), ceiling=True, name: str = "Room") -> Piece:
    """Walls around the rectangle x = (x0, x1), y = (y0, y1) from the floor up ``height``.

    ``walls``: which sides get a wall, named by the side they stand on ("+x" = the wall at x1 ...).
    Each wall stands OUTSIDE the rectangle (its inner face is on the rectangle's edge), so the
    footprint is the rectangle grown by ``thickness`` on the walled sides. Skirting boards (12 mm
    proud, 80 mm high) run along the inner faces. ``floor_material`` sets ``ep.set["floor"]``.
    ``ceiling`` (True or an RGB): a visual ceiling at the top that cameras see but light ignores
    (the dome still lights the room through it; the backdrop shows only past open sides).
    ``windows`` / ``doors``: dicts {wall: "+y", u: centre along the wall (world coordinate along
    it), w, h, sill (window: height of the bottom above the floor)}; a window is a frame + a glowing
    sky pane (visual), a door a frame + leaf + handle on the wall face (all flush prints except the
    10 mm frame and the handle). Walls collide; they are meant to be out of the robot's reach."""
    x0, x1 = x
    y0, y1 = y
    t = thickness
    zc, top = floor_z + height / 2, floor_z + height
    wall_col = (0.87, 0.85, 0.80)
    sk = 0.08
    bodies = []
    spans = {
        "+x": ((x1 + t / 2, (y0 + y1) / 2), (t, y1 - y0 + 2 * t)),
        "-x": ((x0 - t / 2, (y0 + y1) / 2), (t, y1 - y0 + 2 * t)),
        "+y": (((x0 + x1) / 2, y1 + t / 2), (x1 - x0, t)),
        "-y": (((x0 + x1) / 2, y0 - t / 2), (x1 - x0, t)),
    }
    for w in walls:                     # one body per wall: no body's box encloses the room
        B = _Builder(f"Set{name}Wall{'XY'[w[1] == 'y']}{'P' if w[0] == '+' else 'N'}")
        (cx, cy), (sx, sy) = spans[w]
        B.box("wall", (sx, sy, height), (cx, cy, zc), wall_col, material)
        if skirting:
            if w in ("+x", "-x"):
                xs = x1 - 0.006 if w == "+x" else x0 + 0.006
                B.box("skirt", (0.012, y1 - y0, sk), (xs, (y0 + y1) / 2, floor_z + sk / 2), skirting, "plastic")
            else:
                ys = y1 - 0.006 if w == "+y" else y0 + 0.006
                B.box("skirt", (x1 - x0, 0.012, sk), ((x0 + x1) / 2, ys, floor_z + sk / 2), skirting, "plastic")
        bodies += B.add_to(ep)
    if ceiling:
        C = _Builder(f"Set{name}Ceiling")
        C.box("ceiling", (x1 - x0 + 2 * t, y1 - y0 + 2 * t, 0.05), ((x0 + x1) / 2, (y0 + y1) / 2, top + 0.025),
              ceiling if isinstance(ceiling, tuple) else (0.93, 0.93, 0.92), "plaster_wall")
        cb = C.add_to(ep, kind="visual")
        cb[0].meta["camera_only"] = True             # seen by cameras; does not block the dome light
        bodies += cb
    for win in windows:
        bodies += _opening(ep, win, x, y, floor_z, kind="window")
    for door in doors:
        bodies += _opening(ep, door, x, y, floor_z, kind="door")
    if floor_material is not None:
        ep.set.setdefault("floor", {}).setdefault("material", floor_material)     # the spec's choice wins
    return _piece(bodies)


def _opening(ep, o: dict, x, y, floor_z, kind: str) -> list:
    """Window / door print on the inner face of a room wall."""
    wall = o["wall"]
    w, h = o.get("w", 1.0), o.get("h", 1.2 if kind == "window" else 2.05)
    z0 = floor_z + (o.get("sill", 0.95) if kind == "window" else 0.0)
    u = o["u"]
    f = 0.05                                                    # frame width
    vis = _Builder(f"Set{kind.title()}")
    frame = _Builder(f"Set{kind.title()}Frame")
    if wall in ("+x", "-x"):
        xf = x[1] if wall == "+x" else x[0]
        s = -1.0 if wall == "+x" else 1.0                        # into the room
        def P(uu, zz, d=0.0):
            return (xf + s * d, uu, zz)
        def S(du, dz, dd):
            return (dd, du, dz)
    else:
        yf = y[1] if wall == "+y" else y[0]
        s = -1.0 if wall == "+y" else 1.0
        def P(uu, zz, d=0.0):
            return (uu, yf + s * d, zz)
        def S(du, dz, dd):
            return (du, dd, dz)
    fc = (0.95, 0.95, 0.94) if kind == "window" else (0.90, 0.89, 0.86)
    for zz in ([z0, z0 + h] if kind == "window" else [z0 + h]):
        frame.box("frame", S(w + 2 * f, f, 0.02), P(u, zz + (f / 2 if zz > z0 else -f / 2), 0.01), fc, "plastic")
    for uu in (u - w / 2 - f / 2, u + w / 2 + f / 2):
        frame.box("frame", S(f, h + (2 * f if kind == "window" else f), 0.02),
                  P(uu, z0 + h / 2 + (0 if kind == "window" else f / 2), 0.01), fc, "plastic")
    if kind == "window":
        vis.box("pane", S(w, h, 0.002), P(u, z0 + h / 2, 0.002), (0.8, 0.88, 0.96), "window_sky")
        frame.box("mullion", S(0.04, h, 0.016), P(u, z0 + h / 2, 0.008), fc, "plastic")
        frame.box("sill", S(w + 0.16, 0.03, 0.14), P(u, z0 - f - 0.015, 0.07), fc, "plastic")
    else:
        vis.box("leaf", S(w, h, 0.002), P(u, z0 + h / 2, 0.002), (0.78, 0.74, 0.66), "oak")
        frame.box("handle", S(0.12, 0.02, 0.05), P(u + w / 2 - 0.09, z0 + 1.0, 0.03), (0.8, 0.8, 0.8), "chrome")
    return frame.add_to(ep) + vis.add_to(ep, kind="visual")


# ---------------------------------------------------------------- kitchens
def cabinet_fronts(ep, *, front: str, face: float, u: tuple, z: tuple, doors: int | None = None,
                   drawers_top: bool = True, color=(0.90, 0.89, 0.85), material="cabinet_paint",
                   kick: float = 0.10, handle_color=(0.75, 0.76, 0.77), name: str = "Fronts") -> Piece:
    """Base-cabinet fronts on a flat face of an existing body (e.g. the Table under its top).

    ``front``: the direction the face looks; ``face``: its x (for -x/+x) or y (for -y/+y);
    ``u``: the face's extent along it (world y for x faces, world x for y faces); ``z``: (floor, top
    of the fronts), normally (floor_z, work_surface - worktop thickness). Draws a dark 1 mm carcass
    layer, a toe-kick band ``kick`` high, ``doors`` doors (default: one per ~0.5 m) with a drawer row
    above them if ``drawers_top``, 4 mm thick, and bar handles 25 mm proud. Footprint: the face
    grown by 30 mm outward."""
    u0, u1 = sorted(u)
    z0, z1 = z
    ru, rd = _FRONTS[front]
    n = doors or max(1, int(round((u1 - u0) / 0.5)))
    B = _Builder(f"Set{name}")
    out = -rd                                                     # outward normal (x, y)

    def at(uu, d, zz):
        # uu: world coordinate along the face, d: distance outward from the face
        if front in ("-x", "+x"):
            return (face + out[0] * d, uu, zz)
        return (uu, face + out[1] * d, zz)

    def size(du, dz, dd):
        return (dd, du, dz) if front in ("-x", "+x") else (du, dd, dz)

    width = u1 - u0
    B.box("carcass", size(width, z1 - z0, 0.001), at((u0 + u1) / 2, 0.0005, (z0 + z1) / 2), (0.10, 0.10, 0.10), "plastic")
    B.box("kick", size(width - 0.004, kick, 0.003), at((u0 + u1) / 2, 0.0025, z0 + kick / 2), (0.16, 0.16, 0.16), "plastic")
    gap = 0.004
    zt = z1
    if drawers_top:
        dh = 0.14
        for i in range(n):
            a, b = u0 + i * width / n, u0 + (i + 1) * width / n
            B.box("drawer", size(b - a - gap, dh - gap, 0.004), at((a + b) / 2, 0.003, z1 - dh / 2), color, material)
            B.box("handle", size(0.16, 0.012, 0.025), at((a + b) / 2, 0.0175, z1 - dh / 2), handle_color, "chrome")
        zt = z1 - dh
    zb = z0 + kick
    for i in range(n):
        a, b = u0 + i * width / n, u0 + (i + 1) * width / n
        B.box("door", size(b - a - gap, zt - zb - gap, 0.004), at((a + b) / 2, 0.003, (zb + zt) / 2), color, material)
        # handle next to the meeting edge of door pairs, otherwise at the free side
        hu = b - 0.05 if i % 2 == 0 else a + 0.05
        B.box("handle", size(0.012, 0.14, 0.025), at(hu, 0.0175, zt - 0.12), handle_color, "chrome")
    del ru
    return _piece(B.add_to(ep))


def end_panel(ep, *, side: str, face: float, u: tuple, z: tuple, color=(0.90, 0.89, 0.85),
              material="cabinet_paint", name: str = "EndPanel") -> Piece:
    """A flat 4 mm finishing panel on the end face of a counter (``side`` = the direction it faces),
    over ``u`` along the face and heights ``z``."""
    return _flat_panel(ep, side, face, u, z, color, material, name)


def _flat_panel(ep, side, face, u, z, color, material, name) -> Piece:
    u0, u1 = sorted(u)
    z0, z1 = z
    B = _Builder(f"Set{name}")
    out = -_FRONTS[side][1]
    if side in ("-x", "+x"):
        B.box("panel", (0.004, u1 - u0, z1 - z0), (face + out[0] * 0.002, (u0 + u1) / 2, (z0 + z1) / 2), color, material)
    else:
        B.box("panel", (u1 - u0, 0.004, z1 - z0), ((u0 + u1) / 2, face + out[1] * 0.002, (z0 + z1) / 2), color, material)
    return _piece(B.add_to(ep))


def counter_run(ep, *, front: str, face: float, u: tuple, depth: float = 0.60, top_z: float = 0.0,
                floor_z: float = -0.75, top_t: float = 0.04, top_material="quartz_dark",
                door_color=(0.90, 0.89, 0.85), door_material="cabinet_paint", overhang: float = 0.02,
                sink: dict | None = None, name: str = "Counter") -> Piece:
    """A complete counter (carcass + worktop + fronts) for the parts of a kitchen OUTSIDE the task
    area, e.g. further along the wall, out of the robot's reach.

    The fronts lie in the plane ``face`` (x for -x/+x, y for -y/+y) facing ``front``; the counter
    runs along ``u`` = (u0, u1) and goes ``depth`` back from the face. The worktop (``top_t`` thick,
    top at ``top_z``) overhangs the fronts by ``overhang``. ``sink``: {u: centre along the run,
    w, d} cuts a sink opening into the worktop (the worktop becomes four slabs around it) with a
    steel basin 0.18 m deep and a tap. Footprint: u0..u1 along the run, face - overhang .. face +
    depth across it, floor_z .. top_z (tap to top_z + 0.30)."""
    u0, u1 = sorted(u)
    rd = _FRONTS[front][1]
    B = _Builder(f"Set{name}")
    zt0 = top_z - top_t

    def P(uu, d, zz):            # d: depth behind the face (into the counter)
        if front in ("-x", "+x"):
            return (face + rd[0] * d, uu, zz)
        return (uu, face + rd[1] * d, zz)

    def S(du, dd, dz):
        return (dd, du, dz) if front in ("-x", "+x") else (du, dd, dz)

    # carcass (one block, the fronts are drawn on its face)
    B.box("carcass", S(u1 - u0, depth, zt0 - floor_z), P((u0 + u1) / 2, depth / 2, (floor_z + zt0) / 2),
          (0.85, 0.84, 0.80), door_material)
    dtop = depth + overhang
    tc = -overhang + dtop / 2
    if sink:
        su, sw, sd = sink["u"], sink.get("w", 0.50), sink.get("d", 0.40)
        dc = sink.get("depth_c", depth / 2 - 0.02)            # sink centre depth behind the face
        a, b = su - sw / 2, su + sw / 2
        c, e = dc - sd / 2, dc + sd / 2
        B.box("top", S(a - u0, dtop, top_t), P((u0 + a) / 2, tc, top_z - top_t / 2), (0.2, 0.2, 0.2), top_material)
        B.box("top", S(u1 - b, dtop, top_t), P((b + u1) / 2, tc, top_z - top_t / 2), (0.2, 0.2, 0.2), top_material)
        B.box("top", S(sw, c + overhang, top_t), P(su, (-overhang + c) / 2, top_z - top_t / 2), (0.2, 0.2, 0.2), top_material)
        B.box("top", S(sw, depth - e, top_t), P(su, (e + depth) / 2, top_z - top_t / 2), (0.2, 0.2, 0.2), top_material)
        bd = 0.18
        st = (0.72, 0.73, 0.74)
        B.box("basin", S(sw, sd, 0.01), P(su, dc, top_z - bd), st, "brushed_steel")
        for uu in (a + 0.005, b - 0.005):
            B.box("basin", S(0.01, sd, bd), P(uu, dc, top_z - bd / 2), st, "brushed_steel")
        for dd in (c + 0.005, e - 0.005):
            B.box("basin", S(sw, 0.01, bd), P(su, dd, top_z - bd / 2), st, "brushed_steel")
        # tap behind the sink: column + spout
        B.cyl("tap", 0.018, 0.28, P(su, e + 0.06, top_z + 0.14), (0.85, 0.86, 0.87), "chrome")
        sp = P(su, e + 0.06 - 0.11, top_z + 0.27)
        B.box("tap", S(0.025, 0.24, 0.025), sp, (0.85, 0.86, 0.87), "chrome")
    else:
        B.box("top", S(u1 - u0, dtop, top_t), P((u0 + u1) / 2, tc, top_z - top_t / 2), (0.2, 0.2, 0.2), top_material)
    bodies = B.add_to(ep)
    fr = cabinet_fronts(ep, front=front, face=face, u=(u0, u1), z=(floor_z, zt0), color=door_color,
                        material=door_material, name=f"{name}Fronts")
    return _piece(bodies) + fr


def backsplash(ep, *, front: str, face: float, u: tuple, z: tuple, material="subway_tiles",
               thickness: float = 0.008, name: str = "Backsplash") -> Piece:
    """A tiled band on a wall face (``face`` = the wall's inner plane, ``front`` = the direction the
    tiles look, into the room), ``thickness`` proud of the wall. Collides like the wall it is on."""
    u0, u1 = sorted(u)
    z0, z1 = z
    out = -_FRONTS[front][1]
    B = _Builder(f"Set{name}")
    if front in ("-x", "+x"):
        B.box("tiles", (thickness, u1 - u0, z1 - z0), (face + out[0] * thickness / 2, (u0 + u1) / 2, (z0 + z1) / 2),
              (0.93, 0.93, 0.91), material)
    else:
        B.box("tiles", (u1 - u0, thickness, z1 - z0), ((u0 + u1) / 2, face + out[1] * thickness / 2, (z0 + z1) / 2),
              (0.93, 0.93, 0.91), material)
    return _piece(B.add_to(ep))


def wall_cabinets(ep, *, front: str, face: float, u: tuple, z: tuple, depth: float = 0.32,
                  color=(0.90, 0.89, 0.85), material="cabinet_paint", doors: int | None = None,
                  under_light: bool = True, name: str = "WallCabinets") -> Piece:
    """Wall cabinets whose doors lie in the plane ``face`` facing ``front``, ``depth`` deep back to
    the wall, along ``u`` and between heights ``z`` = (bottom, top). Doors with vertical bar
    handles at the bottom corners; an LED strip under the front edge (emissive print) if
    ``under_light``. Footprint: the box plus 30 mm in front of the doors. Keep the bottom out of the
    robot's reach and above the fixed cameras' lines of sight to the task objects."""
    u0, u1 = sorted(u)
    z0, z1 = z
    rd = _FRONTS[front][1]
    B = _Builder(f"Set{name}")

    def P(uu, d, zz):
        if front in ("-x", "+x"):
            return (face + rd[0] * d, uu, zz)
        return (uu, face + rd[1] * d, zz)

    def S(du, dd, dz):
        return (dd, du, dz) if front in ("-x", "+x") else (du, dd, dz)

    B.box("carcass", S(u1 - u0, depth - 0.004, z1 - z0), P((u0 + u1) / 2, depth / 2 + 0.002, (z0 + z1) / 2),
          (0.86, 0.85, 0.81), material)
    n = doors or max(1, int(round((u1 - u0) / 0.45)))
    w = (u1 - u0) / n
    for i in range(n):
        a = u0 + i * w
        B.box("door", S(w - 0.004, 0.004, z1 - z0 - 0.004), P(a + w / 2, 0.002, (z0 + z1) / 2), color, material)
        hu = a + w - 0.04 if i % 2 == 0 else a + 0.04
        B.box("handle", S(0.012, 0.025, 0.12), P(hu, -0.0125, z0 + 0.09), (0.75, 0.76, 0.77), "chrome")
    bodies = B.add_to(ep)
    if under_light:
        L = _Builder(f"Set{name}Led")
        L.box("led", S(u1 - u0 - 0.06, 0.02, 0.004), P((u0 + u1) / 2, 0.04, z0 - 0.002), (1, 1, 1), "led_white")
        bodies += L.add_to(ep, kind="visual")
    return _piece(bodies)


def fridge(ep, *, front: str, face: float, u: tuple, floor_z: float, height: float = 1.85,
           depth: float = 0.66, material="brushed_steel", name: str = "Fridge") -> Piece:
    """A freestanding fridge-freezer: body, two doors (fridge above, freezer below), long bar
    handles. Doors in the plane ``face`` facing ``front``; ``u`` its width span."""
    u0, u1 = sorted(u)
    rd = _FRONTS[front][1]
    B = _Builder(f"Set{name}")

    def P(uu, d, zz):
        if front in ("-x", "+x"):
            return (face + rd[0] * d, uu, zz)
        return (uu, face + rd[1] * d, zz)

    def S(du, dd, dz):
        return (dd, du, dz) if front in ("-x", "+x") else (du, dd, dz)

    st = (0.72, 0.73, 0.74)
    B.box("body", S(u1 - u0, depth - 0.05, height - 0.01), P((u0 + u1) / 2, 0.05 + (depth - 0.05) / 2, floor_z + height / 2),
          st, material)
    split = floor_z + 0.72
    for z0, z1 in ((floor_z + 0.02, split - 0.005), (split + 0.005, floor_z + height - 0.01)):
        B.box("door", S(u1 - u0 - 0.006, 0.05, z1 - z0), P((u0 + u1) / 2, 0.025, (z0 + z1) / 2), st, material)
        hl = min(0.6, z1 - z0 - 0.15)
        hz = z0 + 0.08 + hl / 2 if z0 > split else z1 - 0.08 - hl / 2
        B.box("handle", S(0.022, 0.04, hl), P(u1 - 0.06, -0.02, hz), (0.6, 0.61, 0.62), "aluminium")
    return _piece(B.add_to(ep))


# ---------------------------------------------------------------- benches, shelving, enclosures
def bench(ep, *, x: tuple, y: tuple, top_z: float, floor_z: float, style: str = "lab",
          top_t: float = 0.03, top_material=None, frame_color=(0.82, 0.83, 0.84), shelf: bool = True,
          leg: float = 0.05, name: str = "Bench") -> Piece:
    """A free-standing bench outside the task area: worktop x × y with its top at ``top_z``, four
    square legs ``leg`` wide inset 30 mm, a rail frame under the top and an undershelf 0.15 m above
    the floor. style "lab": black phenolic top, light grey frame; "workshop": oak top, dark grey
    frame. For the task's own work surface use ``bench_frame`` instead."""
    if top_material is None:
        top_material = "phenolic_black" if style == "lab" else "oak"
    if style == "workshop" and frame_color == (0.82, 0.83, 0.84):
        frame_color = (0.22, 0.24, 0.26)
    B = _Builder(f"Set{name}")
    x0, x1 = x
    y0, y1 = y
    B.box("top", (x1 - x0, y1 - y0, top_t), ((x0 + x1) / 2, (y0 + y1) / 2, top_z - top_t / 2),
          (0.06, 0.065, 0.07) if style == "lab" else (0.66, 0.5, 0.32), top_material)
    _bench_legs(B, x, y, top_z - top_t, floor_z, frame_color, leg, shelf)
    return _piece(B.add_to(ep))


def _bench_legs(B, x, y, under_z, floor_z, color, leg, shelf):
    x0, x1 = x
    y0, y1 = y
    inset = 0.03 + leg / 2
    h = under_z - floor_z
    for xx in (x0 + inset, x1 - inset):
        for yy in (y0 + inset, y1 - inset):
            B.box("leg", (leg, leg, h), (xx, yy, floor_z + h / 2), color, "painted_steel")
            B.box("foot", (leg + 0.02, leg + 0.02, 0.012), (xx, yy, floor_z + 0.006), (0.1, 0.1, 0.1), "rubber")
    rail = 0.06
    for yy in (y0 + inset, y1 - inset):
        B.box("rail", (x1 - x0 - 2 * inset, 0.03, rail), ((x0 + x1) / 2, yy, under_z - rail / 2), color, "painted_steel")
    for xx in (x0 + inset, x1 - inset):
        B.box("rail", (0.03, y1 - y0 - 2 * inset, rail), (xx, (y0 + y1) / 2, under_z - rail / 2), color, "painted_steel")
    if shelf:
        B.box("shelf", (x1 - x0 - 2 * inset + leg, y1 - y0 - 2 * inset + leg, 0.02),
              ((x0 + x1) / 2, (y0 + y1) / 2, floor_z + 0.16), color, "painted_steel")


def bench_frame(ep, *, x: tuple, y: tuple, under_z: float, floor_z: float, style: str = "lab",
                frame_color=None, leg: float = 0.05, apron: bool = True, name: str = "BenchFrame") -> Piece:
    """Legs, foot pads and an undershelf drawn on the OUTSIDE of an existing work-surface body whose
    collider reaches the floor (e.g. the Table): the legs stand in front of its faces, 1 mm proud,
    so the work surface and its physics are unchanged. ``under_z`` is the underside of the drawn
    top (work surface - top thickness). Draws a dark apron band under the top if ``apron``."""
    color = frame_color or ((0.82, 0.83, 0.84) if style == "lab" else (0.22, 0.24, 0.26))
    B = _Builder(f"Set{name}")
    x0, x1 = x
    y0, y1 = y
    h = under_z - floor_z
    t = 0.001
    for xx, sx in ((x0 - t - leg / 2, -1), (x1 + t + leg / 2, 1)):
        for yy in (y0 + leg / 2, y1 - leg / 2):
            B.box("leg", (leg, leg, h), (xx, yy, floor_z + h / 2), color, "painted_steel")
    del sx
    if apron:
        B.box("apron", (x1 - x0, 0.004, 0.08), ((x0 + x1) / 2, y0 - 0.002, under_z - 0.04), color, "painted_steel")
        B.box("apron", (x1 - x0, 0.004, 0.08), ((x0 + x1) / 2, y1 + 0.002, under_z - 0.04), color, "painted_steel")
    return _piece(B.add_to(ep))


def shelving(ep, *, front: str, face: float, u: tuple, floor_z: float, height: float = 1.8,
             depth: float = 0.45, levels: int = 5, rng=None, stock: bool = True,
             color=(0.30, 0.33, 0.36), name: str = "Shelving") -> Piece:
    """Steel shelving unit (uprights, ``levels`` shelves) with its open side in the plane ``face``
    facing ``front``. With ``stock``: cartons and bottles on the shelves, seeded by ``rng`` (pass
    ``set_rng(ep)``), kept 20 mm behind the front edge. Footprint: the unit's box."""
    u0, u1 = sorted(u)
    rd = _FRONTS[front][1]
    B = _Builder(f"Set{name}")
    rng = rng if rng is not None else np.random.default_rng(0)

    def P(uu, d, zz):
        if front in ("-x", "+x"):
            return (face + rd[0] * d, uu, zz)
        return (uu, face + rd[1] * d, zz)

    def S(du, dd, dz):
        return (dd, du, dz) if front in ("-x", "+x") else (du, dd, dz)

    for uu in (u0 + 0.02, u1 - 0.02):
        for dd in (0.02, depth - 0.02):
            B.box("post", S(0.035, 0.035, height), P(uu, dd, floor_z + height / 2), color, "painted_steel")
    zs = np.linspace(floor_z + 0.12, floor_z + height - 0.03, levels)
    for z in zs:
        B.box("shelf", S(u1 - u0, depth, 0.025), P((u0 + u1) / 2, depth / 2, z), color, "painted_steel")
    if stock:
        for z, z_next in zip(zs[:-1], zs[1:]):
            clear = z_next - z - 0.05
            uu = u0 + 0.06
            while True:
                w = float(rng.uniform(0.10, 0.28))
                if uu + w > u1 - 0.05:
                    break
                if rng.random() < 0.7:
                    h = float(min(clear, rng.uniform(0.12, 0.30)))
                    d = float(rng.uniform(0.2, depth - 0.06))
                    tint = rng.uniform(0.85, 1.05)
                    B.box("carton", S(w, d, h), P(uu + w / 2, 0.02 + d / 2 + 0.01, z + 0.0125 + h / 2),
                          np.clip(np.array([0.66, 0.50, 0.32]) * tint, 0, 1), "cardboard")
                else:
                    r = 0.035
                    h = float(min(clear, rng.uniform(0.16, 0.26)))
                    for k in range(int(w // (2 * r + 0.01))):
                        col = rng.choice([[0.9, 0.9, 0.9], [0.2, 0.45, 0.8], [0.85, 0.3, 0.2], [0.95, 0.8, 0.2]])
                        B.cyl("bottle", r, h, P(uu + r + k * (2 * r + 0.01), 0.06 + r, z + 0.0125 + h / 2), col, "plastic")
                uu += w + float(rng.uniform(0.01, 0.05))
    return _piece(B.add_to(ep))


def enclosure(ep, *, x: tuple, y: tuple, z: tuple, open_side: str = "-x", window: bool = True,
              color=(0.85, 0.86, 0.84), trim=(0.20, 0.42, 0.62), wall: float = 0.004,
              name: str = "Enclosure") -> Piece:
    """Sheet-metal machine housing (CNC enclosure, cabinet) around the box x × y × z, open on
    ``open_side`` (the robot's side). Side panels carry a window (frame + tinted glass, the glass is
    a visual print) in their upper half if ``window``; a coloured trim band at the top. Walls are
    ``wall`` thick, standing on the box's faces (inside the box). Footprint: the box."""
    x0, x1 = x
    y0, y1 = y
    z0, z1 = z
    B = _Builder(f"Set{name}")
    vis = _Builder(f"Set{name}Glass")
    sides = {"+x": ((x1 - wall / 2, (y0 + y1) / 2), (wall, y1 - y0)),
             "-x": ((x0 + wall / 2, (y0 + y1) / 2), (wall, y1 - y0)),
             "+y": (((x0 + x1) / 2, y1 - wall / 2), (x1 - x0, wall)),
             "-y": (((x0 + x1) / 2, y0 + wall / 2), (x1 - x0, wall))}
    for s, ((cx, cy), (sx, sy)) in sides.items():
        if s == open_side:
            continue
        h = z1 - z0
        if window and s != {"-x": "+x", "+x": "-x", "-y": "+y", "+y": "-y"}[open_side]:
            # lower solid half, window band, upper strip
            wz0, wz1 = z0 + 0.45 * h, z0 + 0.85 * h
            B.box("panel", (sx, sy, wz0 - z0), (cx, cy, (z0 + wz0) / 2), color, "painted_steel")
            B.box("panel", (sx, sy, z1 - wz1), (cx, cy, (wz1 + z1) / 2), color, "painted_steel")
            vis.box("glass", (max(sx, 0.002) if sx < sy else sx * 0.8, max(sy, 0.002) if sy < sx else sy * 0.8,
                              wz1 - wz0), (cx, cy, (wz0 + wz1) / 2), (0.55, 0.62, 0.66), "glass_clear")
            # window frame posts at the panel's ends
            if sx < sy:
                for yy in (y0 + 0.1 * (y1 - y0) / 2, y1 - 0.1 * (y1 - y0) / 2):
                    B.box("panel", (sx, 0.1 * (y1 - y0), wz1 - wz0), (cx, yy, (wz0 + wz1) / 2), color, "painted_steel")
            else:
                for xx in (x0 + 0.1 * (x1 - x0) / 2, x1 - 0.1 * (x1 - x0) / 2):
                    B.box("panel", (0.1 * (x1 - x0), sy, wz1 - wz0), (xx, cy, (wz0 + wz1) / 2), color, "painted_steel")
        else:
            B.box("panel", (sx, sy, h), (cx, cy, (z0 + z1) / 2), color, "painted_steel")
    B.box("roof", (x1 - x0, y1 - y0, wall), ((x0 + x1) / 2, (y0 + y1) / 2, z1 - wall / 2), color, "painted_steel")
    B.box("trim", (x1 - x0 + 0.004, y1 - y0 + 0.004, 0.05), ((x0 + x1) / 2, (y0 + y1) / 2, z1 - 0.03), trim, "painted_steel")
    return _piece(B.add_to(ep) + vis.add_to(ep, kind="visual"))


# ---------------------------------------------------------------- data centre
U_HEIGHT = 0.04445


def rack_frame(ep, *, x0: float = 0.0, y: tuple = (-0.40, 0.40), floor_z: float = 0.0, height: float = 2.0,
               depth: float = 1.07, rail_y: float = 0.2413, fill=((0.10, 0.80),), rng=None,
               front_skip: tuple = (), name: str = "Rack") -> Piece:
    """An open 19-inch network rack with its front plane at x = ``x0`` facing -x, spanning
    ``y`` = (y0, y1) (outer side panels) and ``depth`` back.

    Draws: plinth (0.10 m), side panels, roof, the four 19-inch posts (rail inner faces at
    |y| = ``rail_y``, front posts from x0 to x0 + 0.04) and, in every height band (z0, z1) of
    ``fill``, equipment whose fronts are colliders in the plane x = x0: dummy 1U/2U servers with
    vented bezels and status LEDs, and blank panels, seeded by ``rng``. ``front_skip`` lists (z0, z1)
    bands to leave empty even inside ``fill`` (the task's own equipment). Footprint: x0 .. x0 + depth,
    y0 .. y1, floor_z .. floor_z + height; nothing in front of x0."""
    y0, y1 = y
    rng = rng if rng is not None else np.random.default_rng(0)
    B = _Builder(f"Set{name}")
    L = _Builder(f"Set{name}Leds")
    blk = (0.045, 0.047, 0.05)
    B.box("plinth", (depth, y1 - y0, 0.10), (x0 + depth / 2, (y0 + y1) / 2, floor_z + 0.05), blk, "powder_black")
    B.box("roof", (depth, y1 - y0, 0.02), (x0 + depth / 2, (y0 + y1) / 2, floor_z + height - 0.01), blk, "powder_black")
    for yy in (y0 + 0.01, y1 - 0.01):
        B.box("side", (depth, 0.02, height - 0.12), (x0 + depth / 2, yy, floor_z + 0.10 + (height - 0.12) / 2), blk, "powder_black")
    for s in (-1, 1):
        for xx in (x0 + 0.02, x0 + depth - 0.06):
            yc = s * (rail_y + 0.02)
            B.box("post", (0.04, 0.04, height - 0.12), (xx, yc, floor_z + 0.10 + (height - 0.12) / 2), (0.10, 0.10, 0.11), "powder_black")
        # vertical cable managers between the posts and the side panels (fronts at x0 + 0.04)
        ym = s * (rail_y + 0.04 + (min(abs(y0), abs(y1)) - 0.02 - rail_y - 0.04) / 2)
        wm = min(abs(y0), abs(y1)) - 0.02 - rail_y - 0.04
        if wm > 0.02:
            B.box("manager", (0.02, wm, height - 0.12), (x0 + 0.05, ym, floor_z + 0.10 + (height - 0.12) / 2), (0.06, 0.06, 0.065), "perf_black")
    for z0, z1 in fill:
        z = z0
        while z < z1 - U_HEIGHT * 0.9:
            if any(a - 1e-6 <= z < b for a, b in front_skip):
                z = next(b for a, b in front_skip if a - 1e-6 <= z < b)
                continue
            units = int(rng.choice([1, 1, 2, 2, 2, 4]))
            units = max(1, min(units, int((z1 - z) / U_HEIGHT + 1e-6)))
            for a, b in front_skip:
                if z < a < z + units * U_HEIGHT:
                    units = max(1, int((a - z) / U_HEIGHT + 1e-6))
            h = units * U_HEIGHT - 0.0015
            zc = z + units * U_HEIGHT / 2
            if z + units * U_HEIGHT > z1 + 1e-6 or any(z < a < z + h for a, _ in front_skip):
                z += U_HEIGHT
                continue
            kind = rng.choice(["server", "server", "server", "blank"]) if units < 4 else "server"
            if kind == "blank":
                B.box("blank", (0.003, 2 * rail_y + 0.04, h), (x0 + 0.0015, 0.0, zc), (0.05, 0.052, 0.056), "powder_black")
            else:
                B.box("server", (0.70, 2 * rail_y - 0.004, h), (x0 + 0.35, 0.0, zc), (0.09, 0.095, 0.10), "server_bezel")
                B.box("ear", (0.004, 0.025, h), (x0 + 0.002, -(rail_y + 0.0125), zc), (0.12, 0.12, 0.13), "aluminium")
                B.box("ear", (0.004, 0.025, h), (x0 + 0.002, rail_y + 0.0125, zc), (0.12, 0.12, 0.13), "aluminium")
                for k in range(int(rng.integers(1, 4))):
                    led = rng.choice(["led_green", "led_green", "led_blue", "led_amber"])
                    L.box("led", (0.002, 0.006, 0.004), (x0 - 0.0012, rail_y - 0.03 - 0.012 * k, zc + h / 2 - 0.008),
                          (0.2, 0.9, 0.3), led)
            z += units * U_HEIGHT
    return _piece(B.add_to(ep) + L.add_to(ep, kind="visual"))


def rack_row(ep, *, x0: float, y_start: float, count: int, width: float = 0.60, facing: str = "-x",
             floor_z: float = 0.0, height: float = 2.0, depth: float = 1.07, kind: str = "static",
             rng=None, name: str = "RackRow") -> Piece:
    """``count`` closed racks side by side, starting at y = ``y_start`` and continuing in +y if
    ``width`` > 0 (pass a negative width to go toward -y), front doors (perforated black mesh with
    a handle and a glimpse of LEDs behind) in the plane x = ``x0`` facing ``facing`` ("-x" or "+x").
    ``kind`` "visual" for rows nobody can reach. Footprint: the row's box."""
    rng = rng if rng is not None else np.random.default_rng(1)
    B = _Builder(f"Set{name}")
    s = -1.0 if facing == "-x" else 1.0                     # front normal x
    back = -s                                                 # depth direction
    w = abs(width)
    sgn = 1.0 if width > 0 else -1.0
    blk = (0.045, 0.047, 0.05)
    for i in range(count):
        yc = y_start + sgn * (i + 0.5) * w
        B.box("cab", (depth - 0.03, w - 0.004, height), (x0 + back * (0.03 + (depth - 0.03) / 2), yc, floor_z + height / 2), blk, "powder_black")
        B.box("door", (0.025, w - 0.06, height - 0.16), (x0 + back * 0.0125, yc, floor_z + 0.10 + (height - 0.16) / 2),
              (0.05, 0.052, 0.056), "perf_black")
        B.box("doorframe", (0.025, w - 0.004, 0.06), (x0 + back * 0.0125, yc, floor_z + height - 0.03), blk, "powder_black")
        B.box("doorframe", (0.025, w - 0.004, 0.10), (x0 + back * 0.0125, yc, floor_z + 0.05), blk, "powder_black")
        hy = yc + sgn * (w / 2 - 0.06)
        B.box("handle", (0.03, 0.025, 0.16), (x0 + s * 0.015, hy, floor_z + 1.05), (0.7, 0.7, 0.72), "aluminium")
        if rng.random() < 0.6:
            B.box("label", (0.002, 0.08, 0.03), (x0 + s * 0.001, yc, floor_z + height - 0.03), (0.92, 0.92, 0.9), "plastic")
    return _piece(B.add_to(ep, kind=kind))


def cable_tray(ep, *, x: float, y: tuple, z: float, width: float = 0.30, color=(0.95, 0.78, 0.10),
               name: str = "CableTray") -> Piece:
    """Overhead fibre runner (yellow trough) along y at height z: visual scenery above the racks."""
    y0, y1 = sorted(y)
    B = _Builder(f"Set{name}")
    B.box("floor", (width, y1 - y0, 0.01), (x, (y0 + y1) / 2, z), color, "plastic")
    for s in (-1, 1):
        B.box("wall", (0.008, y1 - y0, 0.10), (x + s * width / 2, (y0 + y1) / 2, z + 0.05), color, "plastic")
    return _piece(B.add_to(ep, kind="visual"))


# ---------------------------------------------------------------- carts and pedestals
def cart(ep, *, deck_xy: tuple, deck_size: tuple, deck_top: float, floor_z: float = 0.0,
         shelf_z: float | None = None, handle: str = "-y", color=(0.18, 0.30, 0.48),
         deck_t: float = 0.02, name: str = "Cart") -> Piece:
    """A utility cart whose top deck is exactly ``deck_size`` (x, y) centred at ``deck_xy`` with its
    upper face at ``deck_top`` (put the task's tray ON it: deck_top = tray underside). Four corner
    legs (30 mm square tube) on casters, a lower shelf at ``shelf_z`` (default floor + 0.25) and a
    push handle on the ``handle`` end below deck level (so nothing rises above the deck).
    Footprint: the deck's x-y box (+ 0.10 m on the handle end) from the floor to ``deck_top``."""
    cx, cy = deck_xy
    sx, sy = deck_size
    B = _Builder(f"Set{name}")
    shelf_z = floor_z + 0.25 if shelf_z is None else shelf_z
    B.box("deck", (sx, sy, deck_t), (cx, cy, deck_top - deck_t / 2), color, "painted_steel")
    caster = 0.10
    lh = deck_top - deck_t - (floor_z + caster)
    for dx in (-1, 1):
        for dy in (-1, 1):
            lx, ly = cx + dx * (sx / 2 - 0.02), cy + dy * (sy / 2 - 0.02)
            B.box("leg", (0.03, 0.03, lh), (lx, ly, floor_z + caster + lh / 2), (0.75, 0.76, 0.77), "aluminium")
            B.box("fork", (0.04, 0.04, 0.03), (lx, ly, floor_z + caster - 0.015), (0.2, 0.2, 0.2), "plastic")
            B.cyl("wheel", 0.035, 0.025, (lx, ly, floor_z + 0.035), (0.05, 0.05, 0.05), "rubber", axis="Y")
    B.box("shelf", (sx, sy, 0.02), (cx, cy, shelf_z), color, "painted_steel")
    if handle:
        ax = 0 if handle in ("-x", "+x") else 1
        s = -1.0 if handle[0] == "-" else 1.0
        if ax == 1:
            hy = cy + s * (sy / 2 + 0.06)
            B.box("handle", (sx * 0.7, 0.025, 0.025), (cx, hy, deck_top - 0.08), (0.1, 0.1, 0.1), "rubber")
            for dx in (-1, 1):
                B.box("handlearm", (0.02, 0.07, 0.02), (cx + dx * sx * 0.3, cy + s * (sy / 2 + 0.03), deck_top - 0.08),
                      (0.75, 0.76, 0.77), "aluminium")
        else:
            hx = cx + s * (sx / 2 + 0.06)
            B.box("handle", (0.025, sy * 0.7, 0.025), (hx, cy, deck_top - 0.08), (0.1, 0.1, 0.1), "rubber")
            for dy in (-1, 1):
                B.box("handlearm", (0.07, 0.02, 0.02), (cx + s * (sx / 2 + 0.03), cy + dy * sy * 0.3, deck_top - 0.08),
                      (0.75, 0.76, 0.77), "aluminium")
    return _piece(B.add_to(ep))


def pedestal(ep, *, base_xyz, floor_z: float = 0.0, style: str = "mobile", column: tuple = (0.20, 0.20),
             base_size: tuple = (0.62, 0.50), base_h: float = 0.30, offset_x: float = -0.10,
             color=(0.88, 0.89, 0.90), name: str = "Mount") -> Piece:
    """The robot's mount, drawn around a column from the floor to the robot base ``base_xyz``.

    style "mobile": a mobile manipulator base (``base_size`` x-y, ``base_h`` tall, centred
    ``offset_x`` behind the column) with bumper strip, status light and wheels, plus the column.
    style "riser": a bolted riser plate on the floor and the column. If the episode already has a
    ``Pedestal`` body (Scene.pedestals) the column is that body and only gets a finish; otherwise a
    column is added. Footprint: the base box and the column."""
    bx, by, bz = (float(v) for v in base_xyz[:3])
    B = _Builder(f"Set{name}")
    if ep.has_body("Pedestal"):
        dress(ep.body("Pedestal"), {"base": "painted_steel", "color": list(color)})
    else:
        B.box("column", (column[0], column[1], bz - floor_z), (bx, by, (floor_z + bz) / 2), color, "painted_steel")
    if style == "mobile":
        sx, sy = base_size
        cx = bx + offset_x
        B.box("base", (sx, sy, base_h - 0.06), (cx, by, floor_z + 0.06 + (base_h - 0.06) / 2), (0.20, 0.21, 0.22), "painted_steel")
        B.box("cover", (sx - 0.04, sy - 0.04, 0.012), (cx, by, floor_z + base_h + 0.006), color, "painted_steel")
        B.box("bumper", (sx + 0.02, sy + 0.02, 0.05), (cx, by, floor_z + 0.085), (0.05, 0.05, 0.05), "rubber")
        for dx in (-1, 1):
            for dy in (-1, 1):
                B.cyl("wheel", 0.06, 0.05, (cx + dx * (sx / 2 - 0.10), by + dy * (sy / 2 - 0.035), floor_z + 0.06),
                      (0.04, 0.04, 0.04), "rubber", axis="Y")
        L = _Builder(f"Set{name}Light")
        L.box("led", (0.004, sy * 0.6, 0.012), (cx - sx / 2 - 0.0125, by, floor_z + base_h - 0.03), (0.2, 0.5, 1), "led_blue")
        bodies = B.add_to(ep) + L.add_to(ep, kind="visual")
    else:
        B.box("plate", (column[0] + 0.16, column[1] + 0.16, 0.02), (bx, by, floor_z + 0.01), (0.3, 0.31, 0.32), "painted_steel")
        bodies = B.add_to(ep)
    pc = _piece(bodies)
    if ep.has_body("Pedestal"):
        lo, hi = body_aabb(ep.body("Pedestal"))
        pc = Piece(pc.bodies, np.minimum(pc.lo, lo), np.maximum(pc.hi, hi))
    return pc


# ---------------------------------------------------------------- props
def utensil_crock(ep, xy, z: float, rng, color=(0.30, 0.42, 0.50), name: str = "Crock") -> Piece:
    """Ceramic utensil crock (r 0.06, h 0.15) with 4 to 6 utensil handles standing in it (up to
    z + 0.32). Footprint: r 0.07 around ``xy``."""
    B = _Builder(f"Set{name}")
    x, y = xy
    B.cyl("crock", 0.06, 0.15, (x, y, z + 0.075), color, "ceramic")
    for k in range(int(rng.integers(4, 7))):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0.0, 0.03)
        h = rng.uniform(0.24, 0.32)
        col = [(0.15, 0.12, 0.10), (0.6, 0.45, 0.3), (0.8, 0.8, 0.8), (0.12, 0.12, 0.12)][int(rng.integers(0, 4))]
        B.cyl("utensil", 0.008, h - 0.02, (x + r * math.cos(a), y + r * math.sin(a), z + 0.02 + (h - 0.02) / 2), col,
              "plastic")
    return _piece(B.add_to(ep))


def paper_towel(ep, xy, z: float, name: str = "PaperTowel") -> Piece:
    """Paper-towel roll on a steel stand (r 0.065, 0.28 tall). Footprint: r 0.08 around ``xy``."""
    B = _Builder(f"Set{name}")
    x, y = xy
    B.cyl("base", 0.08, 0.012, (x, y, z + 0.006), (0.75, 0.76, 0.77), "brushed_steel")
    B.cyl("roll", 0.062, 0.26, (x, y, z + 0.012 + 0.13), (0.96, 0.96, 0.94), "plastic")
    B.cyl("rod", 0.008, 0.30, (x, y, z + 0.15), (0.8, 0.8, 0.8), "chrome")
    return _piece(B.add_to(ep))


def kettle(ep, xy, z: float, name: str = "Kettle") -> Piece:
    """Electric kettle on its base (r 0.09, 0.25 tall incl. handle)."""
    B = _Builder(f"Set{name}")
    x, y = xy
    B.cyl("base", 0.095, 0.02, (x, y, z + 0.01), (0.1, 0.1, 0.1), "plastic")
    B.cyl("body", 0.085, 0.19, (x, y, z + 0.02 + 0.095), (0.80, 0.81, 0.82), "brushed_steel")
    B.box("handle", (0.03, 0.03, 0.17), (x - 0.10, y, z + 0.12), (0.1, 0.1, 0.1), "plastic")
    B.box("spout", (0.05, 0.03, 0.03), (x + 0.10, y, z + 0.17), (0.8, 0.81, 0.82), "brushed_steel")
    B.cyl("lid", 0.05, 0.015, (x, y, z + 0.215), (0.1, 0.1, 0.1), "plastic")
    return _piece(B.add_to(ep))


def dish_rack(ep, center, z: float, size=(0.40, 0.32), rng=None, name: str = "DishRack") -> Piece:
    """Wire dish drainer with a few plates standing in it (0.14 m tall rack, plates to z + 0.25)."""
    rng = rng if rng is not None else np.random.default_rng(2)
    B = _Builder(f"Set{name}")
    cx, cy = center
    sx, sy = size
    wire = (0.85, 0.86, 0.87)
    B.box("tray", (sx + 0.04, sy + 0.04, 0.015), (cx, cy, z + 0.0075), (0.9, 0.9, 0.9), "plastic")
    for s in (-1, 1):
        B.box("rail", (sx, 0.006, 0.006), (cx, cy + s * sy / 2, z + 0.12), wire, "chrome")
        B.box("rail", (0.006, sy, 0.006), (cx + s * sx / 2, cy, z + 0.12), wire, "chrome")
    for dx in (-1, 1):
        for dy in (-1, 1):
            B.box("post", (0.006, 0.006, 0.12), (cx + dx * sx / 2, cy + dy * sy / 2, z + 0.06), wire, "chrome")
    for k in range(int(rng.integers(3, 6))):
        xx = cx - sx / 2 + 0.06 + k * 0.05
        if xx > cx + sx / 2 - 0.04:
            break
        B.cyl("plate", 0.11, 0.012, (xx, cy, z + 0.13), (0.95, 0.95, 0.94), "ceramic", axis="X")
    return _piece(B.add_to(ep))


def box_prop(ep, center, size, material="cardboard", color=(0.66, 0.50, 0.32), yaw: float = 0.0,
             name: str = "Box") -> Piece:
    """A closed box (carton, case) with its base centre at ``center`` (x, y, z_bottom)."""
    B = _Builder(f"Set{name}")
    x, y, z = center
    B.box("box", size, (x, y, z + size[2] / 2), color, material, yaw=yaw)
    if material == "cardboard":
        B.box("tape", (size[0] + 0.001, 0.05, 0.001), (x, y, z + size[2] + 0.0005), (0.75, 0.62, 0.42), "plastic", yaw=yaw)
    return _piece(B.add_to(ep))


def bottle(ep, xy, z: float, radius: float = 0.035, height: float = 0.24, color=(0.2, 0.5, 0.3),
           name: str = "Bottle") -> Piece:
    """Bottle: body cylinder + neck + cap (honest cylinders)."""
    B = _Builder(f"Set{name}")
    x, y = xy
    hb = height * 0.68
    B.cyl("body", radius, hb, (x, y, z + hb / 2), color, "plastic")
    B.cyl("neck", radius * 0.4, height * 0.26, (x, y, z + hb + height * 0.13), color, "plastic")
    B.cyl("cap", radius * 0.45, height * 0.06, (x, y, z + height * 0.97), (0.1, 0.1, 0.1), "plastic")
    return _piece(B.add_to(ep))


def pedal_bin(ep, xy, floor_z: float, height: float = 0.62, radius: float = 0.15, name: str = "Bin") -> Piece:
    """Kitchen pedal bin (steel drum + black lid + pedal)."""
    B = _Builder(f"Set{name}")
    x, y = xy
    B.cyl("drum", radius, height - 0.03, (x, y, floor_z + (height - 0.03) / 2), (0.75, 0.76, 0.77), "brushed_steel")
    B.cyl("lid", radius + 0.005, 0.03, (x, y, floor_z + height - 0.015), (0.08, 0.08, 0.08), "plastic")
    B.box("pedal", (0.08, 0.10, 0.02), (x - radius - 0.03, y, floor_z + 0.04), (0.08, 0.08, 0.08), "plastic")
    return _piece(B.add_to(ep))


def step_stool(ep, xy, floor_z: float, yaw: float = 0.0, color=(0.85, 0.85, 0.83), name: str = "StepStool") -> Piece:
    """Two-step folding stool, 0.50 m tall (top step), 0.42 x 0.40 footprint."""
    B = _Builder(f"Set{name}")
    x, y = xy
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))

    def R(dx, dy):
        return (x + c * dx - s * dy, y + s * dx + c * dy)

    for k, (dx, z) in enumerate(((-0.08, 0.25), (0.08, 0.49))):
        B.box("step", (0.16, 0.40, 0.025), (*R(dx, 0), floor_z + z), color, "plastic", yaw=yaw)
    for dy in (-0.19, 0.19):
        B.box("rail", (0.42, 0.025, 0.025), (*R(0.0, dy), floor_z + 0.02), (0.75, 0.76, 0.77), "aluminium", yaw=yaw)
        for dx in (-0.18, 0.12):
            B.box("leg", (0.025, 0.025, 0.48), (*R(dx, dy), floor_z + 0.25), (0.75, 0.76, 0.77), "aluminium", yaw=yaw)
    return _piece(B.add_to(ep))


# ---------------------------------------------------------------- composite sets
def out_of_reach(piece: Piece, base_xy, radius: float) -> None:
    """Raise if any part of ``piece`` comes within ``radius`` (horizontal distance) of the robot
    base ``base_xy``; use it for scenery that must stay out of the arm's reach."""
    bx, by = (float(v) for v in base_xy[:2])
    for b in piece.bodies:
        for p in b.parts:
            lo, hi = part_aabb(b, p)
            dx = max(lo[0] - bx, 0.0, bx - hi[0])
            dy = max(lo[1] - by, 0.0, by - hi[1])
            if math.hypot(dx, dy) < radius:
                raise AssertionError(f"{b.name}/{p.name} is {math.hypot(dx, dy):.3f} m from the robot base "
                                     f"(< {radius} m): inside the robot's reach")


def home_kitchen(ep, *, counter: str = "Table", floor_z: float = -0.75, base_xy=(-0.45, 0.0),
                 reach: float = 1.05, rng=None, top_material="quartz_dark", door_color=(0.90, 0.89, 0.85),
                 wall_cabinet_z=(0.55, 1.25), props_on_counter=True, room_y: float = 2.4) -> Piece:
    """Dress an existing counter-frame work surface (body ``counter``, a box whose top is z = 0 and
    whose collider reaches the floor) as a home kitchen counter against a wall.

    The counter's +x face is the wall side; its -x face (behind the robot) gets base-cabinet fronts,
    its +-y faces finishing panels, its top the ``top_material`` finish (texture only). Around it:
    the back wall at the counter's +x edge with a tiled backsplash (8 mm tiles, the wall stands
    behind them: nothing new sits on the work surface), wall cabinets above the counter at
    ``wall_cabinet_z`` and 0.32 m deep, side walls at y = +-``room_y``, a counter run with sink,
    dish rack, kettle and window further along the wall on the -y side and a fridge on the +y side,
    both at least ``reach`` from the robot base (checked), a pedal bin and a step stool (below the
    counter top) in the gaps, a utensil crock and a paper-towel stand in the counter's back corners
    if ``props_on_counter``, oak floor, ceiling and under-cabinet lights (``ep.set`` defaults; the
    spec's ``set:`` block wins). Returns everything added; check the wall cabinets against your
    cameras."""
    rng = rng if rng is not None else set_rng(ep)
    T = ep.body(counter)
    (cx, cy, cz), (hx, hy, hz) = T.pos, T.parts[0].shape.half_extents()
    x0, x1, y0, y1 = cx - hx, cx + hx, cy - hy, cy + hy
    top = cz + hz
    tile_t = 0.008
    dress(T, top_material)
    pieces = []
    pieces.append(cabinet_fronts(ep, front="-x", face=x0, u=(y0, y1), z=(floor_z, top - 0.04), color=door_color,
                                 name="CounterFronts"))
    for side, face in (("-y", y0), ("+y", y1)):
        pieces.append(end_panel(ep, side=side, face=face, u=(x0, x1), z=(floor_z, top - 0.04), color=door_color,
                                name="CounterEnd"))
    wall_x = x1 + tile_t
    pieces.append(room(ep, floor_z=floor_z, x=(x0 - 2.2, wall_x), y=(-room_y, room_y), height=2.7,
                       walls=("+x", "+y", "-y"), floor_material="oak_floor",
                       windows=[{"wall": "+x", "u": -1.50, "w": 0.9, "h": 0.9, "sill": top - floor_z + 0.30}],
                       doors=[{"wall": "+y", "u": x0 - 1.0, "w": 0.85}]))
    pieces.append(backsplash(ep, front="-x", face=wall_x, u=(-room_y, room_y), z=(top, top + 0.55), thickness=tile_t))
    pieces.append(wall_cabinets(ep, front="-x", face=wall_x - 0.32, u=(y0, y1), z=wall_cabinet_z, color=door_color))
    # further along the wall: counter run with sink (-y side), fridge (+y side)
    far = []
    gap = 0.50
    far.append(counter_run(ep, front="-x", face=wall_x - 0.60, u=(-room_y, y0 - gap), depth=0.60 - tile_t,
                           top_z=top, floor_z=floor_z, top_material=top_material, door_color=door_color,
                           sink={"u": -1.50, "w": 0.50, "d": 0.38}, name="FarCounter"))
    far.append(dish_rack(ep, (wall_x - 0.30, y0 - gap - 0.30), top, rng=rng))
    far.append(kettle(ep, (wall_x - 0.22, -room_y + 0.35), top))
    far.append(wall_cabinets(ep, front="-x", face=wall_x - 0.32, u=(-room_y, -2.10 + 0.0), z=wall_cabinet_z,
                             color=door_color, name="FarWallCabinets"))
    far.append(fridge(ep, front="-x", face=wall_x - 0.68, u=(y1 + gap, y1 + gap + 0.70), floor_z=floor_z,
                      height=1.85))
    far.append(counter_run(ep, front="-x", face=wall_x - 0.60, u=(y1 + gap + 0.72, room_y), depth=0.60 - tile_t,
                           top_z=top, floor_z=floor_z, top_material=top_material, door_color=door_color,
                           name="FarCounterL"))
    for p in far:
        out_of_reach(p, base_xy, reach)
    pieces += far
    pieces.append(pedal_bin(ep, (wall_x - 0.25, y0 - 0.25), floor_z))
    pieces.append(step_stool(ep, (wall_x - 0.30, y1 + 0.25), floor_z, yaw=90.0))
    if props_on_counter:
        pieces.append(utensil_crock(ep, (x1 - 0.13, y1 - 0.11), top, rng))
        pieces.append(paper_towel(ep, (x1 - 0.12, y0 + 0.12), top))
    s = ep.set
    s.setdefault("lighting", {
        "dome": {"intensity": 400.0, "color": [1.0, 0.97, 0.92]},
        "lights": [
            {"type": "rect", "pos": [(x0 + x1) / 2 - 0.3, 0.0, floor_z + 2.55], "size": [1.2, 0.6], "intensity": 9000.0,
             "color": [1.0, 0.96, 0.90]},
            {"type": "rect", "pos": [x1 - 0.30, 0.0, wall_cabinet_z[0] - 0.01], "size": [0.04, y1 - y0 - 0.1],
             "intensity": 12000.0, "color": [1.0, 0.95, 0.86]},
            {"type": "distant", "dir": [-0.5, 0.35, -0.75], "intensity": 350.0, "angle": 3.0, "color": [1.0, 0.97, 0.9]},
        ]})
    s.setdefault("background", {"color": [0.10, 0.10, 0.11]})
    out = pieces[0]
    for p in pieces[1:]:
        out = out + p
    return out


def floor_decals(ep, *, tiles, z: float, material="raised_floor_perf", size: float = 0.6,
                 name: str = "FloorTiles") -> Piece:
    """Visual 1 mm tiles lying on the floor at height ``z`` (e.g. perforated raised-floor tiles in a
    cold aisle); ``tiles`` = list of (x, y) tile centres."""
    B = _Builder(f"Set{name}")
    for x, y in tiles:
        B.box("tile", (size - 0.004, size - 0.004, 0.001), (x, y, z + 0.0005), (0.7, 0.7, 0.7), material)
    return _piece(B.add_to(ep, kind="visual"))


def data_center_aisle(ep, *, rack_front_x: float = 0.0, rack_y=(-0.40, 0.40), fill=(), keep_free=(),
                      tray: str | None = "Tray", rng=None, hall=(-3.4, 1.8, -3.3, 3.3)) -> Piece:
    """Dress a floor-frame scene whose equipment is mounted in a rack at x = ``rack_front_x``
    (fronts facing -x) as the cold aisle of a data hall.

    Builds: the open 19-inch rack around the task equipment (``rack_frame`` with equipment in the
    height bands ``fill`` and nothing in ``keep_free``), three closed racks on each side as the aisle
    wall (fronts flush with the active rack), the opposite rack row 1.9 m across the aisle, an
    anti-static raised floor with perforated tiles in front of both rows, overhead fibre runners,
    a hall (grey walls, ceiling) ``hall`` = (x0, x1, y0, y1) with rows of ceiling lights, the
    robot's mobile-base mount (``pedestal`` style "mobile") if the episode has a ``Pedestal``, and
    a service cart under the static body ``tray`` (deck = the tray's footprint, top = its
    underside). Lights and floor go to ``ep.set`` as defaults."""
    rng = rng if rng is not None else set_rng(ep)
    x0 = rack_front_x
    pieces = [rack_frame(ep, x0=x0, y=rack_y, fill=fill, front_skip=keep_free, rng=rng, name="Rack")]
    y0, y1 = rack_y
    pieces.append(rack_row(ep, x0=x0, y_start=y1, count=3, width=0.60, rng=rng, name="RackRowL"))
    pieces.append(rack_row(ep, x0=x0, y_start=y0, count=3, width=-0.60, rng=rng, name="RackRowR"))
    xo = x0 - 1.9
    pieces.append(rack_row(ep, x0=xo, y_start=-2.2, count=7, width=0.60, facing="+x", rng=rng, name="RackRowOpp"))
    tiles = [(x0 - 0.3, y) for y in np.arange(-3.0, 3.01, 0.6)] + [(xo + 0.3, y) for y in np.arange(-3.0, 3.01, 0.6)]
    pieces.append(floor_decals(ep, tiles=tiles, z=0.0))
    for xc in (x0 + 0.5, xo - 0.5):
        pieces.append(cable_tray(ep, x=xc, y=(hall[2], hall[3]), z=2.35))
    pieces.append(room(ep, floor_z=0.0, x=(hall[0], hall[1]), y=(hall[2], hall[3]), height=3.0,
                       walls=("+x", "-x", "+y", "-y"), material="grey_wall", skirting=(0.2, 0.2, 0.22),
                       ceiling=(0.55, 0.56, 0.58), floor_material="raised_floor", name="Hall"))
    if ep.has_body("Pedestal"):
        b = ep.robot_bases[0]
        pieces.append(pedestal(ep, base_xyz=b[:3], floor_z=0.0, style="mobile"))
    if tray and ep.has_body(tray):
        T = ep.body(tray)
        (tx, ty, tz), h = T.pos, T.parts[0].shape.half_extents()
        pieces.append(cart(ep, deck_xy=(tx, ty), deck_size=(2 * h[0], 2 * h[1]), deck_top=tz - h[2], floor_z=0.0,
                           handle="-y" if ty < 0 else "+y", name="ServiceCart"))
    aisle_x = (x0 + xo) / 2
    lights = [{"type": "rect", "pos": [aisle_x, float(yy), 2.95], "size": [0.25, 1.1], "intensity": 12000.0,
               "color": [0.93, 0.97, 1.0]} for yy in (-2.4, -1.2, 0.0, 1.2, 2.4)]
    ep.set.setdefault("lighting", {"dome": {"intensity": 300.0, "color": [0.92, 0.96, 1.0]}, "lights": lights})
    ep.set.setdefault("background", {"color": [0.05, 0.055, 0.06]})
    out = pieces[0]
    for p in pieces[1:]:
        out = out + p
    return out
