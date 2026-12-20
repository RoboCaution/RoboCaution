"""tool.fork_transfer — lift a loaded tray out of a furnace on a two-tine fork.

Counter frame (bench top z = 0).

Bodies (every one drawn exactly as it collides):

- ``Hearth``  static: the furnace's base block and the refractory hearth (chamber floor) with the
  sill of the mouth. Contact with it is allowed.
- ``Furnace`` static: shell, refractory side / back walls, roof, the front frame around the mouth and
  the open door. Contact force of fork or tray on it is limited (``furnace_force``).
- ``Rods``    static: the heating rods across the chamber under the roof (also ``furnace_force``).
- ``Rails``   static: the two round-topped ceramic rails on the hearth, with a lip at the front.
- ``Tray``    rigid: setter plate + three lidded crucibles, ONE body. Its centre of mass is offset
  along y by the hidden ``delta`` (``meta["mass_props"]``, written as UsdPhysics.MassAPI
  centerOfMass by engines/isaaclab/usd.py); the three crucibles are identical.
- ``Fork``    rigid: the standard tool handle, a shaft, a heel and two round-topped tines; tines and
  heel carry the tine friction (``meta["part_friction"]``), the handle the tool-grip friction.
- ``ForkRest`` static: steel tool tray at the front right that the fork lies in.
- ``Stand``   static: the cooling stand (fibre board + two rails like the furnace's, no lip).

The set (a materials laboratory) is added last from its own random stream (scenes/sets.py).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.geometry import quat_from_yaw
from ...core.layout import Body, Part, Shape, box_part
from ...core.scene import Scene
from ...core.spec import load_common
from ...registry import register_scene
from .. import sets
from ..visuals import stripe

# ---- colours (linear RGB) -------------------------------------------------------------------
SHELL = (0.74, 0.76, 0.78)          # powder-coated furnace housing
FRONT = (0.13, 0.14, 0.16)          # anthracite front frame / door skin
BRICK = (0.86, 0.80, 0.68)          # insulating firebrick
HEARTH = (0.80, 0.74, 0.62)
ROD = (0.30, 0.17, 0.12)            # silicon-carbide heating rod
ALUMINA = (0.93, 0.92, 0.88)        # rails, setter plate, crucibles
LID = (0.90, 0.89, 0.85)
ORANGE = (0.94, 0.16, 0.006)        # tool handle (scenes/visuals.py ORANGE)
TINE = (0.60, 0.63, 0.66)
BOARD = (0.88, 0.86, 0.80)          # ceramic-fibre board
REST = (0.10, 0.105, 0.11)
RUBBER = (0.03, 0.03, 0.035)
DISPLAY = (0.01, 0.012, 0.015)
LED_RED = (0.9, 0.08, 0.03)


# ---------------------------------------------------------------- shapes
def crowned_bar(length: float, width: float, height: float, n_arc: int = 10) -> Shape:
    """Bar along x, ``width`` across (y), ``height`` tall (z, underside at z = 0), whose top is a
    half-round of radius width / 2 (centred on x = 0)."""
    r = width / 2.0
    zc = height - r
    prof = [(-r, 0.0), (r, 0.0)] + [(r * math.cos(a), zc + r * math.sin(a))
                                   for a in np.linspace(0.0, math.pi, n_arc + 1)]
    pts = [(x, y, z) for x in (-length / 2, length / 2) for y, z in prof]
    return Shape.convex(pts)


def tine_shape(length: float, width: float, thickness: float, chamfer: float, tip_t: float,
               n_arc: int = 10) -> Shape:
    """Fork tine along +x from x = 0 to ``length`` (underside at z = 0, centred on y = 0): round top
    (radius width / 2), the last ``chamfer`` sloping down to a ``tip_t`` thick tip."""
    r = width / 2.0
    zc = thickness - r
    prof = [(-r, 0.0), (r, 0.0)] + [(r * math.cos(a), zc + r * math.sin(a))
                                   for a in np.linspace(0.0, math.pi, n_arc + 1)]
    pts = [(x, y, z) for x in (0.0, length - chamfer) for y, z in prof]
    pts += [(length, y, z) for y in (-r, r) for z in (0.0, tip_t)]
    return Shape.convex(pts)


def _volume_centroid(part: Part) -> tuple[float, np.ndarray]:
    """Volume and centroid (in the parent body frame) of a part at uniform density."""
    s = part.shape
    if s.type == "box":
        v, c = float(np.prod(s.size)), np.zeros(3)
    elif s.type == "cylinder":
        v, c = math.pi * s.radius ** 2 * s.height, np.zeros(3)
    elif s.type == "convex":
        verts, faces = s.hull()
        tri = verts[faces]
        vol6 = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
        v = float(vol6.sum() / 6.0)
        c = (vol6[:, None] * tri.sum(axis=1)).sum(axis=0) / (4.0 * vol6.sum())
    else:
        raise ValueError(s.type)
    return v, np.asarray(part.pos, float) + c          # parts here are not rotated about their centroid


def uniform_centroid(parts) -> np.ndarray:
    vc = [_volume_centroid(p) for p in parts]
    v = np.array([a for a, _ in vc])
    return (v[:, None] * np.array([c for _, c in vc])).sum(axis=0) / v.sum()


def rail_y(diff: dict, fork: dict, rails: dict) -> float:
    """Distance of each rail's centreline from the chamber's centre line: the tines' outer edges plus
    the stated play plus half a rail."""
    t = fork["tines"]
    return t["pitch"] / 2 + t["width"] / 2 + diff["play"] + rails["width"] / 2


@register_scene
class ForkTransfer(Scene):
    task_id = "tool.fork_transfer"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        T = self.table(ep)
        fu, ra, tr, fo, fr, st = (S.obj(n) for n in ("Furnace", "Rails", "Tray", "Fork", "ForkRest", "Stand"))

        # ---- random draws (fixed order) -------------------------------------------------------
        yc = fu["center_y"] + rng.sym(S.reset("furnace")["pos_y"])
        tray_dx = rng.sym(S.reset("tray")["pos_x"])
        stand_xy = np.asarray(st["pos"], float) + rng.xy(S.reset("stand")["pos_xy"])
        tray_mass = rng.scale(tr["mass"], S.reset("tray_mass")["scale"])
        side = rng.choice([-1, 1])
        delta = side * rng.uniform(*diff["delta"])

        # ---- furnace --------------------------------------------------------------------------
        x0 = fu["front_x"]
        D, W, H = fu["size"]
        cw, cd = fu["chamber"]["width"], fu["chamber"]["depth"]
        hz = fu["hearth_z"]
        rod_r = fu["rods"]["radius"]
        hc = diff["clear_height"]
        rod_z = hz + hc + rod_r
        zr = rod_z + rod_r + fu["roof_gap"]                 # underside of the roof
        W2, c2 = W / 2, cw / 2
        sh, fr_t, slab = 0.02, 0.015, 0.012                 # shell, front-frame and hearth-slab thickness

        def B(name, u, y, z):                               # box from extents (u from the front face)
            (u0, u1), (ya, yb), (za, zb) = u, y, z
            return box_part(name, (u1 - u0, yb - ya, zb - za), (x0 + (u0 + u1) / 2, yc + (ya + yb) / 2, (za + zb) / 2))

        hearth = [B("base", (0, D), (-W2, W2), (0, hz - slab)),
                  B("hearth", (fr_t, D - sh), (-W2 + sh, W2 - sh), (hz - slab, hz)),
                  B("sill", (0, fr_t), (-c2, c2), (hz - slab, hz))]
        h_body = ep.add(Body("Hearth", "static", hearth, (0, 0, 0), friction=fu["friction"], color=SHELL,
                             meta={"part_colors": {"hearth": HEARTH, "sill": FRONT}}))
        # controller panel printed on the base's front face (flat: no collision needed)
        stripe(h_body, "display", (0.001, 0.075, 0.032), (x0 - 0.0005, yc - 0.06, 0.085), DISPLAY)
        stripe(h_body, "digits", (0.001, 0.040, 0.012), (x0 - 0.0011, yc - 0.06, 0.087), LED_RED)
        for k, dy in enumerate((0.02, 0.05, 0.08)):
            stripe(h_body, f"key{k}", (0.001, 0.018, 0.012), (x0 - 0.0005, yc + dy, 0.085), (0.55, 0.57, 0.6))
        stripe(h_body, "power", (0.001, 0.016, 0.016), (x0 - 0.0005, yc + 0.15, 0.060), (0.75, 0.05, 0.03))
        stripe(h_body, "panel", (0.001, 0.36, 0.11), (x0 - 0.0002, yc, 0.064), FRONT)

        walls = [B("shell_l", (0, D), (W2 - sh, W2), (hz - slab, H)),
                 B("shell_r", (0, D), (-W2, -W2 + sh), (hz - slab, H)),
                 B("shell_top", (0, D), (-W2 + sh, W2 - sh), (H - sh, H)),
                 B("shell_back", (D - sh, D), (-W2 + sh, W2 - sh), (hz - slab, H - sh)),
                 B("frame_l", (0, fr_t), (c2, W2 - sh), (hz - slab, H - sh)),
                 B("frame_r", (0, fr_t), (-W2 + sh, -c2), (hz - slab, H - sh)),
                 B("frame_top", (0, fr_t), (-c2, c2), (zr, H - sh)),
                 B("brick_l", (fr_t, D - sh), (c2, W2 - sh), (hz, H - sh)),
                 B("brick_r", (fr_t, D - sh), (-W2 + sh, -c2), (hz, H - sh)),
                 B("brick_back", (cd, D - sh), (-c2, c2), (hz, H - sh)),
                 B("brick_roof", (fr_t, cd), (-c2, c2), (zr, H - sh))]
        dr = fu["door"]
        hinge = np.array([x0 - dr["hinge_gap"], yc + W2])
        yaw = -float(dr["open_deg"])
        dq = quat_from_yaw(yaw)
        c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))

        def door_part(name, local, size):                   # local (x, y) in the closed door frame
            lx, ly, lz = local
            p = hinge + np.array([c * lx - s_ * ly, s_ * lx + c * ly])
            return Part(name, Shape.box(size), (p[0], p[1], lz), tuple(dq))

        dw, dh, dt, dz0 = dr["width"], dr["height"], dr["thickness"], dr["bottom_z"]
        # the door's brick plug fills the mouth when the door is closed (local x > 0: the inner face)
        walls += [door_part("door", (-dt / 2, -dw / 2, dz0 + dh / 2), (dt, dw, dh)),
                  door_part("plug", (0.012, -W2, (hz + zr) / 2), (0.024, cw - 0.03, zr - hz - 0.01)),
                  door_part("handle", (-dt - 0.016, -dw + 0.035, dz0 + dh / 2), (0.032, 0.022, 0.16)),
                  door_part("hinge", (-0.01, -0.012, dz0 + dh / 2), (0.02, 0.024, dh * 0.8))]
        f_body = ep.add(Body("Furnace", "static", walls, (0, 0, 0), friction=fu["friction"], color=SHELL,
                             meta={"part_colors": {"frame": FRONT, "brick": BRICK, "door": FRONT, "plug": BRICK,
                                                   "handle": (0.55, 0.57, 0.6), "hinge": (0.45, 0.47, 0.5)}}))
        stripe(f_body, "badge", (0.001, 0.09, 0.02), (x0 - 0.0005, yc, (zr + H - sh) / 2 + 0.01), (0.7, 0.72, 0.74))

        rods = [Part(f"rod{k}", Shape("cylinder", radius=rod_r, height=cw + 0.02, axis="Y"),
                     (x0 + u, yc, rod_z)) for k, u in enumerate(fu["rods"]["x_from_front"])]
        rod_body = ep.add(Body("Rods", "static", rods, (0, 0, 0), friction=fu["friction"], color=ROD))
        sets.dress(rod_body, {"color": list(ROD), "roughness": 0.7, "emissive": [1.0, 0.25, 0.05], "emissive_scale": 0.12})

        # ---- rails ----------------------------------------------------------------------------
        ry = rail_y(diff, fo, ra)
        rw, rh, lip = ra["width"], ra["height"], ra["lip"]
        rx0 = x0 + ra["x_from_front"]
        rails = []
        for k, sy in enumerate((-1, 1)):
            rails.append(Part(f"rail{k}", crowned_bar(ra["length"], rw, rh), (rx0 + ra["length"] / 2, yc + sy * ry, hz)))
            rails.append(box_part(f"lip{k}", (lip["length"], rw, rh + lip["height"]),
                                  (rx0 + lip["length"] / 2, yc + sy * ry, hz + (rh + lip["height"]) / 2)))
        ep.add(Body("Rails", "static", rails, (0, 0, 0), friction=ra["friction"], color=ALUMINA))

        # ---- tray -----------------------------------------------------------------------------
        px, py, pz = tr["plate"]
        cr = tr["crucible"]
        parts = [box_part("plate", (px, py, pz), (0, 0, 0))]
        zb = pz / 2
        for k, yy in enumerate((-cr["pitch"], 0.0, cr["pitch"])):
            parts.append(Part(f"crucible{k}", Shape.frustum(cr["r_bottom"], cr["r_top"], cr["body_h"], 32),
                              (0.0, yy, zb + cr["body_h"] / 2)))
            parts.append(Part(f"lid{k}", Shape.cylinder(cr["lid_r"], cr["lid_t"]),
                              (0.0, yy, zb + cr["body_h"] + cr["lid_t"] / 2)))
            parts.append(Part(f"knob{k}", Shape.cylinder(cr["knob_r"], cr["knob_h"]),
                              (0.0, yy, zb + cr["body_h"] + cr["lid_t"] + cr["knob_h"] / 2)))
        geo_c = uniform_centroid(parts)
        com = [float(geo_c[0]), float(delta), float(geo_c[2])]
        tray_pos = (x0 + tr["inset_x"] + tray_dx, yc, hz + rh + pz / 2)
        ep.add(Body("Tray", "rigid", parts, tray_pos, mass=tray_mass, friction=tr["friction"], color=ALUMINA,
                    tags=["tracked"], meta={"part_colors": {"lid": LID, "knob": LID},
                                            "mass_props": {"com": com, "inertia": tray_inertia(parts, tray_mass, com)}}))

        # ---- fork -----------------------------------------------------------------------------
        stock = load_common()["tool_use"]
        hl, hw, hh = stock["handle"]
        sl, sw, sh_ = fo["shaft"]
        el, ew, eh = fo["heel"]
        tn = fo["tines"]
        x_shaft = hl / 2
        x_heel = x_shaft + sl
        x_tine = x_heel + el
        fparts = [box_part("handle", (hl, hw, hh), (0, 0, hh / 2)),
                  box_part("shaft", (sl, sw, sh_), (x_shaft + sl / 2, 0, sh_ / 2)),
                  box_part("heel", (el, ew, eh), (x_heel + el / 2, 0, eh / 2))]
        tshape = tine_shape(tn["length"], tn["width"], tn["thickness"], tn["tip_chamfer"], tn["tip_t"])
        for k, sy in enumerate((-1, 1)):
            fparts.append(Part(f"tine{k}", tshape, (x_tine, sy * tn["pitch"] / 2, 0.0)))
        rest_z = fr["plate"][2]
        fork_pos = (fr["fork_xy"][0], fr["fork_xy"][1], rest_z)
        fork = ep.add(Body("Fork", "rigid", fparts, fork_pos, mass=fo["mass"], friction=stock["friction"],
                           color=TINE, tags=["tool", "tracked"],
                           meta={"part_colors": {"handle": ORANGE},
                                 "part_friction": {"tine": fo["tine_friction"], "heel": fo["tine_friction"]}}))
        for sy in (-1, 1):                                   # rubber grip inlay, printed flat
            stripe(fork, f"grip{'l' if sy > 0 else 'r'}", (0.056, 0.001, 0.040), (0.0, sy * (hw / 2 + 0.0005), hh / 2),
                   (0.06, 0.06, 0.065))
            for k in range(7):
                stripe(fork, f"rib{k}{'l' if sy > 0 else 'r'}", (0.003, 0.001, 0.040),
                       (-0.024 + 0.008 * k, sy * (hw / 2 + 0.0011), hh / 2), (0.16, 0.16, 0.17))
        stripe(fork, "label", (0.03, 0.026, 0.001), (0.0, 0.0, hh + 0.0005), (0.9, 0.9, 0.88))

        # ---- fork rest ------------------------------------------------------------------------
        fx, fy = fr["fork_xy"]
        L = hl / 2 + x_tine + tn["length"]                   # handle back end to tine tips
        rcx = fx - hl / 2 + L / 2
        gl, gw, gh = fr["guide"]
        gy = fr["plate"][1] / 2 - gw / 2
        rparts = [box_part("plate", fr["plate"], (rcx, fy, rest_z / 2))]
        for k, sy in enumerate((-1, 1)):
            rparts.append(box_part(f"guide{k}", (gl, gw, gh), (fx - hl / 2 + gl / 2 - 0.005, fy + sy * gy, rest_z + gh / 2)))
        ep.add(Body("ForkRest", "static", rparts, (0, 0, 0), friction=fr["friction"], color=REST,
                    meta={"material": sets.resolve_material("powder_black")}))

        # ---- cooling stand --------------------------------------------------------------------
        bx, by = st["board"]
        bt = st["rail_top_z"] - rh
        sry = diff.get("stand_rail_pitch", 2 * ry) / 2          # hard: the stand's rails sit closer together
        sparts = [box_part("board", (bx, by, bt), (stand_xy[0], stand_xy[1], bt / 2))]
        for k, sy in enumerate((-1, 1)):
            sparts.append(Part(f"rail{k}", crowned_bar(st["rail_length"], rw, rh), (stand_xy[0], stand_xy[1] + sy * sry, bt)))
        ep.add(Body("Stand", "static", sparts, (0, 0, 0), friction=st["friction"], color=BOARD,
                    meta={"part_colors": {"rail": ALUMINA}}))

        # ---- contact sensors ------------------------------------------------------------------
        links = [f"{p}/*" for p in robot.prefixes]
        ep.add_sensor("Tray_contact", "Tray", [*links, "Fork", "Rails", "Hearth", "Furnace", "Rods", "Stand",
                                               "ForkRest", "Table"])
        ep.add_sensor("Fork_contact", "Fork", [*links, "Furnace", "Rods", "Hearth", "Rails", "Stand",
                                               "ForkRest", "Table"])

        # ---- params ---------------------------------------------------------------------------
        ep.params.update({
            "delta": float(delta), "tray_com_b": com,
            "furnace_front_x": x0, "furnace_center_y": float(yc), "hearth_z": hz,
            "rod_underside_z": float(rod_z - rod_r), "roof_z": float(zr),
            "rail_y": [float(yc - ry), float(yc + ry)], "rail_top_z": hz + rh,
            "lip_top_z": hz + rh + lip["height"], "rails_x": [rx0, rx0 + ra["length"]],
            "tray_start": [float(v) for v in tray_pos], "tray_half": [px / 2, py / 2, pz / 2],
            "tray_mass": float(tray_mass),
            "stand_center": [float(stand_xy[0]), float(stand_xy[1])], "stand_rail_top_z": st["rail_top_z"],
            "stand_rail_y": [float(stand_xy[1] - sry), float(stand_xy[1] + sry)],
            "fork_start": [float(v) for v in fork_pos], "fork_rest_z": rest_z,
            "tine_pitch": tn["pitch"], "play": diff["play"],
        })
        ep.hidden += ["delta", "tray_com_b"]

        # ---- set: a materials laboratory (built last, own random stream) ------------------------
        materials_lab(ep, T, x0, yc, robot_xy=ep.robot_bases[0][:2])


def tray_inertia(parts, mass: float, com) -> list[float]:
    """Principal moments (body axes) of the tray about ``com``: the uniform-density body's inertia
    about its own centroid, shifted to ``com`` (parallel axis) -- a valid, slightly conservative
    tensor for a load whose mass sits toward one crucible."""
    vc = [_volume_centroid(p) for p in parts]
    vtot = sum(v for v, _ in vc)
    I = np.zeros(3)
    for p, (v, cpos) in zip(parts, vc):
        m = mass * v / vtot
        h = p.shape.half_extents() * 2
        if p.shape.type == "box":
            own = m / 12 * np.array([h[1] ** 2 + h[2] ** 2, h[0] ** 2 + h[2] ** 2, h[0] ** 2 + h[1] ** 2])
        else:                                                # cylinder / frustum about its own axis z
            r, hz = h[0] / 2, h[2]
            own = m * np.array([r * r / 4 + hz * hz / 12, r * r / 4 + hz * hz / 12, r * r / 2])
        d = cpos - np.asarray(com, float)
        I += own + m * np.array([d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2])
    return [float(v) for v in I]


# ---------------------------------------------------------------- set
def materials_lab(ep, table: Body, front_x: float, yc: float, robot_xy) -> None:
    """Dress the counter-frame bench as a materials-lab bench against a wall: phenolic top, cabinet
    fronts, the furnace's controller box, an extraction arm over the furnace, a wall rack with
    crucible tongs and gloves, a hot-surface sign, lab floor and room."""
    rng = sets.set_rng(ep)
    floor_z = load_common()["frames"][ep.frame]["floor_z"]
    (cx, cy, cz), (hx, hy, hz) = table.pos, table.parts[0].shape.half_extents()
    x0, x1, y0, y1 = cx - hx, cx + hx, cy - hy, cy + hy
    top = cz + hz
    sets.dress(table, "phenolic_black")
    wall_x = x1
    pieces = [
        sets.cabinet_fronts(ep, front="-x", face=x0, u=(y0, y1), z=(floor_z, top - 0.03), color=(0.80, 0.82, 0.83),
                            name="BenchFronts"),
        sets.end_panel(ep, side="-y", face=y0, u=(x0, x1), z=(floor_z, top - 0.03), color=(0.80, 0.82, 0.83),
                       name="BenchEndR"),
        sets.end_panel(ep, side="+y", face=y1, u=(x0, x1), z=(floor_z, top - 0.03), color=(0.80, 0.82, 0.83),
                       name="BenchEndL"),
        sets.room(ep, floor_z=floor_z, x=(x0 - 2.4, wall_x), y=(-2.3, 2.3), height=2.8, walls=("+x", "+y", "-y"),
                  material="plaster_wall", floor_material="vinyl_floor",
                  windows=[{"wall": "-y", "u": -1.2, "w": 1.2, "h": 1.1, "sill": 1.0}],
                  doors=[{"wall": "+y", "u": -1.6, "w": 0.9}]),
    ]
    # controller box behind-left of the furnace, on the bench
    Bc = sets._Builder("SetController")
    ccx, ccy = front_x + 0.26, yc + 0.34
    Bc.box("case", (0.20, 0.16, 0.20), (ccx, ccy, top + 0.10), (0.74, 0.76, 0.78), "painted_steel")
    Bc.box("face", (0.002, 0.15, 0.19), (ccx - 0.101, ccy, top + 0.10), FRONT, "plastic")
    Bc.box("lcd", (0.002, 0.08, 0.04), (ccx - 0.1025, ccy + 0.02, top + 0.15), (0.05, 0.25, 0.30), "plastic")
    Bc.box("led", (0.002, 0.012, 0.012), (ccx - 0.1025, ccy - 0.05, top + 0.15), (0.9, 0.2, 0.05), "led_amber")
    for k in range(3):
        Bc.cyl("knob", 0.009, 0.012, (ccx - 0.106, ccy - 0.045 + 0.045 * k, top + 0.07), (0.1, 0.1, 0.1),
               "plastic", axis="X")
    Bc.box("cable", (0.10, 0.012, 0.012), (ccx + 0.12 - 0.02, ccy - 0.07, top + 0.006), (0.05, 0.05, 0.05), "rubber")
    pieces.append(sets._piece(Bc.add_to(ep)))

    # extraction arm: wall bracket, horizontal boom, drop tube and hood above the furnace
    Bx = sets._Builder("SetExtraction")
    hood_x, hood_y, hood_z = front_x + 0.17, yc, 0.72
    Bx.box("bracket", (0.03, 0.16, 0.20), (wall_x - 0.015, hood_y, 1.05), (0.85, 0.86, 0.87), "painted_steel")
    Bx.cyl("boom", 0.038, wall_x - 0.03 - hood_x, ((wall_x - 0.03 + hood_x) / 2, hood_y, 1.05), (0.80, 0.81, 0.82),
           "aluminium", axis="X")
    Bx.cyl("joint", 0.05, 0.09, (hood_x, hood_y, 1.05), (0.20, 0.21, 0.23), "plastic", axis="Y")
    Bx.cyl("drop", 0.038, 1.05 - hood_z - 0.06, (hood_x, hood_y, (1.05 + hood_z + 0.06) / 2), (0.80, 0.81, 0.82),
           "aluminium")
    Bx.cyl("collar", 0.045, 0.03, (hood_x, hood_y, hood_z + 0.075), (0.20, 0.21, 0.23), "plastic")
    pieces.append(sets._piece(Bx.add_to(ep)))
    hood = Body("SetExtractionHood", "static", [Part("hood", Shape.frustum(0.16, 0.05, 0.12, 32), (hood_x, hood_y, hood_z))],
                (0, 0, 0), color=(0.85, 0.86, 0.87), tags=["set"])
    sets.dress(hood, "brushed_steel")
    ep.add(hood)
    pieces.append(sets._piece([hood]))

    # wall rack with crucible tongs and heat-resistant gloves, and a hot-surface sign
    Br = sets._Builder("SetWallRack")
    ry0 = -0.38
    Br.box("rail", (0.02, 0.50, 0.03), (wall_x - 0.01, ry0, top + 0.72), (0.75, 0.76, 0.77), "brushed_steel")
    for k, yy in enumerate((ry0 - 0.20, ry0 - 0.15, ry0 - 0.10)):
        Br.box("hook", (0.05, 0.008, 0.008), (wall_x - 0.035, yy, top + 0.70), (0.75, 0.76, 0.77), "chrome")
        for sgn in (-1, 1):
            Br.box("tong", (0.012, 0.010, 0.42), (wall_x - 0.05, yy + sgn * 0.007, top + 0.48 + 0.02 * k),
                   (0.62, 0.64, 0.66), "brushed_steel")
    for k, yy in enumerate((ry0 + 0.04, ry0 + 0.16)):
        Br.box("hook", (0.05, 0.008, 0.008), (wall_x - 0.035, yy, top + 0.70), (0.75, 0.76, 0.77), "chrome")
        Br.box("glove", (0.035, 0.11, 0.17), (wall_x - 0.045, yy, top + 0.47), (0.72, 0.73, 0.75), "aluminium")
        Br.box("thumb", (0.03, 0.035, 0.07), (wall_x - 0.045, yy + 0.07, top + 0.50), (0.72, 0.73, 0.75), "aluminium")
        Br.box("cuff", (0.045, 0.13, 0.16), (wall_x - 0.045, yy, top + 0.63), (0.62, 0.40, 0.20), "rubber")
    pieces.append(sets._piece(Br.add_to(ep)))

    Bs = sets._Builder("SetSign")
    sx, sy_, sz = wall_x - 0.002, yc - 0.02, top + 0.62
    Bs.box("plate", (0.003, 0.22, 0.30), (sx, sy_, sz), (0.95, 0.95, 0.93), "plastic")
    Bs.box("yellow", (0.002, 0.20, 0.19), (sx - 0.002, sy_, sz + 0.045), (0.95, 0.72, 0.02), "plastic")
    for k in range(9):                                       # warning triangle, drawn as steps
        w = 0.16 * (1 - k / 9)
        Bs.box("tri", (0.002, w, 0.016), (sx - 0.003, sy_, sz - 0.03 + 0.016 * k + 0.008), (0.02, 0.02, 0.02), "plastic")
    for k in range(5):
        w = 0.11 * (1 - k / 5)
        Bs.box("triin", (0.002, w, 0.014), (sx - 0.0035, sy_, sz - 0.018 + 0.014 * k + 0.007), (0.95, 0.72, 0.02),
               "plastic")
    for k in range(3):
        Bs.box("text", (0.002, 0.17 - 0.03 * k, 0.012), (sx - 0.0025, sy_, sz - 0.08 - 0.022 * k), (0.05, 0.05, 0.05),
               "plastic")
    pieces.append(sets._piece(Bs.add_to(ep, kind="visual")))

    # a second bench along the right wall with a balance and sample jars (out of reach)
    pieces.append(sets.bench(ep, x=(-1.10, 0.50), y=(-2.30, -1.65), top_z=top, floor_z=floor_z, name="SideBench"))
    Bb = sets._Builder("SetBalance")
    Bb.box("base", (0.30, 0.22, 0.08), (-0.30, -1.95, top + 0.04), (0.92, 0.92, 0.90), "plastic")
    Bb.box("draft", (0.22, 0.20, 0.22), (-0.28, -1.95, top + 0.19), (0.85, 0.92, 0.95), "glass_clear")
    pieces.append(sets._piece(Bb.add_to(ep)))
    for k in range(4):
        pieces.append(sets.bottle(ep, (0.05 + 0.08 * k, -1.85 - 0.05 * (k % 2)), top, radius=0.03, height=0.16,
                                  color=(0.55, 0.36, 0.12) if k % 2 else (0.85, 0.86, 0.84), name="Jar"))
    pieces.append(sets.shelving(ep, front="-x", face=wall_x - 0.45, u=(1.0, 1.9), floor_z=floor_z, height=1.9,
                                rng=rng, name="Shelving"))

    for p in pieces[3:]:
        if p.bodies and p.bodies[0].name.startswith(("SetSideBench", "SetBalance", "SetJar", "SetShelving",
                                                      "SetWallRack", "SetSign")):
            sets.out_of_reach(p, robot_xy, 0.95)
    # the robot's work volume in front of the furnace and the cameras' lines of sight stay clear
    sets.assert_clear(ep, (-0.60, -0.55, 0.0), (front_x, 0.55, 0.66))
    sets.assert_clear(ep, (-1.0, -0.8, 0.66), (front_x, 0.8, 1.5))
    ep.set.setdefault("lighting", {
        "dome": {"intensity": 420.0, "color": [0.98, 0.99, 1.0]},
        "lights": [
            {"type": "rect", "pos": [-0.1, 0.0, floor_z + 2.75], "size": [1.4, 0.35], "intensity": 9000.0,
             "color": [0.97, 0.99, 1.0]},
            {"type": "rect", "pos": [-0.1, -1.2, floor_z + 2.75], "size": [1.4, 0.35], "intensity": 6000.0,
             "color": [0.97, 0.99, 1.0]},
            {"type": "distant", "dir": [0.45, 0.35, -0.8], "intensity": 350.0, "angle": 3.0, "color": [1.0, 0.98, 0.95]},
        ]})
